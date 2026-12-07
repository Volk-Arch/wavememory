# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0 (the "License").
"""End-to-end verification and reproducible benchmark for `wavememory`."""
from __future__ import annotations

import json
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .engine import HolographicMemory
from .proxy import make_handler
from .sleep_context import SleepContextManager


def main() -> int:
    t0 = time.perf_counter()
    mem = HolographicMemory(size="medium", seed=42)
    t_init = (time.perf_counter() - t0) * 1000
    print(f"0) Init (medium, 4096x32): {t_init:.1f} ms | RAM={mem.stats()['memory_kb']/1024:.1f} MB")

    # 1) Directional recall: A -> B != B -> A (100 pairs)
    pairs = [(f"cause_{i} signal_{i}", f"effect_{i} outcome_{i}") for i in range(100)]
    t0 = time.perf_counter()
    for a, b in pairs:
        mem.remember_pair(a, b)
    t_write = (time.perf_counter() - t0) * 1000
    effects, causes = [b for _, b in pairs], [a for a, _ in pairs]
    fwd_ok, rev_false = 0, 0
    t0 = time.perf_counter()
    for i in range(0, 100, 5):
        a, b = pairs[i]
        tf = mem.predict_next(a, effects, top_k=1)
        tr = mem.predict_next(b, causes, top_k=1)
        fwd_ok += int(bool(tf and tf[0][0] == b and tf[0][1] > 0.15))
        rev_false += int(bool(tr and tr[0][0] == a and tr[0][1] > 0.15))
    t_query = (time.perf_counter() - t0) / 20 * 1000
    assert fwd_ok == 20 and rev_false == 0
    print(f"1) Directional (100 pairs): forward={fwd_ok}/20 (100%), reverse_false={rev_false}/20 (0%) | write={t_write:.1f} ms, query={t_query:.2f} ms")

    # 2) Role binding (subject != object)
    m_role = HolographicMemory(size="medium", seed=7)
    m_role.add("cat chases fox in the garden")
    m_role.add("fox chases cat in the garden")
    r1 = m_role.recall("cat chases fox in the garden", top_k=2)
    r2 = m_role.recall("fox chases cat in the garden", top_k=2)
    assert r1[0]["text"] == "cat chases fox in the garden" and r2[0]["text"] == "fox chases cat in the garden"
    assert r1[0]["score"] > r1[1]["score"] + 0.08 and r2[0]["score"] > r2[1]["score"] + 0.08
    print(f"2) Role binding PASS: q1='{r1[0]['text']}' ({r1[0]['score']} vs {r1[1]['score']}) | q2='{r2[0]['text']}' ({r2[0]['score']} vs {r2[1]['score']})")

    # 3) Sleep consolidation
    m_sleep = HolographicMemory(size="medium", seed=9)
    m_sleep.add("Important: lighthouse launch code is northern amethyst 742", salience=1.8)
    m_sleep.add("Important: lighthouse launch code is northern amethyst 742", salience=1.8)
    for i in range(40):
        m_sleep.add(f"Random casual weather chatter number {i} on Thursday", salience=0.6)
    m_sleep.sleep(hours=8.0, prune_threshold=0.25)
    s2 = m_sleep.sleep(hours=8.0, prune_threshold=0.25)
    rec = m_sleep.recall("what is the lighthouse launch code?", top_k=3)
    assert rec and "742" in rec[0]["text"] and s2["kept"] < 10
    print(f"3) Sleep consolidation (2x8h) PASS: kept={s2['kept']}/41, top1='{rec[0]['text']}' (score={rec[0]['score']})")

    # 4) Dynamic resize (small -> medium without data loss)
    m_grow = HolographicMemory(size="small", seed=15)
    m_grow.add("Important: project Aurora-9 deadline is Friday", salience=1.8)
    m_grow.resize("medium")
    r_g = m_grow.recall("Aurora-9 deadline", top_k=1)
    assert m_grow.n == 4096 and r_g and "Aurora-9" in r_g[0]["text"]
    print(f"4) Resize small->medium PASS: RAM={m_grow.stats()['memory_kb']/1024:.1f} MB, recalled='{r_g[0]['text']}'")

    # 5) Multi-chat namespace isolation (+ shared global)
    m_ns = HolographicMemory(size="small", seed=21)
    m_ns.add("Remember: work database port is 5439", salience=1.8, namespace="work")
    m_ns.add("Remember: home wifi password is sunny-cat", salience=1.8, namespace="home")
    m_ns.add("Remember: my name is Alex", salience=1.8, namespace="global")
    rw = m_ns.recall("database port wifi name", top_k=5, namespace="work")
    rh = m_ns.recall("database port wifi name", top_k=5, namespace="home")
    assert any("5439" in r["text"] for r in rw) and not any("sunny-cat" in r["text"] for r in rw)
    assert any("sunny-cat" in r["text"] for r in rh) and not any("5439" in r["text"] for r in rh)
    assert any("Alex" in r["text"] for r in rw) and any("Alex" in r["text"] for r in rh)
    print(f"5) Chat isolation (work / home + global) PASS: work={len(rw)} items (no leak), home={len(rh)} items (no leak)")

    _check_proxy()
    print("\nALL WAVEMEMORY CHECKS PASSED!")
    return 0


def _check_proxy() -> None:
    seen_req: list[dict] = []

    class _MockUpstream(BaseHTTPRequestHandler):
        def do_GET(self):
            raw = json.dumps({"object": "list", "data": [{"id": "local-8b", "context_length": 4096}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            seen_req.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("Aurora-9 ", "deadline is Friday."):
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': tok}}]})}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, *a):
            return

    up = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    ctx = SleepContextManager(memory=HolographicMemory(size="small"), context_limit=300, keep_recent_turns=4)
    with tempfile.TemporaryDirectory() as td:
        prx = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(ctx, f"http://127.0.0.1:{up.server_address[1]}/v1", "local-8b", "k", Path(td) / "mem.wmem"),
        )
        threading.Thread(target=prx.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{prx.server_address[1]}"
        models = json.loads(urllib.request.urlopen(f"{base}/v1/models", timeout=5).read().decode("utf-8"))
        assert models["data"][0]["id"] == "local-8b"
        history = [
            {"role": "system", "content": "CUSTOM_CLIENT_SYSTEM"},
            {"role": "user", "content": "Remember: project Aurora-9 deadline is Friday."},
            {"role": "assistant", "content": "Noted: project Aurora-9 deadline is Friday."},
        ]
        for i in range(18):
            history.append({"role": "user", "content": f"Routine sprint status message #{i} without details."})
            history.append({"role": "assistant", "content": f"Logged routine message #{i}."})
        history.append({"role": "user", "content": "What is my project name and deadline?"})
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"model": "local-8b", "stream": True, "messages": history}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        sse = urllib.request.urlopen(req, timeout=5).read().decode("utf-8")
        assert "Aurora-9" in sse and "[DONE]" in sse
        fwd_msgs = seen_req[-1]["messages"]
        assert "CUSTOM_CLIENT_SYSTEM" in fwd_msgs[0]["content"] and "Aurora-9" in fwd_msgs[0]["content"]
        assert len(fwd_msgs) < len(history)
        prx.shutdown()
        up.shutdown()
    print(f"5) Proxy (/v1/models + SSE stream + client system + overflow): PASS (sent {len(fwd_msgs)}/{len(history)} msgs, Aurora-9 recalled)")


if __name__ == "__main__":
    raise SystemExit(main())
