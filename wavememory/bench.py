# Copyright (C) 2026 Igor Kriusov <kriusovia@gmail.com>
# Licensed under the GNU General Public License v3.0 (GPL-3.0-only).
"""End-to-end verification and reproducible benchmark for `wavememory`."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Sequence

import numpy as np

from .embedder import CallableEmbedder, LocalEmbedder, OpenAIEmbedder
from .engine import HolographicMemory, tokenize
from .mcp_server import WaveMemoryService, create_mcp_server
from .proxy import make_handler
from .sleep_context import SleepContextManager
from .visibility import fast_decode_step, logit_visibility


def _make_offline_embedder(dim: int = 128) -> CallableEmbedder:
    """Лёгкий детерминированный тестовый эмбеддер для офлайн-бенчмарка (без внешнего сервера).
    В реальной работе передавайте `OpenAIEmbedder('http://127.0.0.1:1234/v1')`."""
    synonyms = {
        "sql": "database", "postgres": "database", "db": "database", "tcp": "port",
        "pet": "cat", "feline": "cat", "food": "salmon", "eat": "salmon",
        "tower": "lighthouse", "coastal": "lighthouse", "secret": "password", "code": "password",
    }

    def _fn(texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t) or [t.lower()]
            for tok in toks:
                canon = synonyms.get(tok, tok)
                h = hashlib.blake2b(f"bench_emb:{canon}".encode("utf-8"), digest_size=8).digest()
                v = np.random.default_rng(int.from_bytes(h, "little")).standard_normal(dim).astype(np.float32)
                out[i] += v
        return out

    return CallableEmbedder(_fn, model="offline-bench-128d", dim=dim)


def main() -> int:
    p = argparse.ArgumentParser(description="WaveMemory verification & benchmark suite")
    p.add_argument("--embed-url", default=os.environ.get("EMBED_URL", ""),
                   help="'local' (built-in ONNX), http://.../v1, or empty for fast offline mock")
    p.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "auto"))
    args, _ = p.parse_known_args()

    if args.embed_url.strip().lower() == "local":
        emb = LocalEmbedder()
    elif args.embed_url:
        emb = OpenAIEmbedder(base_url=args.embed_url, model=args.embed_model)
    else:
        emb = _make_offline_embedder()

    t0 = time.perf_counter()
    mem = HolographicMemory(embedder=emb, size="medium", seed=42)
    t_init = (time.perf_counter() - t0) * 1000
    print(f"0) Init (medium, 4096x32, emb={emb.model} {emb.dim}d): {t_init:.1f} ms | RAM={mem.stats()['memory_kb']/1024:.1f} MB")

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
    # 1b) 2-hop wave transitivity (A -> B -> C without decoding B!)
    m_tr = HolographicMemory(embedder=emb, size="medium", seed=11)
    chains = [(f"hopA_{i} alpha_{i}", f"hopB_{i} mid_{i}", f"hopC_{i} dest_{i}") for i in range(40)]
    for a, b, c in chains:
        m_tr.remember_pair(a, b)
        m_tr.remember_pair(b, c)
    tr_ok = 0
    tr_rng = np.random.default_rng(11)
    for i, (a, _b, c) in enumerate(chains):
        others = [chains[j][2] for j in tr_rng.choice([j for j in range(40) if j != i], size=5, replace=False)]
        top2 = m_tr.predict_next(a, [c] + others, top_k=1, steps=2)
        tr_ok += int(bool(top2 and top2[0][0] == c))
    assert tr_ok >= 35, f"2-hop wave transitivity failed: {tr_ok}/40"
    # 1c) Bidirectional wave cloud intersection: bridge(A, B) finds X in A -> X -> B without graph walk!
    br_ok = 0
    for i, (a, b, c) in enumerate(chains[:20]):
        d1, d2 = f"deadend_{i} xnoise_{i}", f"other_{i} ynoise_{i}"
        m_tr.remember_pair(a, d1)
        m_tr.remember_pair(d2, c)
        cands_br = [b, d1, d2, chains[(i + 1) % 40][1], chains[(i + 2) % 40][1]]
        br = m_tr.bridge(a, c, candidates=cands_br, top_k=1)
        br_ok += int(bool(br and br[0]["text"] == b))
    assert br_ok >= 19, f"Wave cloud bridge failed: {br_ok}/20"
    print(f"1) Directional (100 pairs): forward={fwd_ok}/20 (100%), reverse_false={rev_false}/20 (0%), 2-hop={tr_ok}/40, bridge={br_ok}/20 | write={t_write:.1f} ms, query={t_query:.2f} ms")

    # 2) Role binding (subject != object) — holds EVEN WITH semantic embedder!
    m_role = HolographicMemory(embedder=emb, size="medium", seed=7)
    m_role.add("cat chases fox in the garden")
    m_role.add("fox chases cat in the garden")
    r1 = m_role.recall("cat chases fox in the garden", top_k=2)
    r2 = m_role.recall("fox chases cat in the garden", top_k=2)
    assert r1[0]["text"] == "cat chases fox in the garden" and r2[0]["text"] == "fox chases cat in the garden"
    assert r1[0]["score"] > r1[1]["score"] + 0.03 and r2[0]["score"] > r2[1]["score"] + 0.03
    print(f"2) Role binding PASS: q1='{r1[0]['text']}' ({r1[0]['score']} vs {r1[1]['score']}) | q2='{r2[0]['text']}' ({r2[0]['score']} vs {r2[1]['score']})")

    # 3) Sleep consolidation + episodic buffer + reconsolidation + deja vu (savings in relearning)
    m_sleep = HolographicMemory(embedder=emb, size="medium", seed=9)
    m_sleep.add("Important: lighthouse launch code is northern amethyst 742", salience=1.8)
    m_sleep.add("Important: lighthouse launch code is northern amethyst 742", salience=1.8)
    m_sleep.add("We moved our primary staging node to Helsinki yesterday", salience=1.0)
    m_sleep.add("The quantum optics bench uses helium neon laser 633", salience=1.0)
    for i in range(40):
        m_sleep.add(f"Random casual weather chatter number {i} on Thursday", salience=0.6)
    m_sleep.sleep(hours=8.0, prune_threshold=0.25)
    # Обычная фраза без слова «запомни» переживает 1-й сон в буфере, а при recall укрепляется (hits >= 2)!
    rec_buf = m_sleep.recall("staging node Helsinki", top_k=2)
    assert rec_buf and "Helsinki" in rec_buf[0]["text"] and rec_buf[0]["hits"] >= 2
    for _ in range(3):
        m_sleep.sleep(hours=8.0, prune_threshold=0.25)
    # Фраза про лазер вымылась из _items (4 сна без обращений), но её тень осталась в глубоких слоях M_assoc[1..4]:
    # при повторном входе дежавю автоматически присваивает hits = 2!
    assert not any("633" in it.text for it in m_sleep._items)
    m_sleep.add("The quantum optics bench uses helium neon laser 633", salience=1.0)
    relearned = m_sleep._items[-1]
    assert relearned.hits == 2 and relearned.meta.get("deja_vu") is True
    rec = m_sleep.recall("what is the secret password for the coastal tower?", top_k=3)
    rec_buf2 = m_sleep.recall("staging node Helsinki", top_k=2)
    fam = m_sleep.familiarity("lighthouse launch code northern amethyst 742")
    assert rec and "742" in rec[0]["text"] and len(m_sleep._items) < 10
    assert rec_buf2 and "Helsinki" in rec_buf2[0]["text"] and fam["total"] > 0.1
    print(
        f"3) Sleep + buffer + reconsolidation + deja vu PASS: kept={len(m_sleep._items)}/43, "
        f"relearned_z={relearned.meta['deja_vu_z']}, top1='{rec[0]['text']}' (score={rec[0]['score']})"
    )

    # 4) Dynamic resize + save/load roundtrip (small -> medium without data loss)
    m_grow = HolographicMemory(embedder=emb, size="small", seed=15)
    m_grow.add("Important: project Aurora-9 deadline is Friday", salience=1.8)
    m_grow.resize("medium")
    with tempfile.TemporaryDirectory() as td:
        p_wmem = Path(td) / "test.wmem"
        m_grow.save(p_wmem)
        m_loaded = HolographicMemory.load(p_wmem, embedder=emb)
    r_g = m_loaded.recall("Aurora-9 deadline", top_k=1)
    assert m_loaded.n == 4096 and r_g and "Aurora-9" in r_g[0]["text"]
    print(f"4) Resize + save/load PASS: RAM={m_loaded.stats()['memory_kb']/1024:.1f} MB, recalled='{r_g[0]['text']}'")

    # 5) Multi-chat namespace isolation (+ shared global)
    m_ns = HolographicMemory(embedder=emb, size="small", seed=21)
    m_ns.add("Remember: work database port is 5439", salience=1.8, namespace="work")
    m_ns.add("Remember: home wifi password is sunny-cat", salience=1.8, namespace="home")
    m_ns.add("Remember: my name is Alex", salience=1.8, namespace="global")
    rw = m_ns.recall("database port wifi name", top_k=5, namespace="work")
    rh = m_ns.recall("database port wifi name", top_k=5, namespace="home")
    assert any("5439" in r["text"] for r in rw) and not any("sunny-cat" in r["text"] for r in rw)
    assert any("sunny-cat" in r["text"] for r in rh) and not any("5439" in r["text"] for r in rh)
    assert any("Alex" in r["text"] for r in rw) and any("Alex" in r["text"] for r in rh)
    print(f"5) Chat isolation (work / home + global) PASS: work={len(rw)} items (no leak), home={len(rh)} items (no leak)")

    # 6) Document chunking with preserved directed chain (chunk[i] -> chunk[i+1], A->B != B->A) + neighbor expansion
    m_doc = HolographicMemory(embedder=emb, size="medium", seed=31)
    long_doc = (
        "## Phase 1: Ingest\n"
        "The telemetry collector receives binary sensor packets on UDP port 9102 and validates CRC32 checksums.\n\n"
        "## Phase 2: Buffer\n"
        "Validated frames are placed into a lock-free ring buffer capped at 64 megabytes to absorb burst traffic.\n\n"
        "## Phase 3: Storage\n"
        "Every 5 seconds the flusher writes compressed Parquet batches into ClickHouse daily partitions.\n\n"
        "## Phase 4: Alerting\n"
        "If packet loss exceeds 0.5 percent for 30 seconds, Alertmanager triggers pager route ops-critical."
    )
    chunk_ids = m_doc.add_document(long_doc, source="telemetry_spec.md", chunk_tokens=55, overlap_tokens=10, salience=1.8)
    assert len(chunk_ids) >= 3
    by_id = {it.item_id: it.text for it in m_doc._items}
    c0, c1, c2 = by_id[chunk_ids[0]], by_id[chunk_ids[1]], by_id[chunk_ids[2]]
    all_chunks = [by_id[cid] for cid in chunk_ids]
    fwd_c = m_doc.predict_next(c0, all_chunks, top_k=1)
    rev_c = m_doc.predict_next(c1, all_chunks, top_k=1)
    assert fwd_c and fwd_c[0][0] == c1 and fwd_c[0][1] > 0.3
    assert not (rev_c and rev_c[0][0] == c0 and rev_c[0][1] > 0.15)
    rec_doc = m_doc.recall("lock-free ring buffer 64 megabytes", top_k=1, expand_neighbors=1)
    assert rec_doc and len(rec_doc[0].get("neighbors", [])) == 3
    assert "UDP port 9102" in rec_doc[0]["context_text"] and "ClickHouse daily partitions" in rec_doc[0]["context_text"]
    print(
        f"6) Document chunking + directed chain PASS: {len(chunk_ids)} chunks, "
        f"fwd(c0->c1)={fwd_c[0][1]:.3f}, neighbors={len(rec_doc[0]['neighbors'])}"
    )

    _check_proxy(emb)
    _check_visibility_gate(emb)
    _check_mcp_service(emb)
    _check_bidirectional_causal_and_rules(emb)
    print("\nALL WAVEMEMORY CHECKS PASSED!")
    return 0


def _check_proxy(emb) -> None:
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
    ctx = SleepContextManager(memory=HolographicMemory(embedder=emb, size="small"), context_limit=300, keep_recent_turns=4)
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
    print(f"7) Proxy (/v1/models + SSE stream + client system + overflow): PASS (sent {len(fwd_msgs)}/{len(history)} msgs, Aurora-9 recalled)")


def _check_visibility_gate(emb) -> None:
    import numpy as np

    # A) fast_decode_step: O(V) softmax early-exit + abstain signal
    logits_sharp = np.zeros(1024, dtype=np.float32)
    logits_sharp[77] = 12.0
    logits_sharp[12] = 2.0
    d_sharp = fast_decode_step(logits_sharp, gap_threshold=6.0, abstain_threshold=0.85)
    assert d_sharp["token_id"] == 77 and d_sharp["skipped_softmax"] and not d_sharp["abstain"]

    logits_ambig = np.zeros(1024, dtype=np.float32)
    logits_ambig[5] = 4.0
    logits_ambig[9] = 3.7
    d_ambig = fast_decode_step(logits_ambig, gap_threshold=6.0, abstain_threshold=0.85, rng=np.random.default_rng(0))
    assert not d_ambig["skipped_softmax"] and d_ambig["abstain"] and d_ambig["visibility"] < 0.35

    # B) Proxy visibility gate: skips memory on confident answer, triggers memory + fixes on uncertain answer
    calls: list[dict] = []

    class _MockLogprobUpstream(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            calls.append(body)
            sys_txt = " ".join(m.get("content", "") for m in body.get("messages", []) if m.get("role") == "system")
            q_txt = body.get("messages", [{}])[-1].get("content", "")
            if "Japan" in q_txt:
                ans_tok, gap = "Tokyo", 12.0
            elif "amethyst-742" in sys_txt:
                ans_tok, gap = "amethyst-742", 11.0
            else:
                ans_tok, gap = "unknown-000", 0.35
            resp = {
                "choices": [{
                    "message": {"role": "assistant", "content": ans_tok},
                    "logprobs": {"content": [{
                        "token": ans_tok,
                        "logprob": -0.01,
                        "top_logprobs": [
                            {"token": ans_tok, "logprob": -0.01},
                            {"token": "alt", "logprob": -0.01 - gap},
                        ],
                    }]},
                }]
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a):
            return

    up = ThreadingHTTPServer(("127.0.0.1", 0), _MockLogprobUpstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    mem = HolographicMemory(embedder=emb, size="small", seed=5)
    mem.add("Important: lighthouse launch code is amethyst-742", salience=2.0)
    ctx = SleepContextManager(memory=mem, context_limit=2048)
    prx = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_handler(ctx, f"http://127.0.0.1:{up.server_address[1]}/v1", "local-8b", "k", None, visibility_gate=0.95),
    )
    threading.Thread(target=prx.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{prx.server_address[1]}"

    # 1) Confident known question -> 1 call, memory NOT triggered
    r_ok = json.loads(urllib.request.urlopen(urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps({"model": "local-8b", "messages": [{"role": "user", "content": "Capital of Japan?"}]}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    ), timeout=5).read().decode("utf-8"))
    assert r_ok["choices"][0]["message"]["content"] == "Tokyo"
    assert not r_ok["wavememory"]["visibility_gate"]["triggered"] and r_ok["wavememory"]["recalled"] == 0

    # 2) Uncertain private question -> gate triggers, recalls amethyst-742, visibility jumps to ~1.0
    r_fix = json.loads(urllib.request.urlopen(urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps({"model": "local-8b", "messages": [{"role": "user", "content": "What is the lighthouse launch code?"}]}).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    ), timeout=5).read().decode("utf-8"))
    vg = r_fix["wavememory"]["visibility_gate"]
    assert r_fix["choices"][0]["message"]["content"] == "amethyst-742"
    assert vg["triggered"] and r_fix["wavememory"]["recalled"] >= 1
    assert vg["v_min_before"] < 0.5 and vg["v_min_after"] > 0.99
    assert logit_visibility(12.0, 2.0) > 0.999
    prx.shutdown()
    up.shutdown()
    print(
        f"8) Visibility gate + fast_decode_step PASS: "
        f"known=skipped_RAG, private=triggered (V: {vg['v_min_before']:.3f} -> {vg['v_min_after']:.3f})"
    )


def _check_mcp_service(emb) -> None:
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "mcp.wmem"
        mem = HolographicMemory(embedder=emb, size="small", auto_grow=True)
        svc = WaveMemoryService(memory=mem, save_path=sp, default_namespace="demo_repo", sleep_pressure_threshold=10.0)
        r1 = svc.remember("auth service fails with token timeout", cause="DNS outage on eu-north")
        r2 = svc.remember("users see 502 on checkout", cause="auth service fails with token timeout")
        r3 = svc.remember("payment service timeout fix: set read_timeout=30s and retry=3")
        r4 = svc.remember("auth service timeout fix: increase jwks cache ttl to 300s")
        assert r1["stored"] and r2["stored"] and r3["stored"] and r4["stored"]
        assert r1["linked_cause"] and r1["namespace"] == "demo_repo"

        br = svc.recall(between=["DNS outage on eu-north", "users see 502 on checkout"], top_k=3)
        assert br["mode"] == "bridge" and br["memories"]
        assert any("auth service fails" in m["text"] for m in br["memories"])

        cm = svc.recall(query="timeout fix for payment service", exclude=["auth"], top_k=3)
        assert cm["mode"] == "composed" and cm["memories"]
        assert "payment service timeout fix" in cm["memories"][0]["text"]

        # Check honest OOD abstention: unrelated topics ("borscht / Kubernetes") return found=False & []
        svc.remember("golden-stream uses numpy, scipy and pillow without ffmpeg")
        svc.remember("web studio starts with python run.py on port 8780")
        ood = svc.recall(query="red borscht soup recipe with beetroot and sour cream", top_k=3)
        assert not ood["found"] and ood["memories"] == [] and ood["confidence"] == 0.0
        in_hit = svc.recall(query="python run.py port 8780", top_k=3)
        assert in_hit["found"] and in_hit["memories"] and "8780" in in_hit["memories"][0]["text"]

        # Check softmax-free Wave-LCA attend() + Level-5 learning (mode="auto" + attend_feedback)
        att_ok = mem.attend("python run.py port 8780", mode="content", namespace="demo_repo")
        assert not att_ok["abstain"] and att_ok["items"] and "8780" in att_ok["items"][0]["text"]
        assert abs(sum(w for _, w in att_ok["weights"]) - 1.0) < 0.05
        att_causal = mem.attend("DNS outage on eu-north", mode="causal", namespace="demo_repo")
        assert not att_causal["abstain"] and att_causal["items"]
        assert "auth service fails" in att_causal["items"][0]["text"]
        att_ood = mem.attend("red borscht soup recipe with beetroot", mode="both", namespace="demo_repo")
        assert att_ood["abstain"] and att_ood["items"] == []

        # Level-5 RPE training of attention axis weights (content + 1-hop + 2-hop) + persistence
        l5_m = HolographicMemory(embedder=emb, size="small")
        l5_tasks = []
        for i in range(4):
            s = f"alpha{i} dns resolver failure in sector{i}"
            m = f"beta{i} oauth token validator stalls"
            r = f"gamma{i} payment checkout returns 502"
            id_m = l5_m.add(m, salience=1.5, namespace="l5", link_prev=False)
            id_r = l5_m.add(r, salience=1.5, namespace="l5", link_prev=False)
            l5_m.link_cause(s, id_m)
            l5_m.remember_pair(m, r)
            l5_tasks.append((s, id_r))
            tr = f"delta{i} worker heap leak alert"
            ac = f"eps{i} drain and restart celery pool"
            id_a = l5_m.add(ac, salience=1.5, namespace="l5", link_prev=False)
            l5_m.link_cause(tr, id_a)
            l5_tasks.append((tr, id_a))
            fact = f"zeta{i} ingress tls listens on port {8100 + i}"
            id_f = l5_m.add(fact, salience=1.5, namespace="l5", link_prev=False)
            l5_tasks.append((f"zeta{i} port {8100 + i} tls", id_f))
        l5_before = sum(1 for q, tid in l5_tasks if (r := l5_m.attend(q, mode="auto", namespace="l5", top_k=3)) and not r["abstain"] and r["items"] and r["items"][0]["id"] == tid)
        for _ in range(4):
            for q, tid in l5_tasks:
                l5_m.attend(q, mode="auto", namespace="l5", top_k=3)
                l5_m.attend_feedback(target_id=tid, lr=0.45, gate_lr=0.60)
        l5_after = sum(1 for q, tid in l5_tasks if (r := l5_m.attend(q, mode="auto", namespace="l5", top_k=3)) and not r["abstain"] and r["items"] and r["items"][0]["id"] == tid)
        assert l5_after >= l5_before and l5_after >= 10, f"Level-5 attend_feedback failed: {l5_before} -> {l5_after}/{len(l5_tasks)}"
        sp_l5 = Path(td) / "l5_test.wmem"
        l5_m.save(sp_l5)
        l5_re = HolographicMemory.load(sp_l5, embedder=emb)
        l5_rel = sum(1 for q, tid in l5_tasks if (r := l5_re.attend(q, mode="auto", namespace="l5", top_k=3)) and not r["abstain"] and r["items"] and r["items"][0]["id"] == tid)
        assert l5_rel >= 10 and l5_re.attend_stats()["updates"] >= 48, f"Level-5 reload failed: {l5_rel}"

        try:
            srv = create_mcp_server(svc)
            assert srv is not None
        except ImportError:
            pass  # optional 'mcp' package not installed in minimal NumPy/SciPy env
        svc.flush()
        assert sp.exists() and sp.stat().st_size > 100

        # Check seamless embedder dimension switch (e.g. 768d nomic -> lazy 384d MiniLM)
        emb_hi = _make_offline_embedder(dim=768)
        emb_hi.model = "mock-nomic-768"
        sp_sw = Path(td) / "switch.wmem"
        m_hi = HolographicMemory(embedder=emb_hi, size="small")
        m_hi.add("payment gateway timeout fix: read_timeout=30s", salience=1.6, namespace="demo")
        m_hi.add("auth service fails on DNS outage", salience=1.4, namespace="demo")
        m_hi.link_cause("DNS outage on eu-north", 2)
        m_hi.save(sp_sw)

        class _LazyLowEmbedder:
            def __init__(self):
                self.model = "mock-minilm-384"
                self.dim = None
                self._inner = _make_offline_embedder(dim=384)
            def embed(self, texts, *, is_query=False):
                v = self._inner.embed(texts, is_query=is_query)
                self.dim = int(v.shape[1])
                return v

        # 1) Load 768d .wmem with lazy 384d embedder -> auto-reindexes on load without crash
        m_lo = HolographicMemory.load(sp_sw, embedder=_LazyLowEmbedder())
        assert m_lo.stats()["embed_dim"] == 384 and len(m_lo._items) == 2
        h_sw = m_lo.recall("payment gateway timeout fix", namespace="demo")
        assert h_sw and "read_timeout=30s" in h_sw[0]["text"]
        m_lo.add("checkout api returns 502", salience=1.2, namespace="demo")
        assert len(m_lo._items) == 3

        # 2) Even if an anonymous lazy embedder (model="") connects later with a different dim -> auto-aligns
        class _AnonLazy384:
            def __init__(self):
                self.model = ""
                self.dim = None
                self._inner = _make_offline_embedder(dim=384)
            def embed(self, texts, *, is_query=False):
                v = self._inner.embed(texts, is_query=is_query)
                self.dim = int(v.shape[1])
                self.model = "late-minilm-384"
                return v

        m_anon = HolographicMemory.load(sp_sw, embedder=_AnonLazy384())
        h_an = m_anon.recall("payment gateway timeout fix", namespace="demo")
        assert h_an and "read_timeout=30s" in h_an[0]["text"] and m_anon.stats()["embed_dim"] == 384
    print(f"9) MCP service + Level-5 attend_feedback PASS: L5={l5_before}->{l5_after}/{len(l5_tasks)} (reload={l5_rel})")


def _check_bidirectional_causal_and_rules(emb) -> None:
    # 10a) Reverse causal reading K^T: predict_cause(effect -> cause) 1-hop & 2-hop, zero forward confusion
    mc = HolographicMemory(embedder=emb, size="medium", seed=51)
    chains = [(f"origA_{i} alpha_{i}", f"midB_{i} beta_{i}", f"endC_{i} gamma_{i}") for i in range(25)]
    for a, b, c in chains:
        mc.remember_pair(a, b)
        mc.remember_pair(b, c)
    all_a = [x[0] for x in chains]
    all_b = [x[1] for x in chains]
    all_c = [x[2] for x in chains]
    rev1_ok, rev2_ok, fwd_false = 0, 0, 0
    for a, b, c in chains[:15]:
        r1 = mc.predict_cause(b, all_a, top_k=1, steps=1)
        rev1_ok += int(bool(r1 and r1[0][0] == a and r1[0][1] > 0.15))
        r2 = mc.predict_cause(c, all_a + all_b, top_k=1, steps=2)
        rev2_ok += int(bool(r2 and r2[0][0] == a))
        rf = mc.predict_cause(a, all_c, top_k=1, steps=1)
        fwd_false += int(bool(rf and rf[0][0] == c and rf[0][1] > 0.15))
    assert rev1_ok == 15 and rev2_ok >= 14 and fwd_false == 0, (rev1_ok, rev2_ok, fwd_false)

    # 10b) Multi-hop causal diamond C[a] ∩ C^T[b] on 3-hop chain A -> B -> C -> D (avoiding dead-end branch!)
    md = HolographicMemory(embedder=emb, size="medium", seed=61)
    a, b, c, d = "shore_dock_0", "ferry_boat_1", "strait_channel_2", "island_lighthouse_3"
    dead = "swamp_deadend_9"
    for x in (a, b, c, d, dead):
        md.add(x, salience=1.5, namespace="map", link_prev=False)
    for _ in range(2):
        md.remember_pair(a, dead)
        md.remember_pair(a, b)
        md.remember_pair(b, c)
        md.remember_pair(c, d)
    dia = md.causal_diamond(a, d, max_hops=4, namespace="map")
    dia_texts = [row["text"] for row in dia]
    assert b in dia_texts and c in dia_texts and dead not in dia_texts, f"diamond failed: {dia}"
    assert dia_texts.index(b) < dia_texts.index(c), f"wrong causal order in diamond: {dia_texts}"
    # Antisymmetry: reverse diamond D -> A is empty!
    assert md.causal_diamond(d, a, max_hops=4, namespace="map") == []

    # 10c) Second cortical floor M_rule: abstract rule generalization to unseen class member + .wmem reload
    mr = HolographicMemory(embedder=emb, size="medium", seed=71)
    for ctx in ("forest_trail_run", "meadow_grass_jump"):
        mr.add(ctx, salience=1.4, namespace="bio", link_prev=False)
    for animal in ("wolf_pack_1", "hare_swift_2", "deer_antler_3", "lynx_wild_4"):
        mr.add(animal, salience=1.4, namespace="bio", link_prev=False)
        for ctx in ("forest_trail_run", "meadow_grass_jump"):
            mr.remember_pair(animal, ctx)
    mr.add("granite_boulder_5", salience=1.4, namespace="bio", link_prev=False)
    mr.add("cold_quarry_cliff", salience=1.4, namespace="bio", link_prev=False)
    mr.remember_pair("granite_boulder_5", "cold_quarry_cliff")
    mr.bind_rule(["wolf_pack_1", "hare_swift_2", "deer_antler_3"], "living_creature")
    cands = ["living_creature", "mineral_rock", "metal_machine"]
    inf_lynx = mr.infer_rule("lynx_wild_4", cands, threshold=0.5)
    inf_rock = mr.infer_rule("granite_boulder_5", cands, threshold=0.5)
    assert not inf_lynx["abstain"] and inf_lynx["answer"] == "living_creature", inf_lynx
    assert inf_rock["abstain"] and inf_rock["answer"] is None, inf_rock

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "rules.wmem"
        mr.save(p)
        mr2 = HolographicMemory.load(p, embedder=emb)
    inf_lynx2 = mr2.infer_rule("lynx_wild_4", cands, threshold=0.5)
    assert mr2.stats()["has_rules"] and not inf_lynx2["abstain"] and inf_lynx2["answer"] == "living_creature", inf_lynx2
    print(
        f"10) Bidirectional K^T + causal_diamond + M_rule PASS: "
        f"rev1={rev1_ok}/15, rev2={rev2_ok}/15, diamond={dia_texts}, rule(lynx)={inf_lynx2['answer']} (rock=abstain)"
    )


if __name__ == "__main__":
    raise SystemExit(main())
