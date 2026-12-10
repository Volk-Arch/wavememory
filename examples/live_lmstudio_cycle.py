"""Live end-to-end test: WaveMemory Proxy + real LM Studio (minimal context 1024, SSE, overflow, restart)."""
from __future__ import annotations

import json
import re
import tempfile
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from wavememory import HolographicMemory, OpenAIEmbedder, SleepContextManager
from wavememory.proxy import make_handler
from wavememory.sleep_context import detect_upstream_context

UPSTREAM = "http://127.0.0.1:1234/v1"
MODEL = "qwen/qwen3-8b"


def _chat_stream(base: str, history: list[dict]) -> str:
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps({
            "model": MODEL, "stream": True, "temperature": 0.2, "max_tokens": 120, "messages": history,
        }, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=90) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if line.startswith("data:") and line != "data: [DONE]":
                ev = json.loads(line[5:].strip())
                d = ev.get("choices", [{}])[0].get("delta", {}).get("content")
                if d:
                    chunks.append(d)
    return re.sub(r"<think>.*?</think>", "", "".join(chunks), flags=re.DOTALL).strip()


def main() -> int:
    detected = detect_upstream_context(UPSTREAM)
    print(f"1) detect_upstream_context('{UPSTREAM}') = {detected} tokens", flush=True)
    assert detected is not None and detected >= 512

    with tempfile.TemporaryDirectory() as td:
        mem_path = Path(td) / "live_cycle.wmem"
        emb = OpenAIEmbedder(UPSTREAM)
        mem = HolographicMemory(embedder=emb, size="small", auto_grow=True)
        ctx = SleepContextManager(memory=mem, context_limit=detected, keep_recent_turns=4, sleep_pressure_threshold=16.0)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ctx, UPSTREAM, MODEL, "lm-studio", mem_path))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        print(f"2) Proxy {base}/v1 -> {UPSTREAM} (ctx={detected}, fresh_window={ctx.max_window_tokens})", flush=True)

        history = [{
            "role": "system",
            "content": "/no_think\nОтвечай очень коротко (1 предложение) на русском, опираясь на [Long-Term Memory — WaveMemory], если там есть факты.",
        }]
        seeds = [
            "Запомни пожалуйста: мой главный проект называется Аврора-9, дедлайн в пятницу.",
            "Важно: сервер базы данных стоит на порту 5439, пароль админа — северный-коралл.",
            "Запомни правило: моего кота зовут Пиксель и он любит лосось.",
        ]
        for msg in seeds:
            history.append({"role": "user", "content": msg})
            ans = _chat_stream(base, history)
            history.append({"role": "assistant", "content": ans})
            print(f"   [seed] U: {msg[:52]} -> A: {ans[:80]}", flush=True)

        print("\n3) Sending 16 routine turns (>2.5x model context)...", flush=True)
        for i in range(1, 17):
            filler = (
                f"Ход {i}. Рутина спринта #{i}: переименовали кнопки, поправили отступы CSS, "
                f"проверили логи сборки и закрыли мелкий тикет. Ответь одним словом: принял."
            )
            history.append({"role": "user", "content": filler})
            ans = _chat_stream(base, history)
            history.append({"role": "assistant", "content": ans})
            if i in (1, 6, 12, 16):
                st = json.loads(urllib.request.urlopen(f"{base}/stats").read().decode("utf-8"))["stats"]
                print(f"   [turn {i:2d}] msgs={len(history)} | evicted={st['evicted_to_memory']} | sleeps={st['auto_sleeps']} | items={st['items']} | A='{ans[:25]}'", flush=True)

        raw_chars = sum(len(m["content"]) for m in history)
        print(f"\n4) Raw history: {len(history)} msgs (~{raw_chars//4} tokens >> limit {detected}!). Recall test:", flush=True)
        questions = [
            ("Аврора-9", "Как называется мой главный проект и когда дедлайн?"),
            ("5439", "На каком порту стоит сервер базы данных и какой там пароль админа?"),
            ("Пиксель", "Как зовут моего кота и что он любит?"),
        ]
        hits = 0
        for needle, q in questions:
            history.append({"role": "user", "content": q})
            ans = _chat_stream(base, history)
            history.append({"role": "assistant", "content": ans})
            ok = needle.lower() in ans.lower()
            hits += int(ok)
            print(f"   Q: {q}\n   A: {ans}  [{'PASS' if ok else 'MISS'}]", flush=True)

        time.sleep(0.6)
        srv.shutdown()
        assert mem_path.exists()
        mem2 = HolographicMemory.load(mem_path, embedder=emb)
        ctx2 = SleepContextManager(memory=mem2, context_limit=detected, keep_recent_turns=4)
        srv2 = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ctx2, UPSTREAM, MODEL, "lm-studio", mem_path))
        threading.Thread(target=srv2.serve_forever, daemon=True).start()
        base2 = f"http://127.0.0.1:{srv2.server_address[1]}"

        print(f"\n5) Restart proxy from {mem_path.name} ({mem_path.stat().st_size/1024:.1f} KB) + NEW empty chat:", flush=True)
        fresh = [
            {"role": "system", "content": "/no_think\nОтвечай коротко на русском по блоку [Long-Term Memory — WaveMemory]."},
            {"role": "user", "content": "Привет! Напомни, как называется мой проект, на каком порту база и как зовут кота?"},
        ]
        ans_after = _chat_stream(base2, fresh)
        print(f"   A (after restart, empty chat): {ans_after}", flush=True)
        srv2.shutdown()
        print(f"\nRESULT (LM Studio ctx={detected}): {hits}/3 before restart!", flush=True)
        return 0 if hits == 3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
