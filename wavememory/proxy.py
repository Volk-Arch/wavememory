# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0 (the "License").
"""Drop-in OpenAI-compatible HTTP proxy for WaveMemory (Sleep-on-Overflow, pure Python stdlib)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .embedder import OpenAIEmbedder
from .engine import MEMORY_PROFILES, HolographicMemory
from .sleep_context import SleepContextManager, _msg_text, detect_upstream_context
from .visibility import response_visibility

_CHAT_PATH_RE = re.compile(r"^/c/([^/]+)(/.*)$")

_RELATIONAL_DECOMPOSE_PROMPT = (
    "You are the retrieval layer of WaveMemory. If the user question is RELATIONAL "
    "('X but for Y', 'like X only Y', 'X for Y instead of Z'), decompose it into a composition: "
    "positive = [terms to keep], negative = [terms to remove/replace]. "
    "Use the language of the stored concepts (often English); translate the terms if needed. "
    "Do NOT write any reasoning or thinking — reply with ONLY the JSON object, nothing else. "
    'Format: {"positive": [...], "negative": [...]}. '
    'If the question is ordinary (not relational), reply {"query": "<the question>"}. '
    'Examples: "король, но для женщин" -> {"positive": ["king", "woman"], "negative": ["man"]}; '
    '"как Paris, только Германия" -> {"positive": ["paris", "germany"], "negative": ["france"]}; '
    '"принц, но девочка" -> {"positive": ["prince", "girl"], "negative": ["boy"]}; '
    '"столица Японии" -> {"query": "столица Японии"}.'
)


def make_llm_decomposer(upstream: str, model: str, api_key: str = "lm-studio", timeout: float = 20.0):
    """Разложитель реляционных запросов в композицию через chat-модель upstream (для --compose-relational)."""
    up = upstream.rstrip("/")
    url = f"{up}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def decompose(query: str):
        u_content = query + ("\n/no_think" if "qwen3" in model.lower() else "")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": _RELATIONAL_DECOMPOSE_PROMPT},
                {"role": "user", "content": u_content},
            ],
            "temperature": 0.0,
            "max_tokens": 300,
        }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"] or ""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        dec = json.JSONDecoder()
        for m in re.finditer(r"\{", text):
            try:
                d, _ = dec.raw_decode(text, m.start())
                if isinstance(d, dict) and (d.get("positive") or d.get("negative")):
                    return d
                if isinstance(d, dict) and "query" in d:
                    return None
            except Exception:
                continue
        return None

    return decompose


def _default_memory_path() -> Path:
    return Path.home() / ".wavememory" / "mem.wmem"


def _is_important_reply(reply: str) -> bool:
    """Короткие подтверждения («принял», «ok», «запомнено») не засоряют память дублями —
    в память при ответе ассистента попадают только содержательные ответы (>= 45 симв),
    а всё остальное попадёт при естественном вытеснении из окна."""
    s = (reply or "").strip()
    return len(s) >= 45 and not s.lower().startswith(("запомнено", "принял", "принято", "понял", "noted", "got it"))


def _split_chat_path(path: str) -> tuple[str | None, str]:
    """Извлекает необязательный префикс `/c/<chat_id>/v1/...` → `(chat_id, '/v1/...')`."""
    m = _CHAT_PATH_RE.match(path or "")
    if m:
        return m.group(1), m.group(2)
    return None, path


def _auto_chat_id(messages: list[dict]) -> str:
    """Автоматический fingerprint ветки чата по первому пользовательскому сообщению (когда включён `--isolate-chats auto`)."""
    first_u = next((_msg_text(m) for m in messages if m.get("role") == "user" and _msg_text(m)), "")
    if not first_u:
        return "global"
    h = hashlib.blake2b(first_u[:256].encode("utf-8"), digest_size=6).hexdigest()
    return f"chat_{h}"


def make_handler(
    ctx: SleepContextManager,
    upstream: str,
    default_model: str = "",
    api_key: str = "lm-studio",
    save_path: Path | None = None,
    isolate_chats: str = "shared",
    visibility_gate: float = 0.0,
    fallback_upstream: str = "",
    fallback_model: str = "",
):
    up = upstream.rstrip("/")
    fb_up = fallback_upstream.rstrip("/") if fallback_upstream else ""
    gate_thr = max(0.0, min(1.0, float(visibility_gate)))
    lock = threading.Lock()
    save_lock = threading.Lock()

    def _save_async():
        if not save_path:
            return
        def _run():
            with save_lock:
                with lock:
                    ctx.memory.save(save_path)
        threading.Thread(target=_run, daemon=True).start()

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            _chat_ns, clean_path = _split_chat_path(self.path)
            if clean_path.startswith(("/health", "/stats")):
                with lock:
                    st = ctx.stats()
                return self._send_json(200, {"ok": True, "stats": st})
            if clean_path.startswith("/v1/"):
                return self._proxy_passthrough("GET", None, clean_path)
            return self._send_json(404, {"error": "not found"})

        def _proxy_passthrough(self, method: str, payload: bytes | None, clean_path: str | None = None):
            p = clean_path if clean_path is not None else self.path
            rel = p[3:] if p.startswith("/v1") and up.endswith("/v1") else p
            hdrs = {"Authorization": self.headers.get("Authorization") or f"Bearer {api_key}"}
            if payload is not None:
                hdrs["Content-Type"] = "application/json"
            req = urllib.request.Request(f"{up}{rel}", data=payload, headers=hdrs, method=method)
            try:
                with urllib.request.urlopen(req, timeout=120.0) as resp:
                    raw = resp.read()
                    self.send_response(resp.status)
                    self._cors()
                    self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
            except urllib.error.HTTPError as e:
                raw = e.read()
                self.send_response(e.code)
                self._cors()
                self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except Exception as e:
                self._send_json(502, {"error": f"upstream error: {e}"})

        def do_POST(self):
            url_ns, clean_path = _split_chat_path(self.path)
            n = int(self.headers.get("Content-Length", "0"))
            raw_in = self.rfile.read(n) if n > 0 else b"{}"
            try:
                body = json.loads(raw_in.decode("utf-8") or "{}")
            except Exception:
                return self._send_json(400, {"error": "invalid JSON"})

            if clean_path.startswith("/sleep"):
                with lock:
                    res = ctx.memory.sleep(hours=float(body.get("hours", 8.0)))
                _save_async()
                return self._send_json(200, {"ok": True, "sleep": res})

            if clean_path.startswith("/resize"):
                with lock:
                    st = ctx.memory.resize(
                        size=body.get("size"),
                        n_units=body.get("n_units"),
                        k_bonds=body.get("k_bonds"),
                        max_items=body.get("max_items"),
                    )
                _save_async()
                return self._send_json(200, {"ok": True, "stats": st})

            if clean_path.startswith("/v1/chat/completions"):
                return self._handle_chat(body, url_ns)

            if clean_path.startswith("/v1/"):
                return self._proxy_passthrough("POST", raw_in, clean_path)
            return self._send_json(404, {"error": "not found"})

        def _resolve_namespace(self, body: dict, url_ns: str | None) -> str | None:
            """Определяет пространство памяти чата: URL `/c/<id>/v1` > заголовок `X-WaveMemory-Chat` >
            поле OpenAI `user` > авто-отпечаток ветки (при `--isolate-chats auto`), либо `None` (общая память)."""
            if url_ns:
                return url_ns
            hdr_ns = (self.headers.get("X-WaveMemory-Chat") or self.headers.get("X-Session-Id") or "").strip()
            if hdr_ns:
                return hdr_ns
            if isolate_chats == "auto":
                u = str(body.get("user") or "").strip()
                return u if u else _auto_chat_id(body.get("messages") or [])
            return None

        def _call_upstream_json(self, url_base: str, payload_dict: dict, auth: str) -> tuple[int, bytes, str]:
            req = urllib.request.Request(
                f"{url_base}/chat/completions",
                data=json.dumps(payload_dict, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": auth},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=180.0) as r:
                    return int(r.status), r.read(), r.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                return int(e.code), e.read(), e.headers.get("Content-Type", "application/json")

        def _handle_chat_gated(self, body: dict, ns: str | None, ns_store: str, auth: str):
            """Adaptive RAG + optional model cascade gated by top-2 logit visibility."""
            msgs_in = body.get("messages") or []
            base_fwd = dict(body)
            base_fwd["stream"] = False
            if not base_fwd.get("model") and default_model:
                base_fwd["model"] = default_model

            with lock:
                clean_msgs, _, _ = ctx.prepare_messages(msgs_in, namespace=ns, inject_memory=False)
            p1_req = dict(base_fwd)
            p1_req["messages"] = clean_msgs
            p1_req["logprobs"] = True
            p1_req["top_logprobs"] = max(2, int(p1_req.get("top_logprobs") or 2))

            try:
                code, raw, ctype = self._call_upstream_json(up, p1_req, auth)
            except Exception as e:
                return self._send_json(502, {"error": f"upstream error: {e}"})
            if code != 200:
                self.send_response(code)
                self._cors()
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            ans = json.loads(raw.decode("utf-8"))
            vis1 = response_visibility((ans.get("choices") or [{}])[0])
            v1 = vis1["v_min"]
            need_mem = (v1 is None) or (v1 < gate_thr)
            recalled: list[dict] = []
            vis_after = vis1
            escalated = False

            if need_mem:
                with lock:
                    enriched, recalled, _ = ctx.prepare_messages(msgs_in, namespace=ns, inject_memory=True)
                if recalled:
                    p2_req = dict(base_fwd)
                    p2_req["messages"] = enriched
                    p2_req["logprobs"] = True
                    p2_req["top_logprobs"] = max(2, int(p2_req.get("top_logprobs") or 2))
                    try:
                        c2, r2, _ = self._call_upstream_json(up, p2_req, auth)
                        if c2 == 200:
                            ans = json.loads(r2.decode("utf-8"))
                            vis_after = response_visibility((ans.get("choices") or [{}])[0])
                    except Exception:
                        pass

                v2 = vis_after["v_min"]
                if (fb_up or fallback_model) and (v2 is None or v2 < gate_thr):
                    fb_req = dict(base_fwd)
                    fb_req["messages"] = enriched if recalled else clean_msgs
                    if fallback_model:
                        fb_req["model"] = fallback_model
                    try:
                        cf, rf, _ = self._call_upstream_json(fb_up or up, fb_req, auth)
                        if cf == 200:
                            ans = json.loads(rf.decode("utf-8"))
                            escalated = True
                    except Exception:
                        pass

            reply = (ans.get("choices") or [{}])[0].get("message", {}).get("content", "")
            with lock:
                if reply and _is_important_reply(reply):
                    ctx._archive_message("assistant", reply, salience=1.0, namespace=ns_store)
                    ctx._maybe_sleep()
                st = ctx.stats()
            _save_async()
            ans["wavememory"] = {
                "recalled": len(recalled),
                "namespace": ns_store,
                "visibility_gate": {
                    "threshold": gate_thr,
                    "triggered": bool(need_mem),
                    "escalated": escalated,
                    "v_min_before": vis1["v_min"],
                    "v_min_after": vis_after["v_min"],
                    "skip_softmax_ratio": vis_after["skip_softmax_ratio"],
                },
                "stats": st,
            }
            return self._send_json(200, ans)

        def _handle_chat(self, body: dict, url_ns: str | None = None):
            msgs_in = body.get("messages") or []
            stream = bool(body.get("stream", False))
            ns = self._resolve_namespace(body, url_ns)
            ns_store = ns if ns else "global"
            auth = self.headers.get("Authorization") or f"Bearer {api_key}"
            if gate_thr > 0.0 and not stream:
                return self._handle_chat_gated(body, ns, ns_store, auth)
            with lock:
                enriched, recalled, _meta = ctx.prepare_messages(msgs_in, namespace=ns)
            fwd = dict(body)
            if not fwd.get("model") and default_model:
                fwd["model"] = default_model
            fwd["messages"] = enriched
            req = urllib.request.Request(
                f"{up}/chat/completions",
                data=json.dumps(fwd, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": auth},
                method="POST",
            )
            try:
                resp = urllib.request.urlopen(req, timeout=180.0)
            except urllib.error.HTTPError as e:
                raw = e.read()
                self.send_response(e.code)
                self._cors()
                self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            except Exception as e:
                return self._send_json(502, {"error": f"upstream error: {e}"})

            if stream:
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                chunks: list[str] = []
                try:
                    for raw_line in resp:
                        self.wfile.write(raw_line)
                        self.wfile.flush()
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if line.startswith("data:") and line != "data: [DONE]":
                            try:
                                ev = json.loads(line[5:].strip())
                                delta = ev.get("choices", [{}])[0].get("delta", {}).get("content")
                                if delta:
                                    chunks.append(str(delta))
                            except Exception:
                                pass
                finally:
                    resp.close()
                reply = "".join(chunks).strip()
                if reply and _is_important_reply(reply):
                    with lock:
                        ctx._archive_message("assistant", reply, salience=1.0, namespace=ns_store)
                        ctx._maybe_sleep()
                    _save_async()
                return

            with resp:
                ans = json.loads(resp.read().decode("utf-8"))
            reply = ans.get("choices", [{}])[0].get("message", {}).get("content", "")
            with lock:
                if reply and _is_important_reply(reply):
                    ctx._archive_message("assistant", reply, salience=1.0, namespace=ns_store)
                    ctx._maybe_sleep()
                st = ctx.stats()
            _save_async()
            ans["wavememory"] = {"recalled": len(recalled), "namespace": ns_store, "stats": st}
            return self._send_json(200, ans)

        def log_message(self, fmt, *args):
            return

    return _Handler


def main() -> int:
    p = argparse.ArgumentParser(description="WaveMemory — Sleep-on-Overflow OpenAI-compatible proxy")
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "1235")))
    p.add_argument("--upstream", default=os.environ.get("UPSTREAM", "http://127.0.0.1:1234/v1"))
    p.add_argument("--model", default=os.environ.get("MODEL", ""))
    p.add_argument("--api-key", default=os.environ.get("API_KEY", "lm-studio"))
    p.add_argument("--context", default=os.environ.get("CONTEXT", "auto"),
                   help="Model context window in tokens, or 'auto' to detect from LM Studio / Ollama / vLLM")
    p.add_argument("--size", default=os.environ.get("MEMORY_SIZE", "medium"), choices=list(MEMORY_PROFILES),
                   help="Memory size profile: small (~2.5MB), medium (~10MB), large (~40MB), xl (~120MB)")
    p.add_argument("--auto-grow", action="store_true",
                   default=os.environ.get("AUTO_GROW", "1").lower() in ("1", "true", "yes"),
                   help="Auto-upgrade memory profile when 85%% full (default: enabled)")
    p.add_argument("--no-auto-grow", dest="auto_grow", action="store_false")
    p.add_argument("--memory", default=os.environ.get("MEMORY_PATH", str(_default_memory_path())),
                   help="Path to persistent .wmem file (default: ~/.wavememory/mem.wmem)")
    p.add_argument("--isolate-chats", default=os.environ.get("ISOLATE_CHATS", "shared"),
                   choices=("shared", "auto"),
                   help="Chat isolation: 'shared' (one memory across chats; use /c/<name>/v1 for projects) or 'auto' (isolate per conversation)")
    p.add_argument("--visibility-gate", type=float, default=float(os.environ.get("VISIBILITY_GATE", "0.0")),
                   help="Optional top-2 logit visibility threshold in (0, 1) for Adaptive RAG (e.g. 0.95); 0 disables (default)")
    p.add_argument("--fallback-upstream", default=os.environ.get("FALLBACK_UPSTREAM", ""),
                   help="Optional stronger upstream URL when visibility stays below --visibility-gate after memory recall")
    p.add_argument("--fallback-model", default=os.environ.get("FALLBACK_MODEL", ""),
                   help="Optional stronger model ID for escalation when visibility stays below --visibility-gate")
    p.add_argument("--embed-url", default=os.environ.get("EMBED_URL", ""),
                   help="Embeddings API base URL (defaults to --upstream /v1/embeddings)")
    p.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "auto"),
                   help="Embedding model ID or 'auto' to detect loaded embedding model (required)")
    p.add_argument("--embed-api-key", default=os.environ.get("EMBED_API_KEY", ""),
                   help="API key for --embed-url (defaults to --api-key)")
    p.add_argument("--compose-relational", action="store_true",
                   default=os.environ.get("COMPOSE_RELATIONAL", "0") == "1",
                   help="Decompose relational questions ('X but for Y') into compositional recall via the chat model")
    p.add_argument("--compose-model", default=os.environ.get("COMPOSE_MODEL", ""),
                   help="Chat model ID for --compose-relational (auto-detects a loaded chat model if omitted)")
    args = p.parse_args()

    if str(args.context).lower() == "auto":
        detected = detect_upstream_context(args.upstream, api_key=args.api_key)
        ctx_limit = detected if detected is not None else 8192
        ctx_src = "auto-detected" if detected is not None else "default fallback"
    else:
        ctx_limit = max(512, int(args.context))
        ctx_src = "manual"

    emb_url = args.embed_url or args.upstream
    emb_key = args.embed_api_key or args.api_key
    embedder = OpenAIEmbedder(base_url=emb_url, model=args.embed_model, api_key=emb_key)

    save_path = Path(args.memory).expanduser() if args.memory else None
    if save_path and save_path.exists():
        mem = HolographicMemory.load(save_path, embedder=embedder)
        mem.auto_grow = bool(args.auto_grow)
    else:
        mem = HolographicMemory(embedder=embedder, size=args.size, auto_grow=bool(args.auto_grow))

    decomposer = None
    compose_info = ""
    if args.compose_relational:
        cmodel = args.compose_model
        if not cmodel:
            try:
                up = args.upstream.rstrip("/")
                root = up[:-3] if up.endswith("/v1") else up
                models = []
                for murl in (f"{root}/api/v0/models", f"{up}/models"):
                    try:
                        hdr = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
                        with urllib.request.urlopen(urllib.request.Request(murl, headers=hdr), timeout=4.0) as r:
                            data = json.loads(r.read().decode("utf-8"))
                        models = data.get("data") or data.get("models") or []
                        if models:
                            break
                    except Exception:
                        continue
                for m in models:
                    if not isinstance(m, dict):
                        continue
                    mid = str(m.get("id") or m.get("name") or "")
                    typ = str(m.get("type", "")).lower()
                    low = mid.lower()
                    if mid and typ != "embeddings" and not any(k in low for k in ("embed", "nomic", "bge", "e5", "minilm", "mxbai", "gte")):
                        cmodel = mid
                        break
            except Exception:
                cmodel = ""
        if cmodel:
            decomposer = make_llm_decomposer(args.upstream, cmodel, api_key=args.api_key)
            compose_info = f" | compose_relational={cmodel}"
        else:
            print("WARNING: --compose-relational enabled but no chat model found; pass --compose-model. Composition disabled.")

    ctx = SleepContextManager(memory=mem, context_limit=ctx_limit, relational_decomposer=decomposer)
    srv = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            ctx,
            args.upstream,
            args.model,
            args.api_key,
            save_path,
            isolate_chats=args.isolate_chats,
            visibility_gate=args.visibility_gate,
            fallback_upstream=args.fallback_upstream,
            fallback_model=args.fallback_model,
        ),
    )
    gate_info = (
        f" | visibility_gate={args.visibility_gate:.2f}"
        + (f" -> fallback={args.fallback_model or args.fallback_upstream}" if (args.fallback_model or args.fallback_upstream) else "")
        if args.visibility_gate > 0.0 else ""
    )
    print(
        f"WaveMemory proxy listening on http://{args.host}:{args.port}/v1 -> {args.upstream}\n"
        f"  embedder={embedder.model} (dim={embedder.dim} @ {emb_url})\n"
        f"  context={ctx_limit} tokens ({ctx_src}, fresh window={ctx.max_window_tokens}) | "
        f"memory={mem.size} ({mem.stats()['memory_kb']/1024:.1f} MB, auto_grow={mem.auto_grow}) | "
        f"chats={args.isolate_chats}{gate_info}{compose_info} | file={save_path}"
    )
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
