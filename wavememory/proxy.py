# Copyright (C) 2026 Igor Kriusov <kriusovia@gmail.com>
# Licensed under the GNU General Public License v3.0 (GPL-3.0-only).
"""Drop-in OpenAI-compatible HTTP proxy for WaveMemory (Sleep-on-Overflow, pure Python stdlib)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .embedder import DEFAULT_LOCAL_MODEL, LocalEmbedder, OpenAIEmbedder, get_local_embedder
from .engine import MEMORY_PROFILES, HolographicMemory
from .sleep_context import (
    SleepContextManager,
    _msg_text,
    detect_chat_model,
    detect_upstream_context,
    probe_local_upstream,
)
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
    """Короткие реплики (< 45 симв) не дублируются немедленно — они уйдут при естественном вытеснении."""
    return len((reply or "").strip()) >= 45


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
    auto_upstream: bool = False,
    auto_context: bool = False,
    compose_relational: bool = False,
    compose_model: str = "",
    embed_url_explicit: bool = False,
):
    state = {
        "up": upstream.rstrip("/") if upstream and upstream.lower() != "auto" else "",
        "up_label": "",
        "last_ctx_check": 0.0,
        "compose_model": compose_model,
    }
    fb_up = fallback_upstream.rstrip("/") if fallback_upstream else ""
    gate_thr = max(0.0, min(1.0, float(visibility_gate)))
    lock = threading.Lock()
    save_lock = threading.Lock()
    state_lock = threading.Lock()

    def _ensure_upstream(force_reprobe: bool = False) -> str:
        """Авто-поиск локального сервера (LM Studio / Ollama / vLLM) + ленивый подхват контекста,
        эмбеддера и модели для композиционного разложения без падения при старте."""
        now = time.monotonic()
        with state_lock:
            cur = state["up"]
            need_probe = (not cur) or (auto_upstream and force_reprobe)
        if need_probe:
            found, label = probe_local_upstream(api_key=api_key)
            if found:
                with state_lock:
                    state["up"] = found
                    state["up_label"] = label
                    cur = found
                if not embed_url_explicit and isinstance(ctx.memory.embedder, OpenAIEmbedder):
                    ctx.memory.embedder.set_base_url(found)
        if not cur:
            return ""

        with state_lock:
            stale = (now - state["last_ctx_check"]) > 30.0 or force_reprobe
        if stale:
            got_any = False
            if auto_context:
                det = detect_upstream_context(cur, api_key=api_key, timeout=2.0)
                if det is not None:
                    got_any = True
                    with lock:
                        ctx.update_context_limit(det)
            if compose_relational and ctx.relational_decomposer is None:
                cmod = state["compose_model"] or detect_chat_model(cur, api_key=api_key, timeout=2.0)
                if cmod:
                    got_any = True
                    with state_lock:
                        state["compose_model"] = cmod
                    with lock:
                        ctx.relational_decomposer = make_llm_decomposer(cur, cmod, api_key=api_key)
            if got_any:
                with state_lock:
                    state["last_ctx_check"] = now
        return cur

    def _save_sync():
        if not save_path:
            return
        with save_lock:
            with lock:
                ctx.memory.save(save_path)

    def _save_async():
        if not save_path:
            return
        threading.Thread(target=_save_sync, daemon=True).start()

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
                up_now = _ensure_upstream(force_reprobe=False)
                with lock:
                    st = ctx.stats()
                st["upstream"] = up_now or "waiting"
                return self._send_json(200, {"ok": True, "stats": st})
            if clean_path.startswith("/v1/"):
                return self._proxy_passthrough("GET", None, clean_path)
            return self._send_json(404, {"error": "not found"})

        def _proxy_passthrough(self, method: str, payload: bytes | None, clean_path: str | None = None):
            up = _ensure_upstream(force_reprobe=False) or _ensure_upstream(force_reprobe=True)
            if not up:
                return self._send_json(
                    503,
                    {"error": "no local LLM upstream found (start LM Studio :1234, Ollama :11434, or pass --upstream)"},
                )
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
                if auto_upstream:
                    with state_lock:
                        state["up"] = ""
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

        def _handle_chat_gated(self, body: dict, ns: str | None, ns_store: str, auth: str, up: str):
            """Adaptive RAG + optional model cascade gated by top-2 logit visibility."""
            msgs_in = body.get("messages") or []
            base_fwd = dict(body)
            base_fwd["stream"] = False
            if not base_fwd.get("model") and default_model:
                base_fwd["model"] = default_model

            try:
                with lock:
                    clean_msgs, _, _ = ctx.prepare_messages(msgs_in, namespace=ns, inject_memory=False)
            except Exception as e:
                return self._send_json(503, {"error": f"embedder unavailable: {e}"})
            p1_req = dict(base_fwd)
            p1_req["messages"] = clean_msgs
            p1_req["logprobs"] = True
            p1_req["top_logprobs"] = max(2, int(p1_req.get("top_logprobs") or 2))

            try:
                code, raw, ctype = self._call_upstream_json(up, p1_req, auth)
            except Exception as e:
                if auto_upstream:
                    with state_lock:
                        state["up"] = ""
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
            up = _ensure_upstream(force_reprobe=False) or _ensure_upstream(force_reprobe=True)
            if not up:
                return self._send_json(
                    503,
                    {"error": "no local LLM upstream found (start LM Studio :1234, Ollama :11434, or pass --upstream)"},
                )
            msgs_in = body.get("messages") or []
            stream = bool(body.get("stream", False))
            ns = self._resolve_namespace(body, url_ns)
            ns_store = ns if ns else "global"
            auth = self.headers.get("Authorization") or f"Bearer {api_key}"
            if gate_thr > 0.0 and not stream:
                return self._handle_chat_gated(body, ns, ns_store, auth, up)
            try:
                with lock:
                    enriched, recalled, _meta = ctx.prepare_messages(msgs_in, namespace=ns)
            except Exception as e:
                return self._send_json(503, {"error": f"embedder unavailable: {e}"})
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
                if auto_upstream:
                    with state_lock:
                        state["up"] = ""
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

    _Handler._save_sync = staticmethod(_save_sync)  # type: ignore[attr-defined]
    return _Handler


def main() -> int:
    p = argparse.ArgumentParser(description="WaveMemory — zero-config Sleep-on-Overflow OpenAI-compatible proxy")
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "1235")))
    p.add_argument("--upstream", default=os.environ.get("UPSTREAM", "auto"),
                   help="Upstream OpenAI-compatible URL, or 'auto' (probes LM Studio :1234 -> Ollama :11434 -> vLLM :8000)")
    p.add_argument("--model", default=os.environ.get("MODEL", ""))
    p.add_argument("--api-key", default=os.environ.get("API_KEY", "lm-studio"))
    p.add_argument("--context", default=os.environ.get("CONTEXT", "auto"),
                   help="Model context window in tokens, or 'auto' to detect (and refresh) from LM Studio / Ollama / vLLM")
    p.add_argument("--size", default=os.environ.get("MEMORY_SIZE", "xl"), choices=list(MEMORY_PROFILES),
                   help="Memory size profile: small (~2.5MB), medium (~10MB), large (~40MB), xl (~120MB, default)")
    p.add_argument("--auto-grow", action="store_true",
                   default=os.environ.get("AUTO_GROW", "1").lower() in ("1", "true", "yes"),
                   help="Auto-upgrade memory profile when ~85%% full (default: enabled)")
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
    p.add_argument("--embed-url", default=os.environ.get("EMBED_URL", "local"),
                   help="Embeddings source: 'local' (default: built-in multilingual ONNX), explicit http://.../v1, or 'auto'")
    p.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "auto"),
                   help="Embedding model ID or 'auto' to detect loaded embedding model")
    p.add_argument("--embed-api-key", default=os.environ.get("EMBED_API_KEY", ""),
                   help="API key for --embed-url (defaults to --api-key)")
    p.add_argument("--compose-relational", action="store_true",
                   default=os.environ.get("COMPOSE_RELATIONAL", "1").lower() in ("1", "true", "yes"),
                   help="Decompose relational questions ('X but for Y') into compositional recall via the chat model (default: enabled)")
    p.add_argument("--no-compose-relational", dest="compose_relational", action="store_false",
                   help="Disable automatic relational query decomposition")
    p.add_argument("--compose-model", default=os.environ.get("COMPOSE_MODEL", ""),
                   help="Chat model ID for --compose-relational (auto-detects a loaded chat model if omitted)")
    args = p.parse_args()

    auto_upstream = str(args.upstream).strip().lower() == "auto"
    if auto_upstream:
        found_up, up_label = probe_local_upstream(api_key=args.api_key)
        resolved_up = found_up or ""
        up_display = (
            f"{resolved_up} (auto: {up_label})"
            if resolved_up
            else "auto (waiting for LM Studio :1234 / Ollama :11434 / vLLM :8000)"
        )
    else:
        resolved_up = args.upstream.rstrip("/")
        up_display = resolved_up

    auto_context = str(args.context).lower() == "auto"
    if auto_context:
        detected = detect_upstream_context(resolved_up, api_key=args.api_key) if resolved_up else None
        ctx_limit = detected if detected is not None else 8192
        ctx_src = "auto-detected" if detected is not None else ("waiting for upstream" if not resolved_up else "default fallback")
    else:
        ctx_limit = max(512, int(args.context))
        ctx_src = "manual"

    save_path = Path(args.memory).expanduser() if args.memory else None
    prev_meta = HolographicMemory.peek_meta(save_path) if (save_path and save_path.exists()) else {}
    prev_emb_model = str(prev_meta.get("embed_model", "") or "")

    emb_url_raw = (args.embed_url or "local").strip()
    emb_url_explicit = emb_url_raw.startswith(("http://", "https://"))
    m_loc = DEFAULT_LOCAL_MODEL if (not args.embed_model or args.embed_model.lower() == "auto") else args.embed_model
    if emb_url_raw.lower() in ("local", "onnx", "fastembed"):
        embedder = get_local_embedder(model=m_loc, lazy=True)
    elif emb_url_raw.lower() == "auto":
        emb_key = args.embed_api_key or args.api_key
        embedder = None
        if prev_emb_model == m_loc:
            embedder = get_local_embedder(model=m_loc, lazy=True)
        elif resolved_up:
            try:
                cand = OpenAIEmbedder(base_url=resolved_up, model=args.embed_model, api_key=emb_key, lazy=False)
                embedder = cand
            except Exception:
                embedder = None
        if embedder is None:
            embedder = get_local_embedder(model=m_loc, lazy=True)
    else:
        emb_key = args.embed_api_key or args.api_key
        embedder = OpenAIEmbedder(base_url=emb_url_raw, model=args.embed_model, api_key=emb_key, lazy=True)
        try:
            embedder.ensure_ready()
        except Exception as e:
            print(f"NOTE: embedder not ready yet ({e}) — will auto-connect on first request.")

    if save_path and save_path.exists():
        mem = HolographicMemory.load(save_path, embedder=embedder)
        mem.auto_grow = bool(args.auto_grow)
    else:
        mem = HolographicMemory(embedder=embedder, size=args.size, auto_grow=bool(args.auto_grow))

    decomposer = None
    compose_info = ""
    if args.compose_relational:
        cmodel = args.compose_model or (detect_chat_model(resolved_up, api_key=args.api_key) if resolved_up else "")
        if cmodel and resolved_up:
            decomposer = make_llm_decomposer(resolved_up, cmodel, api_key=args.api_key)
            compose_info = f" | compose_relational={cmodel}"
        else:
            compose_info = " | compose_relational=auto (lazy)"

    ctx = SleepContextManager(memory=mem, context_limit=ctx_limit, relational_decomposer=decomposer)
    handler_cls = make_handler(
        ctx,
        resolved_up if resolved_up else "auto",
        args.model,
        args.api_key,
        save_path,
        isolate_chats=args.isolate_chats,
        visibility_gate=args.visibility_gate,
        fallback_upstream=args.fallback_upstream,
        fallback_model=args.fallback_model,
        auto_upstream=auto_upstream,
        auto_context=auto_context,
        compose_relational=bool(args.compose_relational),
        compose_model=args.compose_model,
        embed_url_explicit=embed_url_explicit,
    )
    srv = ThreadingHTTPServer((args.host, args.port), handler_cls)

    def _graceful_stop(signum=None, frame=None):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, _graceful_stop)
            except Exception:
                pass

    gate_info = (
        f" | visibility_gate={args.visibility_gate:.2f}"
        + (f" -> fallback={args.fallback_model or args.fallback_upstream}" if (args.fallback_model or args.fallback_upstream) else "")
        if args.visibility_gate > 0.0 else ""
    )
    emb_src = "local ONNX" if isinstance(embedder, LocalEmbedder) else (getattr(embedder, "base_url", None) or emb_url_raw)
    emb_display = (
        f"{embedder.model} (dim={embedder.dim} @ {emb_src})"
        if embedder.dim
        else f"{embedder.model or 'lazy'} (lazy @ {emb_src})"
    )
    print(
        f"WaveMemory proxy listening on http://{args.host}:{args.port}/v1 -> {up_display}\n"
        f"  embedder={emb_display}\n"
        f"  context={ctx_limit} tokens ({ctx_src}, fresh window={ctx.max_window_tokens}) | "
        f"memory={mem.size} ({mem.stats()['memory_kb']/1024:.1f} MB, auto_grow={mem.auto_grow}) | "
        f"chats={args.isolate_chats}{gate_info}{compose_info} | file={save_path}"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if save_path:
            try:
                handler_cls._save_sync()
                print(f"WaveMemory saved cleanly to {save_path} ({len(mem._items)} items).")
            except Exception as e:
                print(f"WARNING: failed to save memory on shutdown: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
