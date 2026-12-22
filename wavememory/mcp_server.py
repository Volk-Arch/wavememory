# Copyright (C) 2026 Igor Kriusov <kriusovia@gmail.com>
# Licensed under the GNU General Public License v3.0 (GPL-3.0-only).
"""WaveMemory MCP server (`wavememory-mcp` / `python -m wavememory.mcp_server`).

Exposes TWO emergent tools — `remember` and `recall` — plus passive resource `wavememory://status`.
Built-in local multilingual ONNX embedder (`fastembed`), `xl` profile by default, automatic chunking,
directed links, 2-hop transitivity, two-cloud bridge, deja vu, sleep consolidation, and `.wmem` persistence.
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from .embedder import DEFAULT_LOCAL_MODEL, OpenAIEmbedder, get_local_embedder
from .engine import MEMORY_PROFILES, HolographicMemory
from .sleep_context import DEFAULT_UPSTREAMS, estimate_salience, probe_local_upstream


def _load_mcp_server_class():
    try:
        from mcp.server.mcpserver import MCPServer as _cls
        return _cls
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as _cls  # type: ignore[no-redef]
            return _cls
        except ImportError as exc:
            raise ImportError(
                "The optional 'mcp' package is required for create_mcp_server(); install with `pip install mcp`."
            ) from exc


def _default_memory_path() -> Path:
    return Path.home() / ".wavememory" / "mcp.wmem"


def _clean_ns(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(name).strip())
    return cleaned.strip("_") or "global"


def detect_project_namespace(cwd: str | Path | None = None) -> str:
    """Detects default project namespace from git repo root or current working directory."""
    base = Path(cwd) if cwd else Path.cwd()
    try:
        r = subprocess.run(
            ["git", "-C", str(base), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=1.5,
        )
        if r.returncode == 0 and r.stdout.strip():
            name = Path(r.stdout.strip()).name
            if name:
                return _clean_ns(name)
    except Exception:
        pass
    resolved = base.resolve()
    name = resolved.name
    # Avoid bogus namespaces when an IDE (VS Code / Cursor / Windsurf) spawns MCP from its own install dir
    low_path = str(resolved).lower()
    if any(m in low_path for m in ("program files", "microsoft vs code", "applications", "system32")):
        return "global"
    return _clean_ns(name) if name else "global"


def _resolve_embedder(
    embed_url: str,
    embed_model: str,
    api_key: str,
    preferred_model: str = "",
):
    """Resolves embedder: 'local' (default: built-in fastembed ONNX, always stable),
    'auto' (local LM Studio/Ollama if up, else built-in ONNX), or explicit http://.../v1 URL."""
    url = (embed_url or "local").strip()
    local_model = DEFAULT_LOCAL_MODEL if (not embed_model or embed_model.lower() == "auto") else embed_model
    if url.lower() in ("", "local", "onnx", "fastembed"):
        return get_local_embedder(model=local_model, lazy=True)
    if url.lower() == "auto":
        if preferred_model and preferred_model == local_model:
            return get_local_embedder(model=local_model, lazy=True)
        found_url, _ = probe_local_upstream(DEFAULT_UPSTREAMS, api_key=api_key, timeout=0.35)
        if found_url:
            try:
                return OpenAIEmbedder(base_url=found_url, model=embed_model or "auto", api_key=api_key, lazy=False)
            except Exception:
                pass
        return get_local_embedder(model=local_model, lazy=True)
    return OpenAIEmbedder(base_url=url, model=embed_model or "auto", api_key=api_key, lazy=True)


class WaveMemoryService:
    """Thread-safe WaveMemory backend for MCP with auto-sleep and background persistence."""

    def __init__(
        self,
        memory: HolographicMemory,
        save_path: Path | None = None,
        default_namespace: str = "global",
        auto_chunk_tokens: int = 280,
        sleep_pressure_threshold: float = 24.0,
    ):
        self.memory = memory
        self.save_path = save_path
        self.default_namespace = _clean_ns(default_namespace) if default_namespace else "global"
        self.auto_chunk_tokens = max(80, int(auto_chunk_tokens))
        self.memory.auto_sleep_threshold = float(sleep_pressure_threshold)
        self._lock = threading.Lock()
        self._save_lock = threading.Lock()
        self._dirty = False

    def _ns(self, namespace: str | None) -> str:
        return _clean_ns(namespace) if (namespace and str(namespace).strip()) else self.default_namespace

    def _schedule_save(self) -> None:
        if self.save_path is None:
            return
        self._dirty = True
        t = threading.Thread(target=self.flush, daemon=True)
        self._save_thread = t
        t.start()

    def flush(self) -> None:
        if self.save_path is None:
            return
        with self._save_lock:
            if not self._dirty:
                return
            with self._lock:
                self._dirty = False
                try:
                    self.memory.save(self.save_path)
                except Exception:
                    self._dirty = True

    def remember(
        self,
        text: str,
        cause: str | None = None,
        importance: float | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        body = (text or "").strip()
        if not body:
            return {"stored": False, "error": "empty text"}
        ns = self._ns(namespace)
        sal = float(importance) if importance is not None else max(1.0, estimate_salience(body))
        sal = float(min(3.0, max(0.3, sal)))
        with self._lock:
            sleeps_before = self.memory._sleep_cycles
            tok_est = max(1, int(len(body) / 3.2))
            if tok_est > self.auto_chunk_tokens:
                ids = self.memory.add_document(
                    body, source=ns, role="note", salience=sal, namespace=ns,
                    chunk_tokens=min(220, self.auto_chunk_tokens), overlap_tokens=36,
                )
                primary_id = ids[0] if ids else -1
                chunks = len(ids)
            else:
                primary_id = self.memory.add(body, role="note", salience=sal, namespace=ns)
                chunks = 1
            linked_cause = False
            if cause and str(cause).strip() and primary_id >= 0:
                linked_cause = self.memory.link_cause(str(cause).strip(), primary_id, weight=max(1.2, sal))
            stored_item = next((it for it in reversed(self.memory._items) if it.item_id == primary_id), None)
            deja_vu = bool(stored_item and (stored_item.meta or {}).get("deja_vu"))
            res: dict[str, Any] = {
                "stored": primary_id >= 0,
                "id": primary_id,
                "chunks": chunks,
                "namespace": ns,
                "importance": round(sal, 2),
                "hits": int(stored_item.hits) if stored_item else 1,
                "linked_cause": linked_cause,
                "deja_vu": deja_vu,
                "auto_slept": self.memory._sleep_cycles > sleeps_before,
                "total_items": len(self.memory._items),
            }
            if deja_vu and stored_item:
                res["deja_vu_z"] = round(float((stored_item.meta or {}).get("deja_vu_z", 0.0)), 2)
        self._schedule_save()
        return res

    def recall(
        self,
        query: str = "",
        between: list[str] | None = None,
        exclude: list[str] | None = None,
        top_k: int = 5,
        namespace: str | None = None,
        expand_neighbors: int = 1,
    ) -> dict[str, Any]:
        ns = self._ns(namespace)
        k = max(1, min(20, int(top_k)))
        exp_n = max(0, min(3, int(expand_neighbors)))
        b_terms = [str(x).strip() for x in (between or []) if x and str(x).strip()]
        ex_terms = [str(x).strip() for x in (exclude or []) if x and str(x).strip()]
        q = (query or "").strip()

        with self._lock:
            if len(b_terms) >= 2 and not ex_terms:
                bridge_hits = self.memory.bridge(b_terms[0], b_terms[1], top_k=k, namespace=ns, include_global=True)
                diamond_hits = self.memory.causal_diamond(
                    b_terms[0], b_terms[1], max_hops=4, namespace=ns, include_global=True,
                )
                pos_list = list(b_terms) + ([q] if q else [])
                comp_hits = self.memory.recall(
                    positive=pos_list, top_k=k, namespace=ns, include_global=True, expand_neighbors=exp_n,
                )
                seen: set[int] = set()
                hits: list[dict[str, Any]] = []
                for h in diamond_hits + bridge_hits + comp_hits:
                    hid = int(h["id"])
                    if hid not in seen:
                        seen.add(hid)
                        hits.append(h)
                        if len(hits) >= k:
                            break
                mode = "bridge"
            elif ex_terms:
                pos_terms = ([q] if q else []) + b_terms
                if not pos_terms:
                    return {"mode": "empty", "confidence": 0.0, "memories": []}
                hits = self.memory.recall(
                    positive=pos_terms, negative=ex_terms, top_k=k,
                    namespace=ns, include_global=True, expand_neighbors=exp_n,
                )
                mode = "composed"
            else:
                if not q and not b_terms:
                    return {"mode": "empty", "found": False, "confidence": 0.0, "memories": []}
                hits = self.memory.recall(
                    q or b_terms[0], top_k=k, namespace=ns, include_global=True,
                    expand_neighbors=exp_n, abstain_ood=True,
                )
                mode = "recall"

            if hits:
                s1 = float(hits[0]["score"])
                if "visibility" in hits[0]:
                    visibility = round(float(hits[0]["visibility"]), 4)
                else:
                    s2 = float(hits[1]["score"]) if len(hits) > 1 else 0.0
                    visibility = round((s1 - s2) / s1, 4) if (s1 > 1e-9 and len(hits) > 1) else round(min(1.0, s1 / 0.35), 4)
                z_pop = hits[0].get("z_score")
            else:
                visibility = 0.0
                z_pop = None
            fam = self.memory.familiarity(q or (b_terms[0] if b_terms else "")) if (q or b_terms) else None
            clean_hits = []
            for h in hits:
                entry: dict[str, Any] = {
                    "id": h["id"],
                    "text": h.get("context_text") or h["text"],
                    "score": h["score"],
                    "namespace": h.get("namespace", ns),
                }
                if "hits" in h:
                    entry["hits"] = h["hits"]
                if "from_a" in h and "to_b" in h:
                    entry["bridge"] = {"from_a": h["from_a"], "to_b": h["to_b"]}
                clean_hits.append(entry)
        self._schedule_save()
        out: dict[str, Any] = {
            "mode": mode,
            "namespace": ns,
            "found": bool(clean_hits),
            "confidence": visibility,
            "memories": clean_hits,
        }
        if z_pop is not None:
            out["z_score"] = z_pop
        if fam is not None:
            out["familiarity_z"] = fam["z_score"]
            out["deja_vu"] = fam["deja_vu"]
        return out

    def status(self) -> dict[str, Any]:
        with self._lock:
            st = self.memory.stats()
            ns_counts: dict[str, int] = {}
            for it in self.memory._items:
                ns = (it.meta or {}).get("ns", "default")
                ns_counts[ns] = ns_counts.get(ns, 0) + 1
            st["default_namespace"] = self.default_namespace
            st["namespaces"] = ns_counts
            st["memory_path"] = str(self.save_path) if self.save_path else None
            return st


def create_mcp_server(service: WaveMemoryService) -> Any:
    """Creates official MCPServer with two emergent tools (`remember`, `recall`) and `wavememory://status`."""
    _MCPServer = _load_mcp_server_class()
    server = _MCPServer(
        name="wavememory",
        instructions=(
            "WaveMemory gives you persistent, self-consolidating long-term memory across sessions. "
            "Always pass `namespace='<current_repo_or_workspace_folder>'` for project-specific memories "
            "(IDEs often spawn MCP outside the repo directory) and `namespace='global'` for user-wide preferences. "
            "Every `recall` automatically includes `'global'` alongside the project namespace. "
            "Call `recall` before answering project-specific questions or making changes to retrieve prior "
            "decisions, bug fixes, and 1-2 hop consequences; use `exclude` for 'like X, not Y' lookups or "
            "`between=['A','B']` to intersect two concept clouds. "
            "Call `remember` to store decisions, conventions, and bug fixes (pass `cause` for directed "
            "symptom -> fix links). Chunking, deja vu, sleep consolidation, and persistence are automatic."
        ),
    )

    @server.tool()
    def remember(
        text: str,
        cause: str | None = None,
        importance: float | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Store a fact, decision, bug fix, or document in long-term memory.

        Args:
            text: Fact, decision, code snippet, or document to remember (long texts are chunked automatically).
            cause: Optional cause/symptom that leads to `text` (records a directed `cause -> text` link).
            importance: Optional weight (0.5=minor, 1.0=normal, 1.5=critical); auto-estimated if omitted.
            namespace: Optional project namespace (defaults to current project; use 'global' for cross-project facts).
        """
        return service.remember(text=text, cause=cause, importance=importance, namespace=namespace)

    @server.tool()
    def recall(
        query: str = "",
        between: list[str] | None = None,
        exclude: list[str] | None = None,
        top_k: int = 5,
        namespace: str | None = None,
        expand_neighbors: int = 1,
    ) -> dict[str, Any]:
        """Recall relevant memories, 1-2 hop directed consequences, analogies, or bridges between two concepts.

        Args:
            query: What you want to remember (natural language, code symbol, or symptom).
            between: Optional pair `['concept A', 'concept B']` to find memories bridging both wave clouds.
            exclude: Optional anchor terms to subtract (e.g. `query='timeout fix for payment', exclude=['auth']`).
            top_k: Maximum number of memories to return (default 5).
            namespace: Optional project namespace (always includes 'global' automatically).
            expand_neighbors: Adjacent document chunks to include around each match (default 1).
        """
        return service.recall(
            query=query, between=between, exclude=exclude,
            top_k=top_k, namespace=namespace, expand_neighbors=expand_neighbors,
        )

    @server.resource("wavememory://status", mime_type="application/json")
    def wavememory_status() -> str:
        """Current WaveMemory statistics, memory profile, namespaces, and sleep cycles."""
        return json.dumps(service.status(), ensure_ascii=False, indent=2)

    return server


def main() -> int:
    p = argparse.ArgumentParser(description="WaveMemory MCP server (stdio / streamable-http)")
    p.add_argument("--size", default=os.environ.get("MEMORY_SIZE", "xl"), choices=list(MEMORY_PROFILES),
                   help="Memory profile (default: xl, ~120 MB RAM, ~65 000 entries)")
    p.add_argument("--memory", default=os.environ.get("MEMORY_PATH", ""),
                   help="Path to .wmem file (default: ~/.wavememory/mcp.wmem)")
    p.add_argument("--namespace", default=os.environ.get("WAVEMEMORY_NAMESPACE", "auto"),
                   help="Default project namespace ('auto' detects git repo / folder name)")
    p.add_argument("--embed-url", default=os.environ.get("EMBED_URL", "local"),
                   help="'local' (default: built-in multilingual ONNX, always stable), explicit http://.../v1, or 'auto'")
    p.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "auto"),
                   help="Embedding model name (default: multilingual MiniLM ONNX)")
    p.add_argument("--embed-api-key", default=os.environ.get("EMBED_API_KEY", "local"))
    p.add_argument("--transport", default=os.environ.get("MCP_TRANSPORT", "stdio"),
                   choices=("stdio", "sse", "streamable-http"),
                   help="MCP transport (default: stdio)")
    args = p.parse_args()

    save_path = Path(args.memory).expanduser() if args.memory else _default_memory_path()
    ns = detect_project_namespace() if str(args.namespace).lower() == "auto" else _clean_ns(args.namespace)
    prev_meta = HolographicMemory.peek_meta(save_path) if save_path.exists() else {}
    emb = _resolve_embedder(
        args.embed_url, args.embed_model, args.embed_api_key,
        preferred_model=str(prev_meta.get("embed_model", "") or ""),
    )

    if save_path.exists():
        mem = HolographicMemory.load(save_path, embedder=emb)
    else:
        mem = HolographicMemory(embedder=emb, size=args.size, auto_grow=True)

    service = WaveMemoryService(memory=mem, save_path=save_path, default_namespace=ns)
    atexit.register(service.flush)
    server = create_mcp_server(service)
    server.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    sys.exit(main())
