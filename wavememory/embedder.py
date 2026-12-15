# Copyright (C) 2026 Igor Kriusov <kriusovia@gmail.com>
# Licensed under the GNU General Public License v3.0 (GPL-3.0-only).
"""Семантический эмбеддер для WaveMemory:

  - `LocalEmbedder` (по умолчанию) — встроенный локальный ONNX-эмбеддер через `fastembed`
    (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 50+ языков, CPU, без GPU и серверов);
  - `OpenAIEmbedder` — клиент `/v1/embeddings` для LM Studio, Ollama, vLLM и OpenAI;
  - `CallableEmbedder` — обёртка над произвольной функцией `fn(texts) -> (B, D)`.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Callable, Protocol, Sequence

import numpy as np

DEFAULT_LOCAL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_LOCAL_SINGLETON: dict[str, "LocalEmbedder"] = {}


class Embedder(Protocol):
    """Минимальный интерфейс эмбеддера: список текстов → матрица единичных векторов `(B, D)` float32."""

    dim: int | None
    model: str

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray: ...


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    nrm = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(nrm, 1e-9)


class LocalEmbedder:
    """Встроенный локальный ONNX-эмбеддер (`fastembed`, CPU, без PyTorch, без серверов и API-ключей).

    По умолчанию использует `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384d, 50+ языков).
    Поддерживает `lazy=True` (скачивание/инициализация ONNX-сессии при первом вызове `embed()`).
    """

    def __init__(
        self,
        model: str = DEFAULT_LOCAL_MODEL,
        cache_dir: str | None = None,
        threads: int | None = None,
        lazy: bool = False,
    ):
        self.model = str(model or DEFAULT_LOCAL_MODEL)
        self.cache_dir = cache_dir or os.environ.get("WAVEMEMORY_MODEL_CACHE") or None
        self.threads = threads
        self._engine: Any = None
        self._cache: dict[tuple[bool, str], np.ndarray] = {}
        self.dim: int | None = None
        self._query_prefix = "query: " if "e5" in self.model.lower() else ("search_query: " if "nomic" in self.model.lower() else "")
        self._doc_prefix = "passage: " if "e5" in self.model.lower() else ("search_document: " if "nomic" in self.model.lower() else "")
        if not lazy:
            self.ensure_ready()

    def ensure_ready(self) -> int:
        if self._engine is None:
            from fastembed import TextEmbedding

            kw: dict[str, Any] = {"model_name": self.model}
            if self.cache_dir:
                kw["cache_dir"] = self.cache_dir
            if self.threads is not None:
                kw["threads"] = int(self.threads)
            self._engine = TextEmbedding(**kw)
        if self.dim is None:
            probe = next(iter(self._engine.embed(["ok"])))
            self.dim = int(np.asarray(probe).shape[-1])
        return int(self.dim)

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, int(self.dim or 0)), dtype=np.float32)
        if self._engine is None or self.dim is None:
            self.ensure_ready()
        out: list[np.ndarray | None] = [None] * len(texts)
        missing_idx: list[int] = []
        missing_txt: list[str] = []
        prefix = self._query_prefix if is_query else self._doc_prefix
        for i, t in enumerate(texts):
            s = (t or "").strip()
            key = (bool(is_query), s)
            hit = self._cache.get(key)
            if hit is not None:
                out[i] = hit
            else:
                missing_idx.append(i)
                missing_txt.append(f"{prefix}{s}" if prefix else s)
        if missing_txt:
            raw = list(self._engine.embed(missing_txt))
            vecs = _l2_normalize(np.asarray(raw, dtype=np.float32))
            if self.dim is None:
                self.dim = int(vecs.shape[1])
            for idx, v in zip(missing_idx, vecs):
                out[idx] = v
                if len(self._cache) < 8192:
                    self._cache[(bool(is_query), (texts[idx] or "").strip())] = v
        return np.stack([v for v in out if v is not None], axis=0).astype(np.float32)


def get_local_embedder(model: str = DEFAULT_LOCAL_MODEL, *, lazy: bool = False) -> LocalEmbedder:
    """Возвращает кэшированный экземпляр `LocalEmbedder` для данной модели (не грузит ONNX повторно)."""
    key = str(model or DEFAULT_LOCAL_MODEL)
    hit = _LOCAL_SINGLETON.get(key)
    if hit is None:
        hit = LocalEmbedder(model=key, lazy=lazy)
        _LOCAL_SINGLETON[key] = hit
    elif not lazy and hit.dim is None:
        hit.ensure_ready()
    return hit


def detect_embedding_model(base_url: str, api_key: str = "local", timeout: float = 4.0) -> str | None:
    """Автоматически ищет загруженную модель эмбеддингов на LM Studio / Ollama / OpenAI сервере."""
    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    root = base[:-3] if base.endswith("/v1") else base
    try:
        req = urllib.request.Request(f"{root}/api/v0/models", headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        items = data.get("data", data) if isinstance(data, dict) else data
        if isinstance(items, list):
            loaded = [
                m["id"]
                for m in items
                if isinstance(m, dict) and m.get("type") == "embeddings" and m.get("state") == "loaded" and m.get("id")
            ]
            if loaded:
                return str(loaded[0])
            any_emb = [m["id"] for m in items if isinstance(m, dict) and m.get("type") == "embeddings" and m.get("id")]
            if any_emb:
                return str(any_emb[0])
    except Exception:
        pass

    models_url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
    try:
        req = urllib.request.Request(models_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        ids = [str(m.get("id", "")) for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
        for mid in ids:
            low = mid.lower()
            if any(k in low for k in ("embed", "nomic", "bge", "e5", "minilm", "mxbai", "gte")):
                return mid
    except Exception:
        pass
    return None


class OpenAIEmbedder:
    """Клиент `/v1/embeddings` для LM Studio, Ollama, vLLM и OpenAI (stdlib + NumPy).
    При `lazy=True` не обращается к серверу в `__init__` — подключается при первом `embed()`
    (позволяет запускать прокси раньше, чем открыт LM Studio / Ollama).
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:1234/v1",
        model: str = "auto",
        api_key: str = "local",
        timeout: float = 30.0,
        query_prefix: str = "",
        doc_prefix: str = "",
        lazy: bool = False,
    ):
        self.api_key = api_key
        self.timeout = float(timeout)
        self._model_arg = str(model or "auto")
        self._user_query_prefix = query_prefix
        self._user_doc_prefix = doc_prefix
        self._lazy = bool(lazy)
        self._cache: dict[tuple[bool, str], np.ndarray] = {}
        self.model: str = "" if self._model_arg.lower() == "auto" else self._model_arg
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.dim: int | None = None
        self.set_base_url(base_url)

        if not self._lazy:
            self.ensure_ready()

    def set_base_url(self, base_url: str) -> None:
        base = base_url.rstrip("/")
        if base.endswith("/embeddings"):
            self.endpoint = base
            root_v1 = base[: -len("/embeddings")]
        elif base.endswith("/v1"):
            self.endpoint = f"{base}/embeddings"
            root_v1 = base
        else:
            self.endpoint = f"{base}/v1/embeddings"
            root_v1 = f"{base}/v1"
        old = getattr(self, "base_url", None)
        self.base_url = root_v1
        if old is not None and old != root_v1 and self._model_arg.lower() == "auto":
            self.model = ""

    def _apply_prefixes(self) -> None:
        qp, dp = self._user_query_prefix, self._user_doc_prefix
        if not qp and not dp and self.model:
            low = self.model.lower()
            if "nomic" in low:
                qp, dp = "search_query: ", "search_document: "
            elif "e5" in low:
                qp, dp = "query: ", "passage: "
        self.query_prefix = qp
        self.doc_prefix = dp

    def ensure_ready(self) -> int:
        if not self.model:
            found = detect_embedding_model(self.base_url, api_key=self.api_key, timeout=min(5.0, self.timeout))
            if not found:
                raise RuntimeError(
                    f"No embedding model found at {self.base_url}. "
                    "Load an embedding model (e.g. nomic-embed-text in LM Studio or Ollama) "
                    "or pass embed_model='...' explicitly."
                )
            self.model = found
        self._apply_prefixes()
        if self.dim is None:
            probe = self._post_embed(["ok"], is_query=False)
            self.dim = int(probe.shape[1])
        return int(self.dim)

    def _post_embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        prefix = self.query_prefix if is_query else self.doc_prefix
        inp = [f"{prefix}{t}" if prefix else t for t in texts]
        payload = json.dumps({"model": self.model, "input": inp}, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint, data=payload, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = sorted(data.get("data", []), key=lambda r: int(r.get("index", 0)))
        return _l2_normalize(np.asarray([r["embedding"] for r in rows], dtype=np.float32))

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, int(self.dim or 0)), dtype=np.float32)
        if not self.model or self.dim is None:
            self.ensure_ready()
        out: list[np.ndarray | None] = [None] * len(texts)
        missing_idx: list[int] = []
        missing_txt: list[str] = []
        for i, t in enumerate(texts):
            s = (t or "").strip()
            key = (bool(is_query), s)
            hit = self._cache.get(key)
            if hit is not None:
                out[i] = hit
            else:
                missing_idx.append(i)
                missing_txt.append(s)
        if missing_txt:
            vecs = self._post_embed(missing_txt, is_query=is_query)
            if self.dim is None:
                self.dim = int(vecs.shape[1])
            for idx, v in zip(missing_idx, vecs):
                out[idx] = v
                if len(self._cache) < 8192:
                    self._cache[(bool(is_query), (texts[idx] or "").strip())] = v
        return np.stack([v for v in out if v is not None], axis=0).astype(np.float32)


class CallableEmbedder:
    """Обёртка над произвольной функцией `fn(texts) -> (B, D)` (локальный ONNX, sentence-transformers, тесты)."""

    def __init__(self, fn: Callable[[Sequence[str]], np.ndarray], model: str = "custom", dim: int | None = None):
        self._fn = fn
        self.model = str(model)
        self._cache: dict[str, np.ndarray] = {}
        if dim is None:
            probe = self.embed(["ok"])
            self.dim = int(probe.shape[1])
        else:
            self.dim = int(dim)

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out: list[np.ndarray | None] = [None] * len(texts)
        missing_idx: list[int] = []
        missing_txt: list[str] = []
        for i, t in enumerate(texts):
            s = (t or "").strip()
            hit = self._cache.get(s)
            if hit is not None:
                out[i] = hit
            else:
                missing_idx.append(i)
                missing_txt.append(s)
        if missing_txt:
            vecs = _l2_normalize(self._fn(missing_txt))
            for idx, v in zip(missing_idx, vecs):
                out[idx] = v
                if len(self._cache) < 8192:
                    self._cache[(texts[idx] or "").strip()] = v
        return np.stack([v for v in out if v is not None], axis=0).astype(np.float32)


def coerce_embedder(embedder: Any = None) -> Embedder:
    """Приводит аргумент (`None`, `Embedder`, URL-строку или callable) к единому интерфейсу `Embedder`.

    При `embedder=None` или `embedder="local"` возвращает встроенный `LocalEmbedder` (`fastembed` ONNX).
    """
    if embedder is None:
        return get_local_embedder(lazy=False)
    if isinstance(embedder, str):
        s = embedder.strip()
        if not s or s.lower() == "local":
            return get_local_embedder(lazy=False)
        if s.startswith(("http://", "https://")):
            return OpenAIEmbedder(base_url=s)
        return get_local_embedder(model=s, lazy=False)
    if callable(embedder) and not hasattr(embedder, "embed"):
        return CallableEmbedder(embedder)
    if hasattr(embedder, "embed") and hasattr(embedder, "dim"):
        return embedder
    raise TypeError(f"Unsupported embedder object: {type(embedder).__name__}")
