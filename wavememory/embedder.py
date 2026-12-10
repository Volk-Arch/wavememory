# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0 (the "License").
"""Семантический эмбеддер для WaveMemory через стандартный OpenAI-совместимый `/v1/embeddings` API.

Без тяжёлых зависимостей (только stdlib `urllib` + `numpy`). Работает с LM Studio, Ollama, vLLM,
OpenAI и любым совместимым сервером, а также принимает пользовательскую функцию `fn(texts) -> (B, D)`.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Callable, Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    """Минимальный интерфейс эмбеддера: список текстов → матрица единичных векторов `(B, D)` float32."""

    dim: int
    model: str

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray: ...


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    nrm = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(nrm, 1e-9)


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
    """Клиент `/v1/embeddings` для LM Studio, Ollama, vLLM и OpenAI (stdlib + NumPy)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:1234/v1",
        model: str = "auto",
        api_key: str = "local",
        timeout: float = 30.0,
        query_prefix: str = "",
        doc_prefix: str = "",
    ):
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
        self.base_url = root_v1
        self.api_key = api_key
        self.timeout = float(timeout)

        resolved = str(model or "auto")
        if resolved.lower() == "auto":
            found = detect_embedding_model(root_v1, api_key=api_key, timeout=min(5.0, self.timeout))
            if not found:
                raise RuntimeError(
                    f"No embedding model found at {root_v1}. "
                    "Load an embedding model (e.g. nomic-embed-text in LM Studio or Ollama) "
                    "or pass embed_model='...' explicitly."
                )
            resolved = found
        self.model = resolved

        low = self.model.lower()
        if not query_prefix and not doc_prefix:
            if "nomic" in low:
                query_prefix = "search_query: "
                doc_prefix = "search_document: "
            elif "e5" in low:
                query_prefix = "query: "
                doc_prefix = "passage: "
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self._cache: dict[tuple[bool, str], np.ndarray] = {}

        probe = self.embed(["ok"], is_query=False)
        self.dim = int(probe.shape[1])

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, getattr(self, "dim", 0)), dtype=np.float32)
        prefix = self.query_prefix if is_query else self.doc_prefix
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
                missing_txt.append(f"{prefix}{s}" if prefix else s)
        if missing_txt:
            payload = json.dumps({"model": self.model, "input": missing_txt}, ensure_ascii=False).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            req = urllib.request.Request(self.endpoint, data=payload, headers=headers)
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rows = sorted(data.get("data", []), key=lambda r: int(r.get("index", 0)))
            vecs = _l2_normalize(np.asarray([r["embedding"] for r in rows], dtype=np.float32))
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


def coerce_embedder(embedder: Any) -> Embedder:
    """Приводит аргумент (`Embedder`, URL-строку или callable) к единому интерфейсу `Embedder`."""
    if embedder is None:
        raise ValueError(
            "WaveMemory requires an `embedder` (single semantic+holographic path). "
            "Pass OpenAIEmbedder('http://127.0.0.1:1234/v1'), a URL string, or a callable `fn(texts) -> (B, D)`."
        )
    if isinstance(embedder, str):
        return OpenAIEmbedder(base_url=embedder)
    if callable(embedder) and not hasattr(embedder, "embed"):
        return CallableEmbedder(embedder)
    if hasattr(embedder, "embed") and hasattr(embedder, "dim"):
        return embedder
    raise TypeError(f"Unsupported embedder object: {type(embedder).__name__}")
