# Copyright (C) 2026 Igor Kriusov <kriusovia@gmail.com>
# Licensed under the GNU General Public License v3.0 (GPL-3.0-only).
"""WaveMemory — лёгкая голографическая ассоциативная память O(1) и Sleep-on-Overflow для локальных LLM / edge-агентов.

Основные компоненты:
  - `HolographicMemory` — направленная ассоциативная память на 10D золотом квазикристалле Z[τ]¹⁰
    с 5-ступенчатой консолидацией Benna–Fusi (`sleep`), ролевым фазовым binding (субъект ≠ объект)
    и 0 внешними базами/векторными индексами.
  - `SleepContextManager` — менеджер «вечного контекста» (`Sleep-on-Overflow`): свежий хвост держится
    в точном окне LLM, а вытесняемые реплики сворачиваются в `HolographicMemory` и консолидируются сном.
  - `EndlessChat` — drop-in клиент для любого OpenAI-совместимого сервера (LM Studio / Ollama / vLLM / OpenAI).
"""
from __future__ import annotations

from .embedder import (
    DEFAULT_LOCAL_MODEL,
    CallableEmbedder,
    LocalEmbedder,
    OpenAIEmbedder,
    coerce_embedder,
    detect_embedding_model,
    get_local_embedder,
)
from .engine import MEMORY_PROFILES, HolographicMemory, chunk_text
from .mcp_server import WaveMemoryService, create_mcp_server
from .sleep_context import EndlessChat, SleepContextManager, estimate_salience
from .visibility import fast_decode_step, logit_visibility, response_visibility

__all__ = [
    "HolographicMemory",
    "MEMORY_PROFILES",
    "DEFAULT_LOCAL_MODEL",
    "LocalEmbedder",
    "get_local_embedder",
    "OpenAIEmbedder",
    "CallableEmbedder",
    "coerce_embedder",
    "detect_embedding_model",
    "SleepContextManager",
    "estimate_salience",
    "EndlessChat",
    "chunk_text",
    "logit_visibility",
    "response_visibility",
    "fast_decode_step",
    "WaveMemoryService",
    "create_mcp_server",
]
__version__ = "0.3.5"
