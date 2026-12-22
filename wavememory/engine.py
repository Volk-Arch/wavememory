# Copyright (C) 2026 Igor Kriusov <kriusovia@gmail.com>
# Licensed under the GNU General Public License v3.0 (GPL-3.0-only).
"""Ядро WaveMemory: голографическая направленная память O(1) с 5-ступенчатой консолидацией Benna–Fusi и ролевым binding."""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import expm

from .crystal import CrystalLattice, build_lattice
from .embedder import Embedder, coerce_embedder

TWO_PI = 2.0 * np.pi
LADDER = 5
TAU_PTP_S = 60.0
#: Бар «из ряда вон» (Hampel 1974; Leys et al. 2013): 2.0 / 0.67449 ≈ 2.9652 — точный закон из Baddle.
OUT_OF_ORDINARY_Z = 2.9652


def _stein(noise: float, power: float) -> float:
    """Сжатие Джеймса–Стейна (James & Stein 1961): `max(0, 1 - noise/power)`.
    Гасит фоновый шум голограммы на пустых/несвязанных темах без ручных порогов."""
    if power <= 1e-12:
        return 0.0
    if noise <= 1e-12:
        return 1.0
    return max(0.0, 1.0 - float(noise) / float(power))

#: Готовые профили размера памяти (не нужно знать внутренние n_units / k_bonds):
#:   small  → ~2.5 МБ RAM, edge / Raspberry Pi (~1 000 пар)
#:   medium → ~10 МБ RAM, дефолт для ноутбука (~4 000 пар)
#:   large  → ~40 МБ RAM, долгая история на годы (~16 000 пар)
#:   xl     → ~120 МБ RAM, большие кодовые базы и корпоративный ассистент (~48 000 пар)
MEMORY_PROFILES: dict[str, tuple[int, int, int]] = {
    "small":  (2048,  16,  1024),
    "medium": (4096,  32,  4096),
    "large":  (8192,  64, 16384),
    "xl":     (16384, 96, 65536),
}

_TOKEN_RE = re.compile(r"[^\W_]+(?:_[^\W_]+)*", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Универсальная языконезависимая токенизация без захардкоженных словарей стоп-слов и стеммеров.

    Сохраняет числа, идентификаторы (`Aurora-9`, `5439`) и дополнительно раскладывает `snake_case`
    на подтокены. Заглушение частых служебных слов происходит автоматически через динамический IDF
    накопленной памяти (работает на любом языке без ручных списков).
    """
    out: list[str] = []
    for m in _TOKEN_RE.finditer(text or ""):
        tok = m.group(0).lower().replace("ё", "е")
        if len(tok) <= 1 and not tok.isdigit():
            continue
        out.append(tok)
        if "_" in tok:
            for sub in tok.split("_"):
                if len(sub) > 1 and sub != tok:
                    out.append(sub)
    return out


def estimate_tokens_fast(text: str) -> int:
    """Быстрая оценка числа BPE-токенов (ASCII ~3.6 симв/токен, кириллица/CJK ~1.5 симв/токен)."""
    if not text:
        return 0
    ascii_cnt = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_cnt
    return max(1, int(ascii_cnt / 3.6 + non_ascii / 1.5 + 0.99))


_CODE_SPLIT_RE = re.compile(
    r"(?m)^(?=(?:async\s+def|def|class|function|export\s+(?:async\s+)?function|func|fn|pub\s+fn|interface|struct|#{1,4}\s)\b)"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|(?<=[.!?…][\"'»”)\]])\s+")


def _split_long_unit(text: str, max_tok: int) -> list[str]:
    """Режет слишком длинный абзац сначала по предложениям, и только сверхдлинные предложения — по словам."""
    out: list[str] = []
    for sent in _SENTENCE_SPLIT_RE.split(text):
        sent = sent.strip()
        if not sent:
            continue
        if estimate_tokens_fast(sent) <= max_tok:
            out.append(sent)
        else:
            words = sent.split()
            cur: list[str] = []
            for w in words:
                cand = " ".join(cur + [w])
                if cur and estimate_tokens_fast(cand) > max_tok:
                    out.append(" ".join(cur))
                    cur = [w]
                else:
                    cur.append(w)
            if cur:
                out.append(" ".join(cur))
    return out


def chunk_text(
    text: str,
    chunk_tokens: int = 220,
    overlap_tokens: int = 40,
) -> list[str]:
    """Разбивает длинный текст (книгу, статью или код) на осмысленные чанки с перекрытием.

    Сохраняет границы глав/функций/классов, абзацев и предложений, не разрывает слова.
    Если текст уже короче `chunk_tokens`, возвращает `[text.strip()]`.
    """
    clean = (text or "").strip()
    if not clean:
        return []
    max_tok = max(48, int(chunk_tokens))
    ovl_tok = max(0, min(int(overlap_tokens), max_tok // 2))
    if estimate_tokens_fast(clean) <= max_tok:
        return [clean]

    # 1) Первичное разбиение: заголовки/главы/функции/классы, затем пустые строки (абзацы)
    raw_blocks: list[str] = []
    for part in _CODE_SPLIT_RE.split(clean):
        part = part.strip()
        if not part:
            continue
        if estimate_tokens_fast(part) <= max_tok:
            raw_blocks.append(part)
        else:
            for para in re.split(r"\n\s*\n", part):
                para = para.strip()
                if para:
                    raw_blocks.append(para)

    # 2) Дробим чересчур длинные блоки по строкам -> предложениям -> словам
    units: list[str] = []
    for blk in raw_blocks:
        if estimate_tokens_fast(blk) <= max_tok:
            units.append(blk)
            continue
        if "\n" in blk:
            for line in blk.splitlines():
                line = line.strip()
                if not line:
                    continue
                if estimate_tokens_fast(line) <= max_tok:
                    units.append(line)
                else:
                    units.extend(_split_long_unit(line, max_tok))
        else:
            units.extend(_split_long_unit(blk, max_tok))

    # 3) Упаковываем единицы в чанки с аккуратным перекрытием хвоста (не превышающим overlap_tokens)
    chunks: list[str] = []
    cur_units: list[str] = []
    cur_toks = 0
    for u in units:
        u_toks = estimate_tokens_fast(u)
        if cur_units and cur_toks + u_toks > max_tok:
            chunks.append("\n".join(cur_units))
            if ovl_tok > 0:
                tail: list[str] = []
                tail_toks = 0
                for prev in reversed(cur_units):
                    pt = estimate_tokens_fast(prev)
                    if tail_toks + pt <= ovl_tok:
                        tail.insert(0, prev)
                        tail_toks += pt
                    else:
                        # Если предыдущий абзац длиннее overlap_tokens — берём только его последние ЦЕЛЫЕ предложения
                        # (не рубим отдельное предложение пополам на обрывки фраз)
                        if not tail:
                            sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(prev) if s.strip()]
                            if len(sents) > 1:
                                for s in reversed(sents):
                                    st = estimate_tokens_fast(s)
                                    if tail_toks + st > ovl_tok:
                                        break
                                    tail.insert(0, s)
                                    tail_toks += st
                            elif len(sents) == 1 and pt <= max_tok // 2:
                                tail.insert(0, prev)
                                tail_toks += pt
                        break
                # Не допускаем, чтобы overlap + новый блок превысили лимит чанка
                if tail and tail_toks + u_toks <= max_tok:
                    cur_units = tail
                    cur_toks = tail_toks
                else:
                    cur_units = []
                    cur_toks = 0
            else:
                cur_units = []
                cur_toks = 0
        cur_units.append(u)
        cur_toks += u_toks
    if cur_units:
        chunks.append("\n".join(cur_units))
    return chunks


@dataclass
class MemoryItem:
    item_id: int
    text: str
    role: str
    salience: float
    hits: int = 1
    meta: dict[str, Any] | None = None


class HolographicMemory:
    """Волновая ассоциативная память O(1) на 10D решётке с обязательным семантическим эмбеддером.

    Единый путь кодирования:
      1) Семантика из эмбеддера -> мягкая RFF-волна `Z_sem = exp(i * sigma * R @ e)` (понимает перефразировки и синонимы);
      2) Позиционно-ролевая фаза `Z_role = sum Phi^(pos+1) * z_tok` (различает "кот догнал лису" vs "лиса догнала кота" и точные коды);
      3) Суперпозиция в фиксированные 10D связи `M_dir` / `M_assoc` (5-ступенчатая лестница сна Benna-Fusi).
    """

    def __init__(
        self,
        embedder: Any = None,
        n_units: int | None = None,
        k_bonds: int | None = None,
        seed: int = 42,
        max_items: int | None = None,
        size: str = "medium",
        auto_grow: bool = False,
        semantic_weight: float = 0.72,
        rff_sigma: float = 1.0,
        auto_sleep_threshold: float | None = None,
    ):
        self.embedder: Embedder = coerce_embedder(embedder)
        prof = MEMORY_PROFILES.get(str(size).lower(), MEMORY_PROFILES["medium"])
        self.size = str(size).lower() if str(size).lower() in MEMORY_PROFILES else "medium"
        self.n = int(prof[0] if n_units is None else n_units)
        self.k = int(prof[1] if k_bonds is None else k_bonds)
        self.max_items = int(prof[2] if max_items is None else max_items)
        self.auto_grow = bool(auto_grow)
        self.auto_sleep_threshold = None if auto_sleep_threshold is None else float(auto_sleep_threshold)
        self.seed = int(seed)
        self.semantic_weight = float(np.clip(semantic_weight, 0.0, 1.0))
        self.rff_sigma = max(0.2, float(rff_sigma))
        self.lat: CrystalLattice = build_lattice(self.n, self.k)

        self.M_dir = np.zeros((LADDER, self.n, self.k), dtype=np.complex64)
        self.M_assoc = np.zeros((LADDER, self.n, self.k), dtype=np.complex64)
        self.M_rule: np.ndarray | None = None  # 2-й кортикальный этаж абстрактных правил MR (выделяется лениво)
        self._C = (2.0 ** np.arange(LADDER, dtype=np.float32))
        self._dir_tot = np.zeros((self.n, self.k), dtype=np.complex64)
        self._assoc_tot = np.zeros((self.n, self.k), dtype=np.complex64)

        self._init_projections()

        self._items: list[MemoryItem] = []
        self._waves: list[np.ndarray] = []
        self._role_waves: list[np.ndarray] = []
        self._embs: list[np.ndarray] = []
        self._cause_embs: list[np.ndarray | None] = []
        self._strengths: list[float] = []
        self._tok_df: dict[str, int] = {}
        self._next_id = 1
        self._sleep_cycles = 0
        self._pressure = 0.0
        edim0 = getattr(self.embedder, "dim", None)
        self._embed_dim: int | None = int(edim0) if (edim0 is not None and int(edim0) > 0) else None
        self._embed_model: str = str(getattr(self.embedder, "model", "") or "")
        self._reindexing: bool = False
        self._reindexed_from: str | None = None
        # 5-й уровень обучения (мета-внимание + мета-пластичность без backprop):
        # 4 оси внимания (`content` emb+wave, `assoc` M_assoc, `causal` M_dir 1-hop, `causal2` M_dir² 2-hop),
        # волновой контекстный гейт `_att_gate (4, n)`, острота `_att_sharp` и мета-пластичность от |RPE|.
        self._att_axes = ("content", "assoc", "causal", "causal2")
        self._att_theta = np.zeros(len(self._att_axes), dtype=np.float32)
        self._att_sharp: float = 3.0
        self._att_gate = np.zeros((len(self._att_axes), self.n), dtype=np.complex64)
        self._att_r_base: float = 0.0
        self._meta_plasticity: float = 1.0
        self._att_updates: int = 0
        self._att_last: dict[str, Any] | None = None

    def _init_projections(self) -> None:
        rng = np.random.default_rng((self.seed * 2654435761 ^ 0x51A7F3) & 0xFFFFFFFF)
        self._role_phi = np.exp(1j * TWO_PI * rng.random(self.n)).astype(np.complex64)
        self._rff_b = (TWO_PI * rng.random(self.n)).astype(np.float32)
        self._rff_dc = (np.exp(-0.5 * self.rff_sigma * self.rff_sigma) * np.exp(1j * self._rff_b)).astype(np.complex64)
        self._rff_R: np.ndarray | None = None
        self._null_probes: list[np.ndarray] = []
        self._bg_cache: tuple[float, float] | None = None
        self._power_cache: tuple[float, float] | None = None
        edim = getattr(self.embedder, "dim", None)
        if edim is not None and int(edim) > 0:
            self._build_rff(int(edim))
        self._role_cache: dict[int, np.ndarray] = {}
        self._tok_cache: dict[str, np.ndarray] = {}

    def _build_rff(self, dim: int) -> None:
        r_rng = np.random.default_rng((self.seed * 1140071481 ^ 0x9E3779B9) & 0xFFFFFFFF)
        self._rff_R = (r_rng.standard_normal((int(dim), self.n)) * self.rff_sigma).astype(np.float32)
        # 12 согласованных нуль-зондов (случайные единичные эмбеддинги + случайные лексические фазы)
        # для самокалибровки фона голограммы в `familiarity()` / дежавю-детекторе.
        prng = np.random.default_rng((self.seed * 2246822519 ^ 0x3C6EF372) & 0xFFFFFFFF)
        self._null_probes = []
        for _ in range(12):
            er = prng.standard_normal(int(dim)).astype(np.float32)
            er /= max(float(np.linalg.norm(er)), 1e-9)
            zs = self._semantic_wave(er, sharp=False, zero_mean=True)
            zl = np.exp(1j * TWO_PI * prng.random(self.n)).astype(np.complex64)
            comb = 0.65 * zs + 0.35 * zl
            self._null_probes.append((comb / np.maximum(np.abs(comb), 1e-12)).astype(np.complex64))
        self._bg_cache = None
        self._power_cache = None

    def _token_wave(self, token: str) -> np.ndarray:
        s = token.lower()
        hit = self._tok_cache.get(s)
        if hit is not None:
            return hit
        h = hashlib.blake2b(f"{self.seed}:{s}".encode("utf-8"), digest_size=8).digest()
        rng = np.random.default_rng(int.from_bytes(h, "little"))
        z = np.exp(1j * TWO_PI * rng.random(self.n)).astype(np.complex64)
        self._tok_cache[s] = z
        return z

    def _token_idf(self, token: str) -> float:
        """Языконезависимый динамический IDF: частые служебные слова любого языка сами теряют вес."""
        n_docs = len(self._items)
        if n_docs < 4:
            return 1.0
        df = self._tok_df.get(token, 0)
        return float(np.log((n_docs + 2.0) / (df + 1.0)) + 0.15)

    def _record_df(self, text: str) -> None:
        for t in set(tokenize(text)):
            self._tok_df[t] = self._tok_df.get(t, 0) + 1

    def _rebuild_df(self) -> None:
        df: dict[str, int] = {}
        for it in self._items:
            for t in set(tokenize(it.text)):
                df[t] = df.get(t, 0) + 1
        self._tok_df = df

    def _role_bind(self, wave: np.ndarray, pos: int) -> np.ndarray:
        p = int(pos) + 1
        phi_p = self._role_cache.get(p)
        if phi_p is None:
            phi_p = (self._role_phi ** p).astype(np.complex64)
            self._role_cache[p] = phi_p
        return wave * phi_p

    def _embed_one(self, text: str, *, is_query: bool = False) -> np.ndarray:
        vec = self.embedder.embed([text], is_query=is_query)[0]
        if not self._reindexing:
            self._ensure_embedder_aligned(int(vec.shape[-1]), str(getattr(self.embedder, "model", "") or ""))
        return vec

    def _ensure_embedder_aligned(self, active_dim: int, active_model: str = "") -> bool:
        """Гарантирует, что сохранённые `_embs` и RFF-проекция соответствуют текущему эмбеддеру.

        Если `.wmem` был сохранён с другим эмбеддером (напр. 768d nomic в LM Studio), а сейчас
        используется другой (напр. встроенный 384d MiniLM ONNX, в т.ч. после `lazy=True`),
        автоматически переиндексирует все живые записи без падения и без потери данных.
        """
        dim_i = int(active_dim)
        stored_dim = int(self._embs[0].shape[-1]) if self._embs else self._embed_dim
        rff_dim = int(self._rff_R.shape[0]) if self._rff_R is not None else None
        model_mismatch = bool(
            self._items
            and self._embed_model
            and active_model
            and self._embed_model != active_model
        )
        dim_mismatch = (stored_dim is not None and stored_dim != dim_i) or (rff_dim is not None and rff_dim != dim_i)
        if not dim_mismatch and not model_mismatch:
            if self._embed_dim is None:
                self._embed_dim = dim_i
            if not self._embed_model and active_model:
                self._embed_model = active_model
            if self._rff_R is None:
                self._build_rff(dim_i)
            return False
        self.reindex()
        return True

    def reindex(self) -> dict[str, Any]:
        """Переиндексирует все живые эпизоды под текущий `self.embedder` (с сохранением связей и весов)."""
        if self._reindexing:
            return self.stats()
        self._reindexing = True
        try:
            texts = [it.text for it in self._items]
            if texts:
                vecs = self.embedder.embed(texts, is_query=False)
                self._embs = [vecs[i] for i in range(len(texts))]
                new_dim = int(vecs.shape[1])
            else:
                ed = getattr(self.embedder, "dim", None)
                if ed is None and hasattr(self.embedder, "ensure_ready"):
                    ed = self.embedder.ensure_ready()
                new_dim = int(ed or 0)
            self._embed_dim = new_dim if new_dim > 0 else None
            self._embed_model = str(getattr(self.embedder, "model", "") or "")
            return self.resize()
        finally:
            self._reindexing = False

    def _semantic_wave(self, emb: np.ndarray, *, sharp: bool = False, zero_mean: bool = False) -> np.ndarray:
        """Переводит единичный семантический вектор эмбеддера в фазовую волну кристалла.
        - `sharp=False, zero_mean=False` (поиск): мягкий RFF `exp(i * (sigma * R @ e + b))` сохраняет перефразировки.
        - `zero_mean=True` (запись/дежавю в `M_assoc`): вычитается точное среднее `dc = exp(-sigma^2/2) * exp(i*b)`,
          благодаря чему в 5 сосудах `M_assoc` не копится DC-фон и глубокие слои `[1..4]` чисто ловят дежавю.
        - `sharp=True` (направленные связи `M_dir`): Dentate Gyrus 2-го порядка `z * roll(z, phi)`.
        """
        e = emb.astype(np.float32)
        if self._rff_R is None or self._rff_R.shape[0] != int(e.shape[-1]):
            self._build_rff(int(e.shape[-1]))
        z = np.exp(1j * (e @ self._rff_R + self._rff_b)).astype(np.complex64)
        if sharp:
            shift = int(round(self.n / 1.618033988749895))
            return (z * np.roll(z, shift)).astype(np.complex64)
        if zero_mean:
            zc = z - self._rff_dc
            return (zc * (np.sqrt(float(self.n)) / max(float(np.linalg.norm(zc)), 1e-9))).astype(np.complex64)
        return z

    def _assoc_wave(self, text: str, emb: np.ndarray) -> np.ndarray:
        """Центрированная волна для записи и дежавю-чтения в 5-уровневой голограмме `M_assoc`."""
        zs = self._semantic_wave(emb, sharp=False, zero_mean=True)
        zl = self._lexical_wave(text, role_weight=0.25)
        comb = 0.65 * zs + 0.35 * zl
        return (comb / np.maximum(np.abs(comb), 1e-12)).astype(np.complex64)

    def _lexical_wave(self, text: str, role_weight: float = 0.55) -> np.ndarray:
        """Лексико-ролевая волна (точные коды, числа, идентификаторы и позиционный binding `Φ^pos`)."""
        toks = tokenize(text)
        if not toks:
            h = hashlib.blake2b(f"{self.seed}:raw:{text}".encode("utf-8"), digest_size=8).digest()
            rng = np.random.default_rng(int.from_bytes(h, "little"))
            return np.exp(1j * TWO_PI * rng.random(self.n)).astype(np.complex64)
        sem = np.zeros(self.n, dtype=np.complex64)
        role = np.zeros(self.n, dtype=np.complex64)
        for pos, tok in enumerate(toks):
            zt = self._token_wave(tok)
            w = self._token_idf(tok)
            sem += w * zt
            role += w * self._role_bind(zt, pos)
        sem /= max(float(np.linalg.norm(sem)), 1e-12)
        role /= max(float(np.linalg.norm(role)), 1e-12)
        rw = float(np.clip(role_weight, 0.0, 1.0))
        sw = float(np.sqrt(max(0.0, 1.0 - rw * rw)))
        comb = sw * sem + rw * role
        return (comb / np.maximum(np.abs(comb), 1e-12)).astype(np.complex64)

    def encode(
        self,
        text: str,
        role_weight: float = 0.55,
        *,
        is_query: bool = False,
        emb: np.ndarray | None = None,
        for_directed: bool = False,
    ) -> np.ndarray:
        """Единый путь кодирования: семантическая волна эмбеддера + ролевой binding `Φ^pos`.

        При `for_directed=True` (запись/чтение направленных пар `A -> B` в `M_dir`) используется
        фазовое связывание (произведение `z_sem_sharp * z_lex`), а не линейная сумма — так
        при сохранении семантической основы устраняется общий шаблонный фон (`cause_i` vs `cause_j`)
        и достигается 100% точность направленного переноса при 0% ложных обратных.
        """
        vec = self._embed_one(text, is_query=is_query) if emb is None else emb
        z_lex = self._lexical_wave(text, role_weight=role_weight)
        if for_directed:
            z_sem = self._semantic_wave(vec, sharp=True)
            return (z_sem * z_lex).astype(np.complex64)
        z_sem = self._semantic_wave(vec, sharp=False, zero_mean=True)
        alpha = self.semantic_weight * (1.0 - 0.35 * float(np.clip(role_weight, 0.0, 1.0)))
        comb = alpha * z_sem + (1.0 - alpha) * z_lex
        return (comb / np.maximum(np.abs(comb), 1e-12)).astype(np.complex64)

    def _compose_query(self, positive: list[str], negative: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Композиционный запрос: волна = Σ encode(positive) − Σ encode(negative).

        Нативная линейность суперпозиции: аналогия `a−b+c→d` — частный случай. Эмбеддер и
        семантическая/ролевая волны компонуются линейно (та же алгебра, что и recall).
        """
        pos = [str(t) for t in positive if t and str(t).strip()]
        neg = [str(t) for t in negative if t and str(t).strip()]

        def gnorm(x):
            return x / max(float(np.linalg.norm(x)), 1e-9)

        def wnorm(x):
            return x * (np.sqrt(float(self.n)) / max(float(np.linalg.norm(x)), 1e-9))

        neg_scale = min(1.0, 0.75 * float(len(pos)) / float(len(neg))) if (pos and neg) else 1.0
        pos_embs = [self._embed_one(t, is_query=True) for t in pos]
        neg_embs = [self._embed_one(t, is_query=True) for t in neg]
        sample_e = pos_embs[0] if pos_embs else (neg_embs[0] if neg_embs else None)
        edim = int(sample_e.shape[-1]) if sample_e is not None else int(getattr(self.embedder, "dim", None) or self._embed_dim or 1)
        e = np.zeros(edim, dtype=np.float32)
        for v in pos_embs:
            e += v
        for v in neg_embs:
            e -= neg_scale * v
        q_emb = gnorm(e).astype(np.float32)

        def comb(role_weight):
            z = np.zeros(self.n, dtype=np.complex64)
            for t, v in zip(pos, pos_embs):
                z += self.encode(t, role_weight=role_weight, is_query=True, emb=v)
            for t, v in zip(neg, neg_embs):
                z -= neg_scale * self.encode(t, role_weight=role_weight, is_query=True, emb=v)
            return wnorm(z).astype(np.complex64)

        q_sem, q_role = comb(0.25), comb(0.65)
        zl = sum((self._lexical_wave(t, role_weight=0.75) for t in pos), np.zeros(self.n, dtype=np.complex64))
        zl -= neg_scale * sum((self._lexical_wave(t, role_weight=0.75) for t in neg), np.zeros(self.n, dtype=np.complex64))
        q_lex_role = wnorm(zl).astype(np.complex64)
        return q_emb, q_sem, q_role, q_lex_role

    def _bond_write(self, stack: np.ndarray, tot: np.ndarray, src: np.ndarray, dst: np.ndarray, weight: float = 1.0) -> None:
        u = self.lat.hop(src)
        delta = (np.conj(u[self.lat.nbr]) * (dst * float(weight))[:, None]).astype(np.complex64)
        stack[0] += delta
        tot += delta
        if stack is self.M_assoc:
            self._bg_cache = None
        self._power_cache = None

    def _null_powers(self) -> tuple[float, float]:
        """Средняя мощность шумового отклика `M_assoc` и `M_dir` на 12 нуль-зондах (для сжатия Джеймса–Стейна)."""
        if self._power_cache is not None:
            return self._power_cache
        if not self._null_probes:
            return 0.0, 0.0
        n_f = float(self.n)
        ap = float(np.mean([float(np.linalg.norm(self._bond_read(self._assoc_tot, zp)) ** 2) / n_f for zp in self._null_probes]))
        dp = float(np.mean([float(np.linalg.norm(self._bond_read(self._dir_tot, zp)) ** 2) / n_f for zp in self._null_probes]))
        self._power_cache = (ap, dp)
        return self._power_cache

    def _assoc_background(self) -> tuple[float, float]:
        """Оценка фонового отклика `M_assoc` (самодиагональ решётки + шум) по 12 согласованным нуль-зондам."""
        if self._bg_cache is not None:
            return self._bg_cache
        if not self._null_probes:
            return 0.0, 0.05
        vals = [float(np.real(np.vdot(zp, self._bond_read(self._assoc_tot, zp)))) / float(self.n) for zp in self._null_probes]
        mu = float(np.mean(vals))
        sd = max(float(np.std(vals)), 0.03)
        self._bg_cache = (mu, sd)
        return self._bg_cache

    def _bond_read(self, tot: np.ndarray, cue: np.ndarray) -> np.ndarray:
        u = self.lat.hop(cue)
        return (tot * u[self.lat.nbr]).sum(axis=1) / float(self.k)

    def _bond_read_back(self, tot: np.ndarray, dst_wave: np.ndarray) -> np.ndarray:
        """Обратное чтение причин из направленного тензора `tot (n, k)` без хранения `M^T`."""
        contrib = np.conj(tot) * dst_wave[:, None]
        out = np.zeros(self.n, dtype=np.complex64)
        np.add.at(out, self.lat.nbr, contrib)
        return out / float(self.k)

    def bridge(
        self,
        a: str,
        b: str,
        *,
        top_k: int = 5,
        candidates: list[str] | None = None,
        namespace: str | None = None,
        include_global: bool = True,
        min_score: float = 0.04,
    ) -> list[dict[str, Any]]:
        """Находит связующий мост `X` между мыслями `a` и `b` пересечением двух волновых облаков
        (`M_dir + M_assoc` от `a` и `M_dir^T + M_assoc` от `b`; всё, связанное только с одной стороной, гасится)."""
        za_dir = self.encode(a, role_weight=0.65, is_query=True, for_directed=True)
        zb_dir = self.encode(b, role_weight=0.65, is_query=True, for_directed=True)
        y_fwd = self._bond_read(self._dir_tot, za_dir)
        u_bwd = self._bond_read_back(self._dir_tot, zb_dir)
        yf_n = float(np.linalg.norm(y_fwd)) / np.sqrt(float(self.n))
        ub_n = float(np.linalg.norm(u_bwd)) / np.sqrt(float(self.n))

        ea = self._embed_one(a, is_query=True)
        eb = self._embed_one(b, is_query=True)
        za_sem = self.encode(a, role_weight=0.25, is_query=True, emb=ea)
        zb_sem = self.encode(b, role_weight=0.25, is_query=True, emb=eb)
        ya_ass = self._bond_read(self._assoc_tot, za_sem)
        yb_ass = self._bond_read(self._assoc_tot, zb_sem)
        ya_n = float(np.linalg.norm(ya_ass)) / np.sqrt(float(self.n))
        yb_n = float(np.linalg.norm(yb_ass)) / np.sqrt(float(self.n))

        exclude = {a.strip().lower(), b.strip().lower()}
        results: list[dict[str, Any]] = []
        if candidates is not None:
            for cand in candidates:
                if cand.strip().lower() in exclude:
                    continue
                zc_d = self.encode(cand, role_weight=0.65, for_directed=True)
                uc_d = self.lat.hop(zc_d)
                sd_a = max(0.0, float(np.real(np.vdot(zc_d, y_fwd))) / (self.n * yf_n)) if yf_n > 1e-9 else 0.0
                sd_b = max(0.0, float(np.real(np.vdot(uc_d, u_bwd))) / (self.n * ub_n)) if ub_n > 1e-9 else 0.0
                sc_d = float(np.sqrt(sd_a * sd_b))
                ec = self._embed_one(cand, is_query=False)
                zc_s = self.encode(cand, role_weight=0.25, emb=ec)
                sa_s = max(0.0, 0.5 * float(ec @ ea) + (0.5 * float(np.real(np.vdot(zc_s, ya_ass))) / (self.n * ya_n) if ya_n > 1e-9 else 0.0))
                sb_s = max(0.0, 0.5 * float(ec @ eb) + (0.5 * float(np.real(np.vdot(zc_s, yb_ass))) / (self.n * yb_n) if yb_n > 1e-9 else 0.0))
                sc_a = float(np.sqrt(sa_s * sb_s))
                sc = max(sc_d, 0.75 * sc_a) + 0.25 * min(sc_d, sc_a)
                if sc >= float(min_score):
                    results.append({"text": cand, "score": round(sc, 4), "from_a": round(max(sd_a, sa_s), 4), "to_b": round(max(sd_b, sb_s), 4)})
            results.sort(key=lambda r: -r["score"])
            return results[: int(top_k)]

        if not self._items:
            return []
        allowed = ({str(namespace)} | ({"global"} if include_global else set())) if namespace is not None else None
        W = np.stack(self._waves, axis=0)
        E = np.stack(self._embs, axis=0)
        # Directed basis (matches remember_pair / link_cause) AND wave basis (matches link_prev)
        W_dir = np.stack([self.encode(it.text, role_weight=0.65, for_directed=True) for it in self._items], axis=0)
        U_dir = np.stack([self.lat.hop(w) for w in W_dir], axis=0)
        sa_dir = np.maximum(0.0, np.real(W_dir.conj() @ y_fwd) / (self.n * yf_n)) if yf_n > 1e-9 else np.zeros(len(self._items))
        sb_dir = np.maximum(0.0, np.real(U_dir.conj() @ u_bwd) / (self.n * ub_n)) if ub_n > 1e-9 else np.zeros(len(self._items))

        y_fw = self._bond_read(self._dir_tot, za_sem)
        u_bw = self._bond_read_back(self._dir_tot, zb_sem)
        yfw_n = float(np.linalg.norm(y_fw)) / np.sqrt(float(self.n))
        ubw_n = float(np.linalg.norm(u_bw)) / np.sqrt(float(self.n))
        U_W = np.stack([self.lat.hop(w) for w in self._waves], axis=0)
        sa_w = np.maximum(0.0, np.real(W.conj() @ y_fw) / (self.n * yfw_n)) if yfw_n > 1e-9 else np.zeros(len(self._items))
        sb_w = np.maximum(0.0, np.real(U_W.conj() @ u_bw) / (self.n * ubw_n)) if ubw_n > 1e-9 else np.zeros(len(self._items))

        sa_d = np.maximum(sa_dir, sa_w)
        sb_d = np.maximum(sb_dir, sb_w)
        sa_s = np.maximum(0.0, 0.55 * (E @ ea) + 0.45 * (np.real(W.conj() @ ya_ass) / (self.n * ya_n) if ya_n > 1e-9 else 0.0))
        sb_s = np.maximum(0.0, 0.55 * (E @ eb) + 0.45 * (np.real(W.conj() @ yb_ass) / (self.n * yb_n) if yb_n > 1e-9 else 0.0))
        sa, sb = np.maximum(sa_d, sa_s), np.maximum(sb_d, sb_s)
        sc_d = np.sqrt(sa_d * sb_d)
        sc_a = np.sqrt(sa_s * sb_s)
        sc_all = np.maximum(sc_d, 0.70 * sc_a) + 0.30 * np.minimum(sc_d, sc_a)
        for idx in np.argsort(-sc_all).tolist():
            it = self._items[idx]
            if it.text.strip().lower() in exclude:
                continue
            if allowed is not None and (it.meta or {}).get("ns", "default") not in allowed:
                continue
            sv = float(sc_all[idx])
            if sv < float(min_score):
                break
            results.append({
                "id": it.item_id, "text": it.text, "score": round(sv, 4),
                "from_a": round(float(sa[idx]), 4), "to_b": round(float(sb[idx]), 4),
                "namespace": (it.meta or {}).get("ns", "default"), "meta": it.meta,
            })
            if len(results) >= int(top_k):
                break
        return results

    def remember_pair(self, cause: str, effect: str, weight: float = 1.0) -> None:
        """Записывает направленную связь `cause → effect` в 10D кристалл `M_dir` (`A → B ≠ B → A`!)."""
        za = self.encode(cause, role_weight=0.65, for_directed=True)
        zb = self.encode(effect, role_weight=0.65, for_directed=True)
        self._bond_write(self.M_dir, self._dir_tot, za, zb, weight=weight)
        self._pressure += float(weight)

    def link_cause(self, cause: str, item_id: int, weight: float = 1.2) -> bool:
        """Связывает причину/симптом `cause` с существующим эпизодом `item_id` сразу в обоих базисах `M_dir`
        (направленный `predict_next`/`bridge` и волновой `recall(query=cause)`)."""
        cause_s = (cause or "").strip()
        if not cause_s:
            return False
        idx = next((i for i in range(len(self._items) - 1, -1, -1) if self._items[i].item_id == int(item_id)), None)
        if idx is None:
            return False
        it = self._items[idx]
        self.remember_pair(cause_s, it.text, weight=float(weight))
        emb_c = self._embed_one(cause_s, is_query=False)
        zc = self.encode(cause_s, role_weight=0.65, is_query=False, emb=emb_c)
        self._bond_write(self.M_dir, self._dir_tot, zc, self._waves[idx], weight=float(weight))
        if idx < len(self._cause_embs):
            self._cause_embs[idx] = emb_c
        if it.meta is None:
            it.meta = {}
        it.meta["cause"] = cause_s
        return True

    def predict_next(
        self,
        cause: str,
        candidates: list[str],
        top_k: int = 3,
        *,
        steps: int = 1,
    ) -> list[tuple[str, float]]:
        """Направленный запрос `cause → ?` через 10D кристалл `M_dir` (обратный `effect → cause` даёт ~0!).

        При `steps >= 2` выполняет волновую транзитивность `M_dir^steps(z)` напрямую в волновом
        пространстве без декодирования промежуточных узлов (`A → B → C` за `steps=2`, уверенно до 2–3 шагов).
        """
        if not candidates:
            return []
        n_steps = max(1, int(steps))
        y = self.encode(cause, role_weight=0.65, is_query=True, for_directed=True)
        yn = 0.0
        for step in range(n_steps):
            y = self._bond_read(self._dir_tot, y)
            yn = float(np.linalg.norm(y))
            if yn <= 1e-9:
                return []
            if step + 1 < n_steps:
                y = (y * (np.sqrt(float(self.n)) / yn)).astype(np.complex64)
        scored = []
        for cand in candidates:
            zb = self.encode(cand, role_weight=0.65, for_directed=True)
            sc = float(np.real(np.vdot(zb, y))) / (self.n * max(yn / np.sqrt(self.n), 1e-9))
            scored.append((cand, sc))
        scored.sort(key=lambda kv: -kv[1])
        return scored[: int(top_k)]

    def predict_next_confident(
        self,
        cause: str,
        candidates: list[str],
        threshold: float = 0.5,
        top_k: int = 3,
        *,
        steps: int = 1,
    ) -> dict[str, Any]:
        """`predict_next` с уверенностью и отказом по видности (visibility-based abstain).

        Уверенность — нормированный зазор `norm = (top1 - top2) / top1` (интерферометрическая
        видность кристалла): большой зазор = сигнал торчит над шумом = «уверен». При
        `norm < threshold` возвращает `abstain=True` и `answer=None` («не уверен»).
        Поддерживает `steps >= 2` для волновой транзитивности `M_dir^steps`.
        """
        top = self.predict_next(cause, candidates, top_k=max(2, int(top_k)), steps=steps)
        if not top:
            return {"answer": None, "confidence": 0.0, "abstain": True, "top": []}
        s1 = float(top[0][1])
        s2 = float(top[1][1]) if len(top) > 1 else 0.0
        norm = (s1 - s2) / s1 if s1 > 1e-9 else 0.0
        abstain = norm < float(threshold)
        return {
            "answer": None if abstain else top[0][0],
            "confidence": round(norm, 4),
            "abstain": abstain,
            "top": [(c, round(float(s), 4)) for c, s in top[: int(top_k)]],
        }

    def predict_cause(
        self,
        effect: str,
        candidates: list[str],
        top_k: int = 3,
        *,
        steps: int = 1,
    ) -> list[tuple[str, float]]:
        """Опережающая ветвь Kᵀ на направленном кристалле `M_dir`: обратный запрос `effect ← ?`
        (восстанавливает причину / раннюю стадию на `1..steps` шагов назад без хранения `M^T`)."""
        if not candidates:
            return []
        n_steps = max(1, int(steps))
        cur_w = self.encode(effect, role_weight=0.65, is_query=True, for_directed=True)
        cand_z = [self.encode(c, role_weight=0.65, for_directed=True) for c in candidates]
        u_arr = np.stack([self.lat.hop(z) for z in cand_z], axis=0)
        z_arr = np.stack(cand_z, axis=0)

        for step in range(n_steps):
            u_back = self._bond_read_back(self._dir_tot, cur_w)
            un = float(np.linalg.norm(u_back))
            if un <= 1e-9:
                return []
            scores = np.real(u_arr.conj() @ u_back) / (self.n * max(un / np.sqrt(float(self.n)), 1e-9))
            if step + 1 < n_steps:
                pos_w = np.maximum(0.0, scores)
                if float(pos_w.max()) <= 1e-6:
                    return []
                med = float(np.median(pos_w)) if pos_w.size >= 3 else 0.0
                w_mix = np.power(np.maximum(0.0, pos_w - med), 2.0).astype(np.float32)
                if float(w_mix.sum()) <= 1e-9:
                    return []
                cur_w = (w_mix.astype(np.complex64)[:, None] * z_arr).sum(axis=0)
                cn = float(np.linalg.norm(cur_w))
                if cn <= 1e-9:
                    return []
                cur_w = (cur_w * (np.sqrt(float(self.n)) / cn)).astype(np.complex64)
            else:
                scored = [(candidates[i], float(scores[i])) for i in range(len(candidates))]
                scored.sort(key=lambda kv: -kv[1])
                return scored[: int(top_k)]
        return []

    def causal_diamond(
        self,
        a: str,
        b: str,
        *,
        max_hops: int = 4,
        namespace: str | None = None,
        include_global: bool = True,
        min_score: float = 0.08,
    ) -> list[dict[str, Any]]:
        """Многошаговый причинный ромб `C[a] ∩ Cᵀ[b]` (Commit_Labs):
        пересекает запаздывающую волну от `a` вперёд по `M_dir` (`K`) с опережающей волной
        от `b` назад по `M_dir^T` (`Kᵀ`), восстанавливая упорядоченную цепочку `a → x1 → x2 → ... → b`."""
        if not self._items or max_hops < 2:
            return []
        allowed = ({str(namespace)} | ({"global"} if include_global else set())) if namespace is not None else None
        exclude = {a.strip().lower(), b.strip().lower()}
        valid = [
            i for i, it in enumerate(self._items)
            if (allowed is None or (it.meta or {}).get("ns", "default") in allowed)
            and it.text.strip().lower() not in exclude
        ]
        if not valid:
            return []

        W_dir = np.stack(
            [self.encode(self._items[i].text, role_weight=0.65, emb=self._embs[i], for_directed=True) for i in valid],
            axis=0,
        )
        U_dir = np.stack([self.lat.hop(w) for w in W_dir], axis=0)
        W_sem = np.stack([self._waves[i] for i in valid], axis=0)
        U_sem = np.stack([self.lat.hop(w) for w in W_sem], axis=0)
        n_v = len(valid)

        def _fwd(src_d: np.ndarray, src_s: np.ndarray) -> np.ndarray:
            out = np.zeros(n_v, dtype=np.float32)
            for sw, Wt in ((src_d, W_dir), (src_s, W_sem)):
                y = self._bond_read(self._dir_tot, sw)
                yn = float(np.linalg.norm(y)) / np.sqrt(float(self.n))
                if yn > 1e-9:
                    out = np.maximum(out, np.maximum(0.0, np.real(Wt.conj() @ y) / (self.n * yn)))
            return out

        def _bwd(dst_d: np.ndarray, dst_s: np.ndarray) -> np.ndarray:
            out = np.zeros(n_v, dtype=np.float32)
            for dw, Ut in ((dst_d, U_dir), (dst_s, U_sem)):
                u = self._bond_read_back(self._dir_tot, dw)
                un = float(np.linalg.norm(u)) / np.sqrt(float(self.n))
                if un > 1e-9:
                    out = np.maximum(out, np.maximum(0.0, np.real(Ut.conj() @ u) / (self.n * un)))
            return out

        def _expand(init_sc: np.ndarray, step_fn) -> list[np.ndarray]:
            layers: list[np.ndarray] = []
            cur = init_sc
            for _ in range(int(max_hops) - 1):
                if float(cur.max()) < float(min_score):
                    break
                layers.append(cur)
                top_loc = [j for j in np.argsort(-cur)[: min(4, n_v)].tolist() if float(cur[j]) >= float(min_score)]
                if not top_loc:
                    break
                nxt = np.zeros(n_v, dtype=np.float32)
                for j in top_loc:
                    nxt = np.maximum(nxt, float(cur[j]) * step_fn(W_dir[j], W_sem[j]))
                cur = nxt
            return layers

        fwd_layers = _expand(
            _fwd(self.encode(a, role_weight=0.65, is_query=True, for_directed=True),
                 self.encode(a, role_weight=0.25, is_query=True)),
            _fwd,
        )
        bwd_layers = _expand(
            _bwd(self.encode(b, role_weight=0.65, is_query=True, for_directed=True),
                 self.encode(b, role_weight=0.25, is_query=True)),
            _bwd,
        )
        if not fwd_layers or not bwd_layers:
            return []

        best_for: dict[int, tuple[int, float, float, float]] = {}
        for f_step, f_sc in enumerate(fwd_layers):
            for b_step, b_sc in enumerate(bwd_layers):
                if f_step + b_step + 2 > int(max_hops):
                    continue
                both = np.sqrt(f_sc * b_sc)
                # Требуем, чтобы КАЖДАЯ из двух ветвей (и от `a`, и к `b`) преодолела порог `min_score`,
                # иначе тупик с сильным `from_a` и шумовым `to_b` просачивается через sqrt(from_a * to_b)!
                ok = (f_sc >= float(min_score)) & (b_sc >= float(min_score)) & (both >= float(min_score))
                for j in np.flatnonzero(ok).tolist():
                    sv = float(both[j])
                    prev = best_for.get(j)
                    if prev is None or sv > prev[1]:
                        best_for[j] = (f_step + 1, sv, float(f_sc[j]), float(b_sc[j]))

        ordered = sorted(best_for.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
        return [
            {
                "id": self._items[valid[j]].item_id, "text": self._items[valid[j]].text, "step": hop_i,
                "score": round(sv, 4), "from_a": round(fa, 4), "to_b": round(tb, 4),
                "namespace": (self._items[valid[j]].meta or {}).get("ns", "default"),
                "meta": self._items[valid[j]].meta,
            }
            for j, (hop_i, sv, fa, tb) in ordered
        ]

    def _context_wave(self, text: str) -> np.ndarray:
        """Дистрибутивный контекстный отпечаток понятия по его соседям в `M_dir + M_assoc`
        (в центрированном базисе живых эпизодов без самоэха)."""
        z_d = self.encode(text, role_weight=0.65, is_query=True, for_directed=True)
        z_s = self.encode(text, role_weight=0.25, is_query=True)
        y = self._bond_read(self._dir_tot, z_d) + self._bond_read(self._dir_tot, z_s) + 0.5 * self._bond_read(self._assoc_tot, z_s)
        yn = float(np.linalg.norm(y))
        if yn <= 1e-9:
            return np.zeros(self.n, dtype=np.complex64)
        if self._items:
            W_dir = np.stack(
                [self.encode(it.text, role_weight=0.65, emb=self._embs[i], for_directed=True) for i, it in enumerate(self._items)],
                axis=0,
            )
            W_all = np.concatenate([W_dir, np.stack(self._waves, axis=0)], axis=0)
            sc = np.real(W_all.conj() @ y) / float(self.n)
            low = text.strip().lower()
            for i, it in enumerate(self._items):
                if it.text.strip().lower() == low:
                    sc[i] = -1.0
                    sc[len(self._items) + i] = -1.0
            valid_sc = sc[sc > -0.5]
            med = float(np.median(valid_sc)) if valid_sc.size >= 3 else 0.0
            mad = float(np.median(np.abs(valid_sc - med))) * 1.4826 if valid_sc.size >= 3 else 0.0
            bar = max(med + 1.5 * mad, 2.0 / np.sqrt(2.0 * float(self.n)))
            w = np.maximum(0.0, sc - bar).astype(np.float32)
            if float(w.sum()) > 1e-6:
                c = (w.astype(np.complex64)[:, None] * W_all).sum(axis=0)
                cn = float(np.linalg.norm(c))
                if cn > 1e-6:
                    return (c * (np.sqrt(float(self.n)) / cn)).astype(np.complex64)
        return (y * (np.sqrt(float(self.n)) / yn)).astype(np.complex64)

    def bind_rule(self, premises: list[str], conclusion: str, weight: float = 1.0) -> None:
        """2-й кортикальный этаж (`M_rule`): записывает абстрактное правило `контекстный класс(premises) → conclusion`.
        Новое понятие из того же контекстного класса автоматически наследует правило без общих слов."""
        conc = (conclusion or "").strip()
        if not conc:
            return
        if self.M_rule is None:
            self.M_rule = np.zeros((self.n, self.k), dtype=np.complex64)
        z_dst = self.encode(conc, role_weight=0.65, for_directed=True)
        for prem in premises:
            p = (prem or "").strip()
            if not p:
                continue
            cw = self._context_wave(p)
            if float(np.linalg.norm(cw)) <= 1e-6:
                continue
            u = self.lat.hop(cw)
            self.M_rule += (np.conj(u[self.lat.nbr]) * (z_dst * float(weight))[:, None]).astype(np.complex64)

    def infer_rule(
        self,
        cue: str,
        candidates: list[str],
        *,
        top_k: int = 3,
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Применяет абстрактные правила 2-го этажа `M_rule`: `ctx(cue) → M_rule → candidates`
        с честным отказом по видности (`abstain`)."""
        if self.M_rule is None or not candidates:
            return {"answer": None, "confidence": 0.0, "abstain": True, "top": []}
        cw = self._context_wave(cue)
        if float(np.linalg.norm(cw)) <= 1e-6:
            return {"answer": None, "confidence": 0.0, "abstain": True, "top": []}
        y = self._bond_read(self.M_rule, cw)
        yn = float(np.linalg.norm(y)) / np.sqrt(float(self.n))
        if yn <= 1e-6:
            return {"answer": None, "confidence": 0.0, "abstain": True, "top": []}
        scored: list[tuple[str, float]] = []
        for cand in candidates:
            zc = self.encode(cand, role_weight=0.65, for_directed=True)
            sc = float(np.real(np.vdot(zc, y))) / (self.n * max(yn, 1e-9))
            scored.append((cand, max(0.0, sc)))
        scored.sort(key=lambda kv: -kv[1])
        s1 = float(scored[0][1])
        s2 = float(scored[1][1]) if len(scored) > 1 else 0.0
        vis = (s1 - s2) / s1 if s1 > 1e-9 else 0.0
        min_sig = max(0.12, 4.0 / np.sqrt(2.0 * float(self.n)))
        abstain = (s1 < min_sig) or (yn < 0.08) or (vis < float(threshold))
        return {
            "answer": None if abstain else scored[0][0],
            "confidence": round(vis, 4),
            "abstain": abstain,
            "top": [(c, round(s, 4)) for c, s in scored[: int(top_k)]],
        }

    def add(
        self,
        text: str,
        role: str = "fact",
        salience: float = 1.0,
        meta: dict[str, Any] | None = None,
        namespace: str = "default",
        link_prev: bool = True,
    ) -> int:
        """Добавляет эпизод/факт в память (в пределах пространства `namespace` — напр. чат/проект/global)."""
        text = (text or "").strip()
        if not text:
            return -1
        ns = str(namespace or "default")
        emb = self._embed_one(text, is_query=False)
        z = self.encode(text, is_query=False, emb=emb)
        z_role_self = self._lexical_wave(text, role_weight=0.75)
        z_assoc = self._assoc_wave(text, emb)
        if self._waves:
            W = np.stack(self._waves, axis=0)
            sims = np.real(W.conj() @ z) / self.n
            # Дедупликация в рамках того же namespace — проверяем И общую волну, И ролевую волну
            # (чтобы "cat chases fox" vs "fox chases cat" и "chatter 0" vs "chatter 1" НЕ склеивались!)
            for idx in np.argsort(-sims)[:4].tolist():
                if float(sims[idx]) <= 0.90:
                    break
                it_ns = (self._items[idx].meta or {}).get("ns", "default")
                if it_ns == ns:
                    role_sim = float(np.real(np.vdot(self._role_waves[idx], z_role_self))) / self.n
                    if role_sim <= 0.92:
                        continue
                    self._items[idx].hits += 1
                    self._items[idx].salience = max(self._items[idx].salience, float(salience))
                    self._strengths[idx] += float(salience)
                    self._bond_write(self.M_assoc, self._assoc_tot, z_assoc, z_assoc, weight=float(salience))
                    self._pressure += float(salience)
                    return self._items[idx].item_id
            # Связываем с последним эпизодом ТОГО ЖЕ namespace (если включено link_prev)
            if link_prev:
                for prev_i in range(len(self._items) - 1, -1, -1):
                    if (self._items[prev_i].meta or {}).get("ns", "default") == ns:
                        self._bond_write(self.M_dir, self._dir_tot, self._waves[prev_i], z, weight=0.6 * float(salience))
                        break
        # Дежавю / экономия при переучивании (savings in relearning):
        # если фраза когда-то уже была в памяти и пережила сны (вычистилась из `_items`),
        # её волновая тень всё ещё живёт в глубоких слоях `M_assoc[1..4]`.
        # Если z-score над фоном нуль-зондов >= 3.5 — сразу присваиваем `hits = 2` (как повторно встреченной!).
        deja_vu = False
        deja_z = 0.0
        if self._sleep_cycles > 0 and self._null_probes and float(salience) >= 0.85:
            mu_bg, sd_bg = self._assoc_background()
            val_dv = float(np.real(np.vdot(z_assoc, self._bond_read(self._assoc_tot, z_assoc)))) / float(self.n)
            deja_z = (val_dv - mu_bg) / sd_bg
            if deja_z >= 3.5:
                deja_vu = True

        self._bond_write(self.M_assoc, self._assoc_tot, z_assoc, z_assoc, weight=float(salience))
        item_meta = dict(meta) if meta else {}
        item_meta["ns"] = ns
        if deja_vu:
            item_meta["deja_vu"] = True
            item_meta["deja_vu_z"] = round(float(deja_z), 2)
        init_hits = 2 if deja_vu else 1
        init_strength = float(salience) * (1.35 if deja_vu else 1.0)
        item = MemoryItem(
            item_id=self._next_id, text=text, role=role,
            salience=float(salience), hits=init_hits, meta=item_meta,
        )
        self._next_id += 1
        self._items.append(item)
        self._waves.append(z)
        self._role_waves.append(z_role_self)
        self._embs.append(emb)
        self._cause_embs.append(None)
        self._strengths.append(init_strength)
        self._record_df(text)
        self._pressure += float(salience)
        if self.auto_sleep_threshold is not None and self._pressure >= self.auto_sleep_threshold:
            self.sleep(hours=8.0)
        if self.auto_grow and len(self._items) >= int(0.85 * self.max_items):
            nxt = self._next_profile()
            if nxt is not None:
                self.resize(size=nxt)
        return item.item_id

    def add_document(
        self,
        text: str,
        source: str = "doc",
        role: str = "doc",
        salience: float = 1.4,
        namespace: str = "default",
        chunk_tokens: int = 220,
        overlap_tokens: int = 40,
        meta: dict[str, Any] | None = None,
        add_header: bool = True,
    ) -> list[int]:
        """Нарезает длинный документ/код на связные чанки с направленной цепью `chunk[i] -> chunk[i+1]`.

        Сохраняет:
          - направленную связь `chunk[i] -> chunk[i+1]` в `M_dir` (`A -> B != B -> A`) строго внутри документа;
          - ссылки `doc_id`, `chunk`, `total_chunks`, `prev_id`, `next_id` в `meta` для `get_neighbors()`.
        """
        parts = chunk_text(text, chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens)
        if not parts:
            return []
        doc_hash = hashlib.blake2b(f"{source}:{parts[0][:120]}:{len(parts)}".encode("utf-8"), digest_size=6).hexdigest()
        doc_id = f"{source}#{doc_hash}"
        total = len(parts)
        ids: list[int] = []
        prev_idx: int | None = None
        for ci, part in enumerate(parts):
            if add_header and total > 1:
                chunk_body = f"[{source} #{ci + 1}/{total}]\n{part}"
            elif add_header and source and source != "doc" and not part.startswith("["):
                chunk_body = f"[{source}] {part}"
            else:
                chunk_body = part
            c_meta = dict(meta) if meta else {}
            c_meta.update({
                "source": source,
                "doc_id": doc_id,
                "chunk": ci,
                "total_chunks": total,
                "prev_id": ids[-1] if ids else None,
                "next_id": None,
            })
            item_id = self.add(
                chunk_body,
                role=role,
                salience=salience,
                meta=c_meta,
                namespace=namespace,
                link_prev=False,
            )
            if item_id < 0:
                continue
            cur_idx = next((i for i in range(len(self._items) - 1, -1, -1) if self._items[i].item_id == item_id), None)
            if prev_idx is not None and cur_idx is not None and cur_idx != prev_idx:
                prev_it = self._items[prev_idx]
                cur_it = self._items[cur_idx]
                self.remember_pair(prev_it.text, cur_it.text, weight=float(salience))
                if prev_it.meta is not None:
                    prev_it.meta["next_id"] = item_id
                if cur_it.meta is not None:
                    cur_it.meta["prev_id"] = prev_it.item_id
            ids.append(item_id)
            prev_idx = cur_idx
        return ids

    def get_neighbors(self, item_id: int, before: int = 1, after: int = 1) -> list[dict[str, Any]]:
        """Возвращает связную цепочку соседних чанков `prev ... -> item -> ... next` в порядке документа."""
        by_id = {it.item_id: (idx, it) for idx, it in enumerate(self._items)}
        if item_id not in by_id:
            return []
        chain: list[int] = [int(item_id)]
        cur = int(item_id)
        for _ in range(max(0, int(before))):
            pid = (by_id[cur][1].meta or {}).get("prev_id")
            if pid is None or pid not in by_id or pid in chain:
                break
            chain.insert(0, int(pid))
            cur = int(pid)
        cur = int(item_id)
        for _ in range(max(0, int(after))):
            nid = (by_id[cur][1].meta or {}).get("next_id")
            if nid is None or nid not in by_id or nid in chain:
                break
            chain.append(int(nid))
            cur = int(nid)
        out: list[dict[str, Any]] = []
        for cid in chain:
            idx, it = by_id[cid]
            out.append({
                "id": it.item_id,
                "text": it.text,
                "role": it.role,
                "hits": it.hits,
                "strength": round(float(self._strengths[idx]), 3),
                "namespace": (it.meta or {}).get("ns", "default"),
                "meta": it.meta,
            })
        return out

    def _next_profile(self) -> str | None:
        order = ("small", "medium", "large", "xl")
        if self.size in order:
            idx = order.index(self.size)
            return order[idx + 1] if idx + 1 < len(order) else None
        return None

    def resize(
        self,
        size: str | None = None,
        n_units: int | None = None,
        k_bonds: int | None = None,
        max_items: int | None = None,
    ) -> dict[str, Any]:
        """Увеличивает (или пересобирает) хранилище с сохранением всех накопленных эпизодов и их весов.
        Пример: `mem.resize("large")` или `mem.resize(n_units=8192, k_bonds=64)`."""
        if size is not None:
            key = str(size).lower()
            if key not in MEMORY_PROFILES:
                raise ValueError(f"Unknown size profile {size!r}; choose from {list(MEMORY_PROFILES)}")
            pn, pk, pm = MEMORY_PROFILES[key]
            self.size = key
            new_n = int(pn if n_units is None else n_units)
            new_k = int(pk if k_bonds is None else k_bonds)
            new_m = int(pm if max_items is None else max_items)
        else:
            new_n = int(self.n if n_units is None else n_units)
            new_k = int(self.k if k_bonds is None else k_bonds)
            new_m = int(self.max_items if max_items is None else max_items)

        old_items = list(self._items)
        old_embs = list(self._embs)
        old_strengths = list(self._strengths)
        self.n, self.k, self.max_items = new_n, new_k, new_m
        self.lat = build_lattice(self.n, self.k)
        self.M_dir = np.zeros((LADDER, self.n, self.k), dtype=np.complex64)
        self.M_assoc = np.zeros((LADDER, self.n, self.k), dtype=np.complex64)
        self._dir_tot = np.zeros((self.n, self.k), dtype=np.complex64)
        self._assoc_tot = np.zeros((self.n, self.k), dtype=np.complex64)
        self._init_projections()

        # Переиндексируем все живые эпизоды на новую решётку без повторных вызовов эмбеддера!
        self._waves = []
        self._role_waves = []
        self._embs = []
        self._cause_embs = []
        by_id_new: dict[int, tuple[MemoryItem, np.ndarray, float]] = {}
        prev_by_ns: dict[str, tuple[MemoryItem, np.ndarray]] = {}
        for it, emb, st in zip(old_items, old_embs, old_strengths):
            z = self.encode(it.text, is_query=False, emb=emb)
            zr = self._lexical_wave(it.text, role_weight=0.75)
            w = max(0.2, float(st))
            ns = (it.meta or {}).get("ns", "default")
            pid = (it.meta or {}).get("prev_id")
            if pid is not None and pid in by_id_new:
                prev_it, _, _ = by_id_new[pid]
                self.remember_pair(prev_it.text, it.text, weight=w)
            elif pid is None and not (it.meta or {}).get("doc_id"):
                prev_ns = prev_by_ns.get(ns)
                if prev_ns is not None:
                    self._bond_write(self.M_dir, self._dir_tot, prev_ns[1], z, weight=0.6 * w)
            self._bond_write(self.M_assoc, self._assoc_tot, self._assoc_wave(it.text, emb), self._assoc_wave(it.text, emb), weight=w)
            cause_s = (it.meta or {}).get("cause")
            emb_c: np.ndarray | None = None
            if cause_s:
                self.remember_pair(str(cause_s), it.text, weight=max(1.0, w))
                emb_c = self._embed_one(str(cause_s), is_query=False)
                zc = self.encode(str(cause_s), role_weight=0.65, is_query=False, emb=emb_c)
                self._bond_write(self.M_dir, self._dir_tot, zc, z, weight=max(1.0, w))
            self._waves.append(z)
            self._role_waves.append(zr)
            self._embs.append(emb)
            self._cause_embs.append(emb_c)
            by_id_new[it.item_id] = (it, z, w)
            prev_by_ns[ns] = (it, z)
        self._rebuild_df()
        return self.stats()

    def recall(
        self,
        query: str = "",
        top_k: int = 5,
        min_score: float = 0.06,
        include_directed: bool = True,
        namespace: str | None = None,
        include_global: bool = True,
        expand_neighbors: int = 0,
        positive: list[str] | None = None,
        negative: list[str] | None = None,
        reconsolidate: bool = True,
        reconsolidate_min_score: float = 0.28,
        abstain_ood: bool = False,
        abstain_z: float = OUT_OF_ORDINARY_Z,
        abstain_min_score: float = 0.16,
        abstain_min_emb: float = 0.36,
    ) -> list[dict[str, Any]]:
        """Волновое ассоциативное + направленное припоминание (с опциональной изоляцией по `namespace` / чату).

        Если `expand_neighbors > 0`, к каждому найденному чанку документа автоматически подклеивается
        связный контекст (до `expand_neighbors` соседних чанков до и после него) в порядке документа.

        Композиционный запрос (нативная линейность): `positive`/`negative` термы компонуются в волну
        запроса `Σ encode(positive) − Σ encode(negative)`. Аналогия `a−b+c→d` — частный случай:
        `recall(positive=["король","женщина"], negative=["мужчина"])`. Не отдельный механизм — та же
        линейная алгебра, что и обычный recall.
        """
        if not self._items:
            return []
        if positive or negative:
            q_emb, q_sem, q_role, q_lex_role = self._compose_query(positive or [], negative or [])
        else:
            q_emb = self._embed_one(query, is_query=True)
            q_sem = self.encode(query, role_weight=0.25, is_query=True, emb=q_emb)
            q_role = self.encode(query, role_weight=0.65, is_query=True, emb=q_emb)
            q_lex_role = self._lexical_wave(query, role_weight=0.75)
        W = np.stack(self._waves, axis=0)
        WR = np.stack(self._role_waves, axis=0)
        E = np.stack(self._embs, axis=0)
        sc_wave = np.maximum(0.0, 0.55 * (np.real(W.conj() @ q_sem) / self.n) + 0.45 * (np.real(W.conj() @ q_role) / self.n))
        sc_emb = np.maximum(0.0, E @ q_emb)
        sc_role = np.maximum(0.0, np.real(WR.conj() @ q_lex_role) / self.n)
        # Единая гибридная оценка: семантика (перефразировки) + центрированная 10D волна + ролевой порядок `Φ^pos`
        sc_direct = 0.40 * sc_wave + 0.35 * sc_emb + 0.25 * sc_role

        ass_null, dir_null = self._null_powers()
        q_ass = q_sem if (positive or negative) else self._assoc_wave(query, q_emb)
        y_a = self._bond_read(self._assoc_tot, q_ass)
        pa = float(np.linalg.norm(y_a) ** 2) / float(self.n)
        # При малом числе записей (`< 4`) нуль-зондов для оценки фона ещё недостаточно — мягкий пол max(sqrt(p), 1.0)
        # предотвращает искусственное раздувание слабого шума при 1–3 записях.
        st_a = _stein(ass_null, pa) if len(self._items) >= 4 else min(1.0, float(np.sqrt(pa)))
        sc_assoc = (
            st_a * np.maximum(0.0, np.real(W.conj() @ y_a) / (self.n * max(float(np.sqrt(pa)), 1e-9)))
            if pa > 1e-12
            else 0.0
        )
        sc_dir = 0.0
        if include_directed:
            y_d = self._bond_read(self._dir_tot, q_role)
            pd = float(np.linalg.norm(y_d) ** 2) / float(self.n)
            st_d = _stein(dir_null, pd) if len(self._items) >= 4 else min(1.0, float(np.sqrt(pd)))
            if pd > 1e-12 and st_d > 1e-6:
                yd_n = float(np.sqrt(pd * float(self.n)))
                sc_d1 = st_d * np.maximum(0.0, np.real(W.conj() @ y_d) / (self.n * max(float(np.sqrt(pd)), 1e-9)))
                # Автоматическая 2-шаговая волновая транзитивность (эмерджентно: подсвечивает следствия через 1 звено!)
                y_d2 = self._bond_read(self._dir_tot, (y_d * (np.sqrt(float(self.n)) / yd_n)).astype(np.complex64))
                pd2 = float(np.linalg.norm(y_d2) ** 2) / float(self.n)
                st_d2 = _stein(dir_null, pd2) if len(self._items) >= 4 else min(1.0, float(np.sqrt(pd2)))
                sc_d2 = (
                    st_d2 * np.maximum(0.0, np.real(W.conj() @ y_d2) / (self.n * max(float(np.sqrt(pd2)), 1e-9)))
                    if pd2 > 1e-12 and st_d2 > 1e-6
                    else 0.0
                )
                sc_dir = sc_d1 + 0.45 * sc_d2
        # Эмерджентное пересечение двух облаков: если в запросе ≥2 положительных фокуса (напр. два независимых
        # понятия `positive=["A", "B"]` без `negative`), волновые облака из `A` и `B` автоматически пересекаются!
        sc_bridge = 0.0
        if positive and len(positive) >= 2 and not negative:
            ea_p = self._embed_one(positive[0], is_query=True)
            eb_p = self._embed_one(positive[1], is_query=True)
            za_p = self.encode(positive[0], role_weight=0.25, is_query=True, emb=ea_p)
            zb_p = self.encode(positive[1], role_weight=0.25, is_query=True, emb=eb_p)
            ya_p = self._bond_read(self._assoc_tot, za_p)
            yb_p = self._bond_read(self._assoc_tot, zb_p)
            yan = float(np.linalg.norm(ya_p)) / np.sqrt(float(self.n))
            ybn = float(np.linalg.norm(yb_p)) / np.sqrt(float(self.n))
            sa_p = np.maximum(0.0, 0.55 * (E @ ea_p) + 0.45 * (np.real(W.conj() @ ya_p) / (self.n * yan) if yan > 1e-9 else 0.0))
            sb_p = np.maximum(0.0, 0.55 * (E @ eb_p) + 0.45 * (np.real(W.conj() @ yb_p) / (self.n * ybn) if ybn > 1e-9 else 0.0))
            sc_bridge = np.sqrt(sa_p * sb_p)
        # Причинная семантика для записей с `meta["cause"]` (поддерживает свободные перефразировки симптомов)
        # Порог 0.45 отсекает слабый фоновый косинус случайных запросов против чужих `cause`.
        sc_cause_raw = np.zeros(len(self._items), dtype=np.float32)
        if include_directed and not (positive or negative):
            if len(self._cause_embs) < len(self._items):
                self._cause_embs.extend([None] * (len(self._items) - len(self._cause_embs)))
            c_idx: list[int] = []
            c_vecs: list[np.ndarray] = []
            for ci, it in enumerate(self._items):
                c_txt = (it.meta or {}).get("cause")
                if not c_txt:
                    continue
                ce = self._cause_embs[ci]
                if ce is None:
                    ce = self._embed_one(str(c_txt), is_query=False)
                    self._cause_embs[ci] = ce
                c_idx.append(ci)
                c_vecs.append(ce)
            if c_idx:
                sc_cause_raw[c_idx] = np.maximum(0.0, np.stack(c_vecs, axis=0) @ q_emb)
        sc_cause = np.where(sc_cause_raw >= 0.45, sc_cause_raw, 0.0).astype(np.float32)

        strength = np.asarray(self._strengths, dtype=np.float32)
        boost = np.minimum(1.35, 0.75 + 0.20 * np.log1p(np.maximum(strength, 0.0)))
        sc_dir_eff = np.maximum(sc_dir, 0.75 * sc_cause) if isinstance(sc_dir, np.ndarray) else (0.75 * sc_cause)
        score = (sc_direct + 0.35 * sc_assoc + 0.45 * sc_dir_eff + 0.40 * sc_bridge) * boost
        if positive or negative:
            # композиция ищет остаток (аналогию d), а не сами термы запроса a/b/c
            qterms = {str(t).strip().lower() for t in (positive or []) + (negative or []) if t}
            qmask = np.asarray([it.text.strip().lower() in qterms for it in self._items], dtype=bool)
            score = np.where(qmask, -1.0, score)
        if namespace is not None:
            allowed = {str(namespace)} | ({"global"} if include_global else set())
            mask = np.asarray([(it.meta or {}).get("ns", "default") in allowed for it in self._items], dtype=bool)
            score = np.where(mask, score, -1.0)

        # Статистика по всей доступной популяции кандидатов (бар «из ряда вон» Hampel + честная видность)
        cand_scores = score[score >= 0.0]
        if cand_scores.size == 0:
            return []
        order = np.argsort(-score)[: int(top_k)]
        top_idx = int(order[0])
        s1_all = float(score[top_idx])
        if cand_scores.size >= 2:
            top2_vals = np.partition(cand_scores, -2)[-2:]
            s2_all = float(min(top2_vals[0], top2_vals[1]))
            top_vis = (s1_all - max(0.0, s2_all)) / s1_all if s1_all > 1e-9 else 0.0
        else:
            top_vis = min(1.0, max(0.0, s1_all / 0.35)) if s1_all > 1e-9 else 0.0

        if cand_scores.size >= 5:
            med_s = float(np.median(cand_scores))
            mad_s = max(float(np.median(np.abs(cand_scores - med_s))) * 1.4826, 0.015)
            z_pop = (s1_all - med_s) / mad_s
        else:
            z_pop = s1_all / 0.08

        is_composed = bool(positive or negative)
        if abstain_ood and not is_composed:
            if s1_all < float(abstain_min_score):
                return []
            # Калиброванный OOD-пол: косинус лучшего кандидата (по тексту или по связанному `cause`),
            # либо сильный направленный сигнал `M_dir` / точный лексический якорь (`sc_role`).
            # Не режет «ровные, но по делу» запросы (где 2–3 факта умеренно релевантны и нет острого пика z_pop!).
            top_emb = float(sc_emb[top_idx])
            top_cause = float(sc_cause_raw[top_idx])
            top_dir = float(sc_dir[top_idx]) if isinstance(sc_dir, np.ndarray) else 0.0
            top_rol = float(sc_role[top_idx])
            has_evidence = (
                top_emb >= float(abstain_min_emb)
                or top_cause >= 0.45
                or top_dir >= 0.14
                or top_rol >= 0.10
            )
            if not has_evidence:
                return []

        exp_n = max(0, int(expand_neighbors))
        out = []
        for rank, idx in enumerate(order.tolist()):
            s_val = float(score[idx])
            if s_val < float(min_score):
                continue
            it = self._items[idx]
            # Биологическая реконсолидация: укрепляем ТОЛЬКО уверенный top-1 (не раздуваем hits на промахах!)
            if (
                rank == 0
                and reconsolidate
                and not is_composed
                and s_val >= float(reconsolidate_min_score)
                and (top_vis >= 0.08 or cand_scores.size == 1)
                and (cand_scores.size < 5 or z_pop >= float(abstain_z))
            ):
                it.hits += 1
                self._strengths[idx] = min(5.0, float(self._strengths[idx]) + 0.35)
                za_r = self._assoc_wave(it.text, self._embs[idx])
                self._bond_write(self.M_assoc, self._assoc_tot, za_r, za_r, weight=0.25)
            row = {
                "id": it.item_id, "text": it.text, "role": it.role,
                "score": round(s_val, 4), "hits": it.hits,
                "strength": round(float(self._strengths[idx]), 3),
                "namespace": (it.meta or {}).get("ns", "default"),
                "meta": it.meta,
            }
            if rank == 0:
                row["z_score"] = round(float(z_pop), 2)
                row["visibility"] = round(float(top_vis), 4)
            if exp_n > 0 and (it.meta or {}).get("doc_id"):
                chain = self.get_neighbors(it.item_id, before=exp_n, after=exp_n)
                row["neighbors"] = chain
                row["context_text"] = "\n---\n".join(c["text"] for c in chain)
            out.append(row)
        return out

    def _attend_axis_weights(self, q_wave: np.ndarray, axis_en: dict[str, float]) -> np.ndarray:
        """Эмерджентные веса 4 осей внимания из 5-го уровня (`_att_theta` + волновой гейт `_att_gate @ q`)."""
        axes = self._att_axes
        gate_raw = np.real(self._att_gate.conj() @ q_wave) / float(self.n)
        en = np.asarray([1.0 if axis_en.get(ax, 0.0) > 1e-6 else 0.0 for ax in axes], dtype=np.float32)
        logits = self._att_theta.astype(np.float32) + 6.0 * gate_raw.astype(np.float32)
        w = np.exp(np.clip(logits - float(logits.max()), -8.0, 0.0)) * en
        s = float(w.sum())
        return (w / s).astype(np.float32) if s > 1e-9 else np.full(len(axes), 1.0 / len(axes), dtype=np.float32)

    def attend(
        self,
        query: str,
        *,
        mode: str = "auto",
        sharpness: float | None = None,
        namespace: str | None = None,
        top_k: int = 8,
        abstain_min_emb: float = 0.36,
    ) -> dict[str, Any]:
        """Кристалл-нативное взвешенное внимание без softmax + 5-й уровень обучения (`mode="auto"`).

        При `mode="auto"` сам смешивает 4 оси (`content`, `assoc`, `causal`, `causal2`) обучаемыми
        весами 5-го уровня (`_att_theta` + волновой контекстный гейт `_att_gate @ q_wave`), обучаемыми
        через `attend_feedback(...)` без backprop. Также поддерживает `"content"`, `"causal"`, `"causal2"`, `"both"`.
        """
        zero_w = np.zeros(self.n, dtype=np.complex64)
        empty = {"abstain": True, "visibility": 0.0, "weights": [], "items": [], "wave": zero_w,
                 "embedding": None, "axis_weights": {}, "meta_plasticity": round(float(self._meta_plasticity), 3)}
        if not self._items:
            return empty

        q_emb = self._embed_one(query, is_query=True)
        q_sem = self._semantic_wave(q_emb, zero_mean=True)
        q_role = self._lexical_wave(query, role_weight=0.55)
        q_wave = 0.55 * q_sem + 0.45 * q_role
        qn = float(np.linalg.norm(q_wave))
        if qn > 1e-9:
            q_wave = q_wave * (float(np.sqrt(self.n)) / qn)

        W = np.stack(self._waves, axis=0)
        E = np.stack(self._embs, axis=0)
        if namespace is not None:
            allowed = {str(namespace), "global"}
            ns_mask = np.asarray([(it.meta or {}).get("ns", "default") in allowed for it in self._items], dtype=bool)
        else:
            ns_mask = np.ones(len(self._items), dtype=bool)
        if not bool(ns_mask.any()):
            return empty

        sc_emb = np.maximum(0.0, E @ q_emb)
        sc_wav = np.maximum(0.0, np.real(W.conj() @ q_wave) / self.n)
        sc_content = (0.60 * sc_emb + 0.40 * sc_wav).astype(np.float32)
        sc_dir = np.zeros(len(self._items), dtype=np.float32)
        sc_dir2 = np.zeros(len(self._items), dtype=np.float32)
        sc_ass = np.zeros(len(self._items), dtype=np.float32)
        p_nd, p_na = self._null_powers()

        if mode in ("causal", "causal2", "both", "auto"):
            qd_dir = self.encode(query, role_weight=0.65, is_query=True, emb=q_emb, for_directed=True)
            W_dir = np.stack(
                [self.encode(it.text, role_weight=0.65, emb=self._embs[i], for_directed=True) for i, it in enumerate(self._items)],
                axis=0,
            )
            def _hampel_peak_gate(vec: np.ndarray, *, min_z: float = 2.8) -> np.ndarray:
                """Защита от OOD-шума (направленный сигнал должен выделяться над фоном или нулевым шумом)."""
                if vec.size < 4:
                    return vec
                mx_v = float(vec.max())
                med_v = float(np.median(vec))
                mad_v = max(float(np.median(np.abs(vec - med_v))) * 1.4826, 1e-4)
                z_v = (mx_v - med_v) / mad_v
                # Если в базе >= 25% однотипных целей, сама медиана/MAD завышаются (как 6 похожих алертов);
                # тогда смотрим на нижний квартиль как оценку шумового фона и на абсолютный косинус >= 0.14.
                q25 = float(np.percentile(vec, 25))
                if z_v >= float(min_z):
                    gain = min(1.0, (z_v - (float(min_z) - 0.3)) / 3.0)
                    return (gain * np.maximum(0.0, vec - med_v)).astype(np.float32)
                if mx_v >= 0.18 and (mx_v - q25) >= 0.14:
                    return np.maximum(0.0, vec - q25).astype(np.float32)
                return np.zeros_like(vec)

            yd1 = self._bond_read(self._dir_tot, qd_dir)
            yd1_p = float(np.vdot(yd1, yd1).real) / self.n
            sc_d1 = _hampel_peak_gate(np.maximum(0.0, np.real(W_dir.conj() @ yd1) / (self.n * float(np.sqrt(yd1_p))))) if yd1_p > 1e-12 else np.zeros(len(self._items), dtype=np.float32)
            yd2 = self._bond_read(self._dir_tot, q_wave)
            yd2_p = float(np.vdot(yd2, yd2).real) / self.n
            sc_d2 = _hampel_peak_gate(np.maximum(0.0, np.real(W.conj() @ yd2) / (self.n * float(np.sqrt(yd2_p))))) if yd2_p > 1e-12 else np.zeros(len(self._items), dtype=np.float32)
            sc_dir = np.maximum(sc_d1, sc_d2).astype(np.float32)
            if mode in ("causal2", "auto"):
                sc_d2_list = []
                for y_src, y_p, W_tgt in ((yd1, yd1_p, W_dir), (yd2, yd2_p, W)):
                    if y_p > 1e-12:
                        y_h1 = y_src * (float(np.sqrt(self.n)) / max(float(np.linalg.norm(y_src)), 1e-9))
                        y_h2 = self._bond_read(self._dir_tot, y_h1)
                        yh2_p = float(np.vdot(y_h2, y_h2).real) / self.n
                        if yh2_p > 1e-12:
                            sc_d2_list.append(
                                _hampel_peak_gate(
                                    np.maximum(0.0, np.real(W_tgt.conj() @ y_h2) / (self.n * float(np.sqrt(yh2_p)))),
                                    min_z=2.2,
                                )
                            )
                if sc_d2_list:
                    sc_dir2 = np.maximum.reduce(sc_d2_list).astype(np.float32)

        if mode in ("content", "both", "auto"):
            qa = self._assoc_wave(query, q_emb)
            ya = self._bond_read(self._assoc_tot, qa)
            ya_p = float(np.vdot(ya, ya).real) / self.n
            ga = _stein(p_na, ya_p)
            if ga > 0.0 and ya_p > 1e-12:
                sc_ass = (ga * np.maximum(0.0, np.real(W.conj() @ ya) / (self.n * float(np.sqrt(ya_p))))).astype(np.float32)

        p_use = float(self._att_sharp if sharpness is None else sharpness)
        if mode == "auto":
            def _norm_axis(v: np.ndarray, *, min_peak: float = 0.05) -> np.ndarray:
                if not bool(ns_mask.any()):
                    return np.zeros_like(v)
                sub = v[ns_mask]
                mx = float(sub.max())
                if mx <= float(min_peak):
                    return np.zeros_like(v)
                med = float(np.median(sub)) if sub.size >= 4 else 0.0
                # Масштабируем ось по её реальному пику (если пик сильный — 1.0, если слабый фоновый шум — гасим),
                # чтобы слабая фоновая ось не забивала сильную.
                strength = min(1.0, mx / max(float(min_peak) * 3.0, 1e-6))
                return (strength * np.maximum(0.0, v - med) / max(mx - med, 1e-6)).astype(np.float32)
            ax_sc = {
                "content": _norm_axis(sc_content, min_peak=0.20),
                "assoc": _norm_axis(sc_ass, min_peak=0.05),
                "causal": _norm_axis(sc_dir, min_peak=0.10),
                "causal2": _norm_axis(sc_dir2, min_peak=0.10),
            }
            ax_en = {ax: float(sc[ns_mask].max()) if bool(ns_mask.any()) else 0.0 for ax, sc in ax_sc.items()}
            w_ax = self._attend_axis_weights(q_wave, ax_en)
            raw = (w_ax[0] * ax_sc["content"] + w_ax[1] * ax_sc["assoc"] + w_ax[2] * ax_sc["causal"] + w_ax[3] * ax_sc["causal2"]).astype(np.float32)
            ax_w_dict = {ax: round(float(w_ax[i]), 4) for i, ax in enumerate(self._att_axes)}
            self._att_last = {
                "q_wave": q_wave.copy(), "valid_idx": np.flatnonzero(ns_mask),
                "ax_sc": {ax: sc.copy() for ax, sc in ax_sc.items()},
                "ax_en": dict(ax_en), "w_ax": w_ax.copy(),
            }
        elif mode == "causal":
            raw, ax_w_dict = sc_dir, {"causal": 1.0}
        elif mode == "causal2":
            raw, ax_w_dict = sc_dir2, {"causal2": 1.0}
        elif mode == "content":
            raw, ax_w_dict = (0.50 * sc_emb + 0.30 * sc_wav + 0.20 * sc_ass).astype(np.float32), {"content": 1.0}
        else:
            raw = (0.40 * sc_emb + 0.25 * sc_wav + 0.25 * sc_dir + 0.10 * sc_ass).astype(np.float32)
            ax_w_dict = {"content": 0.65, "causal": 0.25, "assoc": 0.10}

        raw = np.where(ns_mask, raw, -1.0)
        valid_idx = np.flatnonzero(ns_mask)
        cand = raw[valid_idx]
        best_loc = int(np.argmax(cand))
        best_i = int(valid_idx[best_loc])
        s1 = float(cand[best_loc])
        s2 = float(np.partition(cand, -2)[-2]) if cand.size >= 2 else 0.0
        vis = (s1 - max(0.0, s2)) / s1 if s1 > 1e-9 else 0.0

        has_ev = (
            (mode == "causal" and float(sc_dir[best_i]) >= 0.12)
            or (mode == "causal2" and float(sc_dir2[best_i]) >= 0.08)
            or (mode not in ("causal", "causal2") and (
                float(sc_emb[best_i]) >= float(abstain_min_emb)
                or float(sc_dir[best_i]) >= 0.14
                or float(sc_dir2[best_i]) >= 0.10
            ))
        )
        if not has_ev or s1 <= 0.05:
            empty["axis_weights"] = ax_w_dict
            return empty

        # Фоновый бар + степенное заострение (без softmax/exp!)
        if cand.size >= 4:
            med = float(np.median(cand))
            mad = float(np.median(np.abs(cand - med))) * 1.4826
            bar = max(med + 0.5 * mad, 0.05)
        else:
            bar = 0.05
        excess = np.maximum(0.0, cand - bar)
        if float(excess.max()) <= 1e-9:
            excess = np.maximum(0.0, cand - max(0.0, s2 * 0.5))
        w_raw = np.power(excess, max(1.0, p_use))
        w_sum = float(w_raw.sum())
        if w_sum <= 1e-12:
            empty["axis_weights"] = ax_w_dict
            return empty
        w_norm = w_raw / w_sum

        mix_wave = (w_norm.astype(np.complex64)[:, None] * W[valid_idx]).sum(axis=0)
        mwn = float(np.linalg.norm(mix_wave))
        if mwn > 1e-9:
            mix_wave = mix_wave * (float(np.sqrt(self.n)) / mwn)
        mix_emb = (w_norm.astype(np.float32)[:, None] * E[valid_idx]).sum(axis=0)
        men = float(np.linalg.norm(mix_emb))
        if men > 1e-9:
            mix_emb = mix_emb / men

        order = np.argsort(-w_norm)[:max(1, int(top_k))]
        items_out, weights_out = [], []
        for loc in order.tolist():
            wv = float(w_norm[loc])
            if wv < 1e-4:
                continue
            ii = int(valid_idx[loc])
            it = self._items[ii]
            weights_out.append((it.item_id, round(wv, 4)))
            items_out.append({"id": it.item_id, "text": it.text, "weight": round(wv, 4), "raw_score": round(float(cand[loc]), 4)})
        return {
            "abstain": False, "visibility": round(float(vis), 4),
            "weights": weights_out, "items": items_out,
            "wave": mix_wave, "embedding": mix_emb,
            "axis_weights": ax_w_dict, "meta_plasticity": round(float(self._meta_plasticity), 3),
        }

    def attend_feedback(
        self,
        reward: float = 0.0,
        *,
        target_id: int | None = None,
        lr: float = 0.35,
        gate_lr: float = 0.25,
    ) -> dict[str, Any]:
        """5-й уровень обучения (без backprop): 3-факторная RPE-пластичность осей `attend()` + мета-пластичность."""
        last = self._att_last
        if last is None:
            return {"updated": False, "rpe": 0.0, "axis_weights": {}, "meta_plasticity": round(float(self._meta_plasticity), 3)}
        axes = self._att_axes
        q_wave, valid_idx, ax_sc, w_ax = last["q_wave"], last["valid_idx"], last["ax_sc"], last["w_ax"]
        axis_credit = np.zeros(len(axes), dtype=np.float32)
        if target_id is not None:
            t_idx = next((i for i, it in enumerate(self._items) if it.item_id == int(target_id)), None)
            if t_idx is not None:
                for i, ax in enumerate(axes):
                    sc_v = ax_sc[ax]
                    if float(last["ax_en"].get(ax, 0.0)) <= 1e-6:
                        axis_credit[i] = 0.0
                        continue
                    med_a = float(np.median(sc_v[valid_idx])) if valid_idx.size >= 3 else 0.0
                    val_t = max(0.0, float(sc_v[t_idx]) - med_a)
                    mx_a = max(float(sc_v[valid_idx].max()) - med_a, 1e-6) if valid_idx.size > 0 else 1.0
                    # Засчитываем заслугу только если ось реально поставила цель в лидеры (не вознаграждаем шумовые оси).
                    is_top = 1.0 if float(sc_v[t_idx]) >= float(sc_v[valid_idx].max()) - 1e-5 else 0.15
                    axis_credit[i] = is_top * (val_t / mx_a) if val_t > 0.15 else 0.0
                best_hit = float(axis_credit.max()) if float(axis_credit.max()) > 1e-6 else 1.0
                r_eff = float(np.clip(2.0 * (float(np.dot(w_ax, axis_credit)) / best_hit) - 1.0, -1.0, 1.0)) if reward == 0.0 else float(reward)
            else:
                r_eff = float(reward)
        else:
            r_eff = float(reward)

        if float(axis_credit.max()) <= 1e-5 and reward == 0.0:
            return {
                "updated": False, "rpe": 0.0, "sharpness": round(self._att_sharp, 3),
                "meta_plasticity": round(float(self._meta_plasticity), 3),
                "axis_weights": {ax: round(float(w_ax[i]), 4) for i, ax in enumerate(axes)},
                "updates": self._att_updates,
            }

        rpe = float(r_eff - self._att_r_base)
        self._att_r_base = 0.85 * self._att_r_base + 0.15 * r_eff
        self._meta_plasticity = float(np.clip(0.80 * self._meta_plasticity + 0.20 * (1.0 + min(1.5, abs(rpe))), 0.5, 2.5))
        eff_lr = float(lr) * self._meta_plasticity
        q_u = q_wave * (float(np.sqrt(self.n)) / max(float(np.linalg.norm(q_wave)), 1e-9))

        if float(axis_credit.max()) > 1e-5:
            # Сравниваем только среди реально активных осей (чтобы не душить `content` в задаче, где `content` молчал).
            active_mask = np.asarray([1.0 if float(last["ax_en"].get(ax, 0.0)) > 1e-6 else 0.0 for ax in axes], dtype=np.float32)
            target_p = (axis_credit / max(float(axis_credit.sum()), 1e-6)).astype(np.float32)
            delta = (target_p - w_ax) * active_mask
            # Мягкий возврат `_att_theta` к центру (L2-регуляризация), чтобы одна ось не уходила в 0.99.
            self._att_theta = np.clip(0.96 * self._att_theta + eff_lr * delta, -2.5, 2.5).astype(np.float32)
            for i in range(len(axes)):
                d_i = float(delta[i])
                if abs(d_i) > 1e-4:
                    self._att_gate[i] = (0.992 * self._att_gate[i] + (float(gate_lr) * self._meta_plasticity * d_i) * q_u).astype(np.complex64)
        else:
            active_mask = np.asarray([1.0 if float(last["ax_en"].get(ax, 0.0)) > 1e-6 else 0.0 for ax in axes], dtype=np.float32)
            n_act = max(1.0, float(active_mask.sum()))
            mean_act = float((w_ax * active_mask).sum()) / n_act
            centered = (w_ax - mean_act) * active_mask
            self._att_theta = np.clip(self._att_theta + eff_lr * rpe * centered, -4.0, 4.0).astype(np.float32)
            for i in range(len(axes)):
                self._att_gate[i] = (0.995 * self._att_gate[i] + (float(gate_lr) * rpe * float(centered[i])) * q_u).astype(np.complex64)

        # Гомеостаз остроты к базовой 3.0 + шаг от RPE (исключает монотонный дрейф к клипу 5.0)
        self._att_sharp = float(np.clip(3.0 + 0.96 * (self._att_sharp - 3.0) + 0.08 * rpe, 1.5, 5.0))
        self._att_updates += 1
        cur_w = self._attend_axis_weights(q_wave, last["ax_en"])
        return {
            "updated": True, "rpe": round(rpe, 4), "sharpness": round(self._att_sharp, 3),
            "meta_plasticity": round(self._meta_plasticity, 3),
            "axis_weights": {ax: round(float(cur_w[i]), 4) for i, ax in enumerate(axes)},
            "updates": self._att_updates,
        }

    def attend_stats(self) -> dict[str, Any]:
        """Состояние 5-го уровня обучения (веса осей `attend`, острота и мета-пластичность)."""
        th = self._att_theta
        w = np.exp(th - float(th.max()))
        w = w / max(float(w.sum()), 1e-9)
        return {
            "global_axis_weights": {ax: round(float(w[i]), 4) for i, ax in enumerate(self._att_axes)},
            "sharpness": round(float(self._att_sharp), 3),
            "meta_plasticity": round(float(self._meta_plasticity), 3),
            "reward_baseline": round(float(self._att_r_base), 4),
            "updates": int(self._att_updates),
            "gate_norm": round(float(np.linalg.norm(self._att_gate)) / float(np.sqrt(self.n)), 4),
        }


    def familiarity(self, text: str) -> dict[str, Any]:
        """Прямое O(1)-чтение силы следа из всех 5 уровней голограммы `M_assoc` (работает даже без каталога `_items`).

        Возвращает суммарный резонанс (`total`), вклад каждого из 5 сосудов Benna–Fusi (`by_level`),
        а также калиброванный `z_score` над фоном нуль-зондов и флаг `deja_vu` (`z_score >= 3.5`).
        """
        emb = self._embed_one(text, is_query=True)
        z = self._assoc_wave(text, emb)
        by_level: list[float] = []
        for lv in range(LADDER):
            y = self._bond_read(self.M_assoc[lv], z)
            val = float(np.real(np.vdot(z, y))) / float(self.n)
            by_level.append(round(val, 4))
        y_tot = self._bond_read(self._assoc_tot, z)
        tot = float(np.real(np.vdot(z, y_tot))) / float(self.n)
        mu_bg, sd_bg = self._assoc_background()
        z_sc = (tot - mu_bg) / sd_bg if self._null_probes else 0.0
        return {
            "total": round(tot, 4),
            "background": round(mu_bg, 4),
            "z_score": round(float(z_sc), 2),
            "deja_vu": bool(z_sc >= 3.5 and self._sleep_cycles > 0),
            "by_level": by_level,
            "weighted_by_level": [round(float(self._C[i]) * by_level[i], 4) for i in range(LADDER)],
        }

    def sleep(self, hours: float = 8.0, prune_threshold: float = 0.25) -> dict[str, Any]:
        """Ночная консолидация по 5-ступенчатой лестнице Benna–Fusi: шум стекает, важное/повторённое закрепляется.

        Для каталога `_items` действует 3-уровневая политика выживания:
          - явная болтовня (`salience <= 0.65`, `hits == 1`): затухает по быстрому сосуду `keep_fast` (~0.10) и уходит за 1 сон;
          - обычная содержательная запись (`salience >= 0.85`, `hits == 1`): проходит через промежуточный эпизодический
            буфер (`retention ~ 0.58`), переживая 2–3 сна; если за это время её вспомнили (`recall`) или повторили — закрепляется;
          - важное (`salience >= 1.3`) или повторённое/востребованное (`hits >= 2`): защищено от прореживания.
        """
        dt = max(1.0, float(hours) * 3600.0)
        C = 2.0 ** np.arange(LADDER, dtype=np.float64)
        g = (4.0 ** -np.arange(LADDER, dtype=np.float64)) / TAU_PTP_S
        M = np.diag(-(g + np.concatenate([[0.0], g[:-1]])) / C)
        M += np.diag(g[:-1] / C[1:], -1) + np.diag(g[:-1] / C[:-1], 1)
        phi = expm(M * dt).astype(np.float32)

        for stack in (self.M_dir, self.M_assoc):
            re = np.tensordot(phi, stack.real, axes=([1], [0]))
            im = np.tensordot(phi, stack.imag, axes=([1], [0]))
            stack[:] = re + 1j * im
        self._dir_tot = np.tensordot(self._C, self.M_dir, axes=([0], [0])).astype(np.complex64)
        self._assoc_tot = np.tensordot(self._C, self.M_assoc, axes=([0], [0])).astype(np.complex64)
        self._bg_cache = None
        self._power_cache = None

        keep_fast = float(np.clip(phi[0, 0] + phi[1, 0], 0.05, 0.55))
        # Эпизодический буфер (аналог гиппокампа): для обычных содержательных фраз (`sal >= 0.85`)
        # спад мягкий (~0.58 за 8ч), чтобы однократный факт без слова «запомни» пережил 2–3 сна.
        buffer_base = float(np.clip(0.58 * (8.0 / max(1.0, float(hours))) ** 0.25, 0.35, 0.72))
        kept_items, kept_waves, kept_roles, kept_embs, kept_cembs, kept_str = [], [], [], [], [], []
        pruned = 0
        cembs_pad = self._cause_embs if len(self._cause_embs) == len(self._items) else [None] * len(self._items)
        for it, zw, zr, emb, cemb, st in zip(self._items, self._waves, self._role_waves, self._embs, cembs_pad, self._strengths):
            if it.salience <= 0.65 and it.hits <= 1:
                base_ret = keep_fast
            elif it.salience >= 0.85:
                base_ret = max(keep_fast, buffer_base)
            else:
                # Плавный переход в полосе salience ∈ (0.65, 0.85)
                t_blend = (it.salience - 0.65) / 0.20
                base_ret = keep_fast + t_blend * max(0.0, buffer_base - keep_fast)
            retention = min(0.95, base_ret + 0.25 * np.log1p(it.hits - 1) + 0.35 * max(0.0, it.salience - 1.0))
            new_st = float(st) * retention
            if new_st < float(prune_threshold) and it.hits <= 1 and it.salience < 1.3:
                pruned += 1
                continue
            kept_items.append(it)
            kept_waves.append(zw)
            kept_roles.append(zr)
            kept_embs.append(emb)
            kept_cembs.append(cemb)
            kept_str.append(new_st)
        if len(kept_items) > self.max_items:
            idx_top = np.argsort(-np.asarray(kept_str))[: self.max_items]
            pruned += len(kept_items) - len(idx_top)
            kept_items = [kept_items[i] for i in idx_top]
            kept_waves = [kept_waves[i] for i in idx_top]
            kept_roles = [kept_roles[i] for i in idx_top]
            kept_embs = [kept_embs[i] for i in idx_top]
            kept_cembs = [kept_cembs[i] for i in idx_top]
            kept_str = [kept_str[i] for i in idx_top]
        self._items, self._waves, self._role_waves, self._embs, self._cause_embs, self._strengths = (
            kept_items, kept_waves, kept_roles, kept_embs, kept_cembs, kept_str
        )
        self._rebuild_df()
        self._sleep_cycles += 1
        self._pressure = 0.0
        return {
            "sleep_cycle": self._sleep_cycles, "hours": float(hours),
            "kept": len(self._items), "pruned": pruned,
            "crystal_bytes": int(self.M_dir.nbytes + self.M_assoc.nbytes),
        }

    def stats(self) -> dict[str, Any]:
        edim = getattr(self.embedder, "dim", None)
        if edim is None and self._embs:
            edim = int(self._embs[0].shape[-1])
        return {
            "size": self.size, "n_units": self.n, "k_bonds": self.k,
            "items": len(self._items), "max_items": self.max_items,
            "auto_grow": self.auto_grow,
            "embed_model": getattr(self.embedder, "model", "") or "pending",
            "embed_dim": int(edim or 0),
            "sleep_cycles": self._sleep_cycles, "pressure": round(self._pressure, 2),
            "has_rules": self.M_rule is not None,
            "memory_kb": round((self.M_dir.nbytes + self.M_assoc.nbytes + (self.M_rule.nbytes if self.M_rule is not None else 0)) / 1024.0, 1),
        }

    def save(self, path: str | Path) -> int:
        """Сохраняет всю память в компактный ZIP-файл `.wmem` (float16 комплексные связи + эмбеддинги)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        edim = getattr(self.embedder, "dim", None)
        if edim is None and self._embs:
            edim = int(self._embs[0].shape[-1])
        edim_i = int(edim or 0)
        meta = {
            "size": self.size, "n": self.n, "k": self.k, "seed": self.seed,
            "max_items": self.max_items, "auto_grow": self.auto_grow,
            "semantic_weight": self.semantic_weight, "rff_sigma": self.rff_sigma,
            "embed_model": getattr(self.embedder, "model", "") or "custom",
            "embed_dim": edim_i,
            "next_id": self._next_id, "sleep_cycles": self._sleep_cycles, "pressure": self._pressure,
            "att_meta": {
                "theta": [round(float(v), 6) for v in self._att_theta.tolist()],
                "sharp": round(float(self._att_sharp), 4),
                "r_base": round(float(self._att_r_base), 6),
                "meta_plasticity": round(float(self._meta_plasticity), 4),
                "updates": int(self._att_updates),
            },
            "items": [
                {"id": it.item_id, "text": it.text, "role": it.role, "salience": it.salience,
                 "hits": it.hits, "meta": it.meta, "strength": st}
                for it, st in zip(self._items, self._strengths)
            ],
        }
        tmp = target.with_suffix(target.suffix + ".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.writestr("meta.json", json.dumps(meta, ensure_ascii=False).encode("utf-8"))
            for name, arr in (("M_dir_re", self.M_dir.real), ("M_dir_im", self.M_dir.imag),
                              ("M_assoc_re", self.M_assoc.real), ("M_assoc_im", self.M_assoc.imag),
                              ("att_gate_re", self._att_gate.real), ("att_gate_im", self._att_gate.imag)):
                buf = io.BytesIO()
                np.save(buf, arr.astype(np.float16), allow_pickle=False)
                zf.writestr(f"{name}.npy", buf.getvalue())
            if self.M_rule is not None:
                for name, arr in (("M_rule_re", self.M_rule.real), ("M_rule_im", self.M_rule.imag)):
                    buf = io.BytesIO()
                    np.save(buf, arr.astype(np.float16), allow_pickle=False)
                    zf.writestr(f"{name}.npy", buf.getvalue())
            emb_arr = np.stack(self._embs, axis=0).astype(np.float16) if self._embs else np.zeros((0, edim_i), dtype=np.float16)
            buf = io.BytesIO()
            np.save(buf, emb_arr, allow_pickle=False)
            zf.writestr("item_embs.npy", buf.getvalue())
        tmp.replace(target)
        return int(target.stat().st_size)

    @staticmethod
    def peek_meta(path: str | Path) -> dict[str, Any]:
        """Быстро читает только `meta.json` из `.wmem` (размерность и модель эмбеддера без загрузки матриц)."""
        try:
            with zipfile.ZipFile(Path(path), "r") as zf:
                return json.loads(zf.read("meta.json").decode("utf-8"))
        except Exception:
            return {}

    @classmethod
    def load(cls, path: str | Path, embedder: Any = None) -> "HolographicMemory":
        """Загружает `.wmem` файл и восстанавливает память и эпизоды с привязкой к `embedder`.

        Если файл сохранён другим эмбеддером (напр. 768d nomic vs встроенный 384d MiniLM),
        мягко и автоматически переиндексирует все живые эпизоды под активный `embedder` без падения.
        При `lazy=True` с ещё неизвестной моделью (`model=""`, `dim=None`) восстанавливает матрицы лениво
        и при первом запросе автоматически проверит совпадение размерности/модели (`_ensure_embedder_aligned`).
        """
        emb_obj = coerce_embedder(embedder)
        with zipfile.ZipFile(Path(path), "r") as zf:
            meta = json.loads(zf.read("meta.json").decode("utf-8"))
            inst = cls(
                embedder=emb_obj,
                n_units=meta["n"], k_bonds=meta["k"], seed=meta["seed"],
                max_items=meta["max_items"], size=meta.get("size", "medium"),
                auto_grow=bool(meta.get("auto_grow", False)),
                semantic_weight=float(meta.get("semantic_weight", 0.72)),
                rff_sigma=float(meta.get("rff_sigma", 1.0)),
            )
            inst._next_id = int(meta["next_id"])
            inst._sleep_cycles = int(meta["sleep_cycles"])
            inst._pressure = float(meta["pressure"])
            if "att_meta" in meta and isinstance(meta["att_meta"], dict):
                am = meta["att_meta"]
                if "theta" in am and len(am["theta"]) == len(inst._att_axes):
                    inst._att_theta = np.asarray(am["theta"], dtype=np.float32)
                inst._att_sharp = float(am.get("sharp", 3.0))
                inst._att_r_base = float(am.get("r_base", 0.0))
                inst._meta_plasticity = float(am.get("meta_plasticity", 1.0))
                inst._att_updates = int(am.get("updates", 0))
            ld = lambda k: np.load(io.BytesIO(zf.read(f"{k}.npy")), allow_pickle=False).astype(np.float32)  # noqa: E731
            if "att_gate_re.npy" in zf.namelist() and "att_gate_im.npy" in zf.namelist():
                ag = ld("att_gate_re") + 1j * ld("att_gate_im")
                if ag.shape == inst._att_gate.shape:
                    inst._att_gate[:] = ag.astype(np.complex64)
            cur_dim = getattr(emb_obj, "dim", None)
            cur_model = str(getattr(emb_obj, "model", "") or "")
            saved_dim = int(meta.get("embed_dim", -1))
            saved_model = str(meta.get("embed_model", "") or "")
            has_embs = "item_embs.npy" in zf.namelist()
            # Ленивое восстановление безопасно только если модель ещё не определена (`cur_model == ""`)
            # либо точно совпадает с сохранённой в `.wmem` (у `LocalEmbedder(lazy=True)` модель уже известна!).
            model_compatible = (not cur_model) or (not saved_model) or (saved_model == cur_model)
            lazy_restore = has_embs and (cur_dim is None) and model_compatible
            same_emb = (
                has_embs
                and cur_dim is not None
                and saved_dim == int(cur_dim)
                and (saved_model == (cur_model or "custom"))
            )
            if same_emb or lazy_restore:
                inst.M_dir[:] = ld("M_dir_re") + 1j * ld("M_dir_im")
                inst.M_assoc[:] = ld("M_assoc_re") + 1j * ld("M_assoc_im")
                if "M_rule_re.npy" in zf.namelist() and "M_rule_im.npy" in zf.namelist():
                    mr = (ld("M_rule_re") + 1j * ld("M_rule_im")).astype(np.complex64)
                    if mr.shape == (inst.n, inst.k):
                        inst.M_rule = mr
                inst._dir_tot = np.tensordot(inst._C, inst.M_dir, axes=([0], [0])).astype(np.complex64)
                inst._assoc_tot = np.tensordot(inst._C, inst.M_assoc, axes=([0], [0])).astype(np.complex64)
                saved_embs = ld("item_embs")
                n_it = len(meta["items"])
                if saved_dim > 0:
                    inst._embed_dim = saved_dim
                if saved_model:
                    inst._embed_model = saved_model
                if n_it > 0:
                    norms = np.maximum(np.linalg.norm(saved_embs, axis=1, keepdims=True), 1e-9)
                    E_n = (saved_embs / norms).astype(np.float32)
                    inst._embed_dim = int(E_n.shape[1])
                    inst._build_rff(int(E_n.shape[1]))
                    # Batched zero-mean RFF (matches encode() and eliminates DC floor)
                    sem_raw = np.exp(1j * (E_n @ inst._rff_R + inst._rff_b[None, :])).astype(np.complex64)
                    sem_zm = sem_raw - inst._rff_dc[None, :]
                    sem_norms = np.maximum(np.linalg.norm(sem_zm, axis=1, keepdims=True), 1e-9)
                    sem_batch = (sem_zm * (np.sqrt(float(inst.n)) / sem_norms)).astype(np.complex64)
                    sw = inst.semantic_weight * (1.0 - 0.35 * 0.55)
                    lw = 1.0 - sw
                    for idx_r, row in enumerate(meta["items"]):
                        it = MemoryItem(
                            item_id=int(row["id"]), text=row["text"], role=row["role"],
                            salience=float(row["salience"]), hits=int(row["hits"]), meta=row.get("meta"),
                        )
                        z_lex_r = inst._lexical_wave(it.text, role_weight=0.75)
                        z_lex_s = inst._lexical_wave(it.text, role_weight=0.55)
                        z_mix = (sw * sem_batch[idx_r] + lw * z_lex_s).astype(np.complex64)
                        z_mix = (z_mix / np.maximum(np.abs(z_mix), 1e-12)).astype(np.complex64)
                        inst._items.append(it)
                        inst._embs.append(E_n[idx_r])
                        inst._cause_embs.append(None)
                        inst._waves.append(z_mix)
                        inst._role_waves.append(z_lex_r)
                        inst._strengths.append(float(row["strength"]))
                inst._rebuild_df()
            else:
                # Другой эмбеддер (напр. 768d nomic -> встроенный 384d MiniLM) или старый v0.1.x файл:
                # 1) сохраняем однократную резервную копию исходного .wmem, чтобы не потерять старую голограмму;
                # 2) мягко переиндексируем все живые записи батчем под активный эмбеддер.
                src_p = Path(path)
                if saved_dim > 0 and meta.get("items"):
                    bak_p = src_p.with_name(f"{src_p.stem}.bak-{saved_dim}d{src_p.suffix}")
                    if not bak_p.exists():
                        try:
                            bak_p.write_bytes(src_p.read_bytes())
                        except Exception:
                            pass
                inst._reindexed_from = f"{saved_model or 'unknown'} ({saved_dim}d)"
                rows = meta["items"]
                if rows:
                    for row in rows:
                        it = MemoryItem(
                            item_id=int(row["id"]), text=row["text"], role=row["role"],
                            salience=float(row["salience"]), hits=int(row["hits"]), meta=row.get("meta"),
                        )
                        inst._items.append(it)
                        inst._strengths.append(float(row["strength"]))
                    inst.reindex()
                else:
                    ed = getattr(emb_obj, "dim", None)
                    inst._embed_dim = int(ed) if (ed is not None and int(ed) > 0) else None
                    inst._embed_model = cur_model
        return inst
