# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0 (the "License").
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

TWO_PI = 2.0 * np.pi
LADDER = 5
TAU_PTP_S = 60.0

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

_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9_]+")
_STOP_WORDS = frozenset({
    "и", "в", "во", "на", "с", "со", "к", "по", "о", "об", "от", "до", "из", "у", "за", "не", "ни", "но", "а", "же",
    "ли", "бы", "то", "это", "как", "что", "кто", "где", "когда", "чем", "для", "при", "про", "без", "над", "под",
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for", "with", "and", "or",
    "but", "not", "this", "that", "it", "as", "by", "from", "what", "who", "why", "how",
})


def tokenize(text: str) -> list[str]:
    """Лёгкая двуязычная токенизация без внешних библиотек (сохраняет числа и ID вроде `сигнал_7`)."""
    raw = [m.group(0).lower().replace("ё", "е") for m in _TOKEN_RE.finditer(text or "")]
    return [tok for tok in raw if len(tok) > 1 and tok not in _STOP_WORDS]


def _stem(tok: str) -> str:
    if any(ch.isdigit() for ch in tok):
        return tok
    if len(tok) >= 4:
        for suf in ("ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "ость", "ение", "ать", "ять", "ить",
                    "ing", "ed", "es", "ly", "tion"):
            if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                return tok[: -len(suf)]
        if tok[-1] in "аяеиоуыьэюs" and len(tok) >= 4:
            return tok[:-1]
    return tok


@dataclass
class MemoryItem:
    item_id: int
    text: str
    role: str
    salience: float
    hits: int = 1
    meta: dict[str, Any] | None = None


class HolographicMemory:
    """Волновая ассоциативная память O(1) на 10D решётке (NumPy + SciPy, 0 GPU / 0 векторных БД)."""

    def __init__(
        self,
        n_units: int | None = None,
        k_bonds: int | None = None,
        seed: int = 42,
        max_items: int | None = None,
        size: str = "medium",
        auto_grow: bool = False,
    ):
        prof = MEMORY_PROFILES.get(str(size).lower(), MEMORY_PROFILES["medium"])
        self.size = str(size).lower() if str(size).lower() in MEMORY_PROFILES else "medium"
        self.n = int(prof[0] if n_units is None else n_units)
        self.k = int(prof[1] if k_bonds is None else k_bonds)
        self.max_items = int(prof[2] if max_items is None else max_items)
        self.auto_grow = bool(auto_grow)
        self.seed = int(seed)
        self.lat: CrystalLattice = build_lattice(self.n, self.k)

        self.M_dir = np.zeros((LADDER, self.n, self.k), dtype=np.complex64)
        self.M_assoc = np.zeros((LADDER, self.n, self.k), dtype=np.complex64)
        self._C = (2.0 ** np.arange(LADDER, dtype=np.float32))
        self._dir_tot = np.zeros((self.n, self.k), dtype=np.complex64)
        self._assoc_tot = np.zeros((self.n, self.k), dtype=np.complex64)

        rng = np.random.default_rng((self.seed * 2654435761 ^ 0x51A7F3) & 0xFFFFFFFF)
        self._role_phi = np.exp(1j * TWO_PI * rng.random(self.n)).astype(np.complex64)
        self._role_cache: dict[int, np.ndarray] = {}
        self._tok_cache: dict[str, np.ndarray] = {}

        self._items: list[MemoryItem] = []
        self._waves: list[np.ndarray] = []
        self._strengths: list[float] = []
        self._next_id = 1
        self._sleep_cycles = 0
        self._pressure = 0.0

    def _token_wave(self, token: str) -> np.ndarray:
        s = _stem(token.lower())
        hit = self._tok_cache.get(s)
        if hit is not None:
            return hit
        h = hashlib.blake2b(f"{self.seed}:{s}".encode("utf-8"), digest_size=8).digest()
        rng = np.random.default_rng(int.from_bytes(h, "little"))
        z = np.exp(1j * TWO_PI * rng.random(self.n)).astype(np.complex64)
        self._tok_cache[s] = z
        return z

    def _role_bind(self, wave: np.ndarray, pos: int) -> np.ndarray:
        p = int(pos) + 1
        phi_p = self._role_cache.get(p)
        if phi_p is None:
            phi_p = (self._role_phi ** p).astype(np.complex64)
            self._role_cache[p] = phi_p
        return wave * phi_p

    def encode(self, text: str, role_weight: float = 0.55) -> np.ndarray:
        """Кодирует текст в единичную 10D волну: семантическая суперпозиция + ролевой binding `Φ^pos`."""
        toks = tokenize(text)
        if not toks:
            h = hashlib.blake2b(f"{self.seed}:raw:{text}".encode("utf-8"), digest_size=8).digest()
            rng = np.random.default_rng(int.from_bytes(h, "little"))
            return np.exp(1j * TWO_PI * rng.random(self.n)).astype(np.complex64)
        sem = np.zeros(self.n, dtype=np.complex64)
        role = np.zeros(self.n, dtype=np.complex64)
        for pos, tok in enumerate(toks):
            zt = self._token_wave(tok)
            sem += zt
            role += self._role_bind(zt, pos)
        sem /= max(float(np.linalg.norm(sem)), 1e-12)
        role /= max(float(np.linalg.norm(role)), 1e-12)
        rw = float(np.clip(role_weight, 0.0, 1.0))
        sw = float(np.sqrt(max(0.0, 1.0 - rw * rw)))
        comb = sw * sem + rw * role
        return (comb / np.maximum(np.abs(comb), 1e-12)).astype(np.complex64)

    def _bond_write(self, stack: np.ndarray, tot: np.ndarray, src: np.ndarray, dst: np.ndarray, weight: float = 1.0) -> None:
        u = self.lat.hop(src)
        delta = (np.conj(u[self.lat.nbr]) * (dst * float(weight))[:, None]).astype(np.complex64)
        stack[0] += delta
        tot += delta

    def _bond_read(self, tot: np.ndarray, cue: np.ndarray) -> np.ndarray:
        u = self.lat.hop(cue)
        return (tot * u[self.lat.nbr]).sum(axis=1) / float(self.k)

    def remember_pair(self, cause: str, effect: str, weight: float = 1.0) -> None:
        """Записывает направленную связь `cause → effect` в 10D кристалл `M_dir` (`A → B ≠ B → A`!)."""
        za = self.encode(cause, role_weight=0.65)
        zb = self.encode(effect, role_weight=0.65)
        self._bond_write(self.M_dir, self._dir_tot, za, zb, weight=weight)
        self._pressure += float(weight)

    def predict_next(self, cause: str, candidates: list[str], top_k: int = 3) -> list[tuple[str, float]]:
        """Направленный запрос `cause → ?` через 10D кристалл `M_dir` (обратный `effect → cause` даёт ~0!)."""
        if not candidates:
            return []
        za = self.encode(cause, role_weight=0.65)
        y = self._bond_read(self._dir_tot, za)
        yn = float(np.linalg.norm(y))
        if yn <= 1e-9:
            return []
        scored = []
        for cand in candidates:
            zb = self.encode(cand, role_weight=0.65)
            sc = float(np.real(np.vdot(zb, y))) / (self.n * max(yn / np.sqrt(self.n), 1e-9))
            scored.append((cand, sc))
        scored.sort(key=lambda kv: -kv[1])
        return scored[: int(top_k)]

    def add(
        self,
        text: str,
        role: str = "fact",
        salience: float = 1.0,
        meta: dict[str, Any] | None = None,
        namespace: str = "default",
    ) -> int:
        """Добавляет эпизод/факт в память (в пределах пространства `namespace` — напр. чат/проект/global)."""
        text = (text or "").strip()
        if not text:
            return -1
        ns = str(namespace or "default")
        z = self.encode(text)
        if self._waves:
            W = np.stack(self._waves, axis=0)
            sims = np.real(W.conj() @ z) / self.n
            # Дедупликация в рамках того же namespace
            for idx in np.argsort(-sims)[:4].tolist():
                if float(sims[idx]) <= 0.85:
                    break
                it_ns = (self._items[idx].meta or {}).get("ns", "default")
                if it_ns == ns:
                    self._items[idx].hits += 1
                    self._items[idx].salience = max(self._items[idx].salience, float(salience))
                    self._strengths[idx] += float(salience)
                    self._bond_write(self.M_assoc, self._assoc_tot, z, z, weight=float(salience))
                    self._pressure += float(salience)
                    return self._items[idx].item_id
            # Связываем с последним эпизодом ТОГО ЖЕ namespace
            for prev_i in range(len(self._items) - 1, -1, -1):
                if (self._items[prev_i].meta or {}).get("ns", "default") == ns:
                    self._bond_write(self.M_dir, self._dir_tot, self._waves[prev_i], z, weight=0.6 * float(salience))
                    break
        self._bond_write(self.M_assoc, self._assoc_tot, z, z, weight=float(salience))
        item_meta = dict(meta) if meta else {}
        item_meta["ns"] = ns
        item = MemoryItem(item_id=self._next_id, text=text, role=role, salience=float(salience), meta=item_meta)
        self._next_id += 1
        self._items.append(item)
        self._waves.append(z)
        self._strengths.append(float(salience))
        self._pressure += float(salience)
        if self.auto_grow and len(self._items) >= int(0.85 * self.max_items):
            nxt = self._next_profile()
            if nxt is not None:
                self.resize(size=nxt)
        return item.item_id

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
        old_strengths = list(self._strengths)
        self.n, self.k, self.max_items = new_n, new_k, new_m
        self.lat = build_lattice(self.n, self.k)
        self.M_dir = np.zeros((LADDER, self.n, self.k), dtype=np.complex64)
        self.M_assoc = np.zeros((LADDER, self.n, self.k), dtype=np.complex64)
        self._dir_tot = np.zeros((self.n, self.k), dtype=np.complex64)
        self._assoc_tot = np.zeros((self.n, self.k), dtype=np.complex64)
        rng = np.random.default_rng((self.seed * 2654435761 ^ 0x51A7F3) & 0xFFFFFFFF)
        self._role_phi = np.exp(1j * TWO_PI * rng.random(self.n)).astype(np.complex64)
        self._role_cache.clear()
        self._tok_cache.clear()

        # Мягко переиндексируем все живые эпизоды на новую (более ёмкую) решётку с сохранением порядка и силы!
        self._waves = []
        prev_z = None
        for it, st in zip(old_items, old_strengths):
            z = self.encode(it.text)
            w = max(0.2, float(st))
            if prev_z is not None:
                self._bond_write(self.M_dir, self._dir_tot, prev_z, z, weight=0.6 * w)
            self._bond_write(self.M_assoc, self._assoc_tot, z, z, weight=w)
            self._waves.append(z)
            prev_z = z
        return self.stats()

    def recall(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.08,
        include_directed: bool = True,
        namespace: str | None = None,
        include_global: bool = True,
    ) -> list[dict[str, Any]]:
        """Волновое ассоциативное + направленное припоминание (с опциональной изоляцией по `namespace` / чату)."""
        if not self._items:
            return []
        q_sem = self.encode(query, role_weight=0.25)
        q_role = self.encode(query, role_weight=0.65)
        W = np.stack(self._waves, axis=0)
        sc_direct = 0.55 * (np.real(W.conj() @ q_sem) / self.n) + 0.45 * (np.real(W.conj() @ q_role) / self.n)
        y_a = self._bond_read(self._assoc_tot, q_sem)
        ya_n = float(np.linalg.norm(y_a))
        sc_assoc = (np.real(W.conj() @ y_a) / (self.n * max(ya_n / np.sqrt(self.n), 1e-9))) if ya_n > 1e-9 else 0.0
        sc_dir = 0.0
        if include_directed:
            y_d = self._bond_read(self._dir_tot, q_role)
            yd_n = float(np.linalg.norm(y_d))
            if yd_n > 1e-9:
                sc_dir = np.maximum(0.0, np.real(W.conj() @ y_d) / (self.n * max(yd_n / np.sqrt(self.n), 1e-9)))
        strength = np.asarray(self._strengths, dtype=np.float32)
        boost = np.minimum(1.35, 0.75 + 0.20 * np.log1p(np.maximum(strength, 0.0)))
        score = (sc_direct + 0.35 * np.maximum(0.0, sc_assoc) + 0.25 * sc_dir) * boost
        if namespace is not None:
            allowed = {str(namespace)} | ({"global"} if include_global else set())
            mask = np.asarray([(it.meta or {}).get("ns", "default") in allowed for it in self._items], dtype=bool)
            score = np.where(mask, score, -1.0)
        order = np.argsort(-score)[: int(top_k)]
        out = []
        for idx in order.tolist():
            s_val = float(score[idx])
            if s_val < float(min_score):
                continue
            it = self._items[idx]
            out.append({
                "id": it.item_id, "text": it.text, "role": it.role,
                "score": round(s_val, 4), "hits": it.hits,
                "strength": round(float(self._strengths[idx]), 3),
                "namespace": (it.meta or {}).get("ns", "default"),
                "meta": it.meta,
            })
        return out

    def sleep(self, hours: float = 8.0, prune_threshold: float = 0.25) -> dict[str, Any]:
        """Ночная консолидация по 5-ступенчатой лестнице Benna–Fusi: шум стекает, важное/повторённое закрепляется."""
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

        # Устойчивость на 5-ступенчатой лестнице: `keep_fast` — доля воды, уцелевшая в верхних быстрых сосудах
        # после сна (однократный шум за 8 ч почти весь вытекает, а повторённые/важные эпизоды переходят в глубокие сосуды!)
        keep_fast = float(np.clip(phi[0, 0] + phi[1, 0], 0.05, 0.55))
        kept_items, kept_waves, kept_str = [], [], []
        pruned = 0
        for it, zw, st in zip(self._items, self._waves, self._strengths):
            # Устойчивость растёт с повторами (hits) и важностью (salience) — аналог консолидации Benna–Fusi
            retention = min(0.95, keep_fast + 0.35 * np.log1p(it.hits - 1) + 0.45 * max(0.0, it.salience - 1.0))
            new_st = float(st) * retention
            if new_st < float(prune_threshold) and it.hits <= 1 and it.salience < 1.3:
                pruned += 1
                continue
            kept_items.append(it)
            kept_waves.append(zw)
            kept_str.append(new_st)
        if len(kept_items) > self.max_items:
            idx_top = np.argsort(-np.asarray(kept_str))[: self.max_items]
            pruned += len(kept_items) - len(idx_top)
            kept_items = [kept_items[i] for i in idx_top]
            kept_waves = [kept_waves[i] for i in idx_top]
            kept_str = [kept_str[i] for i in idx_top]
        self._items, self._waves, self._strengths = kept_items, kept_waves, kept_str
        self._sleep_cycles += 1
        self._pressure = 0.0
        return {
            "sleep_cycle": self._sleep_cycles, "hours": float(hours),
            "kept": len(self._items), "pruned": pruned,
            "crystal_bytes": int(self.M_dir.nbytes + self.M_assoc.nbytes),
        }

    def stats(self) -> dict[str, Any]:
        return {
            "size": self.size, "n_units": self.n, "k_bonds": self.k,
            "items": len(self._items), "max_items": self.max_items,
            "auto_grow": self.auto_grow,
            "sleep_cycles": self._sleep_cycles, "pressure": round(self._pressure, 2),
            "memory_kb": round((self.M_dir.nbytes + self.M_assoc.nbytes) / 1024.0, 1),
        }

    def save(self, path: str | Path) -> int:
        """Сохраняет всю память в компактный ZIP-файл `.wmem` (float16 комплексные связи)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "size": self.size, "n": self.n, "k": self.k, "seed": self.seed,
            "max_items": self.max_items, "auto_grow": self.auto_grow,
            "next_id": self._next_id, "sleep_cycles": self._sleep_cycles, "pressure": self._pressure,
            "items": [
                {"id": it.item_id, "text": it.text, "role": it.role, "salience": it.salience,
                 "hits": it.hits, "meta": it.meta, "strength": st}
                for it, st in zip(self._items, self._strengths)
            ],
        }
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.writestr("meta.json", json.dumps(meta, ensure_ascii=False).encode("utf-8"))
            for name, arr in (("M_dir_re", self.M_dir.real), ("M_dir_im", self.M_dir.imag),
                              ("M_assoc_re", self.M_assoc.real), ("M_assoc_im", self.M_assoc.imag)):
                buf = io.BytesIO()
                np.save(buf, arr.astype(np.float16), allow_pickle=False)
                zf.writestr(f"{name}.npy", buf.getvalue())
        return int(target.stat().st_size)

    @classmethod
    def load(cls, path: str | Path) -> "HolographicMemory":
        """Загружает `.wmem` файл и восстанавливает память и эпизоды."""
        with zipfile.ZipFile(Path(path), "r") as zf:
            meta = json.loads(zf.read("meta.json").decode("utf-8"))
            inst = cls(
                n_units=meta["n"], k_bonds=meta["k"], seed=meta["seed"],
                max_items=meta["max_items"], size=meta.get("size", "medium"),
                auto_grow=bool(meta.get("auto_grow", False)),
            )
            inst._next_id = int(meta["next_id"])
            inst._sleep_cycles = int(meta["sleep_cycles"])
            inst._pressure = float(meta["pressure"])
            ld = lambda k: np.load(io.BytesIO(zf.read(f"{k}.npy")), allow_pickle=False).astype(np.float32)  # noqa: E731
            inst.M_dir[:] = ld("M_dir_re") + 1j * ld("M_dir_im")
            inst.M_assoc[:] = ld("M_assoc_re") + 1j * ld("M_assoc_im")
            inst._dir_tot = np.tensordot(inst._C, inst.M_dir, axes=([0], [0])).astype(np.complex64)
            inst._assoc_tot = np.tensordot(inst._C, inst.M_assoc, axes=([0], [0])).astype(np.complex64)
            for row in meta["items"]:
                it = MemoryItem(
                    item_id=int(row["id"]), text=row["text"], role=row["role"],
                    salience=float(row["salience"]), hits=int(row["hits"]), meta=row.get("meta"),
                )
                inst._items.append(it)
                inst._waves.append(inst.encode(it.text))
                inst._strengths.append(float(row["strength"]))
        return inst
