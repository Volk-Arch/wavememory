# Copyright (C) 2026 Igor Kriusov <kriusovia@gmail.com>
# Licensed under the GNU General Public License v3.0 (GPL-3.0-only).
"""Геометрия 10D золотого квазикристалла Z[τ]¹⁰ (cut-and-project, 4 толстых + 6 тонких осей) на чистом NumPy + SciPy."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

TAU = (1.0 + 5.0 ** 0.5) / 2.0
_TAU_ = -1.0 / TAU
_S5 = 5.0 ** 0.5
_ST, _SI = math.sqrt(TAU), math.sqrt(-_TAU_)

_CACHE: dict[tuple[int, int], "CrystalLattice"] = {}


def _lattice_cache_path(n: int, k_bonds: int) -> Path:
    root = Path(os.environ.get("WAVEMEMORY_CACHE_DIR", "") or (Path.home() / ".wavememory" / "cache"))
    return root / f"lattice_{n}x{k_bonds}.npz"


@dataclass(frozen=True)
class CrystalLattice:
    """Кэшированная локальная решётка (n узлов × k_bonds соседей) на Z[τ]¹⁰."""
    n: int
    k: int
    nbr: np.ndarray      # (n, k) int32
    w_hop: np.ndarray    # (n, k) float32, L2-нормировано по строкам

    def hop(self, wave: np.ndarray) -> np.ndarray:
        """Локальный диффузионный шаг по 10D соседям с нормировкой на единичный круг."""
        y = (wave[self.nbr] * self.w_hop).sum(axis=1)
        mag = np.abs(y)
        return y / np.maximum(mag, 1e-6)


def _numbers(lo: float, hi: float, rlo: float, rhi: float) -> tuple[np.ndarray, np.ndarray]:
    C, Cp = [], []
    for b in range(math.floor((lo - rhi) / _S5) - 1, math.ceil((hi - rlo) / _S5) + 2):
        alo = max(math.ceil(lo - b * TAU), math.ceil(rlo - b * _TAU_))
        ahi = min(math.floor(hi - b * TAU), math.floor(rhi - b * _TAU_))
        if ahi < alo:
            continue
        a = np.arange(alo, ahi + 1, dtype=np.float64)
        C.append(a + b * TAU)
        Cp.append(a + b * _TAU_)
    if not C:
        return np.empty(0), np.empty(0)
    return np.concatenate(C), np.concatenate(Cp)


def _build_points(n: int) -> np.ndarray:
    r, L = (1.50, 1.5) if n <= 2048 else ((1.74, 2.1) if n <= 4096 else ((1.86, 2.5) if n <= 8192 else (1.98, 3.2)))
    while True:
        box = [(-L, L)] * 4 + [(-1.0, 1.0)] * 6
        (tl, th), *space = box
        c, cp = _numbers(tl / _ST, th / _ST, -r / _SI, r / _SI)
        axes = [(c * _ST, (cp * _SI) ** 2)]
        for lo, hi in space:
            c, cp = _numbers(lo, hi, -r, r)
            axes.append((c, cp ** 2))
        P, W = np.zeros((1, len(box))), np.zeros(1)
        for k, (c, w2) in enumerate(axes):
            P = np.repeat(P, len(c), 0)
            W = np.repeat(W, len(c))
            P[:, k] = np.tile(c, len(P) // len(c))
            W += np.tile(w2, len(W) // len(c))
            keep = W <= r * r
            P, W = P[keep], W[keep]
        if len(P) >= n:
            pts = P[np.argsort(np.linalg.norm(P, axis=1))[:n]]
            pts -= pts.mean(axis=0, keepdims=True)
            return pts.astype(np.float64)
        r += 0.12
        L += 0.35


def build_lattice(n: int = 4096, k_bonds: int = 32) -> CrystalLattice:
    """Строит и кэширует (в RAM + на диске) 10D золотой квазикристалл Z[τ]¹⁰ (`n` узлов, `k_bonds` связей/узел)."""
    n, k_bonds = int(n), min(int(k_bonds), int(n) - 1)
    key = (n, k_bonds)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    cpath = _lattice_cache_path(n, k_bonds)
    if cpath.exists():
        try:
            with np.load(cpath, allow_pickle=False) as z:
                i_nn = z["nbr"].astype(np.int32)
                w_hop = z["w_hop"].astype(np.float32)
                if i_nn.shape == (n, k_bonds) and w_hop.shape == (n, k_bonds):
                    hit = _CACHE[key] = CrystalLattice(n=n, k=k_bonds, nbr=i_nn, w_hop=w_hop)
                    return hit
        except Exception:
            pass
    pts = _build_points(n)
    dists, idxs = cKDTree(pts).query(pts, k=k_bonds + 1)
    d_nn, i_nn = dists[:, 1:], idxs[:, 1:].astype(np.int32)
    d0 = max(float(np.median(d_nn[:, 0])), 1e-6)
    w_raw = np.exp(-((d_nn / d0) - 1.0)).astype(np.float32)
    w_hop = w_raw / np.maximum(np.linalg.norm(w_raw, axis=1, keepdims=True), 1e-9)
    try:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = cpath.with_suffix(".tmp.npz")
        np.savez(tmp, nbr=i_nn, w_hop=w_hop)
        tmp.replace(cpath)
    except Exception:
        pass
    hit = _CACHE[key] = CrystalLattice(n=n, k=k_bonds, nbr=i_nn, w_hop=w_hop)
    return hit
