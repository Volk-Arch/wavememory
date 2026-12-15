# Copyright (C) 2026 Igor Kriusov <kriusovia@gmail.com>
# Licensed under the GNU General Public License v3.0 (GPL-3.0-only).
"""Parameter-free top-2 logit visibility for LLM gating and fast softmax-skipping decoding.

For softmax probabilities `p_i = exp(z_i) / Z`, the normalized top-1 vs top-2 visibility
reduces to a function of only the two largest logits:

    V = (p_1 - p_2) / p_1 = 1 - p_2 / p_1 = 1 - exp(-(z_1 - z_2))

Computing `V` needs no full-vocabulary softmax and no temperature tuning.
Note: in HTTP proxy mode, upstream engines (llama.cpp / vLLM) still run their internal
sampler; `fast_decode_step()` provides true softmax-skipping for local Python loops.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def logit_visibility(z1: float, z2: float) -> float:
    """Normalized visibility `V = 1 - exp(-(z1 - z2))` in `[0.0, 1.0]` from top-2 logits/logprobs."""
    gap = float(z1) - float(z2)
    if gap <= 0.0:
        return 0.0
    if gap >= 40.0:
        return 1.0
    return float(1.0 - math.exp(-gap))


def response_visibility(choice: dict[str, Any], skip_gap: float = 6.0) -> dict[str, Any]:
    """Compute token-level visibility stats from an OpenAI `choice` with `logprobs`.

    Ignores `<think>...</think>` blocks and pure whitespace tokens so `v_min` reflects
    actual answer uncertainty. Returns `v_min=None` if upstream omitted `logprobs`.
    """
    lp = (choice or {}).get("logprobs") or {}
    content = lp.get("content") or []
    vis_list: list[float] = []
    gaps: list[float] = []
    in_think = False

    for item in content:
        if not isinstance(item, dict):
            continue
        tok = str(item.get("token") or "")
        if "<think>" in tok:
            in_think = True
            continue
        if "</think>" in tok:
            in_think = False
            continue
        if in_think or not tok.strip():
            continue

        top = item.get("top_logprobs") or []
        if len(top) >= 2:
            vals = sorted((float(t.get("logprob", -1e9)) for t in top if isinstance(t, dict)), reverse=True)
            if len(vals) >= 2:
                gap = max(0.0, vals[0] - vals[1])
                gaps.append(gap)
                vis_list.append(logit_visibility(vals[0], vals[1]))
        elif len(top) == 1 and isinstance(top[0], dict):
            lp1 = float(top[0].get("logprob", 0.0))
            p1 = min(1.0, max(1e-12, math.exp(lp1)))
            vis = max(0.0, 1.0 - max(0.0, 1.0 - p1) / p1)
            gap = -math.log(max(1e-12, 1.0 - vis)) if vis < 1.0 else 40.0
            gaps.append(gap)
            vis_list.append(vis)

    if not vis_list:
        return {"v_min": None, "v_mean": None, "min_gap": None, "skip_softmax_ratio": None, "n_tokens": 0}

    skipped = sum(1 for g in gaps if g >= float(skip_gap))
    return {
        "v_min": round(float(min(vis_list)), 6),
        "v_mean": round(float(sum(vis_list) / len(vis_list)), 6),
        "min_gap": round(float(min(gaps)), 4),
        "skip_softmax_ratio": round(skipped / len(gaps), 4),
        "n_tokens": len(vis_list),
    }


def fast_decode_step(
    logits: np.ndarray,
    gap_threshold: float = 6.0,
    abstain_threshold: float = 0.85,
    temperature: float = 1.0,
    top_p: float = 1.0,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Single-step O(V) token decoder with top-2 visibility and softmax early-exit.

    Skips full-vocabulary `exp()`/`softmax`/`top_p` whenever `(z1 - z2) / T >= gap_threshold`
    (default 6.0 => p2/p1 < 0.0025) or `temperature <= 0`. Emits `abstain=True` when
    `visibility < abstain_threshold` to trigger WaveMemory retrieval or model escalation.
    """
    arr = np.asarray(logits, dtype=np.float32).ravel()
    if arr.size == 0:
        raise ValueError("logits must be non-empty")
    if arr.size == 1:
        return {"token_id": 0, "visibility": 1.0, "gap": 40.0, "skipped_softmax": True, "abstain": False}

    top2 = np.argpartition(arr, -2)[-2:]
    i_a, i_b = int(top2[0]), int(top2[1])
    i1, i2 = (i_b, i_a) if arr[i_b] > arr[i_a] else (i_a, i_b)
    z1, z2 = float(arr[i1]), float(arr[i2])

    inv_t = (1.0 / float(temperature)) if temperature > 0.0 else 1.0
    eff_gap = max(0.0, (z1 - z2) * inv_t)
    vis = logit_visibility(z1 * inv_t, z2 * inv_t)
    abstain = bool(vis < float(abstain_threshold))

    if temperature <= 0.0 or eff_gap >= float(gap_threshold):
        return {
            "token_id": i1,
            "visibility": round(vis, 6),
            "gap": round(eff_gap, 4),
            "skipped_softmax": True,
            "abstain": abstain,
        }

    probs = np.exp((arr - z1) * inv_t, dtype=np.float32)
    probs /= float(probs.sum())
    g = rng if rng is not None else np.random.default_rng()

    if 0.0 < float(top_p) < 1.0:
        order = np.argsort(probs)[::-1]
        cutoff = int(np.searchsorted(np.cumsum(probs[order]), float(top_p))) + 1
        keep = order[: max(1, cutoff)]
        p_keep = probs[keep]
        p_keep /= float(p_keep.sum())
        tok = int(g.choice(keep, p=p_keep))
    else:
        tok = int(g.choice(arr.size, p=probs))

    return {
        "token_id": tok,
        "visibility": round(vis, 6),
        "gap": round(eff_gap, 4),
        "skipped_softmax": False,
        "abstain": abstain,
    }
