# Copyright (C) 2026 Igor Kriusov <kriusovia@gmail.com>
# Licensed under the GNU General Public License v3.0 (GPL-3.0-only).
"""Интерактивная песочница WaveMemory без LLM (`wavememory-shell` / `python -m wavememory.shell`)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .bench import _make_offline_embedder
from .embedder import DEFAULT_LOCAL_MODEL, OpenAIEmbedder, get_local_embedder
from .engine import MEMORY_PROFILES, HolographicMemory
from .sleep_context import DEFAULT_UPSTREAMS, estimate_salience, probe_local_upstream

HELP_TEXT = """
Команды песочницы WaveMemory (без LLM):
  <текст>                   — запомнить запись (авто-оценка важности salience)
  ? <вопрос>                — поиск в памяти (recall + реконсолидация hits)
  ! <текст>                 — запомнить как важное (salience=1.8)
  + <a; b> - <c>            — композиционный поиск / аналогия (positive / negative)
  -> <A> | <B>              — записать направленную связь A -> B
  :next <A> [steps]         — предсказать следующее по M_dir (steps=1..3)
  :bridge <A> | <B>         — найти связующий мост между двумя понятиями
  :fam <текст>              — прямое O(1) чтение силы следа по 5 уровням голограммы [0..4]
  :sleep [часы]             — запустить цикл сна Benna-Fusi (по умолч. 8 ч)
  :list [n]                 — показать сохранённые записи (силу, salience, hits)
  :stats                    — статистика памяти (RAM, уровни, циклы сна)
  :save [путь]              — сохранить в .wmem
  :help                     — эта справка
  :q                        — выход
""".strip()


def _resolve_embedder(embed_url: str, embed_model: str, api_key: str, offline: bool, preferred_model: str = ""):
    if offline:
        return _make_offline_embedder(), "offline-128d (mock)"
    url = (embed_url or "local").strip()
    m_loc = DEFAULT_LOCAL_MODEL if (not embed_model or embed_model.lower() == "auto") else embed_model
    if url.lower() in ("local", "onnx", "fastembed"):
        emb = get_local_embedder(model=m_loc, lazy=False)
        return emb, f"local ONNX ({emb.model}, {emb.dim}d)"
    if url.lower() == "auto":
        if preferred_model and preferred_model == m_loc:
            emb = get_local_embedder(model=m_loc, lazy=False)
            return emb, f"local ONNX ({emb.model}, {emb.dim}d)"
        found_url, label = probe_local_upstream(DEFAULT_UPSTREAMS, api_key=api_key, timeout=0.4)
        if found_url:
            try:
                emb = OpenAIEmbedder(base_url=found_url, model=embed_model, api_key=api_key, lazy=False)
                return emb, f"{label} ({found_url}, {emb.model})"
            except Exception:
                pass
        emb = get_local_embedder(model=m_loc, lazy=False)
        return emb, f"local ONNX ({emb.model}, {emb.dim}d)"
    emb = OpenAIEmbedder(base_url=url, model=embed_model, api_key=api_key, lazy=False)
    return emb, f"{url} ({emb.model})"


def handle_line(mem: HolographicMemory, line: str, save_path: Path | None = None) -> tuple[bool, list[str]]:
    """Выполняет одну команду песочницы. Возвращает `(keep_running, output_lines)`."""
    line = line.strip()
    if not line:
        return True, []
    if line in (":q", ":quit", ":exit"):
        return False, []
    if line in (":h", ":help", "help"):
        return True, [HELP_TEXT]
    out: list[str] = []

    if line.startswith("?"):
        q = line[1:].strip()
        if not q:
            return True, []
        hits = mem.recall(q, top_k=5)
        fam = mem.familiarity(q)
        if not hits:
            out.append(f"  [пусто] (голограмма total={fam['total']:.3f}, уровни={fam['by_level']})")
        else:
            for i, h in enumerate(hits, 1):
                out.append(f"  {i}. [{h['score']:.3f} | str={h['strength']:.2f} | hits={h['hits']}] {h['text']}")
            out.append(f"  голограмма 5 уровней [0..4]: total={fam['total']:.3f} | raw={fam['by_level']}")
        return True, out

    if line.startswith("!"):
        txt = line[1:].strip()
        if txt:
            iid = mem.add(txt, salience=1.8)
            out.append(f"  + запомнено важное #{iid} (salience=1.80) | items={len(mem._items)}")
        return True, out

    if line.startswith("+"):
        body = line[1:].strip()
        if " - " in body:
            p_part, n_part = body.split(" - ", 1)
            pos = [x.strip() for x in p_part.split(";") if x.strip()]
            neg = [x.strip() for x in n_part.split(";") if x.strip()]
        else:
            pos = [x.strip() for x in body.split(";") if x.strip()]
            neg = []
        hits = mem.recall(positive=pos, negative=neg, top_k=5)
        if not hits:
            out.append("  [ничего не найдено]")
        for i, h in enumerate(hits, 1):
            out.append(f"  {i}. [{h['score']:.3f}] {h['text']}")
        return True, out

    if line.startswith("->"):
        body = line[2:].strip()
        if "|" not in body:
            return True, ["  Формат: -> причина | следствие"]
        a, b = [x.strip() for x in body.split("|", 1)]
        mem.add(a, salience=max(1.0, estimate_salience(a)), link_prev=False)
        mem.add(b, salience=max(1.0, estimate_salience(b)), link_prev=False)
        mem.remember_pair(a, b, weight=1.5)
        return True, [f"  + направленная связь: '{a}' -> '{b}'"]

    if line.startswith(":next"):
        rest = line[5:].strip()
        parts = rest.rsplit(" ", 1)
        steps = 1
        cue = rest
        if len(parts) == 2 and parts[1].isdigit():
            cue, steps = parts[0].strip(), int(parts[1])
        cands = [it.text for it in mem._items]
        if not cands:
            return True, ["  [память пуста]"]
        res = mem.predict_next_confident(cue, cands, steps=steps, top_k=3)
        out.append(f"  шагов={steps} | confidence={res['confidence']:.3f} | abstain={res['abstain']}")
        for txt, sc in res["top"]:
            out.append(f"    [{sc:.4f}] {txt}")
        return True, out

    if line.startswith(":bridge"):
        body = line[7:].strip()
        if "|" not in body:
            return True, ["  Формат: :bridge понятие A | понятие B"]
        a, b = [x.strip() for x in body.split("|", 1)]
        cands = [it.text for it in mem._items]
        hits = mem.bridge(a, b, top_k=5, candidates=cands) if cands else []
        if not hits:
            out.append("  [мост не найден]")
        for i, h in enumerate(hits, 1):
            out.append(f"  {i}. [{h['score']:.3f} | from_a={h['from_a']:.3f} | to_b={h['to_b']:.3f}] {h['text']}")
        return True, out

    if line.startswith(":fam"):
        q = line[4:].strip()
        if not q:
            return True, []
        fam = mem.familiarity(q)
        out.append(
            f"  total={fam['total']:.4f} | bg={fam['background']:.4f} | "
            f"z={fam['z_score']:+.2f} | deja_vu={fam['deja_vu']}"
        )
        out.append(f"  сырые уровни [0..4]:       {fam['by_level']}")
        out.append(f"  взвешенные C_i*L_i [0..4]: {fam['weighted_by_level']}")
        return True, out

    if line.startswith(":sleep"):
        arg = line[6:].strip()
        hrs = float(arg) if arg else 8.0
        res = mem.sleep(hours=hrs)
        return True, [f"  сон {hrs:g}ч (цикл #{res['sleep_cycle']}): осталось={res['kept']}, вычищено={res['pruned']}"]

    if line.startswith(":list"):
        arg = line[5:].strip()
        lim = int(arg) if arg.isdigit() else 20
        pairs = sorted(zip(mem._items, mem._strengths), key=lambda p: -p[1])
        if not pairs:
            return True, ["  [память пуста]"]
        for it, st in pairs[:lim]:
            out.append(f"  #{it.item_id:<3d} str={st:5.2f} sal={it.salience:4.2f} hits={it.hits:<2d} | {it.text}")
        return True, out

    if line == ":stats":
        return True, [f"  {mem.stats()}"]

    if line.startswith(":save"):
        p_str = line[5:].strip()
        target = Path(p_str) if p_str else save_path
        if target is None:
            return True, ["  Укажите путь: :save brain.wmem"]
        sz = mem.save(target)
        return True, [f"  сохранено в {target} ({sz / 1024:.1f} КБ)"]

    sal = estimate_salience(line)
    iid = mem.add(line, salience=sal)
    last_it = next((it for it in reversed(mem._items) if it.item_id == iid), None)
    dv = bool(last_it and (last_it.meta or {}).get("deja_vu"))
    tag = "важное" if sal >= 1.5 else ("факт" if sal >= 1.3 else ("болтовня" if sal <= 0.65 else "буфер"))
    dv_s = f" · ДЕЖАВЮ z={last_it.meta['deja_vu_z']:+.1f} -> hits=2!" if dv and last_it else ""
    return True, [f"  + записано #{iid} ({tag}, salience={sal:.2f}{dv_s}) | items={len(mem._items)}, pressure={mem._pressure:.1f}"]


def run_shell(mem: HolographicMemory, save_path: Path | None = None, emb_desc: str = "") -> int:
    print(f"WaveMemory Interactive Shell (без LLM) | размер={mem.size} ({mem.n}x{mem.k}) | эмбеддер={emb_desc}")
    print("Введите текст чтобы запомнить, `? вопрос` чтобы спросить, `:sleep` чтобы поспать, `:help` — команды.\n")
    while True:
        try:
            line = input("wave> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        keep, lines = handle_line(mem, line, save_path=save_path)
        for ln in lines:
            print(ln)
        if not keep:
            break
    if save_path is not None and len(mem._items) > 0:
        sz = mem.save(save_path)
        print(f"Сохранено в {save_path} ({sz / 1024:.1f} КБ)")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="WaveMemory interactive test shell (no LLM required)")
    p.add_argument("--size", default="xl", choices=list(MEMORY_PROFILES), help="Memory profile (default: xl)")
    p.add_argument("--embed-url", default=os.environ.get("EMBED_URL", "local"),
                   help="'local' (default: built-in multilingual ONNX), explicit http://.../v1, or 'auto'")
    p.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "auto"))
    p.add_argument("--embed-api-key", default=os.environ.get("EMBED_API_KEY", "local"))
    p.add_argument("--offline", action="store_true", help="Force offline deterministic mock embedder (no server)")
    p.add_argument("--memory", default="", help="Optional .wmem file to load/save")
    args = p.parse_args()

    save_path = Path(args.memory).expanduser() if args.memory else None
    prev_meta = HolographicMemory.peek_meta(save_path) if (save_path is not None and save_path.exists()) else {}
    emb, desc = _resolve_embedder(
        args.embed_url, args.embed_model, args.embed_api_key, args.offline,
        preferred_model=str(prev_meta.get("embed_model", "") or ""),
    )
    if save_path is not None and save_path.exists():
        mem = HolographicMemory.load(save_path, embedder=emb)
    else:
        mem = HolographicMemory(embedder=emb, size=args.size, auto_grow=True)
    return run_shell(mem, save_path=save_path, emb_desc=desc)


if __name__ == "__main__":
    sys.exit(main())
