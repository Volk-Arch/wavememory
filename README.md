# WaveMemory

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25250708.svg)](https://doi.org/10.5281/zenodo.25250708)
[![PyPI](https://img.shields.io/pypi/v/wavememory)](https://pypi.org/project/wavememory/)
![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)

[English](https://github.com/Volk-Arch/wavememory/blob/main/README.md) | [Русский](https://github.com/Volk-Arch/wavememory/blob/main/README.ru.md)

**Self-consolidating holographic memory for AI agents & local LLMs — MCP server (`remember` + `recall`), Agent Skill, and OpenAI proxy with built-in multilingual ONNX embeddings, directional chains (`A → B ≠ B → A`), deja vu, and automatic sleep.**

Works out of the box with **Claude Desktop, Claude Code, Cursor, Windsurf, Cline**, and **LM Studio / Ollama / vLLM** — zero Docker, zero vector DB, zero API keys required.

---

## MCP Server + Agent Skill (Recommended, 1-minute setup)

Install once:

```bash
pip install wavememory
```

Add to **Claude Desktop / Claude Code / Cursor / Cline** MCP config:

```json
{
  "mcpServers": {
    "wavememory": {
      "command": "wavememory-mcp"
    }
  }
}
```

That's it. By default `wavememory-mcp` uses:
- **2 clean emergent tools** — `remember(text, cause=..., importance=..., namespace=...)` and `recall(query, between=..., exclude=..., top_k=...)` — plus passive resource `wavememory://status`.
- **Built-in multilingual ONNX embeddings** (`fastembed`, 50+ languages on CPU, zero PyTorch / API keys) — or automatically uses your running LM Studio / Ollama embedding server if one is already up.
- **`xl` profile by default** (~120 MB RAM, ~65 000 entries, disk-cached 10D lattice) + automatic project namespace detection (`--namespace auto` from git root / folder name) while always seeing `global` facts.
- **Everything else is automatic:** long-document chunking into directed chains, 2-hop wave transitivity (`A → B → C`), two-cloud bridge intersection (`between=["A", "B"]`), anchor subtraction (`exclude=["X"]`), reconsolidation on recall, deja vu recognition on relearning, Benna–Fusi sleep consolidation, and atomic `.wmem` persistence to `~/.wavememory/mcp.wmem`.

### Adding the Agent Skill (optional — basic instructions are already built into MCP)

Even without installing the skill file, `wavememory-mcp` injects built-in MCP `instructions` automatically. To give your coding agent the full workflow habit, install the skill with one command:

```bash
npx skills add Volk-Arch/wavememory
```

Or copy [`skills/wavememory/SKILL.md`](https://github.com/Volk-Arch/wavememory/blob/main/skills/wavememory/SKILL.md) manually:
- **Claude Code:** `~/.claude/skills/wavememory/SKILL.md` (or `.claude/skills/wavememory/SKILL.md` in a repo)
- **Cline:** `~/.cline/skills/wavememory/SKILL.md` (or `.clinerules/wavememory.md`)
- **Cursor:** `.cursor/rules/wavememory.mdc`
- **Claude Desktop:** paste into *Project Instructions* (or rely on built-in MCP `instructions`)

---

## Verified Numbers (`python -m wavememory.bench`)

- **20 / 20 (100%)** forward directional recall, **0 / 20 (0%)** false reverse matches (100 causal pairs).
- **Paraphrase & cross-lingual recall (`nomic-embed-text-v2-moe`):** **10/16 top-1, 13/16 top-3 (81.2%)** on hard EN/RU/cross-lingual paraphrases (up from 2/16 lexical-only), while preserving role binding (`cat chases fox` ≠ `fox chases cat`).
- **10 MB RAM** (`medium` profile), **0 vector DB**, **NumPy + SciPy only** (calls your local LM Studio / Ollama `/v1/embeddings` via stdlib `urllib`).
- **Sleep consolidation (2×8h) & Deja Vu (relearning savings):** 40 / 40 one-off noise items pruned automatically while important/repeated facts survive — even when recalled by a paraphrase with zero shared words (`lighthouse launch code` ← `"secret password for the coastal tower"`). If an ordinary fact fades from `_items` after 4 sleeps (32h) and reappears later, deep hologram layers (`M_assoc[1..4]`) recognize it via `z_score ≥ 3.5` (**AUROC = 1.0000** on `nomic-embed-text-v2-moe`: 15/15 exact + 5/5 paraphrases, 0/15 false positives) and automatically promote it to `hits = 2`.
- **Live LM Studio test (`qwen/qwen3-8b`, minimal `1024`-token context):** auto-detected `1024` tokens, survived 39 messages (>2× context overflow) with SSE streaming and automatic sleep, recalled **3 / 3** evicted facts both before and after proxy restart in an empty chat.

> **Honest boundary:** For billions of documents, FAISS / HNSW is faster and more accurate. WaveMemory is built for **edge & local LLMs**: directional links, `O(1)` fixed footprint, zero external database, and sleep-based forgetting of noise.

---

## Installation

```bash
# From PyPI
pip install wavememory

# Or from source
git clone https://github.com/Volk-Arch/wavememory.git
cd wavememory
pip install .

# Verify installation
python -m wavememory.bench
# or: wavememory-bench

# Interactive sandbox directly with memory (NO LLM needed, works offline too!)
wavememory-shell --offline
# or with your local LM Studio / Ollama embedder: wavememory-shell
```

Requirements: Python `>= 3.10` (`numpy`, `scipy`, `fastembed`, `mcp` — all installed automatically by `pip install wavememory`). No PyTorch, no Docker, no vector DB. You can also point `--embed-url` to LM Studio / Ollama / OpenAI or pass any custom `embedder(texts) -> np.ndarray` callable.

---

## Quick Start (3 steps, 2 minutes)

Already running **LM Studio** (`http://127.0.0.1:1234/v1` with a chat model + an embedding model like `nomic-embed-text`) or **Ollama** (`http://127.0.0.1:11434/v1`)?

```bash
# 1. Start WaveMemory proxy with ZERO flags — auto-detects LM Studio / Ollama / vLLM,
#    context length, embedding model, and relational decomposition (starts lazily even if opened first!)
wavememory-proxy
# (or pass explicit URLs if needed: wavememory-proxy --port 1235 --upstream http://127.0.0.1:1234/v1)
```

**2. Change `base_url`** in your client (Open WebUI, Cline, Continue, ChatBox, OpenAI SDK) to `http://127.0.0.1:1235/v1`.

**3. Verify with `curl`:**
```bash
curl http://127.0.0.1:1235/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Remember: project Aurora-9 deadline is Friday."}]}'
```

The proxy preserves your client's `system` prompt, transparently streams SSE (`stream: true`), forwards `/v1/models` and CORS, and consolidates older turns automatically when the window approaches `--context`. Memory is loaded on startup and saved asynchronously to `~/.wavememory/mem.wmem` automatically — no manual save/load required.

### Try in terminal (no chat app needed)

Want to test live long-term memory right away without configuring any GUI client?

1. **Terminal 1** — start LM Studio / Ollama, then start the proxy:
   ```bash
   wavememory-proxy --port 1235 --upstream http://127.0.0.1:1234/v1
   ```
2. **Terminal 2** — run this zero-dependency mini-chat (works on Windows PowerShell, Linux, and macOS):
   ```bash
   python -c "
   import json, urllib.request
   m = json.loads(urllib.request.urlopen('http://127.0.0.1:1235/v1/models').read().decode())['data'][0]['id']
   msgs = []
   print(f'WaveMemory CLI chat [{m}] (:new = clear chat context, :stats = memory stats, :q = quit)')
   while True:
       u = input('\nYou> ').strip()
       if not u or u == ':q': break
       if u == ':new':
           msgs = []; print('--- Chat history cleared (WaveMemory persists!) ---'); continue
       if u == ':stats':
           print(urllib.request.urlopen('http://127.0.0.1:1235/stats').read().decode()); continue
       msgs.append({'role': 'user', 'content': u})
       req = urllib.request.Request('http://127.0.0.1:1235/v1/chat/completions',
           data=json.dumps({'model': m, 'messages': msgs}).encode(),
           headers={'Content-Type': 'application/json'})
       with urllib.request.urlopen(req, timeout=180) as r:
           ans = json.loads(r.read().decode())['choices'][0]['message']['content']
       msgs.append({'role': 'assistant', 'content': ans})
       print(f'\nLLM> {ans}')
   "
   ```
3. **Test memory survival:**
   - Tell the model a fact: `Remember: lighthouse launch code is amethyst-742.`
   - Type `:new` to wipe the chat history (simulating a brand-new empty chat).
   - Ask: `What is the lighthouse launch code?` — WaveMemory retrieves it automatically.
   - You can even stop and restart `wavememory-proxy` — it reloads `~/.wavememory/mem.wmem` automatically and still remembers.

---

## How Memory, Sleep & Deja Vu Work

WaveMemory combines two coupled layers: **fixed-size 10D holographic matrices** `M_dir` and `M_assoc` of shape `(5, N, K)` (Benna–Fusi 5-vessel cascade, `O(1)` RAM) and a **live episode catalog** (`_items`).

```text
[1. Text input]  (chat turn / fact / document chunk)
       │
       ▼
[2. estimate_salience()]  (in SleepContextManager / wavememory-shell)
       │  • "ok", "thanks", "got it"      → sal = 0.45  (chatter)
       │  • ordinary meaningful turn      → sal = 1.00  (episodic buffer)
       │  • IP / port / path / code / ID  → sal = 1.35  (concrete fact)
       │  • "remember / password / rule"  → sal = 1.60  (explicitly important)
       ▼
[3. mem.add(text, salience)]
       ├─► (A) Matches a LIVE item in _items (sim > 0.90 & role > 0.92)?
       │         └─► hits += 1, strength += sal, reinforce M_assoc[0]
       │
       └─► (B) Not in live _items → DEJA VU check in deep hologram M_assoc[1..4]:
                 z_score = (fam(z) − μ_bg) / σ_bg   (calibrated on 12 null probes)
                 • if _sleep_cycles > 0 and z_score ≥ 3.5:
                     DEJA VU!  → hits = 2, strength = 1.35 · sal, meta["deja_vu"] = True
                     (immediately protected from the next sleep!)
                 • else:
                     brand new → hits = 1, strength = sal
                 └─► write ONLY to fast level 0: M_assoc[0] += Δ,  M_dir[0] += Δ
                 └─► append to _items,  _pressure += sal
       │
       ▼
[4. mem.recall(query)]  (during conversation)
       ├─► Reads weighted sum _tot = Σ C_i · M[i]  (C = [1, 2, 4, 8, 16]):
       │     hybrid = 0.40·wave + 0.35·emb + 0.25·role
       │            + 0.35·M_assoc + 0.25·M_dir[1+2 hop] + 0.40·bridge
       └─► RECONSOLIDATION (when score ≥ 0.42):
             hits += 1, strength += 0.35, gentle reinforce M_assoc[0] (+0.25)
             (recalled buffer facts graduate into long-term protection!)
       │
       ▼
[5. mem.sleep(hours=8)]  (auto when _pressure ≥ 24.0, or manual)
       ├─► (1) Exact Benna–Fusi diffusion: M_dir, M_assoc = expm(M · Δt) @ stack
       │         • signal flows deeper: 0 (~1m) → 1 (~8m) → 2 (~1h) → 3 (~8.5h) → 4 (~2.8d)
       │         • 98.4% of hologram energy survives 8h sleep; 64.2% survives 72h
       ├─► (2) Rebuild _dir_tot, _assoc_tot = Σ C_i · M[i] and reset background cache
       ├─► (3) 3-tier catalog pruning of _items:
       │         • chatter  (sal ≤ 0.65, hits = 1) → ×0.10 → PRUNED on 1st sleep
       │         • buffer   (sal = 1.00, hits = 1) → ×0.58 → survives 2–3 sleeps, then
       │             pruned from _items (its deep wave shadow stays in M_assoc[1..4] for DEJA VU!)
       │         • important / recalled (sal ≥ 1.3 or hits ≥ 2) → PROTECTED
       └─► (4) _sleep_cycles += 1,  _pressure = 0.0
```

**Why 5 levels (`C = [1, 2, 4, 8, 16]`, conductances `g_i = 4^(−i) / 60 s`):**
- **Level 0 (~1 min)** is the only write entry point during wakefulness (`stack[0] += Δ`).
- **Levels 1–4 (~8 min → ~1 h → ~8.5 h → ~2.8 days)** receive signal only via `expm(M · Δt)` diffusion during `sleep()`, and carry exponentially larger readout weight (`×2` to `×16`). Because the drain sits at level 4 rather than level 0, one-off noise gets pruned from `_items` while repeated or important facts consolidate deep and even self-repair the fast layer after noisy bursts.
- Use `mem.familiarity(text)` (or `:fam <text>` in `wavememory-shell`) to inspect per-level resonance, calibrated `z_score`, and `deja_vu` directly from the 5 hologram layers.

---

## Full CLI & Environment Reference (`wavememory-proxy`)

| Flag | Env var | Default | Description |
|---|---|---|---|
| `--host` | `HOST` | `127.0.0.1` | Bind address (`0.0.0.0` for LAN / Docker) |
| `--port` | `PORT` | `1235` | Proxy listening port |
| `--upstream` | `UPSTREAM` | `auto` | Upstream OpenAI-compatible server, or `auto` (auto-probes LM Studio `:1234` → Ollama `:11434` → vLLM `:8000`; starts lazily even if opened later) |
| `--embed-url` | `EMBED_URL` | `local` | Built-in multilingual ONNX embedder (`local`, always stable), explicit OpenAI-compatible `http://.../v1`, or `auto` |
| `--embed-model` | `EMBED_MODEL` | `auto` | Embedding model ID (`auto` uses built-in multilingual MiniLM for `local`, or detects a loaded model on an explicit URL) |
| `--embed-api-key` | `EMBED_API_KEY` | *same as `--api-key`* | Bearer token for `--embed-url` if separate from `--upstream` |
| `--model` | `MODEL` | `""` *(client's)* | Default model ID if a client omits `model` |
| `--api-key` | `API_KEY` | `lm-studio` | Upstream Bearer token (client `Authorization` takes precedence) |
| `--context` | `CONTEXT` | `auto` | Context window in tokens or `auto` (detects from LM Studio / Ollama / vLLM; fallback `8192`). Fresh tail defaults to ~half of the window (`max_window_tokens` in SDK); older turns overflow into WaveMemory. |
| `--size` | `MEMORY_SIZE` | `xl` | Initial memory profile for proxy/MCP (`xl` ~120 MB; Python SDK defaults to `medium` ~10 MB) |
| `--auto-grow` / `--no-auto-grow` | `AUTO_GROW` | `1` *(on)* | Auto-upgrade profile (`small → medium → large → xl`) when nearing ~85% capacity (built-in headroom threshold) without losing items |
| `--memory` | `MEMORY_PATH` | `~/.wavememory/mem.wmem` | Path to persistent `.wmem` file (saved asynchronously) |
| `--isolate-chats` | `ISOLATE_CHATS` | `shared` | `shared` (one memory across chats) or `auto` (per-conversation isolation) |
| `--visibility-gate` | `VISIBILITY_GATE` | `0.0` *(off)* | Optional top-2 logit visibility threshold in `(0, 1)` (e.g. `0.95`) for Adaptive RAG: skips memory injection when `V_min = 1 - exp(-(z1 - z2))` is confident, triggers WaveMemory when uncertain (non-streaming) |
| `--fallback-upstream` | `FALLBACK_UPSTREAM` | `""` | Optional stronger upstream URL when visibility stays below `--visibility-gate` even after memory recall |
| `--fallback-model` | `FALLBACK_MODEL` | `""` | Optional stronger model ID to escalate to when visibility stays below `--visibility-gate` |
| `--compose-relational` / `--no-compose-relational` | `COMPOSE_RELATIONAL` | `1` *(on)* | Automatically decompose relational questions («X but for Y») into compositional `recall(positive, negative)` via the chat model (zero overhead on ordinary questions) |
| `--compose-model` | `COMPOSE_MODEL` | `""` *(auto)* | Chat model ID for `--compose-relational` (auto-detects a loaded chat model if omitted) |

### Memory Profiles (`--size`)

| Profile | Fixed RAM | Capacity | Best for |
|---|---:|---:|---|
| `small` | ~2.5 MB | ~1 000 items | Edge / Raspberry Pi |
| `medium` *(default)* | ~10 MB | ~4 000 items | Laptop / daily assistant |
| `large` | ~40 MB | ~16 000 items | Multi-month personal memory |
| `xl` | ~120 MB | ~48 000 items | Large codebases / team agent |

> Need more capacity? Resize live via `POST /resize` (`{"n_units": 32768, "k_bonds": 128}`) or keep separate files per project with `--memory work.wmem`.

### Isolating memory per chat / project
- **Shared across chats (default):** one assistant remembers you in every new chat (`http://127.0.0.1:1235/v1`).
- **Per-project URL (zero client changes):** point different projects/agents to `http://127.0.0.1:1235/c/work/v1` vs `http://127.0.0.1:1235/c/home/v1` (or send header `X-WaveMemory-Chat: work`) — isolated from each other while still reading `global` facts.
- **Automatic per-chat (`--isolate-chats auto`):** isolates each conversation thread automatically by its first user message (or OpenAI `user` field).

---

## HTTP Control Endpoints (Proxy)

| Method & Path | Body | Description |
|---|---|---|
| `GET /health` or `GET /stats` | — | Current window, item count, RAM footprint, sleep cycles, profile |
| `GET /v1/models` | — | Transparently forwarded to `--upstream` |
| `POST /v1/chat/completions` | Standard OpenAI JSON (`stream` supported) | Injects recalled memory and consolidates overflow |
| `POST /c/<chat>/v1/chat/completions` | Standard OpenAI JSON | Same, isolated to namespace `<chat>` (+ `global`) |
| `POST /sleep` | `{"hours": 8.0}` | Triggers manual sleep consolidation and noise pruning |
| `POST /resize` | `{"size": "large"}` or `{"n_units": 8192, "k_bonds": 64}` | Resizes memory live without losing stored items |

---

## Python SDK

### 1. Standalone Semantic + Directional Edge RAG (`HolographicMemory`)
```python
from wavememory import HolographicMemory, OpenAIEmbedder

# Single clean semantic path: pass an OpenAIEmbedder (LM Studio / Ollama / OpenAI)
# or any custom callable `embedder(texts: list[str]) -> np.ndarray`.
emb = OpenAIEmbedder("http://127.0.0.1:1234/v1")  # auto-detects loaded embedding model

mem = HolographicMemory(
    embedder=emb,      # required: semantic + wave hybrid encoding
    size="medium",     # "small" | "medium" | "large" | "xl"
    auto_grow=True,    # auto-upgrade profile at ~85% capacity
    seed=42,
)

# Directional causal links: A -> B != B -> A (and multi-hop wave transitivity via steps=2)
mem.remember_pair("low tide in the bay", "flat boats glide over shallow water")
mem.remember_pair("flat boats glide over shallow water", "salt gatherers reach the far reef")
print(mem.predict_next("low tide in the bay", ["flat boats glide over shallow water"]))
print(mem.predict_next("low tide in the bay", ["salt gatherers reach the far reef", "storm alert"], steps=2))
print(mem.bridge("low tide in the bay", "salt gatherers reach the far reef"))  # finds the bridge concept via cloud intersection

# Role-aware episodes with optional namespace isolation
mem.add("Important: project Aurora-9 deadline is Friday", salience=1.8, namespace="work")
mem.add("My name is Alex", salience=1.8, namespace="global")

# Long documents / source files: auto-chunked with directed chain chunk[i] -> chunk[i+1]
ids = mem.add_document(long_source_or_markdown, source="auth/jwt.py", chunk_tokens=220, overlap_tokens=40)
hits = mem.recall("JWT kid header check", top_k=3, expand_neighbors=1)  # includes adjacent chunks in order

# Sleep consolidation (prunes one-off noise, retains repeated/important facts)
mem.sleep(hours=8.0, prune_threshold=0.25)

# Paraphrase recall works even without shared keywords!
print(mem.recall("when is our main release due?", top_k=5, namespace="work"))

# Compositional recall — native linearity, analogy is a special case (not a separate function):
# query wave = sum(encode(positive)) - sum(encode(negative)); query terms are excluded from results.
print(mem.recall(positive=["king", "woman"], negative=["man"], top_k=3))   # -> queen
# In the proxy, enable --compose-relational: the chat model decomposes "X but for Y" questions
# into positive/negative automatically — no separate call from the user.

# Resize & persist (re-indexes from cached embeddings — zero extra embedder calls!)
mem.resize("large")
mem.save("assistant.wmem")
mem = HolographicMemory.load("assistant.wmem", embedder=emb)
```

### 2. Context Manager & Drop-in Chat (`SleepContextManager`, `EndlessChat`)
```python
from wavememory import EndlessChat, HolographicMemory, OpenAIEmbedder, SleepContextManager

emb = OpenAIEmbedder("http://127.0.0.1:1234/v1")
ctx = SleepContextManager(
    memory=HolographicMemory(embedder=emb, size="medium", auto_grow=True),
    context_limit=8192,            # total model context window
    max_window_tokens=None,        # defaults to ~half of context_limit
    keep_recent_turns=6,           # minimum exact recent messages kept
    sleep_pressure_threshold=24.0, # auto-sleep trigger threshold
    recall_top_k=5,                # max deduplicated memories injected
)

chat = EndlessChat(base_url="http://127.0.0.1:1234/v1", model="qwen/qwen3-8b", context_manager=ctx)
res = chat.ask("What is my project deadline?")
print(res["reply"], res["stats"])
```

### 3. Top-2 Logit Visibility & Softmax Early-Exit (`wavememory.visibility`)
```python
import numpy as np
from wavememory import fast_decode_step, logit_visibility

# O(V) decode step: skips 152K-vocab exp()/softmax whenever (z1 - z2) / T >= 6.0 (~82% of tokens)
# and emits `abstain=True` when top-2 visibility V = 1 - exp(-(z1 - z2)) drops below threshold.
step = fast_decode_step(logits_1d, gap_threshold=6.0, abstain_threshold=0.85)
if step["abstain"]:
    hits = mem.recall(current_text, top_k=3)
```
> **Honest note on `--visibility-gate`:** In live tests on `qwen/qwen3-8b`, top-2 visibility (`V_min`) matched full 152K-softmax AUROC (`0.869` vs `0.864`) and saved 100% of unnecessary RAG calls on known facts, catching 80% of private-fact hallucinations. However, models can still hallucinate *confidently* on strong pretraining defaults (e.g. guessing port `5432` for Postgres with `V = 1.0`). Keep `--visibility-gate 0` (always recall) for personal memory accuracy; enable `--visibility-gate 0.95` when gating expensive external RAG or escalating from a small model to a large model.

---

## Docker

```bash
docker build -t wavememory .
docker run -p 1235:1235 -v wavememory_data:/data \
  -e UPSTREAM=http://host.docker.internal:1234/v1 \
  -e CONTEXT=auto \
  -e MEMORY_SIZE=medium \
  -e ISOLATE_CHATS=shared \
  wavememory
```

---

## Examples (`examples/`)

- `examples/rag_basic.py` — directional pairs, role binding, and sleep consolidation.
- `examples/sleep_overflow.py` — minimal `SleepContextManager` overflow demo.
- `examples/long_dialog_showcase.py` — realistic 50-turn developer conversation under a tight 2048-token window (shows token savings, evictions, auto-sleep cycles, and recall of 40-turn-old facts).
- `examples/coding_agent_memory.py` — coding agent memory with full function-level code chunks (`file:lines` metadata), branch isolation, directional `symptom -> fix` lookup, CI-log sleep pruning, `.wmem` reload, and chunked vs monolith file comparison.
- `examples/multi_agent_workflow.py` — Architect → Coder → Reviewer team sharing one 10 MB crystal (`global` specs & handoffs + private per-agent namespaces + directional security rules).
- `examples/proxy_lmstudio.py` — `EndlessChat` client for LM Studio / Ollama.
- `examples/live_lmstudio_cycle.py` — full live cycle against LM Studio (`ctx=1024`, SSE streaming, overflow, restart).

---

## License

This project is distributed under the **GNU General Public License v3.0 (GNU GPLv3)** for open research and open-source projects — Copyright (C) 2026 Igor Kriusov (`kriusovia@gmail.com`). See [`LICENSE`](https://github.com/Volk-Arch/wavememory/blob/main/LICENSE) and [`NOTICE`](https://github.com/Volk-Arch/wavememory/blob/main/NOTICE).

If you want to use the architecture or code in closed-source commercial projects without disclosing source code, please contact the author: `kriusovia@gmail.com`.

> *Этот проект распространяется под лицензией GNU GPLv3 для открытых исследований и open-source проектов. Если вы хотите использовать архитектуру или код в закрытых коммерческих проектах без раскрытия исходного кода, свяжитесь с автором: `kriusovia@gmail.com`.*


