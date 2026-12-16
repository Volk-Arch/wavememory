<!-- DRAFT note for author (remove before posting):
     "independent test" numbers below were verified by a live run on 2026-12-16 with the
     built-in MiniLM 384d (17 facts, MCP server v0.3.6): 8/8 OOD rejected, 5/5 working
     queries found, 3/3 symptom->fix ranked #1 (incl. cross-lingual), sleep 37->4.
     The project bench was run by me on 2026-12-16 (python -m wavememory.bench
     --embed-url local, MiniLM): all checks PASS, output saved in articles/bench_run_minilm.txt.
     README's AUROC 1.0 and "10/16 top-1" are NOT produced by this bench — excluded here.
     Demo scenes are real output of examples/demo_transcript.py. -->

# Show HN: WaveMemory – local memory for AI agents that sleeps, forgets noise, and says "I don't know"

Hi HN. I built WaveMemory because my coding assistant wakes up with amnesia every new chat: it forgets yesterday's bug, the decisions we made, and the fix we spent two hours on. I wanted memory that behaves more like a brain — keeps what matters, forgets the noise, recognizes things in new words, and honestly says "I don't know" instead of making things up.

It's a local MCP server (works with Claude Desktop/Code, Cursor, Windsurf, Cline) with two tools: `remember` and `recall`. No cloud, no API keys, no Docker, no vector DB, no PyTorch — built-in multilingual ONNX embeddings on CPU, everything in one file. Install is `pip install wavememory` plus three lines of MCP config.

What makes it different from a similarity search:

- **Recall by symptom, not keywords.** You store a fix linked to its symptom (`cause`). Later you describe the bug in your own words — even in another language — and it surfaces the exact past fix. In my independent test (built-in MiniLM, 17 facts), free paraphrases and a cross-lingual query (English symptom, Russian question) all ranked the fix #1.
- **Honest abstention.** Ask something it never stored (a borscht recipe, Tesla stock price, React hooks) and it returns "not in memory" instead of a confident hallucination. 8/8 out-of-domain queries rejected in my test.
- **Sleep and forgetting.** Overnight it consolidates and prunes one-off chatter while keeping important/recalled facts. In the demo, 37 entries became 4 after an auto-sleep; the important fact survived, the noise ("ok", "thanks") was forgotten.

There's a text-only demo narrated from the AI's point of view that reproduces all of this with one command: `python examples/demo_transcript.py` (add `--lang en` for English).

Honest limits: for billions of documents FAISS/HNSW is faster and more accurate — this is for local/edge agents (directional links, fixed RAM footprint, noise forgetting). The lightweight built-in MiniLM sometimes misses abbreviation↔paraphrase links (a stronger local embedder like nomic via LM Studio/Ollama does better, and the server auto-detects it). Licensed GPLv3, with a commercial option.

I ran the project bench myself (`python -m wavememory.bench --embed-url local`, built-in MiniLM) — all checks pass: 20/20 forward directional recall with 0/20 false reverses, 2-hop transitivity 36/40, cloud-bridge 20/20, sleep pruned 40/40 noise items (3 important kept of 43), a forgotten fact recognized by paraphrase (deja vu, z=21.6), role binding (cat chases fox ≠ fox chases cat), project isolation with no leaks, and honest abstention on borscht.

- GitHub: https://github.com/Volk-Arch/wavememory
- PyPI: https://pypi.org/project/wavememory/
- DOI: https://doi.org/10.5281/zenodo.25250708

Would love feedback on what's missing — especially from people running local agents who feel the amnesia tax.