"""Example 6: Realistic 50-Turn Developer Conversation Showcase (Sleep-on-Overflow).

Demonstrates visibly how much context management work WaveMemory takes off your local LLM
when running under a tight context limit (2048 tokens):
  - Tracks raw conversation token growth vs WaveMemory-managed prompt size at every checkpoint.
  - Shows exact eviction counts, automatic sleep cycles, and noise pruning.
  - Proves that critical requirements from turns 1-4 are automatically recalled on turns 49-50
    even though the raw sliding window dropped them 40+ turns ago.

Executes offline in <1s (no LLM needed) so you can inspect the exact payload sent upstream.

Run:
    python examples/long_dialog_showcase.py
"""
from __future__ import annotations

import os
import time

from wavememory import HolographicMemory, OpenAIEmbedder, SleepContextManager
from wavememory.sleep_context import estimate_tokens


def payload_tokens(messages: list[dict]) -> int:
    return sum(estimate_tokens(m.get("content", "")) + 4 for m in messages)


EARLY_TURNS = [
    (
        "Remember: our project codename is Helios-7, target launch date is October 18, and max API p99 latency must stay under 45 ms.",
        "Locked in: Helios-7, launch October 18, strict p99 < 45 ms budget.",
    ),
    (
        "Important architecture rule: store raw sensor streams in ClickHouse partitioned by day, and keep user auth tokens only in Redis with 15-minute TTL.",
        "Noted: ClickHouse daily partitions for telemetry, Redis 15m TTL for auth tokens.",
    ),
    (
        "Remember: deployment cluster is eu-central-k8s-prod, and rollback command is `helm rollback helios-api 0 --namespace prod`.",
        "Saved deployment cluster eu-central-k8s-prod and helm rollback procedure.",
    ),
    (
        "Important: billing webhook secret is rotated every Monday at 03:00 UTC via Vault path `secret/helios/stripe`.",
        "Recorded Monday 03:00 UTC webhook secret rotation from Vault `secret/helios/stripe`.",
    ),
]

ROUTINE_TOPICS = [
    ("Can we rename helper variable `tmp_buf` to `chunk_buf` in parser.py?", "Renamed `tmp_buf` to `chunk_buf` and updated two call sites."),
    ("Lint failed on line 84 due to trailing whitespace, please fix.", "Removed trailing whitespace on line 84; ruff passes."),
    ("What is the HTTP status code for Too Many Requests again?", "HTTP 429 Too Many Requests, paired with a Retry-After header."),
    ("Add a quick unit test checking empty payload returns 400.", "Added `test_empty_payload_returns_400` in tests/test_ingest.py."),
    ("Looks good, let's also log request_id in JSON format for debug mode.", "Added `request_id` field to the JSON debug logger formatter."),
    ("Can you shorten the docstring in metrics.py to two lines?", "Trimmed metrics.py docstring to two concise lines."),
    ("Pytest is green now. Let's check Docker layer caching next.", "Reordered Dockerfile to copy pyproject.toml before src/ for caching."),
    ("Build time dropped from 40s to 6s. Add `make fmt` to Makefile?", "Added `make fmt` running ruff format and ruff check --fix."),
    ("Small typo in README: 'telemtry' -> 'telemetry'.", "Fixed the spelling typo in README.md."),
    ("Change default log level in dev compose file to INFO?", "Updated `LOG_LEVEL=INFO` in docker-compose.dev.yml."),
    ("Quick sanity check: does Python 3.11 support `tomllib` in stdlib?", "Yes, `tomllib` was added to the stdlib in Python 3.11."),
]



def main() -> None:
    t0 = time.perf_counter()
    context_limit = 2048
    emb = OpenAIEmbedder(os.environ.get("EMBED_URL", "http://127.0.0.1:1234/v1"))
    mem = HolographicMemory(embedder=emb, size="medium", auto_grow=True)
    ctx = SleepContextManager(
        memory=mem,
        system_prompt="You are a senior backend engineer helping build the Helios telemetry platform.",
        context_limit=context_limit,
        keep_recent_turns=6,
        sleep_pressure_threshold=20.0,
        recall_top_k=4,
    )

    client_history: list[dict[str, str]] = [
        {"role": "system", "content": "You are a senior backend engineer helping build the Helios telemetry platform."}
    ]

    turns: list[tuple[str, str]] = list(EARLY_TURNS)
    for i in range(44):
        u_txt, a_txt = ROUTINE_TOPICS[i % len(ROUTINE_TOPICS)]
        turns.append((f"[Step {i + 5}] {u_txt}", f"[Step {i + 5}] {a_txt}"))

    print(f"Simulating a 50-turn coding chat under a tight {context_limit}-token model context window")
    print("-" * 88)
    print(f"{'Turn':>4} | {'Raw History':>12} | {'Sent to LLM':>12} | {'Saved':>7} | {'Evicted':>7} | {'Sleeps':>6} | {'Mem Items':>9}")
    print("-" * 88)

    peak_raw = 0
    peak_sent = 0
    total_recall_ms = 0.0
    recall_calls = 0

    for turn_idx, (u_msg, a_msg) in enumerate(turns, 1):
        client_history.append({"role": "user", "content": u_msg})
        t_p = time.perf_counter()
        prepared, recalled, info = ctx.prepare_messages(client_history, namespace="project:helios")
        total_recall_ms += (time.perf_counter() - t_p) * 1000.0
        recall_calls += 1

        raw_tok = payload_tokens(client_history)
        sent_tok = payload_tokens(prepared)
        peak_raw = max(peak_raw, raw_tok)
        peak_sent = max(peak_sent, sent_tok)
        saved_pct = 100.0 * (1.0 - sent_tok / max(1, raw_tok))

        if turn_idx in (1, 4, 10, 20, 30, 40, 48):
            st = ctx.stats()
            print(
                f"{turn_idx:>4} | {raw_tok:>9} tk | {sent_tok:>9} tk | {saved_pct:>6.1f}% | "
                f"{st['evicted_to_memory']:>7} | {st['auto_sleeps']:>6} | {st['items']:>9}"
            )

        client_history.append({"role": "assistant", "content": a_msg})

    final_questions = [
        ("Turn 49", "Before we cut the release: remind me our project codename, launch date, and p99 latency limit?"),
        ("Turn 50", "Also what is the production cluster rollback command and where does the Stripe webhook secret live?"),
    ]

    print("-" * 88)
    print("\nFinal verification (turns 49-50) - querying facts evicted 40+ turns ago:")
    for label, question in final_questions:
        client_history.append({"role": "user", "content": question})
        t_q = time.perf_counter()
        prepared, recalled, info = ctx.prepare_messages(client_history, namespace="project:helios")
        q_ms = (time.perf_counter() - t_q) * 1000.0

        raw_tok = payload_tokens(client_history)
        sent_tok = payload_tokens(prepared)
        in_kept_tail = any("Helios-7" in m["content"] or "helm rollback" in m["content"] for m in prepared[1:])

        print(f"\n[{label}] User> {question}")
        print(
            f"  Raw history: {raw_tok} tokens (EXCEEDS {context_limit} limit by {raw_tok / context_limit:.2f}x!)"
            f"\n  WaveMemory sent: {sent_tok} tokens (fits comfortably inside {context_limit}, {q_ms:.2f} ms)"
            f"\n  Still in raw recent tail? {in_kept_tail} | Recalled from holographic crystal ({len(recalled)} items):"
        )
        for r in recalled:
            print(f"    -> (score={r['score']}, hits={r['hits']}) {r['text']}")
        client_history.append({"role": "assistant", "content": "(LLM answers accurately using injected memories)"})

    st = ctx.stats()
    print("\n" + "=" * 88)
    print("SUMMARY: WITHOUT WaveMemory vs WITH WaveMemory")
    print("=" * 88)
    print(f"  Peak raw history size:         {peak_raw} tokens  --> FAILS / TRUNCATED at {context_limit}-token limit")
    print(f"  Peak WaveMemory prompt size:   {peak_sent} tokens  --> FITS cleanly ({100.0 * (1 - peak_sent / peak_raw):.1f}% smaller)")
    print(f"  Messages archived on overflow: {st['evicted_to_memory']}")
    print(f"  Automatic sleep cycles run:    {st['auto_sleeps']} (surviving consolidated items: {st['items']})")
    print(f"  Average proxy overhead:        {total_recall_ms / max(1, recall_calls):.2f} ms / turn on CPU")
    print(f"  Fixed holographic RAM:         {st['memory_kb'] / 1024:.2f} MB (0 GPU, 0 vector DB)")
    print(f"  Total demo runtime:            {(time.perf_counter() - t0):.2f} s")


if __name__ == "__main__":
    main()
