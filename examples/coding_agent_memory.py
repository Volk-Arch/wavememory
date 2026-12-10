"""Example 5: Coding Agent Long-Term Memory (code chunks, bug->fix rules, branch isolation).

Shows how much work WaveMemory handles for a local coding agent (Cline / Continue / custom agent):
  1. Stores full function-level code chunks with `meta={"file", "lines", "symbol"}` (no truncation).
  2. Stores directional debugging rules (`symptom -> fix`, so `A -> B != B -> A`).
  3. Isolates parallel git branches via `namespace` while sharing `global` architecture invariants.
  4. Prunes noisy CI/linter logs during `sleep()` while preserving critical code contracts.
  5. Survives restart via `.wmem` persistence and compares function chunks vs a giant raw file.

Run:
    python examples/coding_agent_memory.py
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from wavememory import HolographicMemory, OpenAIEmbedder
from wavememory.sleep_context import estimate_tokens


CODE_CHUNKS = [
    {
        "file": "services/auth/jwt_guard.py",
        "symbol": "verify_access_token",
        "lines": "41-66",
        "summary": "JWT access token verification with leeway=15s and mandatory kid header check.",
        "code": (
            "def verify_access_token(token: str, jwks: dict) -> dict:\n"
            "    header = jwt.get_unverified_header(token)\n"
            "    kid = header.get('kid')\n"
            "    if not kid or kid not in jwks:\n"
            "        raise AuthError('unknown_kid')\n"
            "    return jwt.decode(\n"
            "        token, jwks[kid], algorithms=['RS256'],\n"
            "        audience='api-gateway', leeway=15,\n"
            "    )"
        ),
    },
    {
        "file": "services/billing/stripe_webhook.py",
        "symbol": "handle_invoice_paid",
        "lines": "88-115",
        "summary": "Stripe invoice.paid webhook handler with Redis idempotency key (TTL 72h).",
        "code": (
            "def handle_invoice_paid(event: dict, redis_cli, db) -> str:\n"
            "    idem_key = f\"stripe:evt:{event['id']}\"\n"
            "    if not redis_cli.set(idem_key, '1', nx=True, ex=72 * 3600):\n"
            "        return 'duplicate_ignored'\n"
            "    sub_id = event['data']['object']['subscription']\n"
            "    db.activate_subscription(sub_id, paid_at=event['created'])\n"
            "    return 'activated'"
        ),
    },
    {
        "file": "services/ws/gateway.py",
        "symbol": "broadcast_order_update",
        "lines": "130-154",
        "summary": "WebSocket broadcast uses bounded asyncio.Queue(maxsize=256) to prevent slow-client OOM.",
        "code": (
            "async def broadcast_order_update(clients: set, payload: bytes) -> int:\n"
            "    dropped = 0\n"
            "    for cli in list(clients):\n"
            "        try:\n"
            "            cli.send_queue.put_nowait(payload)\n"
            "        except asyncio.QueueFull:\n"
            "            dropped += 1\n"
            "            await cli.close(code=1013, reason='slow_consumer')\n"
            "    return dropped"
        ),
    },
    {
        "file": "services/db/pool.py",
        "symbol": "get_pg_pool",
        "lines": "12-34",
        "summary": "PostgreSQL asyncpg pool configured with max_size=20 and statement_timeout=5000ms.",
        "code": (
            "async def get_pg_pool(dsn: str):\n"
            "    return await asyncpg.create_pool(\n"
            "        dsn=dsn, min_size=4, max_size=20,\n"
            "        server_settings={'statement_timeout': '5000'},\n"
            "    )"
        ),
    },
]


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")



def seed_memory(mem: HolographicMemory) -> tuple[int, list[tuple[str, str]]]:
    section("1. Seeding project invariants, code chunks, and task branches")
    invariants = [
        "Rule: never run SQL migrations inside HTTP request handlers; use alembic CLI job.",
        "Rule: all payment webhooks must check Redis idempotency key with nx=True before DB write.",
        "Rule: JWT validation must enforce RS256 and reject tokens without a known kid header.",
    ]
    for rule in invariants:
        mem.add(rule, role="rule", salience=2.2, namespace="global", meta={"kind": "invariant"})

    # Store full function-level chunks (WaveMemory stores the FULL string without truncation!)
    for ch in CODE_CHUNKS:
        chunk_text = f"[{ch['file']}:{ch['lines']} {ch['symbol']}] {ch['summary']}\n{ch['code']}"
        mem.add(
            chunk_text,
            role="code",
            salience=1.9,
            namespace="global",
            meta={"file": ch["file"], "lines": ch["lines"], "symbol": ch["symbol"]},
        )

    # Branch-specific working memories (isolated per feature branch!)
    mem.add(
        "Branch feat/oauth-refresh: refresh token rotation failed on Safari because SameSite=Strict dropped cookie on 302 redirect; switched to SameSite=Lax.",
        role="decision",
        salience=2.0,
        namespace="branch:feat/oauth-refresh",
        meta={"file": "services/auth/cookies.py", "lines": "19-28"},
    )
    mem.add(
        "Branch feat/stripe-proration: switched proration_behavior to 'create_prorations' and verified webhook invoice.paid handles duplicate retries.",
        role="decision",
        salience=2.0,
        namespace="branch:feat/stripe-proration",
        meta={"file": "services/billing/stripe_webhook.py", "lines": "88-115"},
    )

    # Directional debugging knowledge: symptom -> fix (A -> B != B -> A)
    debug_pairs = [
        ("AuthError unknown_kid after key rotation", "refresh JWKS cache with 60s TTL fallback in services/auth/jwt_guard.py"),
        ("WebSocket gateway RSS memory grows unbounded", "enforce bounded asyncio.Queue maxsize=256 and close slow_consumer 1013"),
        ("asyncpg TooManyConnectionsError under load", "keep pool max_size=20 and enable pgbouncer transaction pooling"),
        ("duplicate subscription activation in billing", "check Redis idempotency key stripe:evt:{id} with nx=True before DB update"),
    ]
    for symptom, fix in debug_pairs:
        mem.remember_pair(symptom, fix, weight=1.5)

    # Flood memory with 60 diverse one-off CI/linter/console logs (typical in real coding sessions)
    noise_templates = [
        "linter warning in module_{i}.py: unused local variable tmp_{i}",
        "docker build step {i}: cached layer sha256_{i}a9f skipped",
        "dev server hot-reload #{i}: restarted worker pid {pid}",
        "local test run #{i}: suite_{i} completed with 0 failures",
        "git status check #{i}: untracked scratch file notes_{i}.txt",
        "formatter pass #{i}: reformatted whitespace in helper_{i}.py",
    ]
    raw_history_tokens = sum(estimate_tokens(r) for r in invariants)
    raw_history_tokens += sum(estimate_tokens(c["code"] + c["summary"]) for c in CODE_CHUNKS)
    for i in range(60):
        noise = noise_templates[i % len(noise_templates)].format(i=i + 1, pid=4000 + i)
        raw_history_tokens += estimate_tokens(noise)
        mem.add(noise, role="log", salience=0.45, namespace="branch:feat/oauth-refresh")

    print(f"Before sleep: {mem.stats()}")
    print(f"Raw accumulated session history: ~{raw_history_tokens} tokens")
    return raw_history_tokens, debug_pairs


def main() -> None:
    t0_all = time.perf_counter()
    emb = OpenAIEmbedder(os.environ.get("EMBED_URL", "http://127.0.0.1:1234/v1"))
    mem = HolographicMemory(embedder=emb, size="medium", auto_grow=True)  # ~10 MB fixed RAM
    raw_history_tokens, debug_pairs = seed_memory(mem)

    # 2. Automatic sleep consolidation: prune CI noise, keep code & rules
    section("2. Sleep consolidation (2 x 8h) - pruning noisy build logs")
    s1 = mem.sleep(hours=8.0)
    s2 = mem.sleep(hours=8.0)
    print(f"Sleep #1: pruned={s1['pruned']}, kept={s1['kept']}")
    print(f"Sleep #2: pruned={s2['pruned']}, kept={s2['kept']}")
    print(f"Fixed crystal RAM: {mem.stats()['memory_kb'] / 1024:.2f} MB (unchanged!)")

    # 3. Persist to disk & restart agent (brand new process / next day)
    section("3. Restarting coding agent from disk (.wmem)")
    with tempfile.TemporaryDirectory() as tmp:
        wmem_path = Path(tmp) / "project_agent.wmem"
        disk_bytes = mem.save(wmem_path)
        reloaded = HolographicMemory.load(wmem_path, embedder=emb)
        print(f"Saved {wmem_path.name}: {disk_bytes / 1024:.1f} KB on disk -> reloaded {reloaded.stats()['items']} items.")

        # 4. Agent receives a new bug report in branch feat/oauth-refresh
        section("4. Agent query: full code chunk + file:lines + branch isolation")
        bug_query = "Safari refresh token cookie fails on redirect and JWT unknown_kid error"
        t_q = time.perf_counter()
        hits = reloaded.recall(bug_query, top_k=3, namespace="branch:feat/oauth-refresh", include_global=True)
        q_ms = (time.perf_counter() - t_q) * 1000.0

        injected_tokens = sum(estimate_tokens(h["text"]) for h in hits)
        print(f"Query: {bug_query!r}")
        print(f"Latency: {q_ms:.2f} ms | Returned {len(hits)} full chunks (~{injected_tokens} tokens vs ~{raw_history_tokens} raw)")
        print(f"Context savings: {100.0 * (1.0 - injected_tokens / max(1, raw_history_tokens)):.1f}%\n")
        for idx, h in enumerate(hits, 1):
            meta = h["meta"] or {}
            loc = f"{meta.get('file', '-')}:{meta.get('lines', '-')}"
            print(f"  [{idx}] score={h['score']} ns={h['namespace']} loc={loc}")
            lines = h["text"].splitlines()
            for line in lines[:6]:
                print(f"      {line}")
            if len(lines) > 6:
                print(f"      ... ({len(lines)} total lines preserved intact)")

        leaked = any("proration_behavior" in h["text"] for h in hits)
        print(f"\nBranch isolation check (Stripe note leaked into OAuth?): {leaked} (expected: False)")

        # 5. Directional root-cause -> fix lookup (A -> B != B -> A)
        section("5. Directional bug -> fix lookup (causal direction preserved)")
        fixes = [f for _, f in debug_pairs]
        symptoms = [s for s, _ in debug_pairs]
        fwd = reloaded.predict_next("WebSocket gateway RSS memory grows unbounded", fixes, top_k=2)
        rev = reloaded.predict_next(fixes[1], symptoms, top_k=2)
        print(f"Forward  (symptom -> fix): {fwd[0][0]!r} (score={fwd[0][1]:.3f})")
        print(f"Reverse  (fix -> symptom): {rev[0][0]!r} (score={rev[0][1]:.3f})  <-- near zero!")

        # 6. Built-in add_document(): automatic chunking with preserved directed chain + neighbors
        section("6. Built-in add_document(): auto-chunking with directed chain (chunk[i] -> chunk[i+1])")
        giant_file = "\n\n".join(
            f"# {c['summary']}\n{c['code']}" for c in CODE_CHUNKS
        ) + "\n\n" + "\n".join(
            f"# filler utility {i}\ndef util_{i}(x): return x + {i}" for i in range(60)
        )
        demo_doc = HolographicMemory(embedder=emb, size="medium")
        doc_ids = demo_doc.add_document(
            giant_file,
            source="services/monolith.py",
            chunk_tokens=140,
            overlap_tokens=25,
            salience=1.8,
        )
        demo_monolith = HolographicMemory(embedder=emb, size="medium")
        demo_monolith.add(giant_file)

        q_code = "Redis idempotency key stripe invoice paid webhook"
        r_doc = demo_doc.recall(q_code, top_k=1, expand_neighbors=1)
        r_mono = demo_monolith.recall(q_code, top_k=1)

        by_id = {it.item_id: it.text for it in demo_doc._items}
        c0, c1 = by_id[doc_ids[0]], by_id[doc_ids[1]]
        all_texts = [by_id[cid] for cid in doc_ids]
        fwd_chain = demo_doc.predict_next(c0, all_texts, top_k=1)
        rev_chain = demo_doc.predict_next(c1, [c0], top_k=1)

        print(f"Query: {q_code!r}")
        print(
            f"  add_document() ({len(doc_ids)} linked chunks): score={r_doc[0]['score']:.4f} | "
            f"chunk={r_doc[0]['meta']['chunk'] + 1}/{r_doc[0]['meta']['total_chunks']} | "
            f"returned {estimate_tokens(r_doc[0]['text'])} tokens | "
            f"expanded neighbors={len(r_doc[0].get('neighbors', []))}"
        )
        print(
            f"  Directed chain integrity: chunk[0]->chunk[1]={fwd_chain[0][1]:.3f} | "
            f"reverse chunk[1]->chunk[0]={rev_chain[0][1]:.3f} (direction preserved!)"
        )
        mono_score = r_mono[0]["score"] if r_mono else 0.0
        mono_toks = estimate_tokens(r_mono[0]["text"]) if r_mono else 0
        print(
            f"  Raw unchunked monolith: score={mono_score:.4f} | "
            f"returned {mono_toks} tokens (signal diluted across 60 unrelated functions)"
        )

    print(f"\nDone in {(time.perf_counter() - t0_all):.2f}s.")


if __name__ == "__main__":
    main()

