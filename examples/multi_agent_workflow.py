"""Example 7: Multi-Agent Team Sharing One 10 MB WaveMemory (Architect -> Coder -> Reviewer).

Shows how specialized agents collaborate cleanly without passing giant chat transcripts around:
  - `global` namespace: shared project specification & security policies visible to all agents.
  - `agent:architect`, `agent:coder`, `agent:reviewer`: private scratchpads isolated per agent.
  - Handoff: Coder publishes finalized patches to `global` (with `meta={"file", "lines"}`),
    while noisy intermediate debugging notes stay in `agent:coder` and get pruned on `sleep()`.
  - Reviewer uses directional memory (`anti-pattern -> review checklist fix`) to catch regressions.

Run:
    python examples/multi_agent_workflow.py
"""
from __future__ import annotations

import os
import time

from wavememory import HolographicMemory, OpenAIEmbedder


def main() -> None:
    t0 = time.perf_counter()
    emb = OpenAIEmbedder(os.environ.get("EMBED_URL", "http://127.0.0.1:1234/v1"))
    mem = HolographicMemory(embedder=emb, size="medium")  # One shared 10 MB crystal for the whole agent team

    # 1. Architect defines shared specs (`global`) + keeps rough brainstorming private (`agent:architect`)
    mem.add(
        "Spec: Password reset tokens must be 32-byte URL-safe random values, stored as SHA-256 hashes, valid for 20 minutes.",
        role="spec",
        salience=2.2,
        namespace="global",
        meta={"owner": "architect", "doc": "ADR-014"},
    )
    mem.add(
        "Spec: Rate-limit POST /auth/reset-password to 5 requests per IP per 15 minutes.",
        role="spec",
        salience=2.2,
        namespace="global",
        meta={"owner": "architect", "doc": "ADR-014"},
    )
    mem.add(
        "Architect rough idea: maybe evaluate passkeys in Q4 after mobile app redesign.",
        role="draft",
        salience=0.6,
        namespace="agent:architect",
    )

    # 2. Coder recalls only relevant shared specs, implements code, logs noisy trial runs in private namespace
    coder_brief = mem.recall("password reset token hash TTL rate limit", top_k=3, namespace="agent:coder")
    print("[1] Coder brief pulled from shared memory:")
    for item in coder_brief:
        print(f"    ({item['namespace']}, score={item['score']}) {item['text']}")

    # Coder writes diverse one-off debugging notes into its own private namespace
    debug_notes = [
        "trying mock smtp listener on localhost port",
        "checking pytest fixture teardown order",
        "restarting uvicorn reload watcher after typo",
        "verifying env file loader path on windows",
        "inspecting temporary sqlite journal lock",
    ]
    for i in range(25):
        mem.add(
            f"Debug note {i + 1}: {debug_notes[i % len(debug_notes)]} step_{i + 100} token_{i * 17}",
            role="debug",
            salience=0.45,
            namespace="agent:coder",
        )

    # Coder promotes the final clean diff summary + code snippet to `global` for handoff to Reviewer
    mem.add(
        "[auth/reset.py:18-39 create_reset_token] Generates secrets.token_urlsafe(32), stores sha256(token) in DB with 20m expiry.\n"
        "def create_reset_token(user_id: int, db) -> str:\n"
        "    raw = secrets.token_urlsafe(32)\n"
        "    digest = hashlib.sha256(raw.encode()).hexdigest()\n"
        "    db.save_reset_hash(user_id, digest, ttl_seconds=1200)\n"
        "    return raw",
        role="patch",
        salience=2.0,
        namespace="global",
        meta={"owner": "coder", "file": "auth/reset.py", "lines": "18-39"},
    )

    # 3. Reviewer keeps directional security rules (`anti-pattern -> required fix`)
    security_rules = [
        ("storing raw password reset token in database", "hash token with SHA-256 before persistence"),
        ("comparing secret tokens with == operator", "use hmac.compare_digest to prevent timing attacks"),
        ("missing rate limit on password reset endpoint", "enforce 5 req / 15m per IP via Redis sliding window"),
    ]
    for antipattern, fix in security_rules:
        mem.remember_pair(antipattern, fix, weight=1.6)

    # End-of-day consolidation: noisy coder debug attempts disappear, specs & patches stay intact
    s = mem.sleep(hours=8.0)
    print(f"\n[2] After overnight sleep: pruned={s['pruned']} noisy notes, kept={s['kept']} high-value items")

    # 4. Reviewer inspects the handoff (sees global specs + coder patch, zero noise from coder or architect drafts!)
    review_ctx = mem.recall(
        "review auth/reset.py create_reset_token SHA-256 TTL rate limit",
        top_k=4,
        namespace="agent:reviewer",
    )
    print("\n[3] Reviewer receives clean, isolated handoff context:")
    for r in review_ctx:
        owner = (r["meta"] or {}).get("owner", "-")
        first_line = r["text"].splitlines()[0]
        print(f"    (score={r['score']}, ns={r['namespace']}, owner={owner}) {first_line}")

    has_architect_draft = any("passkeys in Q4" in r["text"] for r in review_ctx)
    has_coder_noise = any("mock SMTP" in r["text"] for r in review_ctx)
    print(f"    Leaked architect private draft? {has_architect_draft} | Leaked coder debug noise? {has_coder_noise}")

    # Directional security checklist check
    fixes = [f for _, f in security_rules]
    rec = mem.predict_next("comparing secret tokens with == operator", fixes, top_k=1)
    print(f"\n[4] Reviewer directional rule lookup:")
    print(f"    Anti-pattern: 'comparing secret tokens with == operator'")
    print(f"    Suggested fix: {rec[0][0]!r} (score={rec[0][1]:.3f})")

    st = mem.stats()
    print(f"\nShared team memory footprint: {st['memory_kb'] / 1024:.2f} MB RAM | runtime: {(time.perf_counter() - t0):.2f} s")


if __name__ == "__main__":
    main()
