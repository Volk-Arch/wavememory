---
name: wavememory
description: Persistent self-consolidating long-term memory across sessions using WaveMemory MCP (`remember` and `recall`). Use at the start of tasks, after architectural decisions or bug fixes, and whenever recalling cross-session context, cause-to-effect chains, or bridges between two topics.
---

# WaveMemory Agent Skill

You have access to the `wavememory` MCP server with two tools: **`recall`** and **`remember`**.
Chunking, directed chaining, 2-hop transitivity, deja vu recognition, sleep consolidation, and persistence happen automatically — do not try to manage them manually.

## When to call `recall`

1. **At the start of a task or unfamiliar module** — call `recall(query="<topic or file>")` to load prior decisions, invariants, and past fixes for this project.
2. **When adapting a pattern from X to Y** (*"like auth, but for payment"*) — call `recall(query="<pattern for Y>", exclude=["<X>"])` so the anchor term `X` does not dominate retrieval.
3. **When looking for how two topics/modules connect** — call `recall(between=["<concept A>", "<concept B>"])` to intersect both wave clouds and surface bridging notes.

## When to call `remember`

1. **After fixing a non-trivial bug** — call `remember(text="<root cause and fix with file:lines>", cause="<error symptom>")` so future occurrences of the symptom surface the fix directly (and through 2-hop chains).
2. **After agreeing on an architectural decision, convention, or user preference** — call `remember(text="<concise decision>")` (pass `namespace="global"` for user preferences that apply across all repositories).
3. **When ingesting a long spec or key code block** — pass the full text directly to `remember(text=...)`; long inputs are automatically split into a linked chain of chunks.

## Namespaces (project isolation + shared global)

- **Always pass `namespace="<workspace_folder_name>"`** (from your current working directory, e.g. `"Commit_Labs"`, `"wavememory"`) on project-specific `remember` and `recall` calls — IDEs like VS Code/Cline often spawn MCP servers from their install directory instead of the repository root.
- **Use `namespace="global"`** for cross-project user preferences (language, formatting, workflow rules). Every `recall` automatically includes `global` alongside the requested project namespace.

## Guidelines

- Keep memories concise and factual (avoid saving transient greetings or raw terminal noise).
- Check `confidence` in `recall` results: if low, ask the user or verify against the codebase rather than guessing.
