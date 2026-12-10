"""Example 2: Sleep-on-Overflow context manager (keeps fresh turns exact, consolidates overflow)."""
import os
from wavememory import HolographicMemory, OpenAIEmbedder, SleepContextManager

emb = OpenAIEmbedder(os.environ.get("EMBED_URL", "http://127.0.0.1:1234/v1"))
ctx = SleepContextManager(
    memory=HolographicMemory(embedder=emb, size="small", auto_grow=True),
    context_limit=400,  # tiny demo limit to trigger overflow immediately
    keep_recent_turns=4,
)

ctx.push("user", "Remember: project Aurora-9 deadline is Friday.")
ctx.push("assistant", "Got it, Aurora-9 deadline is Friday.")

for i in range(25):
    ctx.push("user", f"Routine status update #{i} about minor UI tweaks.")
    ctx.push("assistant", f"Logged update #{i}.")

print("Still in raw sliding window?", any("Aurora-9" in m["content"] for m in ctx.window))
messages, recalled = ctx.build_messages("What is my project name and deadline?")
print("Recalled from WaveMemory:", recalled[0]["text"], "| stats:", ctx.stats())
