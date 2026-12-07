"""Example 3: Drop-in EndlessChat over a local LM Studio / Ollama server."""
from wavememory import EndlessChat, HolographicMemory, SleepContextManager

chat = EndlessChat(
    base_url="http://127.0.0.1:1234/v1",
    model="qwen/qwen3-8b",
    context_manager=SleepContextManager(
        memory=HolographicMemory(size="medium", auto_grow=True),
        context_limit=8192,
    ),
)

res = chat.ask("Remember: my project is Aurora-9 and the deadline is Friday.")
print("Reply:", res["reply"])
print("Stats:", res["stats"])
