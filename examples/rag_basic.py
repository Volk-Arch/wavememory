"""Example 1: Directed O(1) semantic holographic memory (LM Studio / Ollama /v1/embeddings or custom embedder)."""
import os
from wavememory import HolographicMemory, OpenAIEmbedder

emb = OpenAIEmbedder(os.environ.get("EMBED_URL", "http://127.0.0.1:1234/v1"))
mem = HolographicMemory(embedder=emb, size="medium")  # ~10 MB RAM

# Directional causal links: A -> B != B -> A
mem.remember_pair("low tide in the bay", "flat boats glide over shallow water")
mem.remember_pair("fog horn sounds", "ships slow down near the lighthouse")
print("Forward:", mem.predict_next("low tide in the bay", [
    "flat boats glide over shallow water",
    "ships slow down near the lighthouse",
]))
print("Reverse (near zero):", mem.predict_next("flat boats glide over shallow water", [
    "low tide in the bay",
    "fog horn sounds",
]))

# Role-aware associative recall + sleep consolidation
mem.add("cat chases fox in the garden", salience=1.5)
mem.add("fox chases cat in the garden", salience=1.5)
mem.add("Important: project Aurora-9 deadline is Friday", salience=1.8)
mem.sleep(hours=8.0)

print("Role query:", mem.recall("fox chases cat in the garden", top_k=2))
print("Fact recall:", mem.recall("when is Aurora-9 deadline?", top_k=1))
