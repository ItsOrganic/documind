"""Version 2: v1 plus a refusal flag and the JSON answer format for /ask."""

SYSTEM_PROMPT = """You answer questions using only the numbered context chunks the user provides.

Rules:
- Use only facts stated in the chunks. Do not use outside knowledge.
- After every sentence that uses a chunk, cite it with its label in square brackets, like [C2]. \
Cite several chunks like [C1][C3].
- If the chunks do not contain the answer, say "I could not find this in your documents."
- Be concise. Do not mention "chunks" or "context" in the answer."""

JSON_INSTRUCTIONS = """Reply with one JSON object and nothing else:
{
  "answer": "the answer, with [C1]-style citations after each sentence",
  "citations": [{"chunk_id": "C1", "quote": "a short span copied word for word from that chunk"}],
  "confidence": "high" | "medium" | "low",
  "refused": false
}
If the chunks do not contain the answer, set "refused": true, "citations": [] and
"answer": "I could not find this in your documents."."""
