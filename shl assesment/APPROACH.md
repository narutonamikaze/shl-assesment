# Approach

## Catalog grounding

`AssessmentCatalog` normalizes the supplied 377-item catalog, maps catalog assessment keys to the contract's test-type codes, and exposes exact-name lookup plus a local BM25-style text search. Every recommendation is resolved back to a catalog record before it is returned, so the service does not invent product URLs or names.

## Conversation handling

The API rebuilds context from the full submitted message history on each request. Profile routes cover the supplied conversation patterns, while lexical retrieval handles less specific roles. Clarification, explicit add/remove refinements, completion, comparison, prompt-injection refusal, off-topic refusal, and legal-advice refusal are handled before recommendations are serialized.

## Models and retrieval

Candidate retrieval stays local. When `OPENAI_API_KEY` and `OPENAI_BASE_URL` are configured, the decision model `azure_ai/Microsoft-Decision-1` selects among grounded candidates and `claude-haiku-5.5` writes the short reply. Calls have bounded timeouts and fall back to the deterministic response if the endpoint is unreachable or returns invalid output. The service does not use embeddings or a vector store, so it makes no embedding calls; `text-embedding-3-small` is the only allowed embedding model if that changes.

## Tradeoffs

The rule-based routing and local search are fast and reproducible for the supplied traces. They have less flexibility on unseen phrasing than a model-driven planner, so the trace suite focuses on clarification, refinements, grounded comparisons, and refusal behavior.
