# Approach

## Catalog grounding

`AssessmentCatalog` normalizes the supplied 377-item catalog, maps catalog assessment keys to the contract's test-type codes, and exposes exact-name lookup plus a local BM25-style text search. Every recommendation is resolved back to a catalog record before it is returned, so the service does not invent product URLs or names.

## Conversation handling

The API rebuilds context from the full submitted message history on each request. Profile routes cover the supplied conversation patterns, while lexical retrieval handles less specific roles. Clarification, explicit add/remove refinements, completion, comparison, prompt-injection refusal, off-topic refusal, and legal-advice refusal are handled before recommendations are serialized.

## Models and retrieval

The service makes no runtime model or embedding calls. This keeps startup independent of endpoint availability and makes the contract validator's dummy-key checks deterministic. If model calls are introduced later, the allowed IDs are `claude-haiku-5.5`, `azure_ai/Microsoft-Decision-1`, and `text-embedding-3-small`; no vector store or embedding model is needed for the current local search.

## Tradeoffs

The rule-based routing and local search are fast and reproducible for the supplied traces. They have less flexibility on unseen phrasing than a model-driven planner, so the trace suite focuses on clarification, refinements, grounded comparisons, and refusal behavior.
