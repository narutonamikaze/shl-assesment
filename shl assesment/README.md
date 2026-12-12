# SHL Assessment Recommender

A FastAPI service that recommends SHL assessments from the supplied product catalog. It asks for missing role context, handles shortlist refinements and comparisons, and returns catalog-grounded assessment names, URLs, and test types.

## Run locally

```powershell
python -m pip install -r requirements.txt
$env:PORT = "8000"
$env:OPENAI_API_KEY = "dummy"
$env:OPENAI_BASE_URL = "http://127.0.0.1:9/v1"
python -m uvicorn app:app --host 0.0.0.0 --port $env:PORT
```

The recommender uses local catalog retrieval and does not make runtime model calls. The enabled endpoint model IDs are `claude-haiku-5.5` for chat, `azure_ai/Microsoft-Decision-1` for decisions, and `text-embedding-3-small` for embeddings. No other model is used; this implementation does not require embeddings.

## API

- `GET /health` returns `{"status":"ok"}`.
- `POST /chat` accepts a `messages` array of user and assistant turns. The final turn must be from the user.
- A response contains exactly `reply`, `recommendations`, and `end_of_conversation`. Recommendations are always an array of catalog entries with `name`, `url`, and `test_type`.

## Tests and contract validation

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
```

Run the contract validator from a Bash environment with Docker, curl, and jq installed:

```bash
./scripts/validate_submission.sh
```

The validator checks infrastructure and API shape; the tests cover the supplied conversation traces and recommendation behavior.
