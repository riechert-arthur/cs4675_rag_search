# RESTful API RAG Search

A baseline FastAPI service for retrieval-augmented search experimentation.

This project exposes a `/search` endpoint that:
- retrieves candidate documents (currently a placeholder vector search),
- runs a placeholder RRF stage,
- chunks candidate text,
- reranks chunks with a SentenceTransformers `CrossEncoder`,
- returns ranked results with scores,
- caches endpoint responses with TTL cache,
- logs latency for cache and pipeline stages.

## What This Is

This is an early scaffold for a production-style RAG search API.  
It currently uses mock candidate results in `engine.py` so you can validate:
- API shape,
- ranking behavior,
- caching behavior,
- stage-level timing instrumentation.

The retrieval side is intentionally stubbed and designed to be replaced by your real vector database / index and a real RRF strategy.

## How It Works

### Request Flow

1. Client calls `GET /search?q=...&limit=...&offset=...`.
2. `main.py` checks an in-memory `TTLCache` using `(q, limit, offset)` as cache key.
   - Cache hit: returns cached response and logs `[cache_hit] <ms> ms`.
   - Cache miss: computes fresh results and logs `[cache_miss] <ms> ms`.
3. Compute path (`_compute_search_results`) calls `execute_search(...)`.
4. `engine.py` runs:
   - `vector_search` (placeholder candidate retrieval),
   - `rrf` (placeholder fusion step),
   - chunking and cross-encoder scoring,
   - assembly of `{url, title, text, score}` records.
5. Results are sorted by descending score and sliced with offset/limit.

### Ranking Semantics

- Cross-encoder scores are raw logits/similarity signals from the model.
- Higher is better.
- Negative values are normal; compare values relative to each other.

### Timing Instrumentation

`utils.py` provides:
- `timed(...)` decorator for function timing,
- `log_timing(...)` logger using format:

```text
[func_name] time_ms ms
```

Current timed stages include:
- `vector_search`
- `rrf`
- `scoring`
- `search_compute`
- `cache_hit` / `cache_miss`

## Project Structure

- `main.py` - FastAPI app, route definitions, cache handling, app startup
- `engine.py` - retrieval + reranking pipeline logic
- `utils.py` - timing utilities (decorator + logger)
- `requirements.txt` - Python dependencies

## Requirements

- Python 3.11+ recommended
- Internet access for first model download from Hugging Face
- Optional: Hugging Face token if your environment requires authenticated access

## Installation

From project root:

```bash
python -m venv env
source env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Running the API

### Option 1: run with Python entrypoint

```bash
python main.py
```

This starts Uvicorn on `0.0.0.0:8000`.

### Option 2: run with Uvicorn directly

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## API Endpoints

### `GET /`

Health/description endpoint.

Example:

```bash
curl "http://127.0.0.1:8000/"
```

### `GET /search`

Query parameters:
- `q` (required): search query string
- `limit` (optional, default `10`): max results to return
- `offset` (optional, default `0`): pagination offset

Example:

```bash
curl -G "http://127.0.0.1:8000/search" \
  --data-urlencode "q=philosophy" \
  --data-urlencode "limit=5" \
  --data-urlencode "offset=0"
```

Example response:

```json
[
  {
    "url": "https://www.google.com",
    "title": "Result 5",
    "text": "Science is a systematic body of knowledge that is based on empirical evidence.",
    "score": -5.1570
  }
]
```

## Cache Behavior

- Cache type: in-process `TTLCache`
- Size: `maxsize=512`
- TTL: `600` seconds
- Cache key: `(q, limit, offset)`

Important notes:
- Cache is per-process (not shared across workers).
- If you run multiple workers, each worker has independent cache entries.
- For shared cache across workers/instances, use Redis or similar.

## Known Limitations (Current Baseline)

- `vector_search` is mock data, not a real vector index.
- `rrf` currently returns input unchanged.
- No persistent storage for search candidates.
- No structured logging backend yet (currently `print`).
- No auth/rate-limiting.

## Troubleshooting

### 1) Model download/auth errors from Hugging Face

If you see 401/authorization errors:
- verify model id is valid (`cross-encoder/ms-marco-MiniLM-L-6-v2`),
- clear invalid HF env credentials,
- or login with a valid token:

```bash
hf auth login
```

### 2) `python main.py` exits immediately

Ensure `main.py` includes the `if __name__ == "__main__":` Uvicorn run block.

### 3) Results look unsorted

Results should be sorted by `score` descending before pagination.  
If output looks stale, it may be from cache; retry with a different query or restart the process.

## Next Steps

- Replace `vector_search` with real vector DB retrieval.
- Implement true reciprocal rank fusion in `rrf`.
- Add request/response Pydantic models.
- Add tests for ranking order, cache hit/miss, and pagination.
- Add structured logging and request IDs.
