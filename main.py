from fastapi import FastAPI
from cachetools import TTLCache
from cachetools.keys import hashkey
from engine import execute_search
import uvicorn
from sentence_transformers import CrossEncoder
from typing import Any
from time import perf_counter
from utils import timed, log_timing

"""
Restful API for supporting RAG web search.

By: Arthur Riechert
Created: April 5, 2026
Updated: April 5, 2026
"""

app = FastAPI()
encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", token=False)
search_cache = TTLCache(maxsize=512, ttl=600)

@app.get("/")
def get_app_description() -> dict[str, str]:
    return {
        "message": "Hello! You've found the right url for RAG web search!",
    }

@app.get("/search")
def get_search_results(
    q: str,
    limit: int = 10,
    offset: int = 0,
) -> list[dict[str, Any]]:
    started_at = perf_counter()
    cache_key = hashkey(q, limit, offset)
    cached_response = search_cache.get(cache_key)
    if cached_response is not None:
        elapsed_ms = (perf_counter() - started_at) * 1000
        log_timing("cache_hit", elapsed_ms)
        return cached_response

    res = _compute_search_results(q, limit, offset)
    search_cache[cache_key] = res
    elapsed_ms = (perf_counter() - started_at) * 1000
    log_timing("cache_miss", elapsed_ms)
    return res


@timed("search_compute")
def _compute_search_results(
    q: str,
    limit: int,
    offset: int,
) -> list[dict[str, Any]]:
    res = execute_search(q, encoder)
    ranked = sorted(res, key=lambda row: row["score"], reverse=True)
    return ranked[offset:offset + limit]

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)