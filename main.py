from fastapi import FastAPI
from cachetools import TTLCache, cached
from engine import execute_search
import uvicorn
from sentence_transformers import CrossEncoder
from typing import Any

"""
Restful API for supporting RAG web search.

By: Arthur Riechert
Created: April 5, 2026
Updated: April 5, 2026
"""

app = FastAPI()
encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", token=False)

@app.get("/")
def get_app_description() -> dict[str, str]:
    return {
        "message": "Hello! You've found the right url for RAG web search!",
    }

@app.get("/search")
@cached(cache=TTLCache(maxsize=512, ttl=600))
def get_search_results(
    q: str,
    limit: int = 10,
    offset: int = 0,
) -> list[dict[str, Any]]:

    res = execute_search(q, encoder)
    ranked = sorted(res, key=lambda row: row["score"], reverse=True)

    return ranked[offset:offset + limit]

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)