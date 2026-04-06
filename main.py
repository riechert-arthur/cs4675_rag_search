from fastapi import FastAPI
import cachetools

"""
Restful API for supporting RAG web search.

By: Arthur Riechert
Created: April 5, 2026
Updated: April 5, 2026
"""

app = FastAPI()


@app.get("/")
def get_app_description() -> dict[str, str]:
    return {
        "message": "Hello! You've found the right url for RAG web search!",
    }

@app.get("/search")
@cachetools.func.ttl_cache(maxsize=512, ttl=600)
def search(
    q: str,
    limit: int = 10,
    offset: int = 0,
) -> dict[str, str]:

