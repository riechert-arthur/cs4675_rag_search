from bs4 import BeautifulSoup
from typing import Generator
from sentence_transformers import CrossEncoder
from utils import timed

"""
API for executing a search.

By: Arthur Riechert
Created: April 5, 2026
Updated: April 5, 2026
"""

def strip_html_tags_from_doc(doc: str) -> str:
    """
    Strip HTML tags from a document to save on tokens and improve
    accuracy of similarity searches.

    Args:
        doc (str): The document to strip HTML tags from.

    Returns:
        str: The document with HTML tags stripped.
    """
    return BeautifulSoup(doc, 'html.parser').get_text()

def strip_html_tags_from_docs(docs: list[str]) -> str:
    """
    Strip HTML tags from a list of documents to save on tokens and improve
    accuracy of similarity searches.

    Args:
        docs (list[str]): The list of documents to strip HTML tags from.

    Returns:
        list[str]: The list of documents with HTML tags stripped.
    """
    return [strip_html_tags_from_doc(doc) for doc in docs]

def chunk_doc(doc: str, chunk_size: int = 500) -> Generator[str, None, None]:
    """
    Chunk a document into smaller chunks to save on tokens and improve
    accuracy of similarity searches.

    Args:
        doc (str): The document to chunk.

    Returns:
        Generator[str, None, None]: A generator of chunks.
    """
    for i in range(0, len(doc), chunk_size):
        yield doc[i:i+chunk_size]

@timed("vector_search")
def vector_search(q: str) -> list[dict]:
    """
    Retrieve results from the RRF API.

    Args:
        q (str): The query to search for.

    Returns:
        list[dict]: The results from the RRF API.
    """

    # Placeholder for vector index retrieval for now.
    return [
        {
            "title": "Result 1",
            "url": "https://www.google.com",
            "text": "Watermelon is a fruit that is sweet and juicy.",
        },
        {
            "title": "Result 2",
            "url": "https://www.google.com",
            "text": "The Moon is a natural satellite that orbits the Earth.",
        },
        {
            "title": "Result 3",
            "url": "https://www.google.com",
            "text": "The empire state building is a tall building in New York City.",
        },
        {
            "title": "Result 4",
            "url": "https://www.google.com",
            "text": "The economy of the United States is the largest in the world.",
        },
        {
            "title": "Result 5",
            "url": "https://www.google.com",
            "text": "Science is a systematic body of knowledge that is based on empirical evidence.",
        },
    ]


@timed("rrf")
def rrf(results: list[dict]) -> list[dict]:
    # Placeholder for reciprocal rank fusion.
    return results


@timed("scoring")
def score_pairs(encoder: CrossEncoder, pairs: list[tuple[str, str]]):
    return encoder.predict(pairs)

def execute_search(q: str, encoder: CrossEncoder) -> list[dict]:

    res = []

    if not q:
        return res

    vector_results = vector_search(q)
    search_results = rrf(vector_results)

    # We chunk the data here to ensure that the model can capture the context on cheaper model..
    # The text we'll show the user in the search results is the closest matching chunk.

    pairs = []
    pair_meta = []
    for result in search_results:
        result_text = strip_html_tags_from_doc(result["text"])
        for chunk in chunk_doc(result_text):
            pairs.append((q, chunk))
            pair_meta.append(
                {
                    "url": result["url"],
                    "title": result["title"],
                    "text": chunk,
                }
            )

    scores = score_pairs(encoder, pairs)
    for score, meta in zip(scores, pair_meta):
        res.append({
            "url": meta["url"],
            "title": meta["title"],
            "text": meta["text"],
            "score": float(score),
        })

    return res