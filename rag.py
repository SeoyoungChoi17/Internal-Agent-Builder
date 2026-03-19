from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from urllib import error, request

EMBEDDING_API_URL = "https://api.openai.com/v1/embeddings"
EMBEDDING_MODEL = "text-embedding-3-small"
DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_INDEX_PATH = DATA_DIR / "rag_index.json"


@dataclass(frozen=True)
class RetrievalDocument:
    question: str
    choices: dict[str, str]
    answer: str
    category: str
    embedding: list[float]


@dataclass(frozen=True)
class SearchResult:
    question: str
    choices: dict[str, str]
    answer: str
    category: str
    score: float


def get_openai_api_key() -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")
    return api_key


def build_embedding_text(
    *,
    question: str,
    choices: dict[str, str],
    category: str,
) -> str:
    return (
        f"Category: {category}\n"
        f"Question: {question}\n"
        f"A. {choices['A']}\n"
        f"B. {choices['B']}\n"
        f"C. {choices['C']}\n"
        f"D. {choices['D']}"
    )


def fetch_embeddings(inputs: list[str]) -> list[list[float]]:
    payload = {
        "model": EMBEDDING_MODEL,
        "input": inputs,
    }
    req = request.Request(
        EMBEDDING_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {get_openai_api_key()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=120) as response:
            response_body = response.read().decode("utf-8")
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI embedding request failed: {detail}") from exc
    except error.URLError as exc:
        raise RuntimeError(
            f"Network error while calling embeddings API: {exc.reason}"
        ) from exc

    payload = json.loads(response_body)
    data = payload["data"]
    return [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]


def l2_norm(values: list[float]) -> float:
    return math.sqrt(sum(value * value for value in values))


def cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(
        left_value * right_value
        for left_value, right_value in zip(left, right, strict=True)
    )
    denominator = l2_norm(left) * l2_norm(right)
    if denominator == 0:
        return 0.0
    return numerator / denominator


def load_retrieval_documents(index_path: Path) -> list[RetrievalDocument]:
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    return [
        RetrievalDocument(
            question=item["question"],
            choices={
                "A": item["choices"]["A"],
                "B": item["choices"]["B"],
                "C": item["choices"]["C"],
                "D": item["choices"]["D"],
            },
            answer=item["answer"],
            category=item["category"],
            embedding=[float(value) for value in item["embedding"]],
        )
        for item in payload["documents"]
    ]


def search_similar_documents(
    *,
    query: str,
    documents: list[RetrievalDocument],
    top_k: int,
) -> list[SearchResult]:
    query_embedding = fetch_embeddings([query])[0]
    scored = [
        SearchResult(
            question=document.question,
            choices=document.choices,
            answer=document.answer,
            category=document.category,
            score=cosine_similarity(query_embedding, document.embedding),
        )
        for document in documents
    ]
    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:top_k]


def load_train_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))
