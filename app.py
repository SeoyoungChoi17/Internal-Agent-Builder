from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib import error, request

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from prompt_variants import get_prompt_variant
from rag import (
    DEFAULT_INDEX_PATH,
    RetrievalDocument,
    SearchResult,
    get_openai_api_key,
    load_retrieval_documents,
    search_similar_documents,
)

OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
type AnswerLiteral = Literal["A", "B", "C", "D"]
VALID_ANSWERS: frozenset[AnswerLiteral] = frozenset({"A", "B", "C", "D"})
DEFAULT_TOP_K = 1
DEFAULT_SCORE_THRESHOLD = 0.45


class AgentRequest(BaseModel):
    query: str = Field(
        ...,
        description="The multiple-choice legal question to be analyzed and answered",
    )


class AgentResponse(BaseModel):
    answer: AnswerLiteral = Field(
        ...,
        description="The letter of the correct option",
    )


app = FastAPI(title="Legal RAG Agent")


def get_index_path() -> Path:
    return Path(os.environ.get("RAG_INDEX_PATH", str(DEFAULT_INDEX_PATH)))


def get_top_k() -> int:
    raw = os.environ.get("RAG_TOP_K")
    if raw is None:
        return DEFAULT_TOP_K
    return max(1, int(raw))


def get_score_threshold() -> float:
    raw = os.environ.get("RAG_SCORE_THRESHOLD")
    if raw is None:
        return DEFAULT_SCORE_THRESHOLD
    return float(raw)


@lru_cache(maxsize=1)
def get_retrieval_documents() -> list[RetrievalDocument]:
    index_path = get_index_path()
    if not index_path.exists():
        return []
    return load_retrieval_documents(index_path)


def build_retrieval_context(results: list[SearchResult]) -> str:
    if not results:
        return "No retrieval examples available."

    parts = [
        "Retrieved reference facts from similar training questions:",
    ]
    for index, result in enumerate(results, start=1):
        parts.append(
            f"[Example {index}] category={result.category} similarity={result.score:.4f}\n"
            f"Question: {result.question}\n"
            f"Correct option text: {result.choices[result.answer]}"
        )
    return "\n\n".join(parts)


def retrieve_examples(query: str) -> list[SearchResult]:
    documents = get_retrieval_documents()
    if not documents:
        return []

    query_text = query.strip()
    results = search_similar_documents(
        query=query_text,
        documents=documents,
        top_k=get_top_k(),
    )
    threshold = get_score_threshold()
    return [result for result in results if result.score >= threshold]


def build_messages(query: str) -> list[dict[str, str]]:
    normalized_query = query.strip()
    variant_name = os.environ.get("PROMPT_VARIANT", "baseline_negation_light")
    variant = get_prompt_variant(variant_name)
    retrieval_examples = retrieve_examples(normalized_query)
    retrieval_context = build_retrieval_context(retrieval_examples)

    developer_message = (
        f"{variant.developer_message}\n"
        "You may use retrieved reference facts from the training set as weak hints about "
        "relevant legal concepts. Do not copy the retrieved answer pattern mechanically. "
        "The final answer must be based on the current question stem and current options."
    )

    user_message = (
        f"{variant.user_prefix}"
        "아래 retrieval 내용은 유사한 훈련 문제에서 정답이었던 문장들입니다.\n"
        "법률 개념 힌트로만 참고하고, 현재 문제의 보기와 지문을 우선해서 판단하세요.\n"
        "retrieval이 현재 보기와 충돌하면 현재 문제를 따르세요.\n\n"
        f"{retrieval_context}\n\n"
        "[Current question]\n"
        f"{normalized_query}"
    )

    return [
        {
            "role": "developer",
            "content": developer_message,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]


def extract_answer(raw_content: str) -> AnswerLiteral:
    content = raw_content.strip().upper()
    if content in VALID_ANSWERS:
        return content

    patterns = [
        r"\bANSWER\s*[:：]?\s*([ABCD])\b",
        r"\b정답\s*[:：]?\s*([ABCD])\b",
        r"\b([ABCD])\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, content)
        if match is not None:
            candidate = match.group(1)
            if candidate in VALID_ANSWERS:
                return candidate

    raise HTTPException(
        status_code=502,
        detail=f"Model returned an invalid answer: {raw_content!r}",
    )


def call_openai(query: str) -> AnswerLiteral:
    payload = {
        "model": "gpt-4o-mini",
        "messages": build_messages(query),
        "temperature": 0,
    }

    req = request.Request(
        OPENAI_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {get_openai_api_key()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=60) as response:
            response_body = response.read().decode("utf-8")
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI API request failed: {detail}",
        ) from exc
    except error.URLError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Network error while calling OpenAI: {exc.reason}",
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    data = json.loads(response_body)
    content = str(data["choices"][0]["message"]["content"])
    return extract_answer(content)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/rag-status")
def rag_status() -> dict[str, object]:
    index_path = get_index_path()
    documents = get_retrieval_documents()
    return {
        "index_path": str(index_path),
        "index_exists": index_path.exists(),
        "document_count": len(documents),
        "top_k": get_top_k(),
        "score_threshold": get_score_threshold(),
    }


@app.post("/infer", response_model=AgentResponse)
def infer(request_body: AgentRequest) -> AgentResponse:
    answer = call_openai(request_body.query)
    return AgentResponse(answer=answer)
