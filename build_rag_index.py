from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TypedDict

from rag import (
    DATA_DIR,
    DEFAULT_INDEX_PATH,
    build_embedding_text,
    fetch_embeddings,
    load_train_rows,
)

BATCH_SIZE = 64
ANSWER_MAP = {"1": "A", "2": "B", "3": "C", "4": "D"}


class IndexedRow(TypedDict):
    question: str
    choices: dict[str, str]
    answer: str
    category: str


class IndexedDocument(IndexedRow):
    embedding: list[float]


class IndexPayload(TypedDict):
    model: str
    documents: list[IndexedDocument]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=DATA_DIR / "train.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_INDEX_PATH,
    )
    return parser.parse_args()


def batched[T](items: list[T], batch_size: int) -> list[list[T]]:
    return [
        items[index : index + batch_size] for index in range(0, len(items), batch_size)
    ]


def main() -> None:
    args = parse_args()
    rows = load_train_rows(args.train_csv)

    payload_rows: list[IndexedRow] = []
    embedding_inputs: list[str] = []

    for row in rows:
        choices = {
            "A": row["A"],
            "B": row["B"],
            "C": row["C"],
            "D": row["D"],
        }
        payload_rows.append(
            {
                "question": row["question"],
                "choices": choices,
                "answer": ANSWER_MAP[row["answer"]],
                "category": row["Category"],
            }
        )
        embedding_inputs.append(
            build_embedding_text(
                question=row["question"],
                choices=choices,
                category=row["Category"],
            )
        )

    embeddings: list[list[float]] = []
    for batch in batched(embedding_inputs, BATCH_SIZE):
        embeddings.extend(fetch_embeddings(batch))

    documents: list[IndexedDocument] = []
    for row_payload, embedding in zip(payload_rows, embeddings, strict=True):
        documents.append(
            {
                **row_payload,
                "embedding": embedding,
            }
        )

    output: IndexPayload = {
        "model": "text-embedding-3-small",
        "documents": documents,
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote {len(documents)} indexed documents to {args.output}")


if __name__ == "__main__":
    main()
