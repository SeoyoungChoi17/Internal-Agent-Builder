from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib import error, request

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_INFER_URL = "http://127.0.0.1:8000/infer"
ANSWER_MAP = {"1": "A", "2": "B", "3": "C", "4": "D"}
VALID_ANSWERS = {"A", "B", "C", "D"}


@dataclass(frozen=True)
class EvalExample:
    query: str
    answer: str


@dataclass(frozen=True)
class EvalResult:
    total: int
    correct: int
    accuracy: float
    wrong_examples: list[tuple[int, str, str]]


def build_query(row: dict[str, str]) -> str:
    return f"""다음은 법률 객관식 문제입니다.
문제를 읽고 정답 보기만 하나 고르세요.
반드시 A, B, C, D 중 하나만 답하세요.

문제:
{row["question"]}

보기:
A. {row["A"]}
B. {row["B"]}
C. {row["C"]}
D. {row["D"]}
"""


def load_eval_examples(csv_path: Path, limit: int | None = None) -> list[EvalExample]:
    examples: list[EvalExample] = []

    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            examples.append(
                EvalExample(
                    query=build_query(row),
                    answer=ANSWER_MAP[row["answer"]],
                )
            )
            if limit is not None and len(examples) >= limit:
                break

    return examples


def infer(query: str, infer_url: str) -> str:
    payload = json.dumps({"query": query}).encode("utf-8")
    req = request.Request(
        infer_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=120) as response:
            response_body = response.read().decode("utf-8")
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Inference request failed: {detail}") from exc
    except error.URLError as exc:
        raise RuntimeError(f"Could not reach inference server: {exc.reason}") from exc

    data = json.loads(response_body)
    answer = str(data["answer"]).strip().upper()
    if answer not in VALID_ANSWERS:
        raise RuntimeError(f"Inference server returned invalid answer: {answer!r}")
    return answer


def run_evaluation(
    *,
    csv_path: Path,
    infer_url: str,
    limit: int | None,
    max_wrong_examples: int,
    workers: int,
) -> EvalResult:
    examples = load_eval_examples(csv_path, limit=limit)

    predictions: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_index = {
            executor.submit(infer, example.query, infer_url): index
            for index, example in enumerate(examples, start=1)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            predictions[index] = future.result()

    correct_count = 0
    wrong_examples: list[tuple[int, str, str]] = []
    for index, example in enumerate(examples, start=1):
        predicted = predictions[index]
        if predicted == example.answer:
            correct_count += 1
        elif len(wrong_examples) < max_wrong_examples:
            wrong_examples.append((index, predicted, example.answer))

    accuracy = correct_count / len(examples)
    return EvalResult(
        total=len(examples),
        correct=correct_count,
        accuracy=accuracy,
        wrong_examples=wrong_examples,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=DATA_DIR / "dev.csv",
    )
    parser.add_argument(
        "--infer-url",
        default=DEFAULT_INFER_URL,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--max-wrong-examples",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--json",
        action="store_true",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_evaluation(
        csv_path=args.csv_path,
        infer_url=args.infer_url,
        limit=args.limit,
        max_wrong_examples=args.max_wrong_examples,
        workers=args.workers,
    )

    if args.json:
        print(
            json.dumps(
                {
                    "total": result.total,
                    "correct": result.correct,
                    "accuracy": result.accuracy,
                    "wrong_examples": result.wrong_examples,
                },
                ensure_ascii=False,
            )
        )
        return

    print(f"Evaluated {result.total} examples")
    print(f"Correct: {result.correct}")
    print(f"Accuracy: {result.accuracy:.6f}")

    if result.wrong_examples:
        print()
        print("Sample wrong predictions:")
        for index, predicted, expected in result.wrong_examples:
            print(f"- row {index}: predicted={predicted}, expected={expected}")


if __name__ == "__main__":
    main()
