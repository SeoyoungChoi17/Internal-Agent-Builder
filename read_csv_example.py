from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from urllib import error, request

DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class MultipleChoiceQuestion:
    question: str
    choices: dict[str, str]
    answer: str


def load_questions(csv_path: Path) -> list[MultipleChoiceQuestion]:
    questions: list[MultipleChoiceQuestion] = []

    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            raw_answer = row["answer"]
            answer = {"1": "A", "2": "B", "3": "C", "4": "D"}[raw_answer]

            questions.append(
                MultipleChoiceQuestion(
                    question=row["question"],
                    choices={
                        "A": row["A"],
                        "B": row["B"],
                        "C": row["C"],
                        "D": row["D"],
                    },
                    answer=answer,
                )
            )

    return questions


def build_prompt(item: MultipleChoiceQuestion) -> str:
    return f"""다음은 법률 객관식 문제입니다.
문제를 읽고 정답 보기만 하나 고르세요.
반드시 A, B, C, D 중 하나만 답하세요.

문제:
{item.question}

보기:
A. {item.choices["A"]}
B. {item.choices["B"]}
C. {item.choices["C"]}
D. {item.choices["D"]}
"""


def predict_answer_with_openai(prompt: str) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {
                "role": "developer",
                "content": (
                    "You solve Korean legal multiple-choice questions. "
                    "Reply with exactly one letter: A, B, C, or D."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
    }

    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with request.urlopen(req) as response:
            response_body = response.read().decode("utf-8")
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI API request failed: {detail}") from exc

    data = json.loads(response_body)
    content = data["choices"][0]["message"]["content"].strip().upper()

    if content not in {"A", "B", "C", "D"}:
        raise RuntimeError(f"Unexpected model output: {content!r}")

    return content


def main() -> None:
    questions = load_questions(DATA_DIR / "dev.csv")
    first_question = questions[0]
    prompt = build_prompt(first_question)

    print("첫 번째 문제:")
    print(first_question.question)
    print()
    print("LLM에 넣을 프롬프트:")
    print(prompt)
    print(f"정답: {first_question.answer}")

    should_call_openai = os.environ.get("RUN_OPENAI_EXAMPLE") == "1"
    if should_call_openai:
        predicted_answer = predict_answer_with_openai(prompt)
        print(f"OpenAI 예측: {predicted_answer}")
    else:
        print(
            "OpenAI 호출은 생략했습니다. 실행하려면 RUN_OPENAI_EXAMPLE=1 을 설정하세요."
        )


if __name__ == "__main__":
    main()
