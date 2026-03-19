# AI Assignment

이 프로젝트는 법률 객관식 문제를 입력받아 정답 보기 `A`, `B`, `C`, `D` 중 하나를 반환하는 RAG inference 서버 예제입니다.

## Project Structure

```text
ai-assignment/
├─ app.py
├─ build_rag_index.py
├─ evaluate.py
├─ read_csv_example.py
├─ rag.py
├─ prompt_variants.py
├─ run_prompt_experiments.py
├─ pyproject.toml
├─ Dockerfile
├─ data/
│  ├─ train.csv
│  └─ dev.csv
├─ Makefile
├─ pyrightconfig.json
└─ ruff.toml
```

## Agent Structure

- 입력은 객관식 법률 문제 전체 문자열입니다.
- `app.py`의 `/infer` endpoint가 요청을 받습니다.
- `build_rag_index.py`가 `train.csv`를 임베딩해 retrieval index를 생성합니다.
- 서버는 `text-embedding-3-small`로 현재 문제와 유사한 train 문제를 검색합니다.
- 검색된 예시와 현재 문제를 함께 `gpt-4o-mini`에 전달합니다.
- 모델은 정답 보기 하나만 `A`, `B`, `C`, `D` 중에서 반환해야 합니다.
- `evaluate.py`는 `dev.csv` 전체를 inference 서버에 보내 정확도를 계산합니다.

## Requirements

- Python 3.13
- `uv`
- OpenAI API key

## Setup

환경 변수를 먼저 설정합니다.

```bash
export OPENAI_API_KEY="sk-..."
```

의존성을 설치합니다.

```bash
uv sync
```

## Build The RAG Index

`train.csv`를 retrieval index로 변환합니다.

```bash
uv run python build_rag_index.py
```

기본 출력 파일은 [`data/rag_index.json`](/Users/choeseoyeong/Downloads/ai-assignment/data/rag_index.json)입니다.

## Run The Server

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 8000
```

헬스체크:

```bash
curl http://127.0.0.1:8000/health
```

RAG 상태 확인:

```bash
curl http://127.0.0.1:8000/rag-status
```

추론 예시:

```bash
curl -X POST http://127.0.0.1:8000/infer \
  -H "Content-Type: application/json" \
  -d '{"query":"다음은 법률 객관식 문제입니다.\n문제: 형벌 유형 중 재산형에 포함되지 않는 것은?\nA. 금고\nB. 벌금\nC. 과료\nD. 몰수"}'
```

## Run Evaluation

서버를 먼저 실행한 뒤 아래 명령어로 `dev.csv` 평가를 진행합니다.

```bash
uv run python evaluate.py
```

병렬 요청 수를 늘려 더 빠르게 평가하려면:

```bash
uv run python evaluate.py --workers 8
```

출력 예시:

```text
Evaluated 259 examples
Correct: 120
Accuracy: 0.463320
```

## CSV Prompt Example

CSV를 읽어서 프롬프트를 만드는 예시는 아래처럼 실행할 수 있습니다.

```bash
uv run python read_csv_example.py
```

실제 OpenAI 호출까지 보고 싶으면:

```bash
export RUN_OPENAI_EXAMPLE=1
uv run python read_csv_example.py
```

## Quality Checks

```bash
make lint
make format
make type-check
```

## Docker

이미지를 빌드합니다.

```bash
docker build -t ai-assignment .
```

컨테이너를 실행합니다.

```bash
docker run --rm -p 8000:8000 -e OPENAI_API_KEY="$OPENAI_API_KEY" ai-assignment
```

## Prompt Experiments

프롬프트 후보를 자동 비교하려면:

```bash
uv run python run_prompt_experiments.py --sample-limit 40 --top-k 3 --eval-workers 8 --variant-workers 3
```

결과는 [`experiment_results/latest_results.json`](/Users/choeseoyeong/Downloads/ai-assignment/experiment_results/latest_results.json) 과 [`experiment_results/latest_results.md`](/Users/choeseoyeong/Downloads/ai-assignment/experiment_results/latest_results.md) 에 저장됩니다.

## Benchmark

- Best measured full-dev score so far: `0.494208`

## Notes

- 현재 RAG는 `train.csv` 기반 retrieval입니다.
- 과제 제출 전에는 RAG index를 다시 생성한 뒤 dev 점수를 측정해서 위 benchmark 섹션을 업데이트하는 것이 좋습니다.
