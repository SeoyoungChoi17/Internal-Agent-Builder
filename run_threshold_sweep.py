from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib import error, request

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "experiment_results" / "threshold_sweep.json"
DEFAULT_MARKDOWN_PATH = PROJECT_ROOT / "experiment_results" / "threshold_sweep.md"


@dataclass(frozen=True)
class SweepResult:
    threshold: float
    total: int
    correct: int
    accuracy: float
    wrong_examples: list[list[object]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--thresholds",
        nargs="*",
        type=float,
        default=[0.40, 0.45, 0.50, 0.55],
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
    )
    return parser.parse_args()


def wait_for_health(url: str, timeout_seconds: float = 30.0) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            with request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except error.URLError:
            time.sleep(0.5)
    raise RuntimeError(f"Server did not become healthy: {url}")


def start_server(env: dict[str, str]) -> subprocess.Popen[str]:
    process = subprocess.Popen(
        [
            "uv",
            "run",
            "uvicorn",
            "app:app",
            "--host",
            DEFAULT_HOST,
            "--port",
            str(DEFAULT_PORT),
        ],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    wait_for_health(f"http://{DEFAULT_HOST}:{DEFAULT_PORT}/health")
    time.sleep(0.5)
    return process


def stop_server(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return

    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def run_evaluation(env: dict[str, str], workers: int) -> SweepResult:
    completed = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "evaluate.py",
            "--json",
            "--workers",
            str(workers),
        ],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Threshold evaluation failed.\n"
            f"threshold={env['RAG_SCORE_THRESHOLD']}\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    payload = json.loads(completed.stdout)
    return SweepResult(
        threshold=float(env["RAG_SCORE_THRESHOLD"]),
        total=int(payload["total"]),
        correct=int(payload["correct"]),
        accuracy=float(payload["accuracy"]),
        wrong_examples=[
            [item[0], item[1], item[2]] for item in payload["wrong_examples"]
        ],
    )


def write_reports(results: list[SweepResult]) -> None:
    DEFAULT_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_RESULTS_PATH.write_text(
        json.dumps(
            [asdict(result) for result in results], ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )

    lines = [
        "# Threshold Sweep Results",
        "",
        "| Threshold | Accuracy | Correct / Total |",
        "| ---: | ---: | ---: |",
    ]
    for result in sorted(results, key=lambda item: item.threshold):
        lines.append(
            f"| {result.threshold:.2f} | {result.accuracy:.6f} | "
            f"{result.correct} / {result.total} |"
        )

    best = max(results, key=lambda item: item.accuracy)
    lines.extend(
        [
            "",
            f"Best threshold: `{best.threshold:.2f}` with accuracy `{best.accuracy:.6f}`.",
        ]
    )
    DEFAULT_MARKDOWN_PATH.write_text("\n".join(lines), encoding="utf-8")


def ensure_openai_key(env: dict[str, str]) -> None:
    if not env.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set.")


def main() -> None:
    args = parse_args()
    base_env = os.environ.copy()
    ensure_openai_key(base_env)
    base_env |= {
        "UV_CACHE_DIR": str(PROJECT_ROOT / ".uv-cache"),
        "XDG_CACHE_HOME": str(PROJECT_ROOT / ".cache"),
        "PROMPT_VARIANT": "baseline_negation_light",
        "RAG_TOP_K": "1",
    }

    results: list[SweepResult] = []
    for threshold in args.thresholds:
        env = base_env | {"RAG_SCORE_THRESHOLD": f"{threshold:.2f}"}
        process = start_server(env)
        try:
            result = run_evaluation(env, args.workers)
            results.append(result)
            print(
                f"threshold={result.threshold:.2f} "
                f"accuracy={result.accuracy:.6f} "
                f"correct={result.correct}/{result.total}"
            )
        finally:
            stop_server(process)

    write_reports(results)
    best = max(results, key=lambda item: item.accuracy)
    print()
    print(
        f"Best threshold: {best.threshold:.2f} "
        f"accuracy={best.accuracy:.6f} "
        f"correct={best.correct}/{best.total}"
    )
    print(f"Saved JSON report to: {DEFAULT_RESULTS_PATH}")
    print(f"Saved Markdown report to: {DEFAULT_MARKDOWN_PATH}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
