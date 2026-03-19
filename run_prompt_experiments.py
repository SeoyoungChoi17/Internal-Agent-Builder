from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict, cast
from urllib import error, request

from prompt_variants import PROMPT_VARIANTS

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
FULL_STAGE_PORT_OFFSET = 100
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "experiment_results"


@dataclass(frozen=True)
class ExperimentResult:
    variant: str
    stage: str
    total: int
    correct: int
    accuracy: float
    wrong_examples: list[list[object]]


class EvalPayload(TypedDict):
    total: int
    correct: int
    accuracy: float
    wrong_examples: list[list[object]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=40,
        help="Number of examples for the fast screening stage.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="How many top sample performers to rerun on the full dev set.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=sorted(PROMPT_VARIANTS),
        help="Prompt variant names to test.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
    )
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=6,
        help="Concurrent requests per evaluation run.",
    )
    parser.add_argument(
        "--variant-workers",
        type=int,
        default=2,
        help="How many prompt variants to evaluate at the same time.",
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


def run_json_command(cmd: list[str], env: dict[str, str]) -> EvalPayload:
    completed = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Command failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    return cast(EvalPayload, json.loads(completed.stdout))


def start_server(variant: str, env: dict[str, str], port: int) -> subprocess.Popen[str]:
    server_env = env | {"PROMPT_VARIANT": variant}
    process = subprocess.Popen(
        [
            "uv",
            "run",
            "uvicorn",
            "app:app",
            "--host",
            DEFAULT_HOST,
            "--port",
            str(port),
        ],
        cwd=PROJECT_ROOT,
        env=server_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    wait_for_health(f"http://{DEFAULT_HOST}:{port}/health")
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


def evaluate_variant(
    *,
    variant: str,
    limit: int | None,
    stage: str,
    env: dict[str, str],
    port: int,
    eval_workers: int,
) -> ExperimentResult:
    process = start_server(variant, env, port)
    try:
        cmd = [
            "uv",
            "run",
            "python",
            "evaluate.py",
            "--json",
            "--max-wrong-examples",
            "5",
            "--infer-url",
            f"http://{DEFAULT_HOST}:{port}/infer",
            "--workers",
            str(eval_workers),
        ]
        if limit is not None:
            cmd.extend(["--limit", str(limit)])

        payload = run_json_command(cmd, env)
    finally:
        stop_server(process)

    return ExperimentResult(
        variant=variant,
        stage=stage,
        total=int(payload["total"]),
        correct=int(payload["correct"]),
        accuracy=float(payload["accuracy"]),
        wrong_examples=[
            [item[0], item[1], item[2]] for item in payload["wrong_examples"]
        ],
    )


def evaluate_variants_in_parallel(
    *,
    variants: list[str],
    limit: int | None,
    stage: str,
    env: dict[str, str],
    port_start: int,
    eval_workers: int,
    variant_workers: int,
) -> list[ExperimentResult]:
    results: list[ExperimentResult] = []
    with ThreadPoolExecutor(max_workers=variant_workers) as executor:
        futures = [
            executor.submit(
                evaluate_variant,
                variant=variant,
                limit=limit,
                stage=stage,
                env=env,
                port=port_start + offset,
                eval_workers=eval_workers,
            )
            for offset, variant in enumerate(variants)
        ]
        for future in as_completed(futures):
            results.append(future.result())
    return results


def write_report(results: list[ExperimentResult], results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)

    json_path = results_dir / "latest_results.json"
    markdown_path = results_dir / "latest_results.md"

    sorted_results = sorted(results, key=lambda item: item.accuracy, reverse=True)

    json_path.write_text(
        json.dumps(
            [asdict(result) for result in sorted_results], ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )

    lines = [
        "# Prompt Experiment Results",
        "",
        "| Variant | Stage | Accuracy | Correct / Total |",
        "| --- | --- | ---: | ---: |",
    ]

    for result in sorted_results:
        lines.append(
            f"| {result.variant} | {result.stage} | {result.accuracy:.6f} | "
            f"{result.correct} / {result.total} |"
        )

    best = sorted_results[0]
    lines.extend(
        [
            "",
            f"Best variant: `{best.variant}` ({best.stage}) with accuracy `{best.accuracy:.6f}`.",
        ]
    )

    markdown_path.write_text("\n".join(lines), encoding="utf-8")


def ensure_openai_key(env: dict[str, str]) -> None:
    if "OPENAI_API_KEY" not in env or not env["OPENAI_API_KEY"]:
        raise RuntimeError("OPENAI_API_KEY is not set.")


def main() -> None:
    args = parse_args()
    env = os.environ.copy()
    ensure_openai_key(env)

    base_env = env | {
        "UV_CACHE_DIR": str(PROJECT_ROOT / ".uv-cache"),
        "XDG_CACHE_HOME": str(PROJECT_ROOT / ".cache"),
    }

    sample_results = evaluate_variants_in_parallel(
        variants=args.variants,
        limit=args.sample_limit,
        stage=f"sample-{args.sample_limit}",
        env=base_env,
        port_start=DEFAULT_PORT,
        eval_workers=args.eval_workers,
        variant_workers=args.variant_workers,
    )

    top_sample_results = sorted(
        sample_results, key=lambda item: item.accuracy, reverse=True
    )[: args.top_k]

    full_results = evaluate_variants_in_parallel(
        variants=[result.variant for result in top_sample_results],
        limit=None,
        stage="full-dev",
        env=base_env,
        port_start=DEFAULT_PORT + FULL_STAGE_PORT_OFFSET,
        eval_workers=args.eval_workers,
        variant_workers=args.variant_workers,
    )

    all_results = sample_results + full_results
    write_report(all_results, args.results_dir)

    sorted_results = sorted(all_results, key=lambda item: item.accuracy, reverse=True)
    for result in sorted_results:
        print(
            f"{result.variant:>18} | {result.stage:>10} | "
            f"{result.accuracy:.6f} | {result.correct}/{result.total}"
        )

    best = sorted_results[0]
    print()
    print(f"Best result: {best.variant} ({best.stage}) accuracy={best.accuracy:.6f}")
    print(f"Saved report to: {args.results_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
