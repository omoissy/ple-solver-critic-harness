"""Local eval on the illustrative set, with a critic on/off ablation.

Official dev-set files are probed and recorded. They are not graded here:
the PLE grader and hidden tests are not part of this runner.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

from ple_harness.backend import build_backend
from ple_harness.dataset import OFFICIAL_REPO, load_sample_tasks, probe_official
from ple_harness.loop import run_loop
from ple_harness.scoring import score_deliverable
from ple_harness.session import LocalSession


async def run_task(task, backend, critic_enabled: bool):
    with tempfile.TemporaryDirectory(prefix="ple-eval-") as tmp:
        session = LocalSession(
            task.instruction,
            tmp,
            {"agent_timeout_sec": 600, "exec_timeout_sec": 60, "max_output_bytes": 100_000},
        )
        result = await run_loop(session, backend, critic_enabled=critic_enabled)
    score, notes = score_deliverable(result.deliverable_text, task.reference)
    return result, score, notes


def _row(task, result, score: float, notes: list[str]) -> dict:
    last = result.verdicts[-1] if result.verdicts else None
    return {
        "id": task.id,
        "title": task.title,
        "score": score,
        "retries": result.retries,
        "critic_passed": None if last is None else last.passed,
        "verdicts": [{"passed": verdict.passed, "issues": verdict.issues} for verdict in result.verdicts],
        "elapsed_sec": round(result.elapsed_sec, 6),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cache_read_tokens": result.cache_read_tokens,
        "cost_usd": result.cost_usd,
        "wrote_file": result.wrote_file,
        "score_notes": notes,
        "phases": result.phases,
    }


def _write_task(out: Path, mode: str, task, result, row: dict) -> None:
    dest = out / "tasks" / task.id / mode
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "result.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    (dest / "verdicts.json").write_text(
        json.dumps([verdict.model_dump() for verdict in result.verdicts], indent=2) + "\n",
        encoding="utf-8",
    )
    (dest / "final_message.md").write_text(result.final_message + "\n", encoding="utf-8")
    (dest / "deliverable.txt").write_text(result.deliverable_text, encoding="utf-8")
    (dest / "trace.json").write_text(
        json.dumps({"phases": result.phases, "logs": result.logs}, indent=2) + "\n",
        encoding="utf-8",
    )


def _mean(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    return sum(row["score"] for row in rows) / len(rows)


def _print_mode(name: str, rows: list[dict]) -> None:
    print(f"critic {name}")
    for row in rows:
        state = "no-verdict" if row["critic_passed"] is None else ("PASS" if row["critic_passed"] else "FAIL")
        print(
            f"  {row['id']}  score={row['score']}  retries={row['retries']}  "
            f"critic={state}  elapsed_sec={row['elapsed_sec']}  "
            f"tokens={row['input_tokens']}/{row['output_tokens']}  cost_usd={row['cost_usd']}"
        )
        for index, verdict in enumerate(row["verdicts"], start=1):
            label = "PASS" if verdict["passed"] else "FAIL"
            print(f"    verdict {index}: {label}")
            for issue in verdict["issues"]:
                print(f"      {issue}")
    print(f"  mean_score={_mean(rows)}")


async def evaluate(out: Path, critic: str, backend_name: str, samples: Path | None) -> dict:
    tasks = load_sample_tasks(samples)
    backend = build_backend(backend_name, {task.id: task for task in tasks})
    try:
        official = await probe_official()
    except Exception as exc:
        official = {
            "repo": OFFICIAL_REPO,
            "token_present": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
            "reachable": False,
            "detail": f"{type(exc).__name__}: {exc}",
        }
    modes = ["on", "off"] if critic == "both" else [critic]
    summary_modes: dict[str, dict] = {}
    out.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        rows = []
        for task in tasks:
            result, score, notes = await run_task(task, backend, critic_enabled=(mode == "on"))
            row = _row(task, result, score, notes)
            rows.append(row)
            _write_task(out, f"critic-{mode}", task, result, row)
        summary_modes[f"critic_{mode}"] = {"mean_score": _mean(rows), "tasks": rows}
    summary = {
        "dataset": "illustrative",
        "dataset_note": (
            "Self-authored sample tasks scored by this runner's reference checks. "
            "Not official PLE items and not graded by the PLE grader."
        ),
        "backend": backend_name,
        "official_dev_set": official,
        "modes": summary_modes,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out / "hf_access.json").write_text(json.dumps(official, indent=2) + "\n", encoding="utf-8")
    return summary


def _print_summary(summary: dict) -> None:
    official = summary["official_dev_set"]
    print(f"dataset={summary['dataset']} backend={summary['backend']}")
    print(
        "official dev set "
        f"reachable={official.get('reachable')} "
        f"metadata_status={official.get('metadata_status')} "
        f"file_status={official.get('file_status')} "
        f"gated={official.get('gated')} "
        f"token_present={official.get('token_present')}"
    )
    detail = official.get("detail") or ""
    if detail:
        print(f"official detail: {detail}")
    for name, mode in summary["modes"].items():
        _print_mode(name.removeprefix("critic_"), mode["tasks"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the harness on the illustrative sample set.")
    parser.add_argument("--out", default="runs/eval", help="directory for per-task artifacts and summary.json")
    parser.add_argument("--critic", choices=["on", "off", "both"], default="both")
    parser.add_argument("--backend", default=os.environ.get("MODEL_BACKEND", "scripted"))
    parser.add_argument("--samples", default=None, help="directory of illustrative task folders")
    args = parser.parse_args()
    samples = Path(args.samples) if args.samples else None
    summary = asyncio.run(evaluate(Path(args.out), args.critic, args.backend, samples))
    _print_summary(summary)
    print(f"wrote {args.out}/summary.json")


if __name__ == "__main__":
    main()
