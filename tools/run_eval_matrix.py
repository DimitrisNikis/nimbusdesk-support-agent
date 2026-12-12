import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from uuid import uuid4

from run_cases import run_batch, validate_live_cases, write_json
from validate_data import ROOT, read_jsonl

PHASES = ((1, "baseline"), (1, "candidate"), (2, "candidate"), (2, "baseline"))


def main():
    parser = argparse.ArgumentParser(
        description="Сравнить две версии на выбранном наборе сценариев"
    )
    parser.add_argument("--split", choices=("eval", "custom"), default="eval")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()

    cases = read_jsonl(f"cases_{args.split}.jsonl")
    validate_live_cases(cases, args.split)
    groups = [cases[i :: args.jobs] for i in range(args.jobs)]
    attempts = len(cases) * len(PHASES)
    for repeat, config in PHASES:
        print(f"repeat={repeat} config={config} cases={len(cases)}")
    print(f"Attempts: {attempts}; parallel stands: {args.jobs}", flush=True)
    if args.plan:
        return 0

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = "issued-eval" if args.split == "eval" else "custom-eval"
    experiment_id = f"{name}-{stamp}-{uuid4().hex[:8]}"
    directory = ROOT / "reports" / "experiments" / experiment_id
    directory.mkdir(parents=True)
    manifest_path = directory / "manifest.json"
    manifest = {
        "experiment_id": experiment_id,
        "git_commit": commit,
        "split": args.split,
        "parallel_stands": args.jobs,
        "planned_attempts": attempts,
        "phases": [],
    }

    for repeat, config in PHASES:
        phase = {"repeat": repeat, "config": config, "groups": []}
        for number, group in enumerate(groups, start=1):
            batch_id = f"{experiment_id}-r{repeat}-{config}-g{number}"
            phase["groups"].append(
                {
                    "batch_id": batch_id,
                    "cases": [case["case_id"] for case in group],
                    "summary": f"reports/batches/{batch_id}/summary.json",
                    "status": "queued",
                }
            )
        manifest["phases"].append(phase)

    write_json(manifest_path, manifest)
    print(f"MANIFEST: {manifest_path}", flush=True)
    all_passed = True
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for phase in manifest["phases"]:
            repeat, config = phase["repeat"], phase["config"]
            print(f"START repeat={repeat} config={config}", flush=True)
            experiment = {
                "experiment_id": experiment_id,
                "git_commit": commit,
                "repeat": repeat,
                "parallel_stands": args.jobs,
            }
            pending = {}
            for entry, group in zip(phase["groups"], groups):
                entry["status"] = "running"
                job = pool.submit(
                    run_batch,
                    group,
                    args.split,
                    config,
                    batch_id=entry["batch_id"],
                    experiment=experiment,
                )
                pending[job] = entry
            write_json(manifest_path, manifest)

            for job in as_completed(pending):
                entry = pending[job]
                try:
                    entry["exit_code"] = job.result()
                    summary = json.loads(
                        (ROOT / entry["summary"]).read_text(encoding="utf-8")
                    )
                    entry["counts"] = summary["counts"]
                    entry["status"] = "finished"
                    if entry["exit_code"]:
                        all_passed = False
                except (OSError, ValueError, KeyError) as error:
                    entry.update(status="runner_error", error=str(error))
                write_json(manifest_path, manifest)
            if any(entry["status"] == "runner_error" for entry in phase["groups"]):
                print(f"Runner error; see {manifest_path}", flush=True)
                return 2
    print(f"MANIFEST: {manifest_path}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
