"""Переносит артефакты запуска из старой раскладки в dump/keep. Запускается один раз.

python -m scripts.migrate_layout --experiment code/main --run 1
"""
import argparse
import shutil
from pathlib import Path

from lmdp.monitoring.comparison import write_comparison
from lmdp.monitoring.report import write_report
from lmdp.settings.paths import ExperimentPaths, keep_dir, keep_root


def move(source: Path, target: Path) -> None:
    if not source.exists():
        return
    if target.exists():
        print(f"пропущено, уже есть: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(source, target)
    print(f"{source} -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--run", type=int, required=True)
    args = parser.parse_args()
    paths = ExperimentPaths(args.experiment)
    if paths.dump.with_name(paths.dump.name + ".lock").exists():
        parser.error("идёт запуск: переноси после него")
    run_dir = paths.run_dir(args.run)
    if not run_dir.is_dir():
        parser.error(f"нет запуска {run_dir}")
    keep, experiments = keep_dir(run_dir), paths.experiment.parent

    move(run_dir / "probes", keep / "probes")
    move(run_dir / "orchestrator.log", keep / "orchestrator.log")
    for stage_dir in sorted((run_dir / "manifests").glob("*")):
        if stage_dir.name == "comparison":
            continue
        move(stage_dir / "benchmarks", keep / "benchmarks" / stage_dir.name)
        for suffix in ("jsonl", "md"):
            move(stage_dir / f"anomalies.{suffix}", keep / "anomalies" / f"{stage_dir.name}.{suffix}")
        (stage_dir / "mlflow_run_id").unlink(missing_ok=True)

    old = run_dir / "comparison"
    for path in sorted(old.glob("*.json")):
        if path.stem != "comparison":
            move(path, run_dir / "manifests" / "comparison" / path.name)
    move(old, keep / "comparison")

    for path in sorted((experiments / "baselines").glob("*.json")):
        move(path, keep_root() / "baselines" / path.name)
    move(experiments / "baselines" / "answers", keep_root() / "baselines" / "answers")
    move(experiments / "holdout", paths.cache / "holdout")
    move(experiments / "mlflow.db", run_dir / "mlflow.db")

    for name in ("eval_texts.jsonl", "holdout_texts.jsonl", "report.md", "comparison.md"):
        (run_dir / name).unlink(missing_ok=True)
    shutil.rmtree(experiments / "baselines", ignore_errors=True)
    write_report(run_dir)
    write_comparison(run_dir)


if __name__ == "__main__":
    main()
