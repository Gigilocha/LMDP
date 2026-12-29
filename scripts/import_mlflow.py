"""Переносит графики из старой базы (она лежала в dump) в общую.

python -m scripts.import_mlflow dump/pt/train/mlflow/mlflow.db --name code_main/run_001/pt
"""
import argparse
from pathlib import Path

from mlflow.tracking import MlflowClient

from lmdp.monitoring.mlflow import database_uri
from lmdp.settings.paths import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.database.is_file():
        parser.error(f"нет файла {args.database}")

    old = MlflowClient(f"sqlite:///{args.database.resolve().as_posix()}")
    new = MlflowClient(database_uri(PROJECT_ROOT / "experiments"))
    for number, run in enumerate(old.search_runs(["0"], order_by=["attributes.start_time ASC"]), 1):
        target = new.create_run("0", run_name=f"{args.name} (перенос {number})").info.run_id
        points = [p for key in run.data.metrics for p in old.get_metric_history(run.info.run_id, key)]
        for i in range(0, len(points), 1000):
            new.log_batch(target, metrics=points[i:i + 1000])
        new.set_terminated(target)
        print(f"{args.name}: перенесено точек {len(points)}")


if __name__ == "__main__":
    main()
