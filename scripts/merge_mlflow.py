"""Склеивает куски одного обучения, разбитого на несколько запусков MLflow.

python -m scripts.merge_mlflow --experiment code/main --run 1 --stage pt
"""
import argparse
import re
import shutil

from mlflow.entities import Param
from mlflow.tracking import MlflowClient

from lmdp.monitoring.mlflow import database_uri
from lmdp.settings.paths import ExperimentPaths


def stage_of(name: str) -> str:
    """pt, pt_run, code_main/run_001/pt, "... (перенос 2)" -> pt"""
    return re.sub(r" \(.*\)$", "", name).split("/")[-1].removesuffix("_run")


def merge(client: MlflowClient, stage: str) -> tuple[int, int]:
    runs = [r for r in client.search_runs(["0"], order_by=["attributes.start_time ASC"])
            if stage_of(r.info.run_name) == stage]
    if len(runs) < 2:
        return len(runs), 0

    points, params, tags = {}, {}, {}
    for run in runs:  # от старых к новым: после перезапуска шаги повторяются, берётся поздний
        params |= run.data.params
        tags |= {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")}
        for key in run.data.metrics:
            for point in sorted(client.get_metric_history(run.info.run_id, key), key=lambda p: p.timestamp):
                points[key, point.step] = point

    target = client.create_run("0", run_name=stage, start_time=runs[0].info.start_time,
                               tags=tags | {"stage": stage}).info.run_id
    values = sorted(points.values(), key=lambda p: (p.key, p.step))
    for i in range(0, len(values), 1000):
        client.log_batch(target, metrics=values[i:i + 1000])
    client.log_batch(target, params=[Param(k, v) for k, v in params.items()][:100])
    client.set_terminated(target)
    for run in runs:
        client.delete_run(run.info.run_id)  # помечается удалённым, из базы не стирается
    return len(runs), len(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--stage", required=True)
    args = parser.parse_args()

    paths = ExperimentPaths(args.experiment)
    if paths.dump.with_name(paths.dump.name + ".lock").exists():
        parser.error("идёт обучение: запусти после него, чтобы не мешать записи в базу")
    run_dir = paths.run_dir(args.run)
    database = run_dir / "mlflow.db"
    if not database.is_file():
        parser.error(f"нет базы {database}")
    shutil.copy2(database, database.with_suffix(".backup.db"))

    found, count = merge(MlflowClient(database_uri(run_dir)), args.stage)
    if found < 2:
        print(f"Склеивать нечего: найдено запусков {found}")
    else:
        print(f"Склеено запусков: {found}, точек: {count}")


if __name__ == "__main__":
    main()
