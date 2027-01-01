"""Склейка и продолжение запусков MLflow."""
from mlflow.tracking import MlflowClient

from scripts.merge_mlflow import merge, stage_of


def test_stage_is_read_from_any_old_name():
    for name in ("pt", "pt_run", "code_main/run_001/pt", "code_main/run_001/pt (перенос 2)"):
        assert stage_of(name) == "pt"
    assert stage_of("mid_v1") == "mid_v1"


def test_split_runs_become_one(tmp_path):
    client = MlflowClient(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    for start, steps, value in ((1000, (10, 20), 3.0), (2000, (20, 30), 2.0)):
        run = client.create_run("0", run_name="pt_run", start_time=start).info.run_id
        for step in steps:
            client.log_metric(run, "val_loss", value, timestamp=start + step, step=step)
    assert merge(client, "pt") == (2, 3)
    [result] = client.search_runs(["0"])
    history = {p.step: p.value for p in client.get_metric_history(result.info.run_id, "val_loss")}
    assert result.info.run_name == "pt" and history == {10: 3.0, 20: 2.0, 30: 2.0}
