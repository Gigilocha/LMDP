"""Сводная таблица."""
import json

from lmdp.monitoring.comparison import write_comparison


def test_stages_and_baselines_side_by_side(tmp_path, monkeypatch):
    monkeypatch.setenv("LMDP_DUMP_DIR", str(tmp_path / "dump"))
    run = tmp_path / "exp" / "run_001"
    for name, value in (("mid", 1.2), ("pt", 1.1), ("mid_v1", 1.3)):
        (run / "models" / name).mkdir(parents=True)
        (run / "models" / name / "model.safetensors").touch()
        (run / "manifests" / name).mkdir(parents=True)
        (run / "manifests" / name / "eval.json").write_text(json.dumps({"metrics": {"holdout_bpc_ru": value}}))
    (tmp_path / "dump/keep/baselines").mkdir(parents=True)
    (run.parent / "configs").mkdir()
    (run.parent / "configs" / "comparison.yaml").write_text("models: [{name: org/other}]")
    (tmp_path / "dump/keep/baselines/org__other.json").write_text(json.dumps({"holdout_bpc_ru": 2.0}))
    text = write_comparison(run).read_text(encoding="utf-8")
    assert "| Метрика | pt | mid | mid_v1 | other |" in text
    assert "**1.1000**" in text


def test_forgetting_is_relative_to_the_stage_model(tmp_path, monkeypatch):
    monkeypatch.setenv("LMDP_DUMP_DIR", str(tmp_path / "dump"))
    run = tmp_path / "exp" / "run_001"
    probes = tmp_path / "dump/keep/exp/run_001/probes"
    probes.mkdir(parents=True)
    (probes / "pt.jsonl").touch()
    for name, value in (("pt", 2.0), ("mid", 2.2)):
        (run / "models" / name).mkdir(parents=True)
        (run / "models" / name / "model.safetensors").touch()
        (run / "manifests" / name).mkdir(parents=True)
        (run / "manifests" / name / "eval.json").write_text(json.dumps({"metrics": {"retention_pt": value}}))
    assert "| pt | 2.000 | 2.200 (+10.0%) |" in write_comparison(run).read_text(encoding="utf-8")
    assert (run / "manifests" / "comparison" / "comparison.md").is_file()


def test_new_run_keeps_artifacts(tmp_path):
    from types import SimpleNamespace

    from lmdp.orchestrator.runner import prepare_dump

    paths = SimpleNamespace(dump=tmp_path / "dump", experiment=tmp_path / "exp")
    (paths.dump / "keep").mkdir(parents=True)  # лог оркестратора появляется раньше проверки
    prepare_dump(paths, "run_001", resume=False)
    for name in ("keep", "pt"):
        (paths.dump / name).mkdir(exist_ok=True)
        (paths.dump / name / "file").touch()
    prepare_dump(paths, "run_002", resume=False)
    assert (paths.dump / "keep" / "file").exists() and not (paths.dump / "pt").exists()


def test_config_matches_defaults_and_new_slices_drop_old_numbers():
    from lmdp.monitoring.comparison import fresh
    from lmdp.settings.configs.comparison import Holdout, load_comparison
    from lmdp.settings.paths import PROJECT_ROOT

    config = load_comparison(PROJECT_ROOT / "experiments/code/main/configs")
    assert config.holdout.id == Holdout().id and [m.benchmarks for m in config.models] == [True, False, False]
    old = {"holdout_bpc_ru": 1.0, "long_bpc_ru": 1.0, "mbpp_pass@1": 0.1}
    assert fresh(old, config.holdout) == old
    changed = config.holdout.model_copy(deep=True)
    changed.sets["holdout"].max_chars = 500
    assert fresh(old, changed) == {"mbpp_pass@1": 0.1}
