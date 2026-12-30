"""Сводная таблица."""
import json

from lmdp.monitoring.comparison import write_comparison


def test_stages_and_baselines_side_by_side(tmp_path):
    run = tmp_path / "exp" / "run_001"
    for name, value in (("mid", 1.2), ("pt", 1.1), ("mid_v1", 1.3)):
        (run / "models" / name).mkdir(parents=True)
        (run / "models" / name / "model.safetensors").touch()
        (run / "manifests" / name).mkdir(parents=True)
        (run / "manifests" / name / "eval.json").write_text(json.dumps({"metrics": {"holdout_bpc_ru": value}}))
    (tmp_path / "baselines").mkdir()
    (tmp_path / "baselines" / "org__other.json").write_text(json.dumps({"holdout_bpc_ru": 2.0}))
    text = write_comparison(run).read_text(encoding="utf-8")
    assert "| Метрика | pt | mid | mid_v1 | other |" in text
    assert "**1.1000**" in text


def test_forgetting_is_relative_to_the_stage_model(tmp_path):
    run = tmp_path / "exp" / "run_001"
    (run / "probes").mkdir(parents=True)
    (run / "probes" / "pt.jsonl").touch()
    for name, value in (("pt", 2.0), ("mid", 2.2)):
        (run / "models" / name).mkdir(parents=True)
        (run / "models" / name / "model.safetensors").touch()
        (run / "manifests" / name).mkdir(parents=True)
        (run / "manifests" / name / "eval.json").write_text(json.dumps({"metrics": {"retention_pt": value}}))
    assert "| pt | 2.000 | 2.200 (+10.0%) |" in write_comparison(run).read_text(encoding="utf-8")
