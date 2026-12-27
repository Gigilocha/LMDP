"""Манифесты и конфиги эксперимента."""
import pytest
from pydantic import ValidationError

from lmdp.monitoring.manifest import Manifest
from lmdp.settings.load import config_files, get_config, load_eval_config, load_model_config, load_train_config
from lmdp.settings.paths import ALL_STAGES, ExperimentPaths, Paths


def test_manifest_rejects_wrong_status():
    with pytest.raises(ValidationError):
        Manifest(project="data", stage="pt", status="complete")
    with pytest.raises(ValidationError):
        Manifest(project="data", stage="pt", status="failed")


def test_manifest_roundtrip(tmp_path):
    manifest = Manifest(project="train", stage="sft", status="completed", outputs={"model": tmp_path / "m.pt"})
    manifest.save(tmp_path / "train.json")
    assert Manifest.load(tmp_path / "train.json") == manifest


@pytest.mark.parametrize("stage", ALL_STAGES)
def test_experiment_configs_load(stage):
    paths = Paths(stage)
    load_model_config(paths)
    load_train_config(paths)
    load_eval_config(paths)
    if stage != "rlvr":
        get_config(stage)
    for project in ("data", "model", "train", "eval"):
        for name in config_files(project, stage):
            assert (ExperimentPaths("experiments_1").configs / name).is_file(), name
