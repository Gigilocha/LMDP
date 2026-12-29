"""Готовая модель это папка в раскладке HuggingFace: config.json, model.safetensors, токенизатор."""
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_model

from lmdp.settings.configs.model import ModelConfig


def save_model_package(model: torch.nn.Module, cfg: ModelConfig, path: Path, tokenizer=None) -> Path:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    config = {"model_type": "lmdp", "lmdp_config": cfg.model_dump()}
    if tokenizer is not None:
        config["bos_token_id"] = tokenizer.bos_token_id
        config["eos_token_id"] = tokenizer.eos_token_id
        tokenizer.save_pretrained(tmp.as_posix())
    (tmp / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    save_model(model, str(tmp / "model.safetensors"))  # умеет связанные (tied) веса

    shutil.rmtree(path, ignore_errors=True)
    tmp.replace(path)
    return path
