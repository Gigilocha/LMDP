import json
from pathlib import Path
import torch
from safetensors.torch import load_model as load_weights
import yaml

from lmdp.core.model.builder import build_model, build_model_from_dict
from lmdp.settings.configs.model import ModelConfig


def load_model(config, *, device: str = "cpu") -> torch.nn.Module:
    """
    Загрузка модели по конфигу для обучения.
    config: ModelConfig | dict | str | Path (yaml/json)
    """
    if isinstance(config, ModelConfig):
        cfg = config
    elif isinstance(config, dict):
        cfg = ModelConfig.model_validate(config)
    elif isinstance(config, (str, Path)):
        path = Path(config)
        with path.open(encoding="utf-8") as f:
            if path.suffix in (".yaml", ".yml"):
                raw = yaml.safe_load(f)
            else:
                raw = json.load(f)
        cfg = ModelConfig.model_validate(raw)
    else:
        raise TypeError(f"Unsupported config type: {type(config)}")

    model = build_model(cfg)
    return model.to(device)


def load_model_package(path: Path, device: str = "cpu"):
    """Загрузка готовой модели из папки. Возвращает (model, tokenizer | None)."""
    path = Path(path)
    weights = path / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"Model package not found: {weights}")

    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    cfg = ModelConfig.model_validate(config["lmdp_config"])
    model = build_model(cfg)
    load_weights(model, str(weights))

    tokenizer = None
    if (path / "tokenizer.json").is_file():
        from transformers import PreTrainedTokenizerFast

        tokenizer = PreTrainedTokenizerFast.from_pretrained(path.as_posix())

    model.to(device)
    model.eval()
    model.context_length = cfg.sequence.max_length
    return model, tokenizer
