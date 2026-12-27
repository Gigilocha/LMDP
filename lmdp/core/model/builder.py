import torch.nn as nn
from lmdp.core.model.architectures.registry import ARCHITECTURE_REGISTRY
from lmdp.settings.configs.model import ModelConfig


def build_model(cfg: ModelConfig) -> nn.Module:
    arch = cfg.model.architecture
    try:
        cls = ARCHITECTURE_REGISTRY[arch]
    except KeyError as exc:
        raise ValueError(f"Unknown model architecture: {arch}") from exc
    return cls(cfg)


def build_model_from_dict(config_dict: dict) -> nn.Module:
    cfg = ModelConfig.model_validate(config_dict)
    return build_model(cfg)