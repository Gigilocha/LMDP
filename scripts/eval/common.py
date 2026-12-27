"""Загрузка готовой модели запуска для ручной проверки."""
from lmdp.core.model.loader import load_model_package
from lmdp.settings.device import resolve_device
from lmdp.settings.env import get_env_settings
from lmdp.settings.load import load_eval_config
from lmdp.settings.paths import Paths


def load(stage: str):
    paths = Paths(stage)
    device = resolve_device(get_env_settings().device)
    model, tokenizer = load_model_package(paths.model_file(), device=device)
    return model, tokenizer, load_eval_config(paths).generate, device
