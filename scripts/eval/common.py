"""Загрузка готовой модели запуска для ручной проверки."""
import argparse
import os

from lmdp.core.model.loader import load_model_package
from lmdp.settings.device import resolve_device
from lmdp.settings.env import get_env_settings
from lmdp.settings.load import load_eval_config
from lmdp.settings.paths import ALL_STAGES, DEFAULT_EXPERIMENT, ExperimentPaths, Paths


def run_parser(default_stage: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--run", type=int, help="номер запуска, по умолчанию последний")
    parser.add_argument("--stage", choices=ALL_STAGES, default=default_stage)
    return parser


def load(args: argparse.Namespace):
    experiment = ExperimentPaths(args.experiment)
    run_dir = experiment.run_dir(args.run or experiment.next_run() - 1)
    saved = run_dir / "configs"
    os.environ["LMDP_RUN_DIR"] = str(run_dir)
    os.environ["LMDP_CONFIG_DIR"] = str(saved if saved.is_dir() else experiment.configs)

    paths = Paths(args.stage)
    device = resolve_device(get_env_settings().device)
    model, tokenizer = load_model_package(paths.model_dir(), device=device)
    return model, tokenizer, load_eval_config(paths).generate, device
