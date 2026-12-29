"""Загрузка конфигов. Каждый шаг читает только своё."""
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

from lmdp.settings.configs.benchmark import BenchmarkConfig
from lmdp.settings.configs.cleaning import CleaningConfig
from lmdp.settings.configs.data import DataConfig
from lmdp.settings.configs.eval import RULES, PTEvalRules
from lmdp.settings.configs.generate import GenerateConfig
from lmdp.settings.configs.model import ModelConfig
from lmdp.settings.configs.tokenizer import TokenizerConfig
from lmdp.settings.configs.train import TrainingConfig
from lmdp.settings.paths import Paths


def read_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not data:
        raise ValueError(f"Пустой конфиг: {path}")
    return data


def config_files(project: str, stage: str) -> list[str]:
    """Какие конфиги влияют на шаг. По ним считается config_hash."""
    if project == "data":
        files = ["tokenizer.yaml", "model.yaml", f"{stage}/data.yaml"]
        return files if stage == "rlvr" else files + ["data.yaml", f"{stage}/cleaning.yaml"]
    if project == "train":
        return ["model.yaml", f"{stage}/train.yaml"]
    return ["model.yaml", "generate.yaml", "benchmarks.yaml", f"{stage}/eval.yaml", f"{stage}/prompts.yaml"]


def load_model_config(paths: Paths) -> ModelConfig:
    return ModelConfig.model_validate(read_yaml(paths.configs / "model.yaml"))


class DataBundle(BaseModel):
    data: DataConfig
    cleaning: CleaningConfig
    tokenizer: TokenizerConfig


@lru_cache(maxsize=5)
def get_config(stage: str = "pt") -> DataBundle:
    """Конфиг data: общий data.yaml, поверх него значения стадии."""
    paths = Paths(stage)
    merged = read_yaml(paths.configs / "data.yaml") | read_yaml(paths.configs / stage / "data.yaml")[stage]
    # стадия может задать свой контекст (mid растягивает его), иначе берётся из model.yaml
    merged.setdefault("context_length", load_model_config(paths).sequence.max_length)
    return DataBundle(
        data=DataConfig(**merged),
        cleaning=CleaningConfig(**read_yaml(paths.configs / stage / "cleaning.yaml")[stage]),
        tokenizer=TokenizerConfig(**read_yaml(paths.configs / "tokenizer.yaml")),
    )


class TrainBundle(BaseModel):
    model: ModelConfig
    training: TrainingConfig


def load_train_config(paths: Paths) -> TrainBundle:
    training = read_yaml(paths.configs / paths.stage / "train.yaml")[paths.stage]
    return TrainBundle(model=load_model_config(paths), training=TrainingConfig(**training))


class EvalBundle(BaseModel):
    generate: GenerateConfig
    benchmarks: BenchmarkConfig
    rules: PTEvalRules


def load_eval_config(paths: Paths) -> EvalBundle:
    stage = paths.stage
    return EvalBundle(
        generate=GenerateConfig(**read_yaml(paths.configs / "generate.yaml")["generate"]),
        benchmarks=BenchmarkConfig(**read_yaml(paths.configs / "benchmarks.yaml")["benchmark"]),
        rules=RULES[stage](**read_yaml(paths.configs / stage / "eval.yaml")[f"{stage}_eval"]),
    )
