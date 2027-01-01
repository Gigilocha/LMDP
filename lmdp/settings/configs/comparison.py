"""configs/comparison.yaml: с кем, на чём и по каким метрикам сравнивать.

Значения по умолчанию совпадают с тем, что пишет готовый comparison.yaml, поэтому без файла тоже работает.
"""
import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ComparisonModel(Strict):
    name: str                 # id на HuggingFace или путь к папке
    benchmarks: bool = True   # гонять ли HumanEval и MBPP


class Benchmarks(Strict):
    datasets: list[Literal["humaneval", "mbpp"]] = ["humaneval", "mbpp"]
    max_new_tokens: int = 256
    runner: Literal["docker", "local"] = "docker"


class Source(Strict):
    language: str
    path: str
    fields: list[str]         # поля строки, склеиваются по порядку
    name: str | None = None
    split: str = "test"
    revision: str | None = None


class Slice(Strict):
    """Как режутся тексты одного набора. Набор даёт метрики <имя набора>_bpc_<язык>."""
    min_chars: int = 1
    max_chars: int = 1000
    per_source: int = 200
    languages: list[str]


class Holdout(Strict):
    sources: list[Source] = [
        Source(language="code", path="openai/openai_humaneval", fields=["prompt", "canonical_solution"]),
        Source(language="code", path="google-research-datasets/mbpp", name="sanitized", fields=["code"]),
        Source(language="ru", path="IlyaGusev/gazeta", revision="refs/convert/parquet", fields=["text"]),
        Source(language="en", path="abisee/cnn_dailymail", name="3.0.0", fields=["article"]),
    ]
    sets: dict[str, Slice] = {
        "holdout": Slice(languages=["code", "ru", "en"]),
        "long": Slice(min_chars=3000, max_chars=4000, per_source=100, languages=["ru", "en"]),
    }

    @property
    def id(self) -> str:
        """Меняется вместе с источниками или срезами: старые числа с новыми не смешиваются."""
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()[:10]


class Metric(Strict):
    key: str
    title: str
    best: Literal["min", "max", "none"] = "min"


class ComparisonConfig(Strict):
    models: list[ComparisonModel] = [ComparisonModel(name="HuggingFaceTB/SmolLM2-135M")]
    context: int = 1024       # окно чужих моделей при подсчёте bits/char
    benchmarks: Benchmarks = Benchmarks()
    holdout: Holdout = Holdout()
    forgetting: bool = True
    metrics: list[Metric] = [
        Metric(key="holdout_bpc_code", title="bits/char, код"),
        Metric(key="holdout_bpc_ru", title="bits/char, ru"),
        Metric(key="holdout_bpc_en", title="bits/char, en"),
        Metric(key="holdout_bpc_all", title="bits/char, всё"),
        Metric(key="long_bpc_ru", title="bits/char, длинные ru"),
        Metric(key="long_bpc_en", title="bits/char, длинные en"),
        Metric(key="humaneval_pass@1", title="HumanEval pass@1", best="max"),
        Metric(key="mbpp_pass@1", title="MBPP pass@1", best="max"),
        Metric(key="parameters", title="параметров", best="none"),
    ]


def load_comparison(configs: Path) -> ComparisonConfig:
    path = configs / "comparison.yaml"
    if not path.is_file():
        return ComparisonConfig()
    return ComparisonConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
