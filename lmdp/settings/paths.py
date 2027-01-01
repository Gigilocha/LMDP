"""Единственное место, где формируются пути проекта."""
import os
from pathlib import Path
from types import SimpleNamespace

from lmdp.settings.env import get_env_settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALL_STAGES = ("pt", "mid", "sft", "align", "rlvr")
DEFAULT_EXPERIMENT = "experiments_1"


def _path(env_name: str, default: Path) -> Path:
    """Переменная оркестратора важнее значения по умолчанию; относительный путь считается от корня."""
    path = Path(os.environ.get(env_name) or default)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def experiment_name(experiment_dir: Path) -> str:
    """Имя эксперимента это путь внутри experiments/: code/main, code/pilot."""
    try:
        return experiment_dir.resolve().relative_to(PROJECT_ROOT / "experiments").as_posix()
    except ValueError:
        return experiment_dir.name


def keep_root() -> Path:
    """dump/keep: длинные артефакты, которые переживают новый запуск (очистка dump их не трогает)."""
    return _path("LMDP_DUMP_DIR", PROJECT_ROOT / (get_env_settings().dump or "dump")) / "keep"


def keep_dir(run_dir: Path) -> Path:
    """Артефакты одного запуска: пробы, ответы бенчмарков, аномалии, лог оркестратора."""
    return keep_root() / experiment_name(run_dir.parent) / run_dir.name


class ExperimentPaths:
    """Пути оркестратора: эксперимент и его запуски."""

    def __init__(self, experiment: str, root: Path = PROJECT_ROOT):
        env = get_env_settings()
        self.root = root
        self.experiment = root / "experiments" / experiment
        self.name = experiment_name(self.experiment)
        self.configs = self.experiment / "configs"
        self.dump = (root / (env.dump or "dump")).resolve()
        self.cache = (root / (env.cache or "cache")).resolve()

    def run_dir(self, number: int) -> Path:
        return self.experiment / f"run_{number:03d}"

    def next_run(self) -> int:
        numbers = [int(p.name[4:]) for p in self.experiment.glob("run_*") if p.name[4:].isdigit()]
        return max(numbers, default=0) + 1


class Paths:
    """Пути одной стадии. Шаг запускается и без оркестратора: тогда берутся значения по умолчанию."""

    def __init__(self, stage: str):
        if stage not in ALL_STAGES:
            raise ValueError(f"Неизвестная стадия: {stage}. Доступны: {ALL_STAGES}")
        self.stage = stage
        default = ExperimentPaths(DEFAULT_EXPERIMENT)
        self.configs = _path("LMDP_CONFIG_DIR", default.configs)
        self.run = _path("LMDP_RUN_DIR", default.run_dir(1))
        self.dump = _path("LMDP_DUMP_DIR", default.dump)
        self.cache = _path("LMDP_CACHE_DIR", default.cache)

    def work_dir(self, project: str, stage: str | None = None) -> Path:
        return self.dump / (stage or self.stage) / project

    @property
    def keep(self) -> Path:
        return keep_dir(self.run)

    @property
    def tokenizer_manifest(self) -> Path:
        # токенизатор один на весь запуск, поэтому и манифест не лежит внутри стадии
        return self.run / "manifests" / "tokenizer_manifest.json"

    def manifest(self, project: str) -> Path:
        return self.run / "manifests" / self.stage / f"{project}.json"

    def model_dir(self, stage: str | None = None) -> Path:
        return self.run / "models" / (stage or self.stage)

    def data_manifests_dir(self, stage: str | None = None) -> Path:
        # История запуска лежит в запуске, а не в dump
        return self.run / "manifests" / (stage or self.stage) / "data"

    @property
    def prev_stage(self) -> str | None:
        index = ALL_STAGES.index(self.stage)
        return os.environ.get("LMDP_PREV_STAGE") or (ALL_STAGES[index - 1] if index else None)


# ---------- внутренняя раскладка data ----------

# Версия раскладки. Меняешь вложенность — бампаешь, все шаги инвалидируются.
LAYOUT_VERSION = "v2"

STAGES = ALL_STAGES
STEPS = ("cleaning", "tokenizer", "tokenization", "dataset")

# Директории шагов
CLEANED_DIR = "cleaned"
TOKENIZER_DIR = "tokenizer"
TOKENIZER_SAMPLE_DIR = "tokenizer_sample"
TOKENIZED_DIR = "tokenized"
DATASET_DIR = "dataset"
RUNS_DIR = "runs"
DROPPED_DIR = "dropped_samples"

# Шарды: единый префикс для writer и reader
SHARD_PREFIX = "shard_"
SHARD_SUFFIX = ".parquet"

# ЕДИНЫЙ источник правды: шаг → (папка, имя манифеста)
STEP_MANIFESTS: dict[str, tuple[str, str]] = {
    "cleaning":     ("manifests",   "cleaning_manifest.json"),
    "tokenizer":    ("manifests", "tokenizer_manifest.json"),
    "tokenization": ("manifests", "tokenized_manifest.json"),
    "dataset":      ("manifests",   "dataset_manifest.json"),
}

PIPELINE_MANIFEST_NAME = "pipeline_manifest.json"
SAMPLE_MANIFEST_NAME = "tokenizer_sample_manifest.json"
SUCCESS_MARKER_NAME = "success.json"


# --- стадии ---

def stage_dir(base: Path, stage: str) -> Path:
    """output/pt, output/sft, output/align. Токенизатор живёт на корне base."""
    return base / stage


# --- манифесты ---

def step_manifest_path(base: Path, step: str) -> Path:
    folder, name = STEP_MANIFESTS[step]
    return base / folder / name


def step_manifest_relpath(step: str) -> str:
    return Path(*STEP_MANIFESTS[step]).as_posix()


def pipeline_manifest_path(base: Path) -> Path:
    return base / PIPELINE_MANIFEST_NAME


def run_manifest_path(base: Path, run_id: str) -> Path:
    return base / RUNS_DIR / run_id / PIPELINE_MANIFEST_NAME


def tokenizer_sample_manifest_path(base: Path) -> Path:
    return base / TOKENIZER_SAMPLE_DIR / SAMPLE_MANIFEST_NAME


# Совместимость со старыми импортами — делегируют в step_manifest_path
def cleaned_manifest_path(base: Path) -> Path:
    return step_manifest_path(base, "cleaning")


def tokenizer_manifest_path(base: Path) -> Path:
    return step_manifest_path(base, "tokenizer")


def tokenized_manifest_path(base: Path) -> Path:
    return step_manifest_path(base, "tokenization")


def dataset_manifest_path(base: Path) -> Path:
    return step_manifest_path(base, "dataset")


# --- артефакты ---

def shard_filename(shard_index: int) -> str:
    return f"{SHARD_PREFIX}{shard_index:04d}{SHARD_SUFFIX}"


def shard_glob_pattern() -> str:
    return f"{SHARD_PREFIX}*{SHARD_SUFFIX}"


def cleaned_dir(base: Path, lang: str, split: str) -> Path:
    return base / CLEANED_DIR / lang / split


def cleaned_split_dir(base: Path, split: str) -> Path:
    return base / CLEANED_DIR / split


def cleaned_source_split_dir(base: Path, lang: str, source: str, split: str) -> Path:
    return base / CLEANED_DIR / lang / source / split


def success_marker_path(base: Path, lang: str, source: str, split: str) -> Path:
    return cleaned_source_split_dir(base, lang, source, split) / SUCCESS_MARKER_NAME


def tokenized_source_split_dir(base: Path, lang: str, source: str, split: str) -> Path:
    return base / TOKENIZED_DIR / lang / source / split


def tokenizer_sample_dir(base: Path) -> Path:
    return base / TOKENIZER_SAMPLE_DIR


def tokenizer_dir(base: Path) -> Path:
    return base / TOKENIZER_DIR


def dataset_dir(base: Path, split: str) -> Path:
    return base / DATASET_DIR / split


def dropped_samples_dir(base: Path, lang: str) -> Path:
    return base / CLEANED_DIR / DROPPED_DIR / lang


def run_dir(base: Path, run_id: str) -> Path:
    return base / RUNS_DIR / run_id



def data_env(stage: str) -> SimpleNamespace:
    """Рабочие папки data одной стадии и токен HuggingFace."""
    work = Paths(stage).work_dir("data")
    token = get_env_settings().hf_token
    if token:
        os.environ.setdefault("HF_TOKEN", token)
    return SimpleNamespace(output_dir=work, logs_dir=work / "logs",
                           stages_manifests_dir=Paths(stage).data_manifests_dir(),
                           tokenizer_manifest=Paths(stage).tokenizer_manifest, hf_token=token)
