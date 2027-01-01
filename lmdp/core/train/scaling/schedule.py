"""epochs -> шаги, warmup, интервалы. Значение, заданное в конфиге явно, не меняется."""
import math

from lmdp.settings.configs.train import TrainingConfig

WARMUP_FRACTION = 0.02
EVALS = 50          # точек на графике val
CHECKPOINTS = 200   # усредняются последние 10, то есть последние 5% обучения


def resolve_schedule(cfg: TrainingConfig, examples: int) -> TrainingConfig:
    steps = cfg.max_steps
    if steps is None:
        steps = max(1, math.ceil(cfg.epochs * examples / (cfg.batch_size * cfg.gradient_accumulation_steps)))
    fraction = WARMUP_FRACTION if cfg.warmup_fraction is None else cfg.warmup_fraction
    defaults = {
        "max_steps": steps,
        "warmup_steps": round(steps * fraction),
        "eval_interval": max(1, steps // EVALS),
        "checkpoint_interval": max(1, steps // CHECKPOINTS),
    }
    return cfg.model_copy(update={k: v for k, v in defaults.items() if getattr(cfg, k) is None})
