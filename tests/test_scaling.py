"""Расписание из epochs, кривая масштабирования и состав датасета."""
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lmdp.core.data.composition import composition
from lmdp.core.train.scaling import fit_power_law, resolve_schedule
from lmdp.settings.configs.train import TrainingConfig

BASE = dict(max_len=512, batch_size=8, gradient_accumulation_steps=2, learning_rate=1e-4,
            min_learning_rate=1e-5, grad_clip_norm=1.0, weight_decay=0.1,
            optimizer={"type": "hybrid", "params": {}})


def test_schedule_from_epochs():
    cfg = resolve_schedule(TrainingConfig(**BASE, epochs=2), examples=80_000)
    assert (cfg.max_steps, cfg.warmup_steps, cfg.eval_interval, cfg.checkpoint_interval) == (10_000, 200, 200, 50)


def test_explicit_values_win_and_length_is_required():
    cfg = resolve_schedule(TrainingConfig(**BASE, max_steps=100, warmup_steps=7), examples=10)
    assert (cfg.max_steps, cfg.warmup_steps) == (100, 7)
    with pytest.raises(ValueError):
        TrainingConfig(**BASE)


def test_power_law_is_recovered():
    points = [(d, 0.5 + 200 * d ** -0.3) for d in (2e7, 8e7, 3.2e8, 2e9)]
    law = fit_power_law(points)
    assert law.plateau == pytest.approx(0.5, abs=0.02)
    assert law.b == pytest.approx(0.3, abs=0.02)


def test_composition_counts_tokens_by_source(tmp_path):
    (tmp_path / "train").mkdir()
    pq.write_table(pa.table({"source": ["a", "a", "b"], "length": [10, 20, 70]}), tmp_path / "train/index.parquet")
    sources = [SimpleNamespace(name=n, weight=1.0) for n in ("a", "b", "c")]
    result = composition(tmp_path, {"ru": SimpleNamespace(share=1.0, sources=sources)})["train"]
    assert result["b"]["share"] == 0.7 and result["a"]["docs"] == 2
    assert result["c"] == {"docs": 0, "tokens": 0, "share": 0.0, "planned": 0.3333}
