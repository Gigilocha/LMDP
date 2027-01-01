"""Журнал аномалий, блокировка запуска, конфиг sft."""
import json
import os

import pytest

from lmdp.monitoring.anomalies import AnomalyLog
from lmdp.orchestrator.lock import run_lock


def test_spike_is_written_with_documents(tmp_path):
    log = AnomalyLog(tmp_path / "a.jsonl", lambda i: {"window": i, "docs": [{"doc_id": i, "source": "s", "language": "ru"}]}, warmup_steps=10)
    for step in range(100):
        assert log.check(step, 2.0 + 0.01 * (step % 3), 1.0, [step]) is None
    assert log.check(100, 4.0, 1.0, [7, 8])
    record = json.loads((tmp_path / "a.jsonl").read_text(encoding="utf-8"))
    assert record["step"] == 100 and [w["window"] for w in record["windows"]] == [7, 8]
    text = (tmp_path / "a.md").read_text(encoding="utf-8")
    assert "- ru / s: 2" in text and "- doc_id=7, source=s, language=ru" in text


def test_second_run_is_blocked_and_stale_lock_is_removed(tmp_path):
    dump = tmp_path / "dump"
    with run_lock(dump):
        with pytest.raises(RuntimeError):
            with run_lock(dump):
                pass
    (tmp_path / "dump.lock").write_text("999999999")
    with run_lock(dump):
        assert (tmp_path / "dump.lock").read_text() == str(os.getpid())
    assert not (tmp_path / "dump.lock").exists()


def test_sft_config_of_main_experiment_loads(monkeypatch):
    from lmdp.settings.load import get_config
    from lmdp.settings.paths import PROJECT_ROOT

    monkeypatch.setenv("LMDP_CONFIG_DIR", str(PROJECT_ROOT / "experiments/code/main/configs"))
    get_config.cache_clear()
    config = get_config("sft")
    get_config.cache_clear()
    assert config.data.context_length == 1024
