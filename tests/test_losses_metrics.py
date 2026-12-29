"""Loss и метрики."""
import math

import pytest
import torch

from lmdp.core.eval.metrics import LanguageLoss, token_nll
from lmdp.core.losses import build_loss


def test_uniform_logits_give_log_vocab():
    logits, labels = torch.zeros(2, 4, 10), torch.tensor([[1, 2, -100, 3], [4, 5, 6, -100]])
    assert build_loss("pt")(logits, labels).item() == pytest.approx(math.log(10))
    assert token_nll(logits, labels)[0, 2] == 0


def test_loss_is_chosen_by_name():
    logits, labels = torch.randn(1, 5, 8), torch.randint(0, 8, (1, 5))
    plain = build_loss("pt")(logits, labels)
    assert not torch.isclose(build_loss("pt", "label_smoothing", {"smoothing": 0.3})(logits, labels), plain)
    assert build_loss("align", params={"beta": 0.5})(torch.zeros(3), torch.zeros(3)).item() == pytest.approx(math.log(2))
    with pytest.raises(ValueError):
        build_loss("pt", "dpo")


def test_val_loss_is_split_by_language():
    logits = torch.zeros(1, 4, 10)
    logits[0, :2, 1] = 20.0  # первые два токена (документ на code) угаданы
    languages = LanguageLoss(["code", "ru"])
    languages.add(logits, torch.tensor([[1, 1, 1, 1]]), torch.tensor([[0, 0, 1, 1]]))
    result = languages.result()
    assert result["val_loss_code"] < 0.01
    assert result["val_loss_ru"] == pytest.approx(math.log(10))
    assert result["val_loss"] == pytest.approx((result["val_loss_code"] + result["val_loss_ru"]) / 2)
