"""С кэшем модель обязана давать те же логиты, что и без него."""
import pytest
import torch
import yaml

from lmdp.core.model.builder import build_model_from_dict
from lmdp.settings.paths import PROJECT_ROOT


@pytest.fixture(scope="module")
def model():
    path = PROJECT_ROOT / "experiments/experiments_1/configs/model.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["model"].update(hidden_size=64, num_layers=2)
    config["embeddings"]["token"].update(vocab_size=200, embedding_dim=64)
    config["attention"].update(num_heads=4, num_kv_heads=2, head_dim=16)
    config["mlp"]["intermediate_size"] = 128
    torch.manual_seed(0)
    return build_model_from_dict(config).eval()


# куски, на которые режется последовательность: по токену и по несколько
@pytest.mark.parametrize("chunks", [[1] * 20, [12, 1, 1, 1, 5], [3, 7, 10]])
@torch.inference_mode()
def test_cache_matches_full_forward(model, chunks):
    ids = torch.randint(0, 200, (2, sum(chunks)))
    full = model(ids)
    cache, parts, start = None, [], 0
    for size in chunks:
        logits, cache = model(ids[:, start:start + size], past_key_values=cache, use_cache=True)
        parts.append(logits)
        start += size
    assert torch.allclose(torch.cat(parts, dim=1), full, atol=1e-4)
    assert cache[0][0].shape == (2, 2, sum(chunks), 16)  # в кэше KV-головы, а не Q
