import torch

from lmdp.core.model.builder import build_model
from lmdp.core.model.loader import load_model_package, load_model
from lmdp.core.model.packager import save_model_package


def test_load_model_from_config_obj(tiny_config):
    m = load_model(tiny_config)
    assert m is not None


def test_load_model_from_dict(tmp_path):
    import lmdp.core.model.loader as loader_mod
    # load_model с dict
    from .conftest import BASE_CONFIG
    m = load_model(BASE_CONFIG)
    assert m is not None


def test_load_model_from_yaml(tmp_path):
    import yaml
    from .conftest import BASE_CONFIG
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(BASE_CONFIG), encoding="utf-8")
    m = load_model(p)
    assert m is not None


def test_package_roundtrip(tmp_path, tiny_config, tiny_input):
    model = build_model(tiny_config).eval()
    with torch.no_grad():
        ref = model(tiny_input)

    path = save_model_package(model, tiny_config, tmp_path / "model")
    loaded, tokenizer = load_model_package(path)

    assert tokenizer is None
    with torch.no_grad():
        assert torch.allclose(ref, loaded(tiny_input), atol=1e-6)
def test_quality_keeps_long_varied_text():
    from lmdp.core.data.cleaning.rules.filtration import quality

    # начало разнообразное, дальше слова повторяются: длинный текст не должен отсеиваться
    head = " ".join("слово" + "а" * (i % 7) + "бвгдежз"[i % 7] + "xyz"[i % 3] for i in range(30))
    varied = " ".join(f"{a}{b}{c}о" for a in "бвгдк" for b in "аеиуы" for c in "лмнрст")
    text = f"{varied} " + f"{head} " * 300
    assert quality(text, unique_window=150) == text
