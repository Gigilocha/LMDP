"""MODEL: проверяет конфиг и собирает модель. Обучением не занимается."""
import argparse
import json
import sys

from lmdp.core.model.builder import build_model
from lmdp.monitoring.manifest import write_final_manifest
from lmdp.settings.load import load_model_config
from lmdp.settings.paths import ALL_STAGES, Paths


def main() -> int:
    parser = argparse.ArgumentParser(description="LMDP MODEL")
    parser.add_argument("--stage", choices=ALL_STAGES, required=True)
    stage = parser.parse_args().stage
    paths = Paths(stage)
    output = paths.work_dir("model") / "config.json"
    info = {"project": "model", "stage": stage, "inputs": {"config": paths.configs / "model.yaml"}}
    try:
        cfg = load_model_config(paths)
        params = sum(p.numel() for p in build_model(cfg).parameters())
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(cfg.model_dump(), indent=2), encoding="utf-8")
    except Exception as error:
        write_final_manifest(paths.manifest("model"), status="failed", error=str(error), **info)
        raise
    write_final_manifest(paths.manifest("model"), status="completed", outputs={"model_config": output},
                         metrics={"parameters": params}, **info)
    print(f"MODEL: {params / 1e6:.2f}M параметров -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
