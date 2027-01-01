"""Состав уже собранного датасета: python -m scripts.data.composition --stage mid"""
import argparse
import json

from lmdp.core.data.composition import composition, format_table
from lmdp.settings.load import get_config
from lmdp.settings.paths import ALL_STAGES, ExperimentPaths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="code/main")
    parser.add_argument("--stage", choices=ALL_STAGES, required=True)
    args = parser.parse_args()

    experiment = ExperimentPaths(args.experiment)
    import os

    os.environ["LMDP_CONFIG_DIR"] = str(experiment.configs)
    dataset = experiment.dump / args.stage / "data" / "dataset"
    result = composition(dataset, get_config(args.stage).data.languages)
    if not result:
        parser.error(f"нет датасета в {dataset}")
    print("\n".join(format_table(result)))


if __name__ == "__main__":
    main()
