"""Сколько данных нужно: кривая по запускам разного объёма.

python -m scripts.train.scaling code/pilot:4 code/scale_80m:1 code/main:1
"""
import argparse
import json

from lmdp.core.train.scaling import fit_power_law
from lmdp.settings.paths import ExperimentPaths


def point(spec: str, stage: str, metric: str) -> tuple[float, float]:
    experiment, number = spec.split(":")
    manifests = ExperimentPaths(experiment).run_dir(int(number)) / "manifests"
    data = json.loads((manifests / stage / "data.json").read_text(encoding="utf-8"))
    results = json.loads((manifests / "comparison" / f"{stage}.json").read_text(encoding="utf-8"))
    return data["metrics"]["data_flow"]["final_dataset"]["train"]["actual_tokens"], results[metric]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="эксперимент:номер_запуска")
    parser.add_argument("--stage", default="pt")
    parser.add_argument("--metric", default="holdout_bpc_all", help="должна мериться на общем наборе")
    args = parser.parse_args()

    points = sorted(point(spec, args.stage, args.metric) for spec in args.runs)
    for tokens, value in points:
        print(f"{tokens / 1e6:8.0f}M токенов  {args.metric} = {value:.4f}")
    law = fit_power_law(points)
    print(f"\nloss(D) = {law.plateau:.4f} + {law.a:.3g} * D^-{law.b:.3f}  (ошибка {law.error:.4f})")
    last = points[-1][0]
    for factor in (2, 4):
        print(f"прогноз на {last * factor / 1e9:.1f}B: {law(last * factor):.4f}")
    print(f"удвоение даёт меньше 1% начиная примерно с {law.tokens_until() / 1e9:.1f}B")
    if len(points) < 4:
        print("Точек всего три: это грубая прикидка, а не прогноз.")


if __name__ == "__main__":
    main()
