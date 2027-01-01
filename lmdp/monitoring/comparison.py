"""comparison.md: свои стадии и чужие модели рядом. Модели не загружаются, только читаются результаты."""
import json
from pathlib import Path

from lmdp.settings.configs.comparison import Holdout, load_comparison
from lmdp.settings.paths import experiment_name, ALL_STAGES, keep_dir, keep_root

BEST = {"min": min, "max": max, "none": None}


def fresh(results: dict, holdout: Holdout) -> dict:
    """Выкидывает bits/char, посчитанные на других текстах. Без метки это набор по умолчанию."""
    if results.get("holdout_id", Holdout().id) == holdout.id:
        return results
    prefixes = tuple(f"{name}_bpc_" for name in {*holdout.sets, *Holdout().sets})
    return {k: v for k, v in results.items() if not k.startswith(prefixes) and k != "holdout_id"}


def slug(name: str) -> str:
    return name.replace("\\", "/").rstrip("/").replace("/", "__").replace(":", "")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def model_names(run_dir: Path) -> list[str]:
    """Папки в models/: стадии по порядку, за ними их сохранённые копии (mid_v1)."""
    names = [p.name for p in (run_dir / "models").glob("*") if (p / "model.safetensors").is_file()]
    order = {stage: i for i, stage in enumerate(ALL_STAGES)}
    return sorted(names, key=lambda n: (order.get(n.split("_")[0], len(order)), n))


def own_results(run_dir: Path, name: str, holdout: Holdout) -> dict:
    """Метрики из eval стадии плюс то, что досчитал compare.py (для старых запусков и новых срезов)."""
    extra = read_json(run_dir / "manifests" / "comparison" / f"{name}.json")
    evaluated = read_json(run_dir / "manifests" / name / "eval.json").get("metrics", {})
    trained = read_json(run_dir / "manifests" / name / "train.json").get("metrics", {})
    size = {"parameters": trained["parameters"]} if "parameters" in trained else {}
    return size | fresh(extra, holdout) | fresh(evaluated, holdout)


def forgetting_table(run_dir: Path, columns: dict[str, dict]) -> list[str]:
    """Строка: данные стадии. Столбец: модель. Процент: хуже или лучше модели самой этой стадии."""
    probes = sorted((p.stem for p in (keep_dir(run_dir) / "probes").glob("*.jsonl")),
                    key=lambda s: ALL_STAGES.index(s) if s in ALL_STAGES else len(ALL_STAGES))
    keys = [key for probe in probes
            for key in sorted({k for c in columns.values() for k in c
                               if k == f"retention_{probe}" or k.startswith(f"retention_{probe}_")})]
    if not keys:
        return []
    lines = ["", "## Забывание", "",
             "Loss на токен на данных стадии, меньше лучше. Процент: отличие от модели самой стадии, "
             "плюс означает, что забыто.", "",
             "| Данные | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for key in keys:
        stage, _, language = key.removeprefix("retention_").partition("_")
        own = columns.get(stage, {}).get(key)
        cells = []
        for name, column in columns.items():
            value = column.get(key)
            if value is None:
                cells.append("")
            elif own and name != stage:
                cells.append(f"{value:.3f} ({(value / own - 1) * 100:+.1f}%)")
            else:
                cells.append(f"{value:.3f}")
        lines.append(f"| {stage}{', ' + language if language else ''} | " + " | ".join(cells) + " |")
    return lines


def write_comparison(run_dir: Path) -> Path:
    config = load_comparison(run_dir.parent / "configs")
    columns = {name: own_results(run_dir, name, config.holdout) for name in model_names(run_dir)}
    own = dict(columns)  # забывание считается только для своих моделей: токенизатор общий
    for model in config.models:  # только модели из comparison.yaml и в его порядке
        results = fresh(read_json(keep_root() / "baselines" / f"{slug(model.name)}.json"), config.holdout)
        if results:
            columns[slug(model.name).split("__")[-1]] = results

    folder = run_dir / "manifests" / "comparison"
    folder.mkdir(parents=True, exist_ok=True)
    for name, results in columns.items():  # по файлу на колонку: свои стадии и чужие модели
        if results:
            (folder / f"{name}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [f"# Сравнение: {experiment_name(run_dir.parent)} / {run_dir.name}", "",
             "Жирным лучшее в строке. bits/char: меньше лучше, pass@1: больше лучше.", "",
             "| Метрика | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for metric in config.metrics:
        key, title, best = metric.key, metric.title, BEST[metric.best]
        values = [column.get(key) for column in columns.values()]
        known = [v for v in values if v is not None]
        if not known:
            continue
        cells = []
        for value in values:
            text = "" if value is None else f"{value / 1e6:.1f}M" if key == "parameters" else f"{value:.4f}"
            cells.append(f"**{text}**" if best and len(known) > 1 and value == best(known) else text)
        lines.append(f"| {title} | " + " | ".join(cells) + " |")

    if config.forgetting:
        lines += forgetting_table(run_dir, own)

    output = folder / "comparison.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output
