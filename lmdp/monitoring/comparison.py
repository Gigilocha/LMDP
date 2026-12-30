"""comparison.md: свои стадии и чужие модели рядом. Модели не загружаются, только читаются результаты."""
import json
from pathlib import Path

from lmdp.settings.paths import ALL_STAGES

# (ключ, подпись, что лучше)
ROWS = [
    ("holdout_bpc_code", "bits/char, код", min), ("holdout_bpc_ru", "bits/char, ru", min),
    ("holdout_bpc_en", "bits/char, en", min), ("holdout_bpc_all", "bits/char, всё", min),
    ("long_bpc_ru", "bits/char, длинные ru", min), ("long_bpc_en", "bits/char, длинные en", min),
    ("humaneval_pass@1", "HumanEval pass@1", max), ("mbpp_pass@1", "MBPP pass@1", max),
    ("parameters", "параметров", None),
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def model_names(run_dir: Path) -> list[str]:
    """Папки в models/: стадии по порядку, за ними их сохранённые копии (mid_v1)."""
    names = [p.name for p in (run_dir / "models").glob("*") if (p / "model.safetensors").is_file()]
    order = {stage: i for i, stage in enumerate(ALL_STAGES)}
    return sorted(names, key=lambda n: (order.get(n.split("_")[0], len(order)), n))


def own_results(run_dir: Path, name: str) -> dict:
    """Метрики из eval стадии плюс то, что досчитал compare.py для старых запусков."""
    extra = read_json(run_dir / "comparison" / f"{name}.json")
    return extra | read_json(run_dir / "manifests" / name / "eval.json").get("metrics", {})


def forgetting_table(run_dir: Path, columns: dict[str, dict]) -> list[str]:
    """Строка: данные стадии. Столбец: модель. Процент: хуже или лучше модели самой этой стадии."""
    probes = sorted((p.stem for p in (run_dir / "probes").glob("*.jsonl")),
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
    columns = {name: own_results(run_dir, name) for name in model_names(run_dir)}
    own = dict(columns)  # забывание считается только для своих моделей: токенизатор общий
    for path in sorted((run_dir.parent.parent / "baselines").glob("*.json")):
        columns[path.stem.split("__")[-1]] = read_json(path)

    lines = [f"# Сравнение: {run_dir.parent.name} / {run_dir.name}", "",
             "Жирным лучшее в строке. bits/char: меньше лучше, pass@1: больше лучше.", "",
             "| Метрика | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for key, title, best in ROWS:
        values = [column.get(key) for column in columns.values()]
        known = [v for v in values if v is not None]
        if not known:
            continue
        cells = []
        for value in values:
            text = "" if value is None else f"{value / 1e6:.1f}M" if key == "parameters" else f"{value:.4f}"
            cells.append(f"**{text}**" if best and len(known) > 1 and value == best(known) else text)
        lines.append(f"| {title} | " + " | ".join(cells) + " |")

    lines += forgetting_table(run_dir, own)

    output = run_dir / "comparison.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output
