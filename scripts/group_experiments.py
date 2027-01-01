"""Складывает эксперименты одной темы в общую папку: experiments/code/{main,pilot,...}. Запускается один раз.

python -m scripts.group_experiments
"""
import json
import re
from pathlib import Path

from lmdp.monitoring.comparison import write_comparison
from lmdp.monitoring.report import write_report
from lmdp.settings.env import get_env_settings
from lmdp.settings.paths import PROJECT_ROOT

MOVES = {"code_main": "code/main", "code_pilot": "code/pilot",
         "scale_80m": "code/scale_80m", "scale_320m": "code/scale_320m"}


def dump_roots() -> list[Path]:
    """Основной dump и соседние (например dump_scale)."""
    custom = get_env_settings().dump
    roots = {p for p in PROJECT_ROOT.glob("dump*") if p.is_dir()}
    if custom:
        roots.add((PROJECT_ROOT / custom).resolve())
    return sorted(roots)


def rewrite_paths(value, old: str, new: str):
    """В манифестах лежат абсолютные пути: без замены оркестратор решит, что выходов нет."""
    if isinstance(value, dict):
        return {k: rewrite_paths(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [rewrite_paths(v, old, new) for v in value]
    if isinstance(value, str):
        pattern = rf"experiments([\\/]){re.escape(old)}(?=[\\/]|$)"
        return re.sub(pattern, lambda m: f"experiments{m[1]}{new.replace('/', m[1])}", value)
    return value


def main() -> None:
    experiments = PROJECT_ROOT / "experiments"
    for dump in dump_roots():
        if dump.with_name(dump.name + ".lock").exists():
            raise SystemExit(f"идёт запуск ({dump.name}.lock): переноси после него")

    for old, new in MOVES.items():
        source, target = experiments / old, experiments / new
        if not source.is_dir():
            continue
        if target.exists():
            raise SystemExit(f"уже есть {target}: убери её или {source}, сливать не буду")
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
        print(f"{old} -> {new}")

        for path in target.glob("run_*/manifests/**/*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            path.write_text(json.dumps(rewrite_paths(data, old, new), ensure_ascii=False, indent=2),
                            encoding="utf-8")
        for dump in dump_roots():
            kept = dump / "keep" / old
            if kept.is_dir():
                (dump / "keep" / new).parent.mkdir(parents=True, exist_ok=True)
                kept.rename(dump / "keep" / new)
            owner = dump / ".owner"
            if owner.is_file() and owner.read_text(encoding="utf-8").startswith(f"{old}/"):
                owner.write_text(new + owner.read_text(encoding="utf-8")[len(old):], encoding="utf-8")

        readme = target / "README.md"
        if readme.is_file():
            text = readme.read_text(encoding="utf-8")
            readme.write_text(text.replace(f"--experiment {old}", f"--experiment {new}")
                              .replace(f"# {old}", f"# {new}"), encoding="utf-8")
        for run_dir in sorted(target.glob("run_*")):
            write_report(run_dir)
            write_comparison(run_dir)


if __name__ == "__main__":
    main()
