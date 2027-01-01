"""README.md запуска: всё о нём в одном файле, собирается из манифестов."""
from pathlib import Path

from lmdp.core.data.composition import format_table
from lmdp.monitoring.manifest import Manifest
from lmdp.settings.paths import experiment_name, ALL_STAGES


def _value(value) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _table(metrics: dict) -> list[str]:
    rows = [(k, v) for k, v in metrics.items() if isinstance(v, (int, float, str))]
    return ["| Показатель | Значение |", "|---|---|", *[f"| {k} | {_value(v)} |" for k, v in rows], ""] if rows else []


def _data(flow: dict) -> list[str]:
    lines = []
    for source, info in flow.get("raw_sources", {}).items():
        lines.append(f"- {source}: {info.get('cleaned_chars')} символов ({info.get('completion_pct')}% плана)")
    dataset = flow.get("final_dataset", {})
    for split in ("train", "val"):
        if split in dataset:
            lines.append(f"- {split}: {dataset[split].get('actual_tokens')} токенов")
    return [*lines, ""] if lines else []


def write_report(run_dir: Path) -> Path:
    lines = [f"# Отчёт: {experiment_name(run_dir.parent)} / {run_dir.name}", ""]
    for stage in ALL_STAGES:
        folder = run_dir / "manifests" / stage
        manifests = {}
        for project in ("data", "train", "eval"):
            path = folder / f"{project}.json"
            if path.is_file():
                try:
                    manifests[project] = Manifest.load(path)
                except ValueError:
                    lines += [f"Не читается манифест {stage}/{project}.json", ""]
        if not manifests:
            continue
        lines += [f"## {stage}", ""]
        for project, manifest in manifests.items():
            duration = f", {manifest.duration_seconds / 3600:.2f} ч" if manifest.duration_seconds else ""
            commit = f", коммит {manifest.git_commit}" if manifest.git_commit else ""
            lines += [f"### {project}: {manifest.status}{duration}{commit}", ""]
            metrics = dict(manifest.metrics)
            lines += _data(metrics.pop("data_flow", None) or {})
            lines += format_table(metrics.pop("composition", None) or {})
            lines += _table(metrics)

    output = run_dir / "README.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    return output
