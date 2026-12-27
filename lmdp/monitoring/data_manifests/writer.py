from pathlib import Path

from lmdp.monitoring.data_manifests.schema import SCHEMAS


def write_manifest(path: Path, manifest: dict) -> None:
    """Проверяет по схеме и пишет атомарно (через tmp-файл)."""
    model = SCHEMAS[path.name].model_validate(manifest)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(model.model_dump_json(indent=2, exclude_none=True), encoding="utf-8")
    tmp.replace(path)


def read_manifest(path: Path) -> dict:
    """Читает и проверяет манифест шага."""
    text = path.read_text(encoding="utf-8")
    return SCHEMAS[path.name].model_validate_json(text).model_dump(exclude_none=True)


def _row_size(row: dict) -> int:
    if "text" in row:
        return len(row["text"].encode("utf-8")) + 100
    chars = sum(len(m["content"].encode("utf-8")) for m in row.get("prompt", []))
    chars += len(row.get("chosen", "").encode("utf-8"))
    chars += len(row.get("rejected", "").encode("utf-8"))
    return chars + 100

