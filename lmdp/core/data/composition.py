"""Из чего на самом деле состоит финальный датасет: доли источников в токенах против плана."""
from pathlib import Path

import pyarrow.parquet as pq


def planned_shares(languages: dict) -> dict[str, float]:
    """Доля источника по конфигу: доля языка, поделённая по весам источников."""
    shares = {}
    for language in languages.values():
        total = sum(source.weight for source in language.sources)
        for source in language.sources:
            shares[source.name] = language.share * source.weight / total
    return shares


def composition(dataset_dir: Path, languages: dict) -> dict:
    """Считает по всему index.parquet каждого сплита: это быстро, выборка не нужна."""
    planned = planned_shares(languages)
    result = {}
    for split in ("train", "val"):
        path = dataset_dir / split / "index.parquet"
        if not path.is_file():
            continue
        table = pq.read_table(path, columns=["source", "length"]).group_by("source").aggregate(
            [("length", "sum"), ("length", "count")]).to_pylist()
        total = sum(row["length_sum"] for row in table)
        rows = {row["source"]: {"docs": row["length_count"], "tokens": row["length_sum"],
                                "share": round(row["length_sum"] / total, 4),
                                "planned": round(planned.get(row["source"], 0.0), 4)} for row in table}
        for name, share in planned.items():  # источник из плана, не давший ни токена, тоже виден
            rows.setdefault(name, {"docs": 0, "tokens": 0, "share": 0.0, "planned": round(share, 4)})
        result[split] = rows
    return result


def format_table(result: dict) -> list[str]:
    lines = []
    for split, rows in result.items():
        lines += [f"Состав {split}:", "", "| Источник | документов | токенов | доля | по плану |", "|---|---|---|---|---|"]
        lines += [f"| {name} | {r['docs']} | {r['tokens']} | {r['share']:.1%} | {r['planned']:.1%} |"
                  for name, r in sorted(rows.items(), key=lambda item: -item[1]["tokens"])]
        lines.append("")
    return lines
