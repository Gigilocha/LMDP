"""Случайные очищенные документы в файл: python -m scripts.data.inspect_data --stage pt"""
import argparse
import random

import pyarrow.parquet as pq

from lmdp.settings.paths import ALL_STAGES, PROJECT_ROOT, Paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=ALL_STAGES, default="pt")
    parser.add_argument("--docs", type=int, default=20, help="документов из каждого источника")
    args = parser.parse_args()

    cleaned = Paths(args.stage).work_dir("data") / "cleaned"
    random.seed(0)
    parts = []
    for folder in sorted(cleaned.glob("*/*/train")):
        shards = sorted(folder.glob("*.parquet"))
        if not shards:
            continue
        texts = pq.read_table(shards[0], columns=["text"])["text"].to_pylist()
        name = f"{folder.parent.parent.name}/{folder.parent.name}"
        for i, text in enumerate(random.sample(texts, min(args.docs, len(texts))), 1):
            parts.append(f"{'=' * 30} {name} #{i} ({len(text)} символов) {'=' * 30}\n{text[:3000]}\n")
        print(f"{name}: документов в первом шарде {len(texts)}")

    if not parts:
        print(f"Очищенных данных нет в {cleaned}")
        return
    output = PROJECT_ROOT / f"data_review_{args.stage}.txt"
    output.write_text("\n".join(parts), encoding="utf-8")
    print(f"Смотри {output}")


if __name__ == "__main__":
    main()
