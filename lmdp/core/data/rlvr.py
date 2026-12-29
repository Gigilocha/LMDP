"""DATA для rlvr: задача + эталонный ответ. Текст задач не чистится, чтобы не испортить условие."""
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from transformers import PreTrainedTokenizerFast


def _rows(source: dict, token: str | None):
    if source["kind"] == "local":
        with open(source["location"], encoding="utf-8") as file:
            yield from (json.loads(line) for line in file if line.strip())
        return
    from datasets import load_dataset

    yield from load_dataset(
        source["location"], source.get("subset"), split=source.get("split", "train"),
        revision=source.get("revision", "main"), streaming=True, token=token,
    )


def _task(source: dict, row: dict) -> dict | None:
    """Приводит строку источника к задаче. Набор ключей всегда одинаковый: это колонки parquet."""
    prompt = str(row[source.get("prompt_field", "prompt")]).strip()
    if source.get("task", "text") == "code":
        tests = row["test_list"]
        if not prompt or not tests:
            return None
        # один тест показываем в условии: по нему модель узнаёт имя функции
        prompt = f"{prompt}\nExample: {tests[0]}"
        code_tests = "\n".join([*(row.get("test_imports") or []), *tests])
        return {"prompt": prompt, "kind": "code", "answer": "", "tests": code_tests,
                "runner": source.get("runner", "docker")}

    answer = str(row[source.get("answer_field", "answer")])
    if source.get("answer_after"):
        answer = answer.split(source["answer_after"])[-1]
    answer = answer.strip()
    if not prompt or not answer:
        return None
    return {"prompt": prompt, "kind": "text", "answer": answer, "tests": "", "runner": ""}


def build_rlvr_tasks(config_path: Path, work_dir: Path, token: str | None = None) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))["rlvr"]
    tokenizer = PreTrainedTokenizerFast.from_pretrained((work_dir / "tokenizer").as_posix())
    tasks = []
    for source in cfg["sources"]:
        for row in _rows(source, token):
            task = _task(source, row)
            if task is None:
                continue
            # тот же формат диалога, что и в SFT
            text = f"<|user_start|>\n{task.pop('prompt')}\n<|assistant_start|>\n"
            ids = [tokenizer.bos_token_id] + tokenizer.encode(text, add_special_tokens=False)
            tasks.append({"prompt_ids": ids, "source": source["name"], **task})
            if len(tasks) >= cfg["max_tasks"]:
                break
        if len(tasks) >= cfg["max_tasks"]:
            break
    if len(tasks) < 2:
        raise ValueError("Для rlvr нужно хотя бы 2 задачи")

    random.Random(cfg["seed"]).shuffle(tasks)
    val_size = max(1, int(len(tasks) * cfg["val_split_ratio"]))
    for split, rows in (("val", tasks[:val_size]), ("train", tasks[val_size:])):
        folder = work_dir / "dataset" / split
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), folder / "tasks.parquet")
    return {"train_tasks": len(tasks) - val_size, "val_tasks": val_size}
