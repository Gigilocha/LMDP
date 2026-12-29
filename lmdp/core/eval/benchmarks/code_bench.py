"""HumanEval и MBPP: модель дописывает функцию, тесты запускаются, считается pass@1."""
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from lmdp.core.eval.sandbox import passes
from lmdp.monitoring.progress import progress_bar


@dataclass
class Task:
    task_id: str
    prompt: str  # начало функции, которое получает модель
    tests: str   # код проверки после ответа


def humaneval_task(row: dict) -> Task:
    return Task(row["task_id"], row["prompt"], f"{row['test']}\ncheck({row['entry_point']})")


def mbpp_task(row: dict) -> Task:
    # MBPP даёт описание словами: берём заголовок функции из эталона и один пример из тестов
    code, tests = row["code"].replace("\r\n", "\n"), row["test_list"]
    headers = re.findall(r"^def (\w+)(.*:)[ \t]*$", code, flags=re.M)
    name, rest = next((h for h in headers if f"{h[0]}(" in tests[0]), headers[0])
    imports = "".join(f"{line}\n" for line in code.split("\n") if line.startswith(("import ", "from ")))
    prompt = f'{imports}def {name}{rest}\n    """{row["prompt"]}\n    Example: {tests[0]}\n    """\n'
    setup = "\n".join(row.get("test_imports") or [])
    return Task(f"mbpp/{row['task_id']}", prompt, "\n".join([setup, *tests]))


DATASETS = {
    "humaneval": ({"path": "openai/openai_humaneval", "split": "test"}, humaneval_task),
    "mbpp": ({"path": "google-research-datasets/mbpp", "name": "sanitized", "split": "test"}, mbpp_task),
}


def load_tasks(name: str, max_tasks: int | None = None) -> list[Task]:
    from datasets import load_dataset

    source, convert = DATASETS[name]
    tasks = [convert(row) for row in load_dataset(**source)]
    return tasks[:max_tasks]


def function_body(completion: str) -> str:
    """Берём только тело функции: всё до первой строки без отступа."""
    lines = []
    for line in completion.split("<|")[0].split("\n"):
        if line.strip() and not line[0].isspace():
            break
        lines.append(line)
    return "\n".join(lines).rstrip() + "\n"


def saved_results(path: Path, tasks: list[Task]) -> dict | None:
    """Готовые ответы из eval. None, если файла нет или в нём не все задачи."""
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    passed_by_id = {row["task_id"]: row["passed"] for row in rows}
    if not tasks or any(task.task_id not in passed_by_id for task in tasks):
        return None
    passed = sum(passed_by_id[task.task_id] for task in tasks)
    return {"pass@1": passed / len(tasks), "passed": passed, "total": len(tasks)}


def run_code_benchmark(generate: Callable[[str], str], tasks: list[Task], runner: str,
                       output: Path, label: str) -> dict:
    """generate(prompt) -> продолжение. Ответы пишутся в output, чтобы их можно было прочитать."""
    output.parent.mkdir(parents=True, exist_ok=True)
    passed = 0
    with output.open("w", encoding="utf-8") as file:
        for task in progress_bar(tasks, desc=label):
            raw = generate(task.prompt)
            body = function_body(raw)
            ok = passes(f"{task.prompt}{body}\n{task.tests}", runner)
            passed += ok
            file.write(json.dumps({"task_id": task.task_id, "passed": ok, "prompt": task.prompt,
                                   "completion": body, "raw": raw}, ensure_ascii=False) + "\n")
    return {"pass@1": passed / len(tasks) if tasks else 0.0, "passed": passed, "total": len(tasks)}
