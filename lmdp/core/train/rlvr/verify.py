"""Награда rlvr: текстовый ответ сравнивается с эталоном, код запускается с тестами."""
import re
from concurrent.futures import ThreadPoolExecutor

from lmdp.core.eval.sandbox import check_runner, passes
from lmdp.core.generate.simple import is_correct

PARALLEL = 8  # контейнеров одновременно: ответы группы проверяются не по очереди


def extract_code(text: str) -> str:
    """Берёт первый блок ```...```, а если его нет, весь ответ."""
    blocks = re.findall(r"```(?:python)?[ \t]*\n(.*?)```", text, flags=re.S)
    return blocks[0] if blocks else text


def score(texts: list[str], task: dict) -> list[float]:
    if task.get("kind") != "code":
        return [float(is_correct(text, task["answer"])) for text in texts]

    def run(text: str) -> float:
        return float(passes(f"{extract_code(text)}\n{task['tests']}", task["runner"]))

    with ThreadPoolExecutor(PARALLEL) as pool:
        return list(pool.map(run, texts))


def check_runners(tasks: list[dict]) -> None:
    for runner in {task["runner"] for task in tasks if task.get("kind") == "code"}:
        check_runner(runner)
