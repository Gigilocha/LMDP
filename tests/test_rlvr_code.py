"""Награда за код и сборка задач."""
from lmdp.core.data.rlvr import _task
from lmdp.core.train.rlvr.verify import extract_code, score


def test_code_is_taken_from_markdown_block():
    assert extract_code("Вот:\n```python\nx = 1\n```\nготово") == "x = 1\n"
    assert extract_code("x = 2") == "x = 2"


def test_reward_runs_tests():
    source = {"task": "code", "runner": "local"}
    row = {"prompt": "Square a number.", "test_list": ["assert sq(3) == 9"], "test_imports": []}
    task = _task(source, row)
    assert "assert sq(3) == 9" in task["prompt"]
    answers = ["```python\ndef sq(x):\n    return x * x\n```", "def sq(x):\n    return x", "не знаю"]
    assert score(answers, task) == [1.0, 0.0, 0.0]


def test_text_task_keeps_same_columns():
    text = _task({"answer_after": "####"}, {"prompt": "2+2?", "answer": "мыслю #### 4"})
    code = _task({"task": "code"}, {"prompt": "f", "test_list": ["assert f()"]})
    assert text.keys() == code.keys() and text["answer"] == "4"
