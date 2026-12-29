from lmdp.core.eval.benchmarks.code_bench import function_body, humaneval_task, mbpp_task, run_code_benchmark, saved_results
from lmdp.core.eval.sandbox import passes


def test_body_stops_at_top_level_code():
    assert function_body("    return 1\n\nprint(f())\n") == "    return 1\n"


def test_exit_does_not_count_as_passed():
    assert passes("assert 1 == 1", runner="local")
    assert not passes("import sys\nsys.exit(0)\nassert False", runner="local")


def test_reference_solutions_pass(tmp_path):
    human = humaneval_task({"task_id": "he/0", "prompt": "def add(a, b):\n", "entry_point": "add",
                            "test": "def check(f):\n    assert f(1, 2) == 3\n"})
    mbpp = mbpp_task({"task_id": 1, "prompt": "Square a number.", "test_list": ["assert sq(3) == 9"],
                      "test_imports": [], "code": "def helper(x):\n    return x\ndef sq(x): \n    return x * x"})
    answers = {human.prompt: "    return a + b\n", mbpp.prompt: "    return x * x\n"}
    result = run_code_benchmark(answers.get, [human, mbpp], "local", tmp_path / "out.jsonl", "test")
    assert result == {"pass@1": 1.0, "passed": 2, "total": 2}
    # сравнение берёт эти ответы, а не считает заново
    assert saved_results(tmp_path / "out.jsonl", [human, mbpp]) == result
    assert saved_results(tmp_path / "out.jsonl", [human])["total"] == 1
    assert saved_results(tmp_path / "no.jsonl", [human]) is None
