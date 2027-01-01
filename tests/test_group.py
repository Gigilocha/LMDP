"""Перенос экспериментов в общую папку."""
from scripts.group_experiments import rewrite_paths


def test_paths_in_manifests_follow_the_folder():
    data = {"outputs": {"model": "E:\\my\\LMDP\\experiments\\code_main\\run_001\\models\\pt"},
            "other": ["/x/experiments/code_main/run_001", "dump/pt", "experiments/code_mainly/run_001"]}
    result = rewrite_paths(data, "code_main", "code/main")
    assert result["outputs"]["model"] == "E:\\my\\LMDP\\experiments\\code\\main\\run_001\\models\\pt"
    assert result["other"] == ["/x/experiments/code/main/run_001", "dump/pt", "experiments/code_mainly/run_001"]
