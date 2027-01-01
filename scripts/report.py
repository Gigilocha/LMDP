"""python -m scripts.report --experiment code/main --run 1"""
import argparse

from lmdp.monitoring.report import write_report
from lmdp.settings.paths import ExperimentPaths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--run", type=int, help="по умолчанию последний")
    args = parser.parse_args()
    paths = ExperimentPaths(args.experiment)
    print(write_report(paths.run_dir(args.run or paths.next_run() - 1)))


if __name__ == "__main__":
    main()
