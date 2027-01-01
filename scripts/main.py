"""Оркестратор: python -m scripts.main --experiment experiments_1"""
import argparse
import sys

from lmdp.monitoring.logger import setup_logger
from lmdp.monitoring.comparison import write_comparison
from lmdp.monitoring.report import write_report
from lmdp.orchestrator.runner import STAGES, run
from lmdp.settings.paths import ExperimentPaths, keep_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="LMDP orchestrator")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--run", type=int, help="продолжить этот запуск; без флага создаётся новый")
    parser.add_argument("--stage", choices=STAGES)
    args = parser.parse_args()

    paths = ExperimentPaths(args.experiment)
    if not (paths.configs / "orchestrator.yaml").exists():
        parser.error(f"нет конфига {paths.configs / 'orchestrator.yaml'}")
    resume = args.run is not None
    if resume and not paths.run_dir(args.run).exists():
        parser.error(f"нет запуска {paths.run_dir(args.run)}")
    number = args.run if resume else paths.next_run()

    logger = setup_logger("orchestrator", keep_dir(paths.run_dir(number)) / "orchestrator.log")
    ok = run(paths, number, logger, resume=resume, only_stage=args.stage)
    logger.info("Отчёт: %s", write_report(paths.run_dir(number)))
    logger.info("Сравнение: %s", write_comparison(paths.run_dir(number)))
    logger.info("Запуск %03d: %s", number, "готово" if ok else "остановлен с ошибкой")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
