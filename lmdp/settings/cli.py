import argparse

from lmdp.settings.paths import ALL_STAGES, STEPS


def add_common(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--stage", choices=ALL_STAGES, default="pt")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def parse_stage_argv(description: str = "") -> tuple[str, argparse.Namespace]:
    args = add_common(description).parse_args()
    return args.stage, args


def create_pipeline_parser() -> argparse.ArgumentParser:
    parser = add_common("LMDP DATA: подготовка данных для обучения")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=None,
                        help="Шаги для запуска (по умолчанию все). Было --stages.")
    parser.add_argument("--force", action="store_true",
                        help="Игнорировать идемпотентность")
    parser.add_argument("--dry-run", action="store_true",
                        help="Показать план, не запуская")
    parser.add_argument("--list-stages", action="store_true",
                        help="Показать статус шагов для стадии и выйти")
    return parser
