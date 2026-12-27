# LMDP — Language Model Development Project

Воспроизводимый цикл разработки небольшой языковой модели: от сырых данных до оценки,
пять стадий обучения, одна команда запуска.

    DATA -> MODEL -> TRAIN -> EVAL     на каждой стадии: pt -> mid -> sft -> align -> rlvr

Модель по умолчанию: декодер на ~125M параметров (12 слоёв, hidden 768, GQA 12/4 с QK-norm,
RoPE, SwiGLU, RMSNorm, контекст 512).

## Статус

Все пять стадий проходят сквозной прогон через оркестратор на крошечной модели и синтетических
локальных данных (CPU, PyTorch 2.5.1, `torch.compile` выключен, language_id выключен). Это проверка того,
что части стыкуются, а не качества модели. GPU, источники HuggingFace, fastText и бенчмарки не проверялись.

## Стадии

| Стадия | Данные | Обучение | Главная метрика |
|---|---|---|---|
| pt | текст | языковая модель | perplexity |
| mid | текст | то же, от весов pt, меньший learning rate | perplexity |
| sft | диалоги | loss только на репликах ассистента | perplexity, instruction rouge / exact |
| align | пары chosen / rejected | DPO против модели sft | preference_accuracy |
| rlvr | задача и эталон | GRPO: награда за верный ответ, KL к модели align | verifiable_accuracy |

## Архитектура

| Часть | Делает |
|---|---|
| `lmdp/core` | data, tokenizer, model, train, eval, generate |
| `lmdp/monitoring` | логи, манифесты (Pydantic), телеметрия, mlflow |
| `lmdp/orchestrator` | порядок стадий, запуски, пропуск готовых шагов |
| `lmdp/settings` | `.env`, схемы конфигов, пути |
| `scripts` | точки входа: data, model, train, eval, main |

Принципы:

- Один пакет, один `Paths`, один логгер.
- Каждый шаг запускается отдельным процессом и обменивается файлами и манифестами.
- Конфиги принадлежат эксперименту, результаты принадлежат запуску.
- Итоговая модель стадии: среднее весов по последним (до 10) чекпоинтам, один файл.

## Установка

Нужен Python 3.12+ и PyTorch под вашу версию CUDA.

    pip install -e ".[dev]"

Для фильтра языка: `pip install -e ".[lang]"` (на Windows проще `fasttext-wheel`) и путь к
`lid.176.ftz` в `.env`. Остальные настройки машины описаны в `.env.example`.

## Перед первым запуском

- `tokenizer.yaml` задаёт словарь 4000, а `model.yaml` 32000. Выберите одно значение. Не больше 32767.
- `mid/data.yaml` повторяет источники pt. Укажите свои.
- Гиперпараметры align и rlvr стартовые, не подобранные.
- Для пробы оставьте `stages: [pt]` и уменьшите `target_tokens` и `max_steps`.

## Запуск

    python -m scripts.main --experiment experiments_1           # новый запуск
    python -m scripts.main --experiment experiments_1 --run 1   # продолжить запуск 1

Новый запуск очищает `DUMP` (только папку, созданную оркестратором). При продолжении выполненные
шаги с теми же конфигами пропускаются.

Один шаг отдельно (по умолчанию `experiments_1/run_001`):

    python -m scripts.train.run_train --stage pt
    python -m scripts.data.run_data --stage pt --list-stages
    python -m scripts.eval.chat --stage sft

## Структура

    experiments/<exp>/configs/                  общие конфиги и orchestrator.yaml
    experiments/<exp>/configs/<stage>/          data, cleaning, train, eval
    experiments/<exp>/run_NNN/manifests/<stage>/
    experiments/<exp>/run_NNN/models/<stage>/model.pt
    dump/<stage>/<шаг>/                         временное: данные, логи, чекпоинты
    cache/                                      кэш скачанных источников

## Контракт проекта

Вход: `--stage` и необязательные `LMDP_CONFIG_DIR`, `LMDP_RUN_DIR`, `LMDP_DUMP_DIR`,
`LMDP_CACHE_DIR`, `LMDP_PREV_STAGE`, `LMDP_CONFIG_HASH`.

Выход: `manifests/<stage>/<шаг>.json`, схема в `lmdp/monitoring/manifest.py`.

## Тесты

    python -m pytest

## Ограничения

- Генерация без KV-кэша: rlvr и метрики с генерацией медленные.
- Проверка ответа в rlvr: число сравнивается с последним числом ответа, текст целиком.
  Для кода и формул нужна своя функция в `lmdp/core/generate/simple.py`.
- Judge-оценка не реализована. Всё непосчитанное перечислено в `skipped` отчёта.
- Обучение рассчитано на одну GPU.
