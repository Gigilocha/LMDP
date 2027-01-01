# LMDP: Language Model Development Project

Полный цикл разработки небольшой языковой модели с нуля на одной видеокарте: от сырых данных
до обученной модели и её оценки. Одна команда запускает эксперимент, а всё, что в нём
происходило, остаётся в манифестах.

    на каждой стадии:  DATA -> TRAIN -> EVAL
    стадии:            pt -> mid -> sft -> align -> rlvr

## Возможности

- **Данные:** потоковая загрузка с HuggingFace, очистка, дедупликация, свой BPE-токенизатор,
  смесь источников по заданным долям.
- **Модель:** декодер с GQA, QK-norm, RoPE, SwiGLU и RMSNorm; FlexAttention при обучении,
  KV-кэш при генерации.
- **Обучение:** pretrain, mid-training с растяжением контекста, SFT, DPO и GRPO
  (награда за пройденные тесты); Muon + AdamW, bfloat16, продолжение с чекпоинта.
- **Оценка:** perplexity по языкам, HumanEval и MBPP с запуском кода в Docker, примеры
  генерации, сравнение с моделями из HuggingFace.
- **Воспроизводимость:** конфиги эксперимента, манифесты на Pydantic с хешем конфигов и коммитом,
  пропуск уже выполненных шагов, журнал скачков loss.

## Стадии

| Стадия | На чём учится | Что происходит | Метрика |
|---|---|---|---|
| pt | тексты и код | языковая модель с нуля | perplexity |
| mid | отобранные тексты | продолжение с длинным контекстом | perplexity |
| sft | диалоги | loss только на ответах ассистента | perplexity, pass@1 |
| align | пары chosen / rejected | DPO против модели sft | preference accuracy |
| rlvr | задачи с проверкой | GRPO: награда за верный ответ или пройденные тесты | доля решённых |

## Установка

Нужны Python 3.12, [uv](https://docs.astral.sh/uv/), видеокарта NVIDIA и Docker (для запуска
сгенерированного кода).

    uv sync
    docker pull python:3.12-slim

Настройки машины задаются в `.env`, все поля описаны в `.env.example`. Для фильтра языка
нужен файл модели fastText `lid.176.ftz`.

## Запуск

    uv run python -m scripts.main --experiment code/main           # новый запуск
    uv run python -m scripts.main --experiment code/main --run 1   # продолжить запуск 1

Новый запуск очищает папку `DUMP`, при продолжении выполненные шаги пропускаются.

    uv run python -m scripts.eval.human_check --experiment code/main --stage pt
    uv run python -m scripts.eval.chat --experiment code/main --stage sft
    uv run python -m scripts.eval.compare --experiment code/main --run 1
    uv run mlflow ui --backend-store-uri sqlite:///experiments/code/main/run_001/mlflow.db
    uv run python -m scripts.report --experiment code/main --run 1   # обновить README запуска

## Свой эксперимент

Эксперимент это папка с конфигами. Скопируйте существующую и поменяйте нужное:

    experiments/<имя>/
      README.md                  цель, модель, результаты
      configs/
        orchestrator.yaml        какие стадии запускать
        model.yaml, tokenizer.yaml, data.yaml, generate.yaml, benchmarks.yaml
        <стадия>/                data, cleaning, train, eval, prompts
      run_NNN/                   появляется при запуске: только итоги
        README.md                что было в запуске
        configs/                 копия конфигов
        manifests/<стадия>/      data, train, eval, примеры генерации
        manifests/comparison/    результаты по стадиям и моделям, comparison.md
        models/<стадия>/         model.safetensors, config.json, токенизатор
        mlflow.db                графики обучения

Всё объёмное лежит вне результатов:

    dump/<стадия>/               временное: данные и чекпоинты, стирается новым запуском
    dump/keep/<exp>/run_NNN/     пробы, ответы бенчмарков, аномалии, лог; не стирается
    cache/                       скачанное: датасеты, модели, независимый набор

## Устройство кода

| Часть | Что делает |
|---|---|
| `lmdp/core` | данные, токенизатор, модель, обучение, генерация |
| `lmdp/core/losses` | чем учим: функция потерь выбирается в `train.yaml` (`loss`, `loss_params`) |
| `lmdp/core/eval` | чем меряем: `metrics` и `benchmarks` |
| `lmdp/monitoring` | логи, манифесты, телеметрия, MLflow |
| `lmdp/orchestrator` | порядок шагов, запуски, блокировка |
| `lmdp/settings` | `.env`, схемы конфигов, пути |
| `scripts` | точки входа |
| `tests` | тесты: `uv run python -m pytest` |

Каждый шаг запускается отдельным процессом и обменивается с другими только файлами и манифестами.

## Ограничения

- Обучение рассчитано на одну GPU.
- Веса лежат в раскладке HuggingFace, но архитектура своя: загружаются кодом этого проекта.

## Лицензия

Код под MIT. У датасетов и обученных на них моделей могут быть свои условия.
