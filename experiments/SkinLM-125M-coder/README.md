# Эксперименты

Эксперименты одной темы лежат в общей папке. Имя эксперимента это путь внутри `experiments/`:

    experiments/
      code/
        main/             основной прогон всех стадий
        pilot/            быстрая проверка на 20M токенов
        scale_80m/        точки кривой масштабирования
        scale_320m/
      experiments_1/      шаблон конфигов

Внутри эксперимента: `README.md` (цель и выводы), `configs/`, `run_NNN/` (только итоги).
Объёмное лежит в `dump/keep/<эксперимент>/run_NNN/`.

    uv run python -m scripts.main --experiment code/main --run 1
