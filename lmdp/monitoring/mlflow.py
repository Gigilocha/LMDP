"""MLflow. База своя у каждого запуска и лежит рядом с его результатами."""
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException

from lmdp.settings.paths import experiment_name


def database_uri(run_dir: Path) -> str:
    return f"sqlite:///{(run_dir / 'mlflow.db').resolve().as_posix()}"


def setup_mlflow(run_dir: Path, stage: str, config, config_hash: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(database_uri(run_dir))
    experiment_dir = run_dir.parent

    # после перезапуска дописываем тот же run, иначе график распадается на куски.
    # Если конфиг обучения другой, это новое обучение и новый run
    found = mlflow.search_runs(experiment_ids=["0"], filter_string=f"attributes.run_name = '{stage}'",
                               output_format="list")
    previous = found[0] if found else None  # самый свежий
    if previous and previous.data.tags.get("config_hash", config_hash) == config_hash:
        mlflow.start_run(run_id=previous.info.run_id)
    else:
        mlflow.start_run(run_name=stage)

    mlflow.set_tags({"experiment": experiment_name(experiment_dir), "run": run_dir.name, "stage": stage,
                     "config_hash": config_hash})
    params = {
        "hidden_size": config.model.model.hidden_size,
        "num_layers": config.model.model.num_layers,
        "vocab_size": config.model.embeddings.token.vocab_size,
        "max_len": config.training.max_len,
        "batch_size": config.training.batch_size,
        "learning_rate": config.training.learning_rate,
        "loss": config.training.loss or "default",
    }
    for key, value in config.training.optimizer.params.items():
        params[f"opt_{key}"] = value
    try:
        mlflow.log_params(params)
    except MlflowException:
        pass  # при продолжении run параметры уже записаны
