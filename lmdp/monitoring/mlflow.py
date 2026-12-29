"""MLflow. База одна на все эксперименты и лежит в experiments/: dump стирается, а графики нужны."""
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException


def database_uri(experiments_dir: Path) -> str:
    return f"sqlite:///{(experiments_dir / 'mlflow.db').resolve().as_posix()}"


def setup_mlflow(run_dir: Path, stage: str, config) -> None:
    experiment_dir = run_dir.parent
    mlflow.set_tracking_uri(database_uri(experiment_dir.parent))
    name = f"{experiment_dir.name}/{run_dir.name}/{stage}"

    # после перезапуска дописываем тот же run, иначе график распадается на куски
    id_file = run_dir / "manifests" / stage / "mlflow_run_id"
    run = None
    if id_file.exists():
        try:
            run = mlflow.start_run(run_id=id_file.read_text().strip())
        except MlflowException:
            run = None  # базу удалили или перенесли
    run = run or mlflow.start_run(run_name=name)
    id_file.parent.mkdir(parents=True, exist_ok=True)
    id_file.write_text(run.info.run_id)

    mlflow.set_tags({"experiment": experiment_dir.name, "run": run_dir.name, "stage": stage})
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
