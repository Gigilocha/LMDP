"""TRAIN: обучает ровно одну стадию. Данные -> цикл -> усреднение чекпоинтов -> один файл модели."""
import argparse
import copy
import sys

import mlflow
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast

from lmdp.monitoring.idempotence import get_config_hash
from lmdp.monitoring.mlflow import setup_mlflow
from lmdp.settings.load import load_train_config
from lmdp.settings.env import get_env_settings
from lmdp.settings.paths import ALL_STAGES, Paths
from lmdp.monitoring.manifest import write_final_manifest
from lmdp.core.losses import STAGE_KIND, build_loss
from lmdp.core.eval.metrics import LanguageLoss
from lmdp.monitoring.anomalies import AnomalyLog
from lmdp.core.train.scaling import resolve_schedule
from lmdp.monitoring.logger import setup_logger
from lmdp.settings.device import get_device_info, resolve_device
from lmdp.core.train.dataloader.align import DPODataset, dpo_collate_fn
from lmdp.core.train.dataloader.pt import PackedLLMDataset
from lmdp.core.train.dataloader.sft import SFTDataset, sft_collate_fn
from lmdp.core.model import build_model, load_model_package, save_model_package
from lmdp.core.generate.simple import sample
from lmdp.core.train.rlvr.verify import check_runners, score
from lmdp.core.train.align.train_step import dpo_eval_step, dpo_train_step
from lmdp.core.train.rlvr.train_step import rlvr_train_step
from lmdp.core.train.checkpoint import (
    average_checkpoints, cleanup_old_checkpoints, find_latest_checkpoint,
    load_checkpoint, save_checkpoint,
)
from lmdp.core.train.loop import run_training_loop
from lmdp.core.train.optimizers.build_optimizer import build_optimizer
from lmdp.core.train.pt.train_step import train_step
from lmdp.core.train.sft.train_step import sft_train_step

KEEP_CHECKPOINTS = 10
EVAL_BATCHES = 50


TEXT_STAGES = ("pt", "mid")


def _datasets(stage: str, data_dir, cfg, tokenizer):
    """Возвращает (train, val, collate) для стадии."""
    result = []
    for split in ("train", "val"):
        folder = data_dir / "dataset" / split
        files = (folder / "data.bin", folder / "index.parquet")
        if stage in TEXT_STAGES:
            result.append(PackedLLMDataset(*files, context_length=cfg.max_len, dtype=np.int16))
        elif stage == "sft":
            result.append(SFTDataset(*files, max_len=cfg.max_len, tokenizer=tokenizer))
        elif stage == "align":
            result.append(DPODataset(folder / "preferences.parquet", cfg.max_len, tokenizer.bos_token_id))
        else:
            tasks = pq.read_table(folder / "tasks.parquet").to_pylist()
            tasks = [t for t in tasks if len(t["prompt_ids"]) < cfg.max_len]
            if not tasks:
                raise ValueError(f"Нет задач короче max_len={cfg.max_len} в {folder}")
            result.append(tasks)
    collate = {"sft": sft_collate_fn, "align": dpo_collate_fn, "rlvr": lambda rows: rows[0]}.get(stage)
    return result[0], result[1], collate


def run_stage(paths, logger):
    stage = paths.stage
    config = load_train_config(paths)
    cfg = config.training
    config_hash = get_config_hash(config)
    data_dir = paths.work_dir("data")
    work_dir = paths.work_dir("train")
    checkpoint_dir = work_dir / "checkpoints"
    device = resolve_device(get_env_settings().device)
    logger.info("Стадия %s | device: %s", stage, get_device_info(device))

    tokenizer = PreTrainedTokenizerFast.from_pretrained((data_dir / "tokenizer").as_posix())
    inputs = {"data": data_dir, "model_config": paths.configs / "model.yaml"}

    # Контекст модели растёт вместе со стадиями и не уменьшается: RoPE строится под него.
    # config_hash выше уже посчитан, поэтому чекпоинты стадий без растяжения не меняются
    sequence = config.model.sequence
    sequence.max_length = max(sequence.max_length, cfg.max_len)

    # Все стадии после pt продолжают веса предыдущей
    source = None
    if stage != "pt":
        previous = paths.model_dir(paths.prev_stage)
        source, _ = load_model_package(previous)
        sequence.max_length = max(sequence.max_length, source.context_length)
        inputs["previous_model"] = previous
        config_hash = f"{config_hash}-from-{paths.prev_stage}"  # другая основа это другое обучение

    model = build_model(config.model)
    reference = None
    if source is not None:
        model.load_state_dict(source.state_dict())
        if stage in ("align", "rlvr"):  # замороженная копия для DPO и KL
            if cfg.beta is None:
                raise ValueError(f"Для стадии {stage} нужен параметр beta")
            reference = copy.deepcopy(model).to(device).eval().requires_grad_(False)
    model.to(device).train()

    optimizer = build_optimizer(config, model)
    train_ds, val_ds, collate = _datasets(stage, data_dir, cfg, tokenizer)
    # шаги и интервалы, не заданные явно, считаются по объёму данных
    cfg = config.training = resolve_schedule(cfg, len(train_ds))
    if cfg.epochs is not None:
        config_hash = f"{config_hash}-{cfg.max_steps}"  # другой объём данных: старые чекпоинты не годятся
        logger.info("Расписание: %d шагов, warmup %d, eval каждые %d", cfg.max_steps,
                    cfg.warmup_steps, cfg.eval_interval)
    if stage == "rlvr":
        check_runners(train_ds + val_ds)  # без Docker падаем сразу, а не посреди обучения
    batch_size = 1 if stage == "rlvr" else cfg.batch_size  # в rlvr батч — это group_size
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, collate_fn=collate)

    start_step = 0
    last = find_latest_checkpoint(checkpoint_dir)
    if last is not None:
        checkpoint = load_checkpoint(checkpoint_dir, last, model, optimizer, device)
        if checkpoint.get("config_hash") != config_hash:
            raise RuntimeError(f"Чекпоинты в {checkpoint_dir} от другого конфига, очисти папку")
        start_step = last + 1
        logger.info("Продолжаю с шага %d", start_step)

    setup_mlflow(paths.run, stage, config, config_hash)

    loss_params = dict(cfg.loss_params or {})
    if STAGE_KIND[stage] != "language":
        loss_params.setdefault("beta", cfg.beta)
    loss_fn = build_loss(stage, cfg.loss, loss_params)

    doc_languages = None  # для val loss по языкам
    if stage in TEXT_STAGES:
        doc_languages = val_ds.doc_info["language"].tolist()
    elif stage == "sft":
        doc_languages = [doc["language"] for doc in val_ds.doc_info]
    data_iter = iter(train_loader)
    step_windows: list[int] = []  # окна текущего шага (все микро-батчи)

    def describe_window(idx: int) -> dict:
        start = train_ds[idx]["input_ids"][:100].tolist()
        return train_ds.describe(idx) | {"text": tokenizer.decode(start, skip_special_tokens=False)}

    anomalies = None
    if stage in (*TEXT_STAGES, "sft"):
        anomalies = AnomalyLog(paths.keep / "anomalies" / f"{stage}.jsonl",
                               describe_window, cfg.warmup_steps)

    def next_batch():
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            return next(data_iter)

    def micro_step():
        batch = next_batch()
        if stage == "rlvr":
            return rlvr_train_step(model, reference, batch, tokenizer, cfg, config.model.sequence.max_length, device, loss_fn)
        if "window" in batch:
            step_windows.extend(batch.pop("window").tolist())
        batch = {k: v.to(device) for k, v in batch.items()}
        if stage == "align":
            loss, metrics = dpo_train_step(model, reference, **batch, beta=cfg.beta,
                                           grad_accum_steps=cfg.gradient_accumulation_steps,
                                           loss_fn=loss_fn)
            tokens = int(batch["chosen_mask"].sum() + batch["rejected_mask"].sum())
            return loss, metrics | {"tokens": tokens}
        step_fn = train_step if stage in TEXT_STAGES else sft_train_step
        return step_fn(model, batch, cfg.gradient_accumulation_steps, loss_fn)

    def on_step(step, loss, lr, grad_norm, elapsed, metrics):
        if anomalies is not None:
            reason = anomalies.check(step, loss, grad_norm, step_windows)
            if reason:
                logger.warning("Аномалия на шаге %d: %s -> %s", step, reason, anomalies.path)
        step_windows.clear()
        if step % 10 == 0:
            logger.info("Step %d | loss=%.4f | lr=%.2e | grad=%.2f", step, loss, lr, grad_norm)
            mlflow.log_metrics({"train_loss": loss, "lr": lr, "grad_norm": grad_norm}, step=step)

    def save(step, loss):
        save_checkpoint(model, optimizer, step, loss, checkpoint_dir,
                        config_hash=config_hash)
        cleanup_old_checkpoints(checkpoint_dir, keep_last=KEEP_CHECKPOINTS)

    @torch.inference_mode()
    def evaluate(step, metric="val_loss"):
        """Чем меньше, тем лучше: кросс-энтропия, loss DPO, а для rlvr доля нерешённых задач.

        Кросс-энтропия всегда обычная, каким бы loss ни учили: так кривые сравнимы.
        """
        model.eval()
        languages = LanguageLoss(doc_languages) if doc_languages else None
        total, count = 0.0, 0
        for batch in val_loader:
            if stage == "rlvr":
                stop = {tokenizer.convert_tokens_to_ids("<|assistant_end|>"), tokenizer.eos_token_id}
                tokens, generated = sample(model, batch["prompt_ids"], 1, cfg.max_new_tokens,
                                           config.model.sequence.max_length, stop, 0, device)
                start = len(batch["prompt_ids"])
                text = tokenizer.decode(tokens[0, start:][generated[0, start:]].tolist(), skip_special_tokens=True)
                total += 1.0 - score([text], batch)[0]
            else:
                window = batch.pop("window", None)
                batch = {k: v.to(device) for k, v in batch.items()}
                if stage == "align":
                    total += dpo_eval_step(model, reference, **batch, beta=cfg.beta)[0]
                else:
                    masks = {k: batch[k] for k in ("document_ids", "attention_mask") if k in batch}
                    with torch.autocast(device_type="cuda" if batch["input_ids"].is_cuda else "cpu",
                                        dtype=torch.bfloat16, enabled=batch["input_ids"].is_cuda):
                        logits = model(batch["input_ids"], **masks)
                    # pt: документ известен для каждого токена, sft: один диалог на строку
                    documents = window if stage == "sft" else batch["document_ids"]
                    languages.add(logits, batch["labels"], documents)
            count += 1
            if count >= EVAL_BATCHES:
                break
        model.train()

        values = languages.result() if languages else {"val_loss": total / max(count, 1)}
        loss = values["val_loss"]
        if metric != "val_loss":  # оценка кандидатов не должна засорять кривые
            values = {metric: loss}
        logger.info("Eval @%d | %s", step, " | ".join(f"{k}={v:.4f}" for k, v in values.items()))
        mlflow.log_metrics(values, step=step)
        return loss

    results = run_training_loop(
        start_step=start_step, max_steps=cfg.max_steps, warmup_steps=cfg.warmup_steps,
        learning_rate=cfg.learning_rate, min_learning_rate=cfg.min_learning_rate,
        grad_clip_norm=cfg.grad_clip_norm, checkpoint_interval=cfg.checkpoint_interval,
        eval_interval=cfg.eval_interval, grad_accum_steps=cfg.gradient_accumulation_steps,
        optimizer=optimizer, model_for_clip=model, micro_step=micro_step, on_step=on_step,
        checkpoint_fn=save, eval_fn=evaluate, early_stopping_patience=cfg.early_stopping_patience,
    )
    if start_step < cfg.max_steps:  # финальное состояние тоже участвует в усреднении
        save(results["total_steps"] - 1, results["final_loss"])

    # Выбор весов после обучения: среднее и каждый из последних чекпоинтов сравниваются на val
    averaged, used_steps = average_checkpoints(checkpoint_dir, config_hash, keep_last=KEEP_CHECKPOINTS)
    model.load_state_dict(averaged)
    scores = {"average": evaluate(results["total_steps"], "candidate_loss")}
    for step in used_steps:
        load_checkpoint(checkpoint_dir, step, model)
        scores[f"step_{step}"] = evaluate(step, "candidate_loss")
    best = min(scores, key=scores.get)
    if best == "average":
        model.load_state_dict(averaged)
    else:
        load_checkpoint(checkpoint_dir, int(best.removeprefix("step_")), model)
    logger.info("Лучшие веса: %s (val=%.4f)", best, scores[best])
    mlflow.end_run()

    model.to("cpu")
    output = save_model_package(model, config.model, paths.model_dir(), tokenizer)
    logger.info("Модель (%s) -> %s", best, output)

    metrics = {
        "total_steps": results["total_steps"], "total_tokens": results["total_tokens"],
        "max_steps": cfg.max_steps, "warmup_steps": cfg.warmup_steps, "eval_interval": cfg.eval_interval,
        "train_examples": len(train_ds),
        "final_loss": results["final_loss"], "best_val_loss": results["best_val_loss"],
        "averaged_steps": used_steps, "selected": best, "parameters": sum(p.numel() for p in model.parameters()), "val_by_candidate": scores,
    }
    return inputs, {"model": output}, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="LMDP TRAIN")
    parser.add_argument("--stage", choices=ALL_STAGES, required=True)
    stage = parser.parse_args().stage
    paths = Paths(stage)
    logger = setup_logger("train", paths.work_dir("train") / "logs" / "train.log")
    info = {"project": "train", "stage": stage}
    try:
        inputs, outputs, metrics = run_stage(paths, logger)
    except Exception as error:
        write_final_manifest(paths.manifest("train"), status="failed", error=str(error), **info)
        raise
    write_final_manifest(paths.manifest("train"), status="completed", inputs=inputs,
                         outputs=outputs, metrics=metrics, **info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
