from pydantic import BaseModel, model_serializer, model_validator


"""
Заметка:
    Конфигурация обучения для любой стадии (pt, sft, rlft)
"""


# Конфиг оптимизатора
class OptimizerConfig(BaseModel):
    type: str
    params: dict


# Конфигурация обучения
class TrainingConfig(BaseModel):
    max_len: int
    batch_size: int
    gradient_accumulation_steps: int
    # Длина обучения: либо max_steps, либо epochs (тогда шаги считаются по объёму данных)
    max_steps: int | None = None
    epochs: float | None = None
    warmup_fraction: float | None = None
    learning_rate: float
    warmup_steps: int | None = None
    min_learning_rate: float
    grad_clip_norm: float
    weight_decay: float
    early_stopping_patience: int | None = None
    eval_interval: int | None = None
    checkpoint_interval: int | None = None
    
    # Оптимизатор
    optimizer: OptimizerConfig
    
    # Функция потерь из core/losses. Пусто = обычная для стадии
    loss: str | None = None
    loss_params: dict | None = None

    @model_validator(mode="after")
    def _check_length(self):
        if (self.max_steps is None) == (self.epochs is None):
            raise ValueError("Задайте ровно одно из двух: max_steps или epochs")
        return self

    @model_serializer(mode="wrap")
    def _skip_default_loss(self, handler):
        # пустые поля не попадают в хеш, поэтому старые чекпоинты остаются совместимыми
        data = handler(self)
        for key in ("loss", "loss_params", "epochs", "warmup_fraction"):
            if data.get(key) is None:
                data.pop(key, None)
        return data

    # Для RLFT (опционально)
    beta: float | None = None          # DPO и RLVR

    # Только RLVR
    group_size: int = 8                # сколько ответов на одну задачу
    max_new_tokens: int = 128
    temperature: float = 1.0