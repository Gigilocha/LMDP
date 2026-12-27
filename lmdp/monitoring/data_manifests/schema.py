"""Схемы манифестов шагов data. Проверяются и при записи, и при чтении."""
from typing import Any

from pydantic import BaseModel, ConfigDict


class StepManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created_at: str
    config_hash: str
    timing: dict[str, Any] | None = None


class CleaningManifest(StepManifest):
    stage: str
    run_id: str
    cleaning_rules: dict[str, Any]
    cleaning_params: dict[str, Any]
    planned_chars_by_source: dict[str, int]
    written_by_source: dict[str, Any]
    shortfalls: list[dict[str, Any]]
    deduplication: dict[str, int] | None = None
    summary: dict[str, Any] | None = None


class TokenizerManifest(StepManifest):
    algorithm: str
    library: str
    type: str
    languages: list[str]
    language_prop: dict[str, float]
    vocab_size_requested: int
    vocab_size_actual: int
    sample_chars_requested: int
    sample_chars_actual: int
    sample_sha256: str
    special_tokens: dict[str, str]
    sample_sources: dict[str, Any] | None = None
    training_params: dict[str, Any] | None = None
    evaluation: dict[str, Any] | None = None


class TokenizedManifest(StepManifest):
    tokenizer_vocab_size: int
    dtype: str
    train: dict[str, Any]
    val: dict[str, Any]
    stage: str | None = None
    data_format: str | None = None
    tokenizer: dict[str, Any] | None = None
    filtering: dict[str, Any] | None = None


class DatasetManifest(StepManifest):
    stage: str
    target_tokens: int
    context_length: int
    train: dict[str, Any]
    val: dict[str, Any]
    assembly_params: dict[str, Any] | None = None
    output_files: dict[str, Any] | None = None
    filtering: dict[str, Any] | None = None


class PipelineManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline_id: str
    stage: str
    created_at: str
    config_hash: str
    steps: dict[str, Any]
    data_flow: dict[str, Any]
    metadata: dict[str, Any] | None = None


SCHEMAS: dict[str, type[BaseModel]] = {
    "cleaning_manifest.json": CleaningManifest,
    "tokenizer_manifest.json": TokenizerManifest,
    "tokenized_manifest.json": TokenizedManifest,
    "dataset_manifest.json": DatasetManifest,
    "pipeline_manifest.json": PipelineManifest,
}
