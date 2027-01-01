"""Что именно делает eval стадии. Каждый раздел yaml соответствует одному действию; лишний ключ это ошибка."""
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Rules(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Switch(Rules):
    enabled: bool = True


class PerplexityRules(Switch):
    batch_size: int = 4
    max_batches: int | None = None       # None = весь val
    context_length: int | None = None    # None = контекст модели


class BenchmarkRules(Switch):            # MMLU и подобные из benchmarks.yaml
    enabled: bool = False
    max_samples: int | None = None


class CodeBenchmarkRules(Switch):        # HumanEval и MBPP
    enabled: bool = False
    datasets: list[Literal["humaneval", "mbpp"]] = ["humaneval", "mbpp"]
    max_tasks: int | None = None
    max_new_tokens: int = 256
    runner: Literal["docker", "local"] = "docker"


class GenerationSamplesRules(Switch):
    num_samples: int = 5


class InstructionFollowingRules(Switch):
    metric: Literal["rouge", "exact_match", "judge"] = "rouge"


class PreferenceAccuracyRules(Switch):
    max_pairs: int = 500


class VerifiableAccuracyRules(Switch):
    max_tasks: int = 200


class PTEvalRules(Rules):
    perplexity: PerplexityRules = PerplexityRules()
    holdout: Switch = Switch()           # bits/char на независимых текстах
    retention: Switch = Switch()         # забывание: пробы прошлых стадий
    generation_samples: GenerationSamplesRules = GenerationSamplesRules()
    benchmark: BenchmarkRules = BenchmarkRules()
    code_benchmark: CodeBenchmarkRules = CodeBenchmarkRules()


class SFTEvalRules(PTEvalRules):
    instruction_following: InstructionFollowingRules = InstructionFollowingRules()


class AlignmentEvalRules(SFTEvalRules):
    preference_accuracy: PreferenceAccuracyRules = PreferenceAccuracyRules()
    verifiable_accuracy: VerifiableAccuracyRules = VerifiableAccuracyRules()


RULES = {
    "pt": PTEvalRules, "mid": PTEvalRules, "sft": SFTEvalRules,
    "align": AlignmentEvalRules, "rlvr": AlignmentEvalRules,
}
