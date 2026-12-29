"""Чем меряем. Всегда обычная кросс-энтропия, каким бы loss ни учили: иначе модели не сравнить."""
from lmdp.core.eval.metrics.nll import bits_per_char, perplexity, token_nll
from lmdp.core.eval.metrics.corpus import compute_perplexity, text_bits_per_char
from lmdp.core.eval.metrics.validation import LanguageLoss

__all__ = ["LanguageLoss", "bits_per_char", "compute_perplexity", "perplexity", "text_bits_per_char", "token_nll"]
