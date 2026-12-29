"""Val loss во время обучения: общая и по языкам."""
import torch

from lmdp.core.eval.metrics.nll import IGNORE_INDEX, perplexity, token_nll


class LanguageLoss:
    """Копит NLL по батчам. Язык токена берётся из документа, в котором он лежит."""

    def __init__(self, doc_languages: list[str]):
        self.names = sorted(set(doc_languages))
        code = {name: i for i, name in enumerate(self.names)}
        self.doc_codes = torch.tensor([code[name] for name in doc_languages])
        self.sums = torch.zeros(len(self.names), dtype=torch.float64)
        self.counts = torch.zeros(len(self.names), dtype=torch.float64)

    def add(self, logits: torch.Tensor, labels: torch.Tensor, documents: torch.Tensor) -> None:
        """documents: номер документа для каждого токена [B, T] или для каждой строки [B]."""
        nll, valid = token_nll(logits, labels).cpu(), (labels != IGNORE_INDEX).cpu()
        documents = documents.cpu().long()
        if documents.dim() == 1:
            documents = documents[:, None].expand_as(valid)
        codes = self.doc_codes[documents][valid]
        self.sums += torch.bincount(codes, weights=nll[valid].double(), minlength=len(self.names))
        self.counts += torch.bincount(codes, minlength=len(self.names))

    def result(self) -> dict[str, float]:
        loss = (self.sums.sum() / self.counts.sum().clamp(min=1)).item()
        values = {"val_loss": loss, "val_perplexity": perplexity(loss)}
        for i, name in enumerate(self.names):
            if self.counts[i]:
                values[f"val_loss_{name}"] = (self.sums[i] / self.counts[i]).item()
        return values
