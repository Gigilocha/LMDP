"""Степенной закон масштабирования: loss(D) = plateau + a * D^(-b), D это токены обучения.

Точки должны быть отдельными обучениями разного объёма, каждое со своим полным расписанием lr,
и мериться на одном наборе. Кривая одного запуска не годится: в конце она выравнивается
просто потому, что lr падает до нуля.
"""
import math
from dataclasses import dataclass


@dataclass
class PowerLaw:
    plateau: float
    a: float
    b: float
    error: float  # средняя ошибка на точках

    def __call__(self, tokens: float) -> float:
        return self.plateau + self.a * tokens ** -self.b

    def tokens_until(self, min_gain: float = 0.01) -> float:
        """Объём, после которого удвоение данных улучшает метрику меньше чем на min_gain."""
        tokens = 1e6
        while tokens < 1e15 and 1 - self(2 * tokens) / self(tokens) >= min_gain:
            tokens *= 1.1
        return tokens


def fit_power_law(points: list[tuple[float, float]]) -> PowerLaw:
    """points: (токены, метрика), минимум три. Плато перебирается, остальное линейная регрессия."""
    if len({d for d, _ in points}) < 3:
        raise ValueError("Нужно минимум три обучения разного объёма")
    lowest = min(y for _, y in points)
    xs = [math.log(d) for d, _ in points]
    mean_x = sum(xs) / len(xs)
    best = None
    for i in range(1000):
        plateau = lowest * i / 1000
        ys = [math.log(y - plateau) for _, y in points]
        mean_y = sum(ys) / len(ys)
        slope = (sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
                 / sum((x - mean_x) ** 2 for x in xs))
        a = math.exp(mean_y - slope * mean_x)
        error = math.sqrt(sum((plateau + a * d ** slope - y) ** 2 for d, y in points) / len(points))
        if slope < 0 and (best is None or error < best.error):
            best = PowerLaw(plateau, a, -slope, error)
    if best is None:
        raise ValueError("Метрика не убывает с объёмом данных: степенной закон не подходит")
    return best
