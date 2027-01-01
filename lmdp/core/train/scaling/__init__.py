"""Что вычисляется из объёма данных, а не пишется руками: расписание обучения и кривая масштабирования.

Подбор гиперпараметров, когда понадобится, тоже сюда.
"""
from lmdp.core.train.scaling.curve import PowerLaw, fit_power_law
from lmdp.core.train.scaling.schedule import resolve_schedule

__all__ = ["PowerLaw", "fit_power_law", "resolve_schedule"]
