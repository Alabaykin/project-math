"""Абстрактный интерфейс солвера.

Венгерский метод и алгоритм Литтла реализуют один и тот же
контракт. Благодаря этому UI и анализ устойчивости не знают, какой
именно алгоритм запущен.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ..models import Instance, Solution, SolverCapabilities, SolverOptions


class Solver(ABC):
    key: ClassVar[str]
    display_name: ClassVar[str]
    description: ClassVar[str]
    capabilities: ClassVar[SolverCapabilities]

    @abstractmethod
    def solve(self, instance: Instance, options: SolverOptions | None = None) -> Solution:
        """Решает задачу и возвращает унифицированный Solution."""
        raise NotImplementedError
