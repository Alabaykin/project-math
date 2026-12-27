"""Базовые модели предметной области.

Главная идея архитектуры: любой метод (венгерский или Литтл)
возвращает один и тот же объект Solution. Поэтому интерфейс не нужно
переписывать при добавлении нового солвера.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


class InstanceError(ValueError):
    """Ошибка в исходных данных задачи."""


class SolverError(RuntimeError):
    """Ошибка во время работы солвера."""


@dataclass(frozen=True)
class City:
    """Город. Координаты необязательны: матрицу можно задать и без них."""

    name: str
    x: float | None = None
    y: float | None = None


@dataclass
class Instance:
    """Экземпляр задачи коммивояжёра.

    matrix[i, j] — стоимость переезда из i в j. Запрещённые рёбра
    задаются как np.inf. Диагональ всегда принудительно делается
    бесконечной: коммивояжёр не может «переехать» из города в себя.
    """

    matrix: np.ndarray
    name: str = "Без названия"
    cities: list[City] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        matrix = np.array(self.matrix, dtype=float, copy=True)

        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise InstanceError("Матрица стоимостей должна быть квадратной.")

        n = matrix.shape[0]
        if n == 0:
            raise InstanceError("Матрица не должна быть пустой.")

        if np.isnan(matrix).any():
            raise InstanceError("Матрица содержит NaN.")

        if np.isneginf(matrix).any():
            raise InstanceError("Матрица содержит -∞.")

        finite = np.isfinite(matrix)
        if np.any(matrix[finite] < 0):
            raise InstanceError("Стоимости переездов не могут быть отрицательными.")

        diagonal = np.diag(matrix)
        if np.any(np.isfinite(diagonal)):
            self.warnings.append("Диагональ матрицы заменена на ∞: переезд в тот же город запрещён.")
        np.fill_diagonal(matrix, np.inf)
        self.matrix = matrix

        if not self.cities:
            self.cities = [City(f"C{i + 1}") for i in range(n)]
        elif len(self.cities) != n:
            raise InstanceError(
                f"Количество городов ({len(self.cities)}) не совпадает с размером матрицы ({n})."
            )

        for city in self.cities:
            if (city.x is None) != (city.y is None):
                raise InstanceError(
                    f"У города «{city.name}» должны быть заданы либо обе координаты, либо ни одной."
                )
            if city.x is not None and not math.isfinite(city.x):
                raise InstanceError(f"Некорректная координата X у города «{city.name}».")
            if city.y is not None and not math.isfinite(city.y):
                raise InstanceError(f"Некорректная координата Y у города «{city.name}».")

        self.metadata.setdefault("symmetric", self.is_symmetric())

        if n > 1:
            for i in range(n):
                if not np.isfinite(matrix[i]).any():
                    self.warnings.append(
                        f"В строке {i + 1} нет допустимых рёбер — назначение может быть невозможно."
                    )
            for j in range(n):
                if not np.isfinite(matrix[:, j]).any():
                    self.warnings.append(
                        f"В столбце {j + 1} нет допустимых рёбер — назначение может быть невозможно."
                    )

    @property
    def n(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def labels(self) -> list[str]:
        return [city.name or str(i + 1) for i, city in enumerate(self.cities)]

    @property
    def has_coordinates(self) -> bool:
        return all(city.x is not None and city.y is not None for city in self.cities)

    @property
    def finite_edge_count(self) -> int:
        return int(np.isfinite(self.matrix).sum())

    def is_symmetric(self, tolerance: float = 1e-9) -> bool:
        """Проверка симметричности с корректной обработкой ∞."""
        left = self.matrix
        right = self.matrix.T
        left_finite = np.isfinite(left)
        right_finite = np.isfinite(right)
        if not np.array_equal(left_finite, right_finite):
            return False
        if not left_finite.any():
            return True
        return bool(
            np.allclose(
                left[left_finite],
                right[right_finite],
                rtol=tolerance,
                atol=tolerance,
            )
        )


@dataclass(frozen=True)
class Cycle:
    """Цикл перестановки. Для тура это один цикл длины n."""

    nodes: tuple[int, ...]
    cost: float

    @property
    def length(self) -> int:
        return len(self.nodes)

    def is_hamiltonian(self, n: int) -> bool:
        return self.length == n

    def format(self, labels: list[str] | None = None) -> str:
        if not self.nodes:
            return ""
        names = labels or [str(i + 1) for i in range(max(self.nodes) + 1)]
        route = [names[i] for i in self.nodes]
        return " → ".join(route + [route[0]])


class SolutionStatus:
    """Строковые статусы, чтобы UI и экспорт не зависели от классов солверов."""

    OPTIMAL_TOUR = "optimal_tour"
    ASSIGNMENT = "assignment"
    INFEASIBLE = "infeasible"
    TIMEOUT = "timeout"
    NODE_LIMIT = "node_limit"
    CANCELLED = "cancelled"
    GAP_REACHED = "gap_reached"
    HEURISTIC_TOUR = "heuristic_tour"
    NOT_FOUND = "not_found"
    ERROR = "error"


@dataclass
class SolverStats:
    """Единая статистика для всех методов."""

    elapsed: float = 0.0
    assignment_solves: int = 0
    nodes_explored: int = 0
    nodes_pruned: int = 0
    max_depth: int = 0
    lower_bound: float | None = None
    gap: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "elapsed": self.elapsed,
            "assignment_solves": self.assignment_solves,
            "nodes_explored": self.nodes_explored,
            "nodes_pruned": self.nodes_pruned,
            "max_depth": self.max_depth,
            "lower_bound": self.lower_bound,
            "gap": self.gap,
            "extra": dict(self.extra),
        }


@dataclass
class SolverOptions:
    """Параметры, общие для всех методов.

    Венгерский метод их игнорирует. Алгоритм Литтла поддерживает:
    лимит времени, лимит узлов, допустимый gap, отмена и progress-callback.
    """

    time_limit: float | None = None
    max_nodes: int | None = None
    gap_tolerance: float = 0.0
    seed: int | None = None
    cancel_event: Any | None = None
    progress_callback: Callable[[str], None] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def should_cancel(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    def report(self, message: str) -> None:
        if self.progress_callback is not None:
            self.progress_callback(message)


@dataclass(frozen=True)
class SolverCapabilities:
    """Что умеет метод. UI включает/выключает элементы по этим флагам."""

    produces_tour: bool
    provides_lower_bound: bool = True
    supports_time_limit: bool = False
    supports_max_nodes: bool = False
    supports_gap_tolerance: bool = False
    supports_cancel: bool = False
    supports_sensitivity: bool = False
    supports_ant_parameters: bool = False


@dataclass
class Solution:
    """Результат работы любого солвера.

    cycles — циклы перестановки. Если цикл один и покрывает все города,
    то это гамильтонов тур. Если циклов несколько, это решение
    assignment-релаксации, а не тур.
    """

    cycles: list[Cycle]
    n: int
    cost: float
    solver_key: str
    solver_name: str
    status: str
    lower_bound: float | None = None
    message: str = ""
    stats: SolverStats = field(default_factory=SolverStats)
    assignment: tuple[int, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_tour(self) -> bool:
        return bool(self.n > 0 and len(self.cycles) == 1 and self.cycles[0].length == self.n)

    @property
    def tour(self) -> tuple[int, ...] | None:
        return self.cycles[0].nodes if self.is_tour else None

    @property
    def cycle_count(self) -> int:
        return len(self.cycles)

    @property
    def gap_percent(self) -> float | None:
        """Относительный gap, если есть нижняя оценка и допустимый тур."""
        if not self.is_tour or self.lower_bound is None:
            return None
        if not math.isfinite(self.cost) or not math.isfinite(self.lower_bound):
            return None
        if abs(self.cost) < 1e-12:
            return 0.0 if abs(self.lower_bound) < 1e-12 else None
        return max(0.0, (self.cost - self.lower_bound) / abs(self.cost) * 100.0)
