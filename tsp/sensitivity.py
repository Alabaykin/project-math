"""Устойчивость оптимального тура при изменении одной стоимости за раз."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .models import Cycle, Instance, Solution, SolutionStatus, SolverOptions
from .solvers import get_solver


@dataclass(frozen=True)
class Scenario:
    route: Cycle | None
    cost: float
    tie: bool = False


@dataclass(frozen=True)
class RoadImpact:
    source: int
    target: int
    price: float
    used: bool
    base: Cycle
    alternative: Cycle | None
    both_directions: bool

    @property
    def threshold(self) -> float | None:
        """Цена равенства двух лучших туров. Отрицательный порог недостижим."""
        if self.alternative is None:
            return None
        # Туры с дорогой и без неё образуют две группы с разными наклонами.
        difference = max(0.0, self.alternative.cost - self.base.cost)
        return self.price + difference if self.used else self.price - difference

    @property
    def interval(self) -> tuple[float, float]:
        """Диапазон неотрицательных цен, при которых исходный тур оптимален."""
        limit = self.threshold
        if limit is None:
            return 0.0, math.inf
        return (0.0, limit) if self.used else (max(0.0, limit), math.inf)

    def scenario(self, price: float) -> Scenario:
        """Цена +∞ означает закрытие дороги. Маршрут хранит исходную стоимость."""
        if math.isnan(price) or price < 0:
            raise ValueError("Цена должна быть неотрицательной.")
        with_road = self.base if self.used else self.alternative
        without_road = self.alternative if self.used else self.base
        if math.isinf(price) or with_road is None:
            return Scenario(without_road, without_road.cost if without_road else math.inf)
        # При двух городах единственный тур обязательно использует обе дуги.
        if self.both_directions and self.base.length == 2:
            return Scenario(with_road, 2 * price)
        cost = math.fsum([with_road.cost, -self.price, price])
        if without_road is None:
            return Scenario(with_road, cost)
        if price == self.threshold:
            return Scenario(self.base, without_road.cost, tie=True)
        if price < self.threshold:
            return Scenario(with_road, cost)
        return Scenario(without_road, without_road.cost)


@dataclass
class SensitivityReport:
    optimum: Solution | None
    rows: list[RoadImpact]
    total: int
    status: str


def proven_tour(solution: Solution | None) -> bool:
    return bool(solution and solution.solver_key == "little"
                and solution.status == SolutionStatus.OPTIMAL_TOUR and solution.is_tour)


def analyze(
    instance: Instance,
    optimum: Solution | None = None,
    *,
    all_edges: bool = False,
    both_directions: bool = False,
    options: SolverOptions | None = None,
) -> SensitivityReport:
    """Лимит времени общий для поиска базового тура и всех повторных запусков."""
    if instance.n < 2:
        raise ValueError("Для анализа дорог нужно хотя бы два города.")
    if both_directions and not np.array_equal(instance.matrix, instance.matrix.T):
        raise ValueError("Для двусторонних дорог нужна симметричная матрица.")
    if optimum is not None and (not proven_tour(optimum) or optimum.n != instance.n):
        raise ValueError("Нужен доказанный оптимум Литтла для текущей задачи.")

    options = options or SolverOptions()
    started = time.perf_counter()
    solver = get_solver("little")
    rows = []
    total = 0

    def solve(task: Instance) -> Solution | None:
        if options.should_cancel():
            return None
        remaining = options.time_limit
        if remaining is not None:
            remaining -= time.perf_counter() - started
            if remaining <= 0:
                return None
        return solver.solve(task, SolverOptions(time_limit=remaining, cancel_event=options.cancel_event))

    def stopped(result: Solution | None) -> SensitivityReport:
        status = result.status if result else (
            SolutionStatus.CANCELLED if options.should_cancel() else SolutionStatus.TIMEOUT
        )
        return SensitivityReport(optimum, rows, total, status)

    if optimum is None:
        options.report("Литтл ищет исходный оптимальный тур…")
        original = solve(instance)
        if not proven_tour(original):
            return stopped(original)
        optimum = original

    base = optimum.cycles[0]
    path = base.nodes
    if sorted(path) != list(range(instance.n)):
        raise ValueError("Маршрут должен содержать каждый город ровно один раз.")
    edges = list(zip(path, path[1:] + path[:1]))
    matrix = instance.matrix
    if not math.isclose(math.fsum(matrix[i, j] for i, j in edges), base.cost, rel_tol=1e-12):
        raise ValueError("Стоимость тура не соответствует текущей матрице.")

    used = set(edges)
    if both_directions:
        used.update((j, i) for i, j in edges)
        if instance.n == 2:
            edges = edges[:1]
    if all_edges:
        for i, j in zip(*np.nonzero(np.isfinite(matrix))):
            if (i, j) not in used and (not both_directions or i < j):
                edges.append((int(i), int(j)))

    total = len(edges)
    labels = instance.labels
    arrow = "↔" if both_directions else "→"
    for index, (i, j) in enumerate(edges, 1):
        options.report(f"Проверка {index} из {total} · {labels[i]} {arrow} {labels[j]}")
        if options.should_cancel():
            return stopped(None)
        # Instance копирует матрицу, поэтому сценарии не влияют друг на друга.
        task = Instance(matrix, cities=instance.cities)
        if (i, j) in used:
            task.matrix[i, j] = np.inf
            if both_directions:
                task.matrix[j, i] = np.inf
        else:
            # Требуем i → j. В симметричном случае любой тур с j → i
            # можно развернуть без изменения стоимости.
            task.matrix[i, :] = np.inf
            task.matrix[:, j] = np.inf
            task.matrix[i, j] = matrix[i, j]
        result = solve(task)
        if result is not None and result.status == SolutionStatus.INFEASIBLE:
            other = None
        elif proven_tour(result):
            other = result.cycles[0]
        else:
            return stopped(result)
        rows.append(RoadImpact(i, j, float(matrix[i, j]), (i, j) in used, base, other, both_directions))
    return SensitivityReport(optimum, rows, total, SolutionStatus.OPTIMAL_TOUR)
