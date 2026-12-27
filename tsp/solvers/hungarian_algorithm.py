"""Венгерский алгоритм для задачи о назначениях.

Реализация O(n^3) через кратчайшие дополняющие пути и потенциалы.
Это не TSP-солвер: алгоритм решает assignment-релаксацию. Полученная
перестановка может состоять из нескольких подциклов. Именно эту
перестановку алгоритм Литтла использует как нижнюю
оценку в branch-and-bound.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AssignmentResult:
    successor: np.ndarray
    cost: float
    potentials_u: np.ndarray
    potentials_v: np.ndarray
    feasible: bool
    used_forbidden_edges: bool = False


def solve_assignment(cost_matrix: np.ndarray) -> AssignmentResult:
    """Решает задачу о назначениях.

    Запрещённые рёбра задаются как np.inf. Внутри они заменяются на
    достаточно большую константу, после чего проверяется, не вошло ли
    такое ребро в ответ. Это позволяет не усложнять основной цикл
    алгоритма обработкой бесконечностей.
    """
    costs = np.asarray(cost_matrix, dtype=float)
    if costs.ndim != 2 or costs.shape[0] != costs.shape[1]:
        raise ValueError("Матрица стоимостей должна быть квадратной.")
    n = int(costs.shape[0])
    if n == 0:
        raise ValueError("Матрица не должна быть пустой.")
    if np.isnan(costs).any():
        raise ValueError("Матрица содержит NaN.")
    if np.isneginf(costs).any():
        raise ValueError("Матрица содержит -∞.")

    finite = np.isfinite(costs)
    if not finite.any():
        return _infeasible_result(n)

    finite_values = costs[finite]
    max_finite = float(np.max(finite_values))
    if max_finite < 0:
        raise ValueError("Стоимости не могут быть отрицательными.")

    # BIG строго больше суммы любых n допустимых рёбер, поэтому
    # назначение с запрещённым ребром не может выиграть у допустимого.
    big = max_finite * (n + 1) + 1.0
    if not math.isfinite(big):
        big = float(np.finfo(float).max) / (n + 2)
    work = np.where(finite, costs, big)

    # Классический алгоритм с потенциалами (1-индексация, как в e-maxx).
    u = np.zeros(n + 1, dtype=float)
    v = np.zeros(n + 1, dtype=float)
    p = np.zeros(n + 1, dtype=int)
    way = np.zeros(n + 1, dtype=int)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=float)
        used = np.zeros(n + 1, dtype=bool)

        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0

            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = work[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j

            if not math.isfinite(delta):
                return _infeasible_result(n)

            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    successor = np.full(n, -1, dtype=int)
    for j in range(1, n + 1):
        row = int(p[j]) - 1
        if row < 0:
            return _infeasible_result(n)
        successor[row] = j - 1

    if np.any(successor < 0) or sorted(int(x) for x in successor) != list(range(n)):
        return _infeasible_result(n)

    used_forbidden = not bool(np.all(finite[np.arange(n), successor]))
    if used_forbidden:
        return AssignmentResult(
            successor=successor,
            cost=math.inf,
            potentials_u=u[1:].copy(),
            potentials_v=v[1:].copy(),
            feasible=False,
            used_forbidden_edges=True,
        )

    cost = float(np.sum(costs[np.arange(n), successor]))
    return AssignmentResult(
        successor=successor,
        cost=cost,
        potentials_u=u[1:].copy(),
        potentials_v=v[1:].copy(),
        feasible=True,
        used_forbidden_edges=False,
    )


def _infeasible_result(n: int) -> AssignmentResult:
    return AssignmentResult(
        successor=np.full(n, -1, dtype=int),
        cost=math.inf,
        potentials_u=np.zeros(n, dtype=float),
        potentials_v=np.zeros(n, dtype=float),
        feasible=False,
        used_forbidden_edges=False,
    )
