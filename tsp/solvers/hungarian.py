"""Солвер на основе венгерского алгоритма.

Метод решает задачу о назначениях и проверяет, получился ли единый тур.
"""

from __future__ import annotations

import math
import time

from ..cycles import extract_cycles
from ..models import (
    Cycle,
    Instance,
    Solution,
    SolutionStatus,
    SolverCapabilities,
    SolverOptions,
    SolverStats,
)
from .base import Solver
from .hungarian_algorithm import solve_assignment
from .registry import register_solver


@register_solver
class HungarianSolver(Solver):
    key = "hungarian"
    display_name = "Венгерский метод (assignment)"
    description = (
        "Решает LP-релаксацию задачи коммивояжёра (задачу о назначениях). "
        "Если назначение образует один цикл, он оптимален и для TSP. "
        "Если циклов несколько, это нижняя оценка, а не тур."
    )
    capabilities = SolverCapabilities(
        produces_tour=False,
        provides_lower_bound=True,
        supports_time_limit=False,
        supports_max_nodes=False,
        supports_cancel=False,
        supports_sensitivity=True,
    )

    def solve(self, instance: Instance, options: SolverOptions | None = None) -> Solution:
        options = options or SolverOptions()
        started = time.perf_counter()
        n = instance.n

        # Для одного города TSP-тур — это [0] стоимости 0. Матрица
        # с бесконечной диагональю assignment-алгоритму не подходит.
        if n == 1:
            return Solution(
                cycles=[Cycle(nodes=(0,), cost=0.0)],
                n=1,
                cost=0.0,
                solver_key=self.key,
                solver_name=self.display_name,
                status=SolutionStatus.OPTIMAL_TOUR,
                lower_bound=0.0,
                message="Один город: тривиальный тур найден.",
                stats=SolverStats(
                    elapsed=time.perf_counter() - started,
                    assignment_solves=0,
                    nodes_explored=0,
                    lower_bound=0.0,
                ),
                assignment=(0,),
            )

        options.report("Венгерский алгоритм: решение задачи о назначениях...")
        assignment = solve_assignment(instance.matrix)

        if not assignment.feasible:
            reason = (
                "В оптимальное назначение вошло запрещённое ребро."
                if assignment.used_forbidden_edges
                else "Допустимого назначения не существует."
            )
            return self._infeasible(instance, started, reason)

        cycles = extract_cycles(assignment.successor, instance.matrix)
        is_tour = len(cycles) == 1 and cycles[0].length == n
        elapsed = time.perf_counter() - started

        if is_tour:
            message = (
                "Assignment-релаксация дала гамильтонов цикл. "
                "Так как это нижняя оценка TSP, найденный тур оптимален."
            )
            status = SolutionStatus.OPTIMAL_TOUR
        else:
            message = (
                f"Получено подциклов: {len(cycles)}. Это решение задачи о назначениях, "
                "а не тур. Стоимость является нижней оценкой TSP. "
                "Для поиска единого тура выберите алгоритм Литтла."
            )
            status = SolutionStatus.ASSIGNMENT

        stats = SolverStats(
            elapsed=elapsed,
            assignment_solves=1,
            nodes_explored=0,
            lower_bound=assignment.cost,
            extra={
                "potentials_u": assignment.potentials_u.tolist(),
                "potentials_v": assignment.potentials_v.tolist(),
            },
        )

        return Solution(
            cycles=cycles,
            n=n,
            cost=assignment.cost,
            solver_key=self.key,
            solver_name=self.display_name,
            status=status,
            lower_bound=assignment.cost,
            message=message,
            stats=stats,
            assignment=tuple(int(x) for x in assignment.successor),
            metadata={"is_assignment_relaxation": True},
        )

    def _infeasible(self, instance: Instance, started: float, reason: str) -> Solution:
        return Solution(
            cycles=[],
            n=instance.n,
            cost=math.inf,
            solver_key=self.key,
            solver_name=self.display_name,
            status=SolutionStatus.INFEASIBLE,
            lower_bound=math.inf,
            message=f"Допустимого решения нет: {reason}",
            stats=SolverStats(
                elapsed=time.perf_counter() - started,
                assignment_solves=1,
                nodes_explored=0,
            ),
        )
