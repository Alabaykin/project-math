"""Солвер-обёртка над муравьиным алгоритмом (ACO).

Алгоритм живёт в `ant_colony_algorithm.py` и повторяет исходную
Nim-реализацию. Здесь только взаимодействие с интерфейсом TSP Lab:
матрица `Instance` переводится в граф, параметры берутся из
`SolverOptions`, результат упаковывается в `Solution`.
"""

from __future__ import annotations

import math
import random
import time

import numpy as np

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
from .ant_colony_algorithm import (
    ALPHA,
    BETA,
    INITIAL_PHEROMONE_LEVEL,
    NUM_ANTS,
    NUM_ITERATIONS,
    Q,
    RO,
    STAGNATION_LIMIT,
    Graph,
    run_ant_colony_optimization,
)
from .base import Solver
from .registry import register_solver


@register_solver
class AntColonySolver(Solver):
    key = "ant"
    display_name = "Муравьиный алгоритм (ACO)"
    description = (
        "Эвристический поиск тура муравьиной колонией: феромоны и "
        "близость городов задают вероятности переходов. Оптимальность "
        "не гарантируется."
    )
    capabilities = SolverCapabilities(
        produces_tour=True,
        provides_lower_bound=False,
        supports_time_limit=True,
        supports_max_nodes=False,
        supports_gap_tolerance=False,
        supports_cancel=True,
        supports_sensitivity=False,
        supports_ant_parameters=True,
    )

    def solve(self, instance: Instance, options: SolverOptions | None = None) -> Solution:
        options = options or SolverOptions()
        started = time.perf_counter()
        n = instance.n
        extra = options.extra or {}

        alpha = float(extra.get("alpha", ALPHA))
        beta = float(extra.get("beta", BETA))
        rho = float(extra.get("rho", RO))
        q = float(extra.get("q", Q))
        initial_level = float(extra.get("initial_level", INITIAL_PHEROMONE_LEVEL))
        num_ants = max(1, int(extra.get("num_ants", NUM_ANTS)))
        num_iterations = max(1, int(extra.get("num_iterations", NUM_ITERATIONS)))
        stagnation_limit = max(0, int(extra.get("stagnation_limit", STAGNATION_LIMIT)))

        if n == 1:
            elapsed = time.perf_counter() - started
            stats = SolverStats(
                elapsed=elapsed,
                lower_bound=0.0,
                extra={
                    "iterations_completed": 0,
                    "num_iterations": num_iterations,
                    "num_ants": num_ants,
                },
            )
            return Solution(
                cycles=[Cycle(nodes=(0,), cost=0.0)],
                n=1,
                cost=0.0,
                solver_key=self.key,
                solver_name=self.display_name,
                status=SolutionStatus.OPTIMAL_TOUR,
                lower_bound=0.0,
                message="Один город: тривиальный тур найден.",
                stats=stats,
                assignment=(0,),
            )

        graph = Graph.from_matrix(instance.matrix)
        rng = random.Random(options.seed)
        deadline = (
            started + options.time_limit
            if options.time_limit is not None
            else None
        )
        stopped_by_cancel = False
        stopped_by_time = False

        def should_stop() -> bool:
            nonlocal stopped_by_cancel, stopped_by_time
            if options.should_cancel():
                stopped_by_cancel = True
                return True
            if deadline is not None and time.perf_counter() >= deadline:
                stopped_by_time = True
                return True
            return False

        def on_iteration(
            iteration: int,
            iteration_path: list[int],
            iteration_length: float,
            best_path: list[int],
            best_length: float,
        ) -> None:
            del iteration_path, iteration_length
            best_text = f"{best_length:g}" if best_path else "пока не найден"
            options.report(
                f"ACO · итерация {iteration}/{num_iterations} · "
                f"лучший тур: {best_text}"
            )

        options.report(
            f"Муравьиный алгоритм: {num_ants} муравьёв, "
            f"{num_iterations} итераций."
        )
        result = run_ant_colony_optimization(
            graph,
            num_ants,
            num_iterations,
            alpha=alpha,
            beta=beta,
            rho=rho,
            q=q,
            initial_level=initial_level,
            stagnation_limit=stagnation_limit,
            rng=rng,
            should_stop=should_stop,
            on_iteration=on_iteration,
        )

        elapsed = time.perf_counter() - started
        stats = SolverStats(
            elapsed=elapsed,
            assignment_solves=0,
            nodes_explored=0,
            nodes_pruned=0,
            max_depth=0,
            lower_bound=None,
            gap=None,
            extra={
                "alpha": alpha,
                "beta": beta,
                "rho": rho,
                "q": q,
                "num_ants": num_ants,
                "num_iterations": num_iterations,
                "iterations_completed": result.iterations_completed,
                "stopped_early": result.stopped_early,
                "stopped_by_stagnation": result.stopped_by_stagnation,
                "stagnation_limit": stagnation_limit,
            },
        )

        cycles: list[Cycle] = []
        assignment: tuple[int, ...] | None = None
        cost = math.inf
        if result.path and len(result.path) == n + 1:
            nodes = result.path[:-1]
            successor = np.full(n, -1, dtype=int)
            for index, node in enumerate(nodes):
                successor[node] = nodes[(index + 1) % n]
            # extract_cycles сам канонизирует цикл и считает стоимость
            # по исходной матрице, поэтому берём его результат.
            extracted = extract_cycles(successor, instance.matrix)
            if len(extracted) == 1 and extracted[0].length == n:
                cycles = extracted
                assignment = tuple(int(value) for value in successor)
                cost = extracted[0].cost

        if stopped_by_cancel:
            status = SolutionStatus.CANCELLED
            message = "Поиск остановлен пользователем."
            if cycles:
                message += " Показан лучший найденный тур."
            else:
                message += " Тур не найден."
        elif stopped_by_time:
            status = SolutionStatus.TIMEOUT
            message = "Достигнут лимит времени."
            if cycles:
                message += " Показан лучший найденный тур."
            else:
                message += " Тур не найден."
        elif cycles:
            status = SolutionStatus.HEURISTIC_TOUR
            message = (
                f"Муравьиный алгоритм нашёл тур стоимости {cost:g}. "
                "Это эвристика: оптимальность не гарантируется."
            )
            if result.stopped_by_stagnation:
                message += (
                    f" Поиск остановлен по стагнации после "
                    f"{result.iterations_completed} итераций."
                )
        else:
            status = SolutionStatus.NOT_FOUND
            message = (
                "Муравьиный алгоритм не нашёл гамильтонов тур. "
                "Это эвристика: отсутствие результата не доказывает, "
                "что тура не существует."
            )
            if result.stopped_by_stagnation:
                message += " Поиск остановлен по стагнации."

        return Solution(
            cycles=cycles,
            n=n,
            cost=cost,
            solver_key=self.key,
            solver_name=self.display_name,
            status=status,
            lower_bound=None,
            message=message,
            stats=stats,
            assignment=assignment,
        )
