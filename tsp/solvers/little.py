"""Алгоритм Литтла: редукция, штрафы нулей и ветвление по дуге."""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from itertools import count

import numpy as np

from ..cycles import extract_cycles
from ..models import Instance, Solution, SolutionStatus, SolverCapabilities, SolverOptions, SolverStats
from .base import Solver
from .registry import register_solver


# При заполнении очереди продолжаем текущую ветвь в глубину.
_QUEUE_MATRIX_BUDGET = 64 * 1024 * 1024


@dataclass
class _Node:
    matrix: np.ndarray
    rows: list[int]  # города без выбранного выезда
    cols: list[int]  # города без выбранного въезда
    successor: list[int]  # -1 означает, что выезд ещё не выбран
    bound: float = 0.0
    depth: int = 0


def _reduce(node: _Node) -> bool:
    """Вычитаем минимумы строк, затем столбцов, накапливая оценку."""
    for matrix in (node.matrix, node.matrix.T):
        minima = matrix.min(axis=1)
        if not np.isfinite(minima).all():
            return False
        matrix -= minima[:, None]
        node.bound += float(minima.sum())
    return True


def _branch_zero(matrix: np.ndarray) -> tuple[int, int, float]:
    """Минимум без выбранного нуля равен второму элементу по возрастанию."""
    row_alt = np.partition(matrix, 1, axis=1)[:, 1]
    col_alt = np.partition(matrix, 1, axis=0)[1, :]
    rows, cols = np.nonzero(matrix == 0)
    penalties = row_alt[rows] + col_alt[cols]
    k = penalties.argmax()
    return int(rows[k]), int(cols[k]), float(penalties[k])


def _include(node: _Node, i: int, j: int) -> _Node:
    rows, cols = node.rows.copy(), node.cols.copy()
    source, target = rows.pop(i), cols.pop(j)
    successor = node.successor.copy()
    successor[source] = target
    matrix = np.delete(np.delete(node.matrix, i, axis=0), j, axis=1)

    # Новая дуга соединяет две цепочки. Запрещаем замкнуть всю цепочку
    # до посещения всех городов. Последнюю дугу тура оставляем доступной.
    if len(rows) > 1:
        start, end = source, target
        while start in successor:
            start = successor.index(start)
        while successor[end] != -1:
            end = successor[end]
        matrix[rows.index(end), cols.index(start)] = np.inf
    return _Node(matrix, rows, cols, successor, node.bound, node.depth + 1)


def _matrix_text(node: _Node, labels: list[str]) -> str:
    lines = ["Из / В\t" + "\t".join(labels[j] for j in node.cols)]
    for city, row in zip(node.rows, node.matrix):
        values = ["∞" if math.isinf(x) else f"{x:g}" for x in row]
        lines.append("\t".join([labels[city], *values]))
    return "\n".join(lines)


@register_solver
class LittleSolver(Solver):
    key = "little"
    display_name = "Алгоритм Литтла"
    description = "Метод ветвей и границ. Ищет кратчайший замкнутый маршрут через все города."
    capabilities = SolverCapabilities(
        produces_tour=True,
        supports_time_limit=True,
        supports_max_nodes=True,
        supports_gap_tolerance=True,
        supports_cancel=True,
        supports_sensitivity=True,
    )

    def solve(self, instance: Instance, options: SolverOptions | None = None) -> Solution:
        options = options or SolverOptions()
        started = time.perf_counter()
        stats = SolverStats()
        n = instance.n
        labels = instance.labels
        cities = list(range(n))
        root = _Node(instance.matrix.copy(), cities, cities, [-1] * n)
        queue = []
        queue_limit = max(1, _QUEUE_MATRIX_BUDGET // root.matrix.nbytes)
        pending = []
        serial = count()
        best = math.inf
        cycles = []
        assignment = None
        trace = n <= 6 and options.progress_callback is not None

        def enqueue(node: _Node, action: str) -> None:
            if not _reduce(node):
                stats.nodes_pruned += 1
                if trace and stats.nodes_explored <= 12:
                    options.report(f"{action} · нет допустимого въезда или выезда.")
                return
            if node.bound >= best:
                stats.nodes_pruned += 1
                return
            if pending or len(queue) >= queue_limit:
                # Минимум по всему стеку нужен для корректного gap при остановке.
                minimum = min(node.bound, pending[-1][0]) if pending else node.bound
                pending.append((minimum, node))
            else:
                heapq.heappush(queue, (node.bound, -node.depth, next(serial), node))
            if trace and stats.nodes_explored <= 12:
                options.report(f"{action} · H = {node.bound:g}\n{_matrix_text(node, labels)}")

        if n == 1:
            assignment = (0,)
            cycles = extract_cycles(np.array(assignment), instance.matrix)
            best = 0.0
        else:
            enqueue(root, "Начальная редукция")

        status = SolutionStatus.OPTIMAL_TOUR
        message = "Оптимальность маршрута доказана."
        last_report = started
        while queue or pending:
            lower = min(
                queue[0][0] if queue else math.inf,
                pending[-1][0] if pending else math.inf,
            )
            if lower >= best:
                stats.nodes_pruned += len(queue) + len(pending)
                if trace:
                    options.report(f"Осталось ветвей: {len(queue)}. Их оценки H ≥ {lower:g}. "
                                   f"Улучшить тур за {best:g} невозможно.")
                break
            if cycles and best - lower <= options.gap_tolerance * best:
                status = SolutionStatus.GAP_REACHED
                message = "Достигнут заданный разрыв между стоимостью тура и нижней границей."
                break
            now = time.perf_counter()
            if options.should_cancel():
                status, message = SolutionStatus.CANCELLED, "Поиск остановлен пользователем."
                break
            if options.time_limit is not None and now - started >= options.time_limit:
                status, message = SolutionStatus.TIMEOUT, "Достигнут лимит времени."
                break
            if options.max_nodes is not None and stats.nodes_explored >= options.max_nodes:
                status, message = SolutionStatus.NODE_LIMIT, "Достигнут лимит узлов."
                break
            if now - last_report >= 0.5:
                cost_text = f"{best:g}" if cycles else "пока не найден"
                options.report(f"Узлов обработано: {stats.nodes_explored}, граница: {lower:g}, "
                               f"лучший тур: {cost_text}")
                last_report = now

            if pending:
                _, node = pending.pop()
            else:
                _, _, _, node = heapq.heappop(queue)
            stats.nodes_explored += 1
            stats.max_depth = max(stats.max_depth, node.depth)
            if node.bound >= best:
                stats.nodes_pruned += 1
                continue
            if len(node.rows) == 1:
                # Редукция проверила допустимость последней дуги.
                successor = node.successor.copy()
                successor[node.rows[0]] = node.cols[0]
                candidate = extract_cycles(np.array(successor), instance.matrix)
                if len(candidate) == 1 and candidate[0].cost < best:
                    best = candidate[0].cost
                    cycles = candidate
                    assignment = tuple(successor)
                    options.report(f"Тур за {best:g} · {cycles[0].format(labels)}")
                continue

            i, j, penalty = _branch_zero(node.matrix)
            edge = f"{labels[node.rows[i]]} → {labels[node.cols[j]]}"
            if trace and stats.nodes_explored <= 12:
                options.report(f"Узел {stats.nodes_explored} · H = {node.bound:g} · "
                               f"штраф за запрет {edge} = {penalty:g}")
            enqueue(_include(node, i, j), f"Берём {edge}")
            if math.isfinite(penalty):
                excluded = node.matrix.copy()
                excluded[i, j] = np.inf
                enqueue(_Node(excluded, node.rows, node.cols, node.successor,
                              node.bound, node.depth + 1), f"Запрещаем {edge}")
            else:
                stats.nodes_pruned += 1

        if status != SolutionStatus.OPTIMAL_TOUR:
            message += " Показан лучший найденный тур." if cycles else " Тур пока не найден."
        elif cycles:
            lower = best
        else:
            lower = None
            status = SolutionStatus.INFEASIBLE
            message = "Единого маршрута через все города не существует."

        stats.elapsed = time.perf_counter() - started
        stats.lower_bound = lower
        if cycles:
            stats.gap = (best - lower) / best if best else 0.0
        return Solution(
            cycles=cycles, n=n, cost=best, solver_key=self.key, solver_name=self.display_name,
            status=status, lower_bound=lower, message=message, stats=stats, assignment=assignment,
        )
