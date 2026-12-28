"""
* граф задаётся матрицей расстояний (`inf` — запрещённое ребро);
* феромоны хранятся для существующих рёбер и ограничены
  `min_level..max_level`;
* вероятность перехода `i -> j` пропорциональна
  `tau_ij^alpha * (1 / w_ij)^beta`;
* на каждой итерации муравьи строят туры, затем феромоны испаряются
  и откладываются на турах валидных муравьёв (`Q / длина`);
* каждый муравей стартует из случайной вершины (воспроизводимо по seed).

Отличия только в интеграции и оптимизации: тяжёлые вычисления
переведены на NumPy, случайность вынесена в `random.Random`, добавлены
остановка по стагнации и хуки остановки/прогресса.
"""


from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

import numpy as np

# Параметры по умолчанию. Исходные значения из config.nim:
# ALPHA=1.0, BETA=2.0, RO=0.1, Q=100.0, NUM_ANTS=10, NUM_ITERATIONS=100.
# Здесь они подобраны на серии задач из 100 городов (см. docs/session.md).
ALPHA: float = 1.5
BETA: float = 3.0
RO: float = 0.15
Q: float = 100.0
NUM_ANTS: int = 10
NUM_ITERATIONS: int = 100
INITIAL_PHEROMONE_LEVEL: float = 1.0
PHEROMONES_VAPORIZATION_SPEED: float = 1.0 - RO
STAGNATION_LIMIT: int = 20


@dataclass(frozen=True)
class Neighbor:
    """Соседняя вершина и вес ребра до неё."""

    id: int
    weight: float


class Graph:
    """Ориентированный взвешенный граф на NumPy-матрице."""

    def __init__(self, vertex_count: int) -> None:
        self.vertex_count = vertex_count
        self.weights = np.full((vertex_count, vertex_count), np.inf, dtype=float)
        self.finite = np.zeros((vertex_count, vertex_count), dtype=bool)

    @classmethod
    def from_matrix(cls, matrix) -> "Graph":
        """Строит граф по матрице Instance: конечные элементы — рёбра."""
        weights = np.array(matrix, dtype=float, copy=True)
        if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
            raise ValueError("Матрица стоимостей должна быть квадратной.")
        np.fill_diagonal(weights, np.inf)
        graph = cls(int(weights.shape[0]))
        graph.weights = weights
        graph.finite = np.isfinite(weights)
        return graph

    def add_edge(self, from_vertex: int, to_vertex: int, weight: float) -> None:
        self.weights[from_vertex, to_vertex] = weight
        self.finite[from_vertex, to_vertex] = True

    def get_neighbors(self, vertex: int) -> list[Neighbor]:
        columns = np.flatnonzero(self.finite[vertex])
        return [
            Neighbor(id=int(j), weight=float(self.weights[vertex, j]))
            for j in columns
        ]

    def get_weight(self, from_vertex: int, to_vertex: int) -> float:
        if not self.finite[from_vertex, to_vertex]:
            return math.inf
        return float(self.weights[from_vertex, to_vertex])

    def has_edge(self, from_vertex: int, to_vertex: int) -> bool:
        return bool(self.finite[from_vertex, to_vertex])


@dataclass
class Ant:
    """Состояние муравья (аналог ant.nim).

    Оставлен для наглядности и совместимости; основной цикл строит туры
    через векторизованные операции.
    """

    id: int
    current_vertex: int
    start_vertex: int
    visited: list[int]
    path: list[int]
    path_length: float

    @classmethod
    def new(cls, ant_id: int, start_vertex: int) -> "Ant":
        return cls(
            id=ant_id,
            current_vertex=start_vertex,
            start_vertex=start_vertex,
            visited=[start_vertex],
            path=[start_vertex],
            path_length=0.0,
        )

    def reset(self, start_vertex: int) -> None:
        self.current_vertex = start_vertex
        self.start_vertex = start_vertex
        self.visited = [start_vertex]
        self.path = [start_vertex]
        self.path_length = 0.0

    def is_visited(self, vertex: int) -> bool:
        return vertex in self.visited

    def get_unvisited_neighbors(self, graph: Graph) -> list[Neighbor]:
        return [
            neighbor
            for neighbor in graph.get_neighbors(self.current_vertex)
            if not self.is_visited(neighbor.id)
        ]

    def move_to(self, next_vertex: int, graph: Graph) -> None:
        distance = graph.get_weight(self.current_vertex, next_vertex)
        self.current_vertex = next_vertex
        self.visited.append(next_vertex)
        self.path.append(next_vertex)
        self.path_length += distance

    def complete_path(self, graph: Graph) -> bool:
        """Замкнуть путь возвратом в стартовую вершину, если ребро есть."""
        if self.current_vertex != self.start_vertex and graph.has_edge(
            self.current_vertex, self.start_vertex
        ):
            self.path.append(self.start_vertex)
            self.path_length += graph.get_weight(
                self.current_vertex, self.start_vertex
            )
            return True
        return False

    def is_stuck(self, graph: Graph) -> bool:
        if len(self.visited) >= graph.vertex_count:
            return False
        return len(self.get_unvisited_neighbors(graph)) == 0


class Pheromones:
    """Матрица феромонов с ограничениями (аналог pheromones.nim)."""

    def __init__(self, graph: Graph, initial_level: float = 0.1) -> None:
        self.initial_level = initial_level
        self.min_level = 0.01
        self.max_level = 10.0
        self.matrix = np.zeros(
            (graph.vertex_count, graph.vertex_count), dtype=float
        )
        self.matrix[graph.finite] = initial_level

    def get_pheromone(self, from_vertex: int, to_vertex: int) -> float:
        return float(self.matrix[from_vertex, to_vertex])

    def set_pheromone(self, from_vertex: int, to_vertex: int, level: float) -> None:
        clamped = level
        if clamped < self.min_level:
            clamped = self.min_level
        elif clamped > self.max_level:
            clamped = self.max_level
        self.matrix[from_vertex, to_vertex] = clamped

    def add_pheromone(self, from_vertex: int, to_vertex: int, amount: float) -> None:
        current = self.get_pheromone(from_vertex, to_vertex)
        self.set_pheromone(from_vertex, to_vertex, current + amount)


@dataclass
class ACOResult:
    """Результат одного запуска ACO."""

    path: list[int]
    length: float
    iterations_completed: int
    stopped_early: bool
    stopped_by_stagnation: bool = False


def calculate_transition_probability(
    graph: Graph,
    pheromones: Pheromones,
    current: int,
    next_neighbor: Neighbor,
    unvisited_neighbors: list[Neighbor],
    alpha: float = ALPHA,
    beta: float = BETA,
) -> float:
    """Вероятность перехода current -> next_neighbor (формула из ACO)."""
    del graph  # параметр сохранён для совместимости с исходной сигнатурой
    tau = pheromones.get_pheromone(current, next_neighbor.id)
    eta = 1.0 / next_neighbor.weight if next_neighbor.weight > 0.0 else 0.0
    numerator = (tau ** alpha) * (eta ** beta)

    denominator = 0.0
    for neighbor in unvisited_neighbors:
        t = pheromones.get_pheromone(current, neighbor.id)
        e = 1.0 / neighbor.weight if neighbor.weight > 0.0 else 0.0
        denominator += (t ** alpha) * (e ** beta)

    if denominator > 0.0:
        return numerator / denominator
    return 0.0


def select_next_vertex(
    ant: Ant,
    graph: Graph,
    pheromones: Pheromones,
    rng: random.Random,
    alpha: float = ALPHA,
    beta: float = BETA,
) -> int:
    """Выбор следующей вершины по рулетке; -1, если идти некуда."""
    unvisited_neighbors = ant.get_unvisited_neighbors(graph)
    if not unvisited_neighbors:
        return -1

    probabilities: list[float] = []
    total_prob = 0.0
    for neighbor in unvisited_neighbors:
        prob = calculate_transition_probability(
            graph,
            pheromones,
            ant.current_vertex,
            neighbor,
            unvisited_neighbors,
            alpha=alpha,
            beta=beta,
        )
        probabilities.append(prob)
        total_prob += prob

    if total_prob > 0.0:
        r = rng.random() * total_prob
        cumulative = 0.0
        for idx, prob in enumerate(probabilities):
            cumulative += prob
            if cumulative >= r:
                return unvisited_neighbors[idx].id

    return unvisited_neighbors[0].id


def evaporate_pheromones(
    pheromones: Pheromones,
    graph: Graph,
    vaporization_speed: float = PHEROMONES_VAPORIZATION_SPEED,
) -> None:
    """Глобальное испарение феромонов на существующих рёбрах."""
    mask = graph.finite
    levels = pheromones.matrix[mask] * vaporization_speed
    levels = np.maximum(levels, pheromones.min_level)
    pheromones.matrix[mask] = levels


def deposit_pheromones(
    pheromones: Pheromones,
    path: list[int],
    path_length: float,
    q: float = Q,
) -> None:
    """Откладывание феромона на рёбрах пути: delta = Q / длина."""
    if path_length > 0.0:
        delta_tau = q / path_length
    else:
        delta_tau = math.inf
    for i in range(len(path) - 1):
        pheromones.add_pheromone(path[i], path[i + 1], delta_tau)


def _build_attractiveness(graph: Graph, beta: float) -> np.ndarray:
    """Матрица eta^beta = (1 / w)^beta для существующих рёбер."""
    eta = np.zeros_like(graph.weights)
    positive = graph.finite & (graph.weights > 0.0)
    eta[positive] = 1.0 / graph.weights[positive]
    attractiveness = np.power(eta, beta)
    attractiveness[~graph.finite] = 0.0
    return attractiveness


def _construct_tour(
    graph: Graph,
    transition_weights: np.ndarray,
    rng: random.Random,
    start_vertex: int,
) -> tuple[list[int], float] | None:
    """Один муравей строит тур по готовым весам переходов из start_vertex."""
    n = graph.vertex_count
    weights = graph.weights
    finite = graph.finite
    visited = np.zeros(n, dtype=bool)
    visited[start_vertex] = True
    path = [start_vertex]
    current = start_vertex
    length = 0.0
    visited_count = 1

    while visited_count < n:
        candidates = (~visited) & finite[current]
        candidate_indices = np.flatnonzero(candidates)
        if candidate_indices.size == 0:
            return None
        candidate_weights = transition_weights[current, candidate_indices]
        total = float(candidate_weights.sum())
        if total > 0.0:
            r = rng.random() * total
            cumulative = np.cumsum(candidate_weights)
            idx = int(np.searchsorted(cumulative, r, side="left"))
            if idx >= candidate_indices.size:
                idx = candidate_indices.size - 1
        else:
            idx = 0
        next_vertex = int(candidate_indices[idx])
        length += float(weights[current, next_vertex])
        current = next_vertex
        visited[current] = True
        visited_count += 1
        path.append(current)

    if current != start_vertex and finite[current, start_vertex]:
        length += float(weights[current, start_vertex])
        path.append(start_vertex)
        return path, length
    return None


def run_ant_colony_optimization(
    graph: Graph,
    num_ants: int,
    num_iterations: int,
    *,
    alpha: float = ALPHA,
    beta: float = BETA,
    rho: float = RO,
    q: float = Q,
    initial_level: float = INITIAL_PHEROMONE_LEVEL,
    stagnation_limit: int = STAGNATION_LIMIT,
    rng: random.Random | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_iteration: Callable[
        [int, list[int], float, list[int], float], None
    ] | None = None,
) -> ACOResult:
    """Основной цикл ACO.

    Феромоны всех муравьёв итерации накапливаются после того, как все
    муравьи построили туры: сначала испарение, затем отложение.
    """
    rng = rng or random.Random()
    pheromones = Pheromones(graph, initial_level=initial_level)
    attractiveness = _build_attractiveness(graph, beta)
    best_path: list[int] = []
    best_length = math.inf
    iterations_completed = 0
    stopped_early = False
    stopped_by_stagnation = False
    vaporization_speed = 1.0 - rho
    stagnation_counter = 0

    for iteration in range(num_iterations):
        if should_stop is not None and should_stop():
            stopped_early = True
            break

        previous_best = best_length
        tau_power = np.power(pheromones.matrix, alpha)
        transition_weights = tau_power * attractiveness

        tours: list[tuple[list[int], float]] = []
        iteration_best_path: list[int] = []
        iteration_best_length = math.inf
        aborted = False

        for _ in range(num_ants):
            if should_stop is not None and should_stop():
                stopped_early = True
                aborted = True
                break

            start_vertex = rng.randrange(graph.vertex_count)
            tour = _construct_tour(
                graph, transition_weights, rng, start_vertex
            )
            if tour is None:
                continue
            path, length = tour
            tours.append((path, length))

            if length < iteration_best_length:
                iteration_best_length = length
                iteration_best_path = path
            if length < best_length:
                best_length = length
                best_path = path

        if aborted:
            break

        # Феромоны обновляются только после завершения всех муравьёв
        # итерации, чтобы муравьи одной итерации были независимы.
        evaporate_pheromones(pheromones, graph, vaporization_speed)
        for path, length in tours:
            deposit_pheromones(pheromones, path, length, q=q)

        iterations_completed = iteration + 1
        if on_iteration is not None:
            on_iteration(
                iterations_completed,
                iteration_best_path,
                iteration_best_length,
                best_path,
                best_length,
            )

        if best_length < previous_best - 1e-12:
            stagnation_counter = 0
        else:
            stagnation_counter += 1
            if stagnation_limit > 0 and stagnation_counter >= stagnation_limit:
                stopped_early = True
                stopped_by_stagnation = True
                break

    return ACOResult(
        path=list(best_path),
        length=best_length,
        iterations_completed=iterations_completed,
        stopped_early=stopped_early,
        stopped_by_stagnation=stopped_by_stagnation,
    )
