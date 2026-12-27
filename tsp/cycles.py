"""Работа с перестановками и циклами."""

from __future__ import annotations

import math

import numpy as np

from .models import Cycle


def canonicalize_cycle(nodes: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    """Поворачивает цикл так, чтобы он начинался с минимального индекса."""
    if not nodes:
        return ()
    values = list(nodes)
    start = min(range(len(values)), key=lambda i: values[i])
    return tuple(values[start:] + values[:start])


def extract_cycles(successor: np.ndarray, matrix: np.ndarray) -> list[Cycle]:
    """Разбирает перестановку successor на циклы и считает их стоимости.

    successor[i] — город, в который идём из i. Для корректной перестановки
    массив должен содержать каждое значение ровно один раз.
    """
    n = len(successor)
    if n != matrix.shape[0] or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Размер successor не совпадает с размером матрицы.")
    if sorted(int(x) for x in successor) != list(range(n)):
        raise ValueError("successor не является перестановкой.")

    visited = [False] * n
    cycles: list[Cycle] = []

    for start in range(n):
        if visited[start]:
            continue
        nodes: list[int] = []
        current = start
        while not visited[current]:
            visited[current] = True
            nodes.append(current)
            current = int(successor[current])
        if current != start:
            raise ValueError("Перестановка содержит некорректный цикл.")
        canonical = canonicalize_cycle(nodes)
        if len(canonical) == 1:
            cost = 0.0
        else:
            cost = sum(
                float(matrix[canonical[i], canonical[(i + 1) % len(canonical)]])
                for i in range(len(canonical))
            )
        if not math.isfinite(cost):
            cost = math.inf
        cycles.append(Cycle(nodes=canonical, cost=cost))

    cycles.sort(key=lambda cycle: min(cycle.nodes))
    return cycles


def successor_from_cycles(cycles: list[Cycle], n: int) -> np.ndarray:
    """Обратная операция: строит successor по списку циклов."""
    successor = np.full(n, -1, dtype=int)
    for cycle in cycles:
        nodes = cycle.nodes
        for i, node in enumerate(nodes):
            successor[node] = nodes[(i + 1) % len(nodes)]
    if np.any(successor < 0):
        raise ValueError("Циклы не покрывают все города.")
    return successor
