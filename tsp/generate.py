"""Генерация случайных экземпляров задачи."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from .models import City, Instance, InstanceError


def distance_matrix(cities: Sequence[City], metric: str = "euclidean") -> np.ndarray:
    """Строит матрицу расстояний по координатам городов."""
    if not cities:
        raise InstanceError("Список городов пуст.")
    if any(city.x is None or city.y is None for city in cities):
        raise InstanceError("Для расчёта матрицы у всех городов должны быть координаты.")

    points = np.array([[float(city.x), float(city.y)] for city in cities], dtype=float)
    if metric == "euclidean":
        diff = points[:, None, :] - points[None, :, :]
        matrix = np.sqrt(np.sum(diff * diff, axis=2))
    elif metric == "manhattan":
        diff = np.abs(points[:, None, :] - points[None, :, :])
        matrix = np.sum(diff, axis=2)
    else:
        raise InstanceError(f"Неизвестная метрика: {metric!r}.")
    np.fill_diagonal(matrix, np.inf)
    return matrix


def generate_instance(
    n: int,
    kind: str = "euclidean",
    seed: int | None = None,
    *,
    coordinate_limit: float = 100.0,
    cost_min: int = 1,
    cost_max: int = 100,
) -> Instance:
    """Создаёт случайный экземпляр.

    kind:
      euclidean  — точки на плоскости, евклидовы расстояния;
      manhattan  — точки на плоскости, манхэттенское расстояние;
      clustered  — несколько кластеров точек;
      symmetric  — случайная симметричная матрица;
      asymmetric — случайная асимметричная матрица.
    """
    if n < 1:
        raise InstanceError("Число городов должно быть не меньше 1.")
    if cost_min < 0 or cost_max < cost_min:
        raise InstanceError("Некорректный диапазон стоимостей.")

    rng = np.random.default_rng(seed)
    labels = [f"C{i + 1}" for i in range(n)]

    if kind in {"euclidean", "manhattan", "clustered"}:
        if kind == "clustered":
            points = _clustered_points(n, rng, coordinate_limit)
        else:
            points = _distinct_points(n, rng, coordinate_limit)
        cities = [
            City(name=labels[i], x=float(points[i, 0]), y=float(points[i, 1]))
            for i in range(n)
        ]
        metric = "manhattan" if kind == "manhattan" else "euclidean"
        matrix = distance_matrix(cities, metric=metric)
        name = {
            "euclidean": "Случайные точки (евклидова метрика)",
            "manhattan": "Случайные точки (манхэттенская метрика)",
            "clustered": "Кластеризованные точки",
        }[kind]
        return Instance(matrix=matrix, name=name, cities=cities)

    if kind == "symmetric":
        upper = rng.integers(cost_min, cost_max + 1, size=(n, n)).astype(float)
        matrix = np.triu(upper, k=1)
        matrix = matrix + matrix.T
        np.fill_diagonal(matrix, np.inf)
        return Instance(
            matrix=matrix,
            name="Случайная симметричная матрица",
            cities=[City(name=label) for label in labels],
        )

    if kind == "asymmetric":
        matrix = rng.integers(cost_min, cost_max + 1, size=(n, n)).astype(float)
        np.fill_diagonal(matrix, np.inf)
        return Instance(
            matrix=matrix,
            name="Случайная асимметричная матрица",
            cities=[City(name=label) for label in labels],
        )

    raise InstanceError(f"Неизвестный тип генерации: {kind!r}.")


def _distinct_points(n: int, rng: np.random.Generator, limit: float) -> np.ndarray:
    """Точки без совпадений (совпадения приводят к нулевым расстояниям)."""
    points = rng.uniform(0.0, limit, size=(n, 2))
    seen: list[np.ndarray] = []
    for i in range(n):
        attempts = 0
        while any(np.allclose(points[i], other, atol=1e-9) for other in seen):
            attempts += 1
            if attempts > 10000:
                raise InstanceError("Не удалось сгенерировать различные точки.")
            points[i] = rng.uniform(0.0, limit, size=2)
        seen.append(points[i].copy())
    return points


def _clustered_points(n: int, rng: np.random.Generator, limit: float) -> np.ndarray:
    cluster_count = 3
    centers = rng.uniform(0.15 * limit, 0.85 * limit, size=(cluster_count, 2))
    assignments = rng.integers(0, cluster_count, size=n)
    points = centers[assignments] + rng.normal(0.0, 0.07 * limit, size=(n, 2))
    return np.clip(points, 0.0, limit)


def kind_labels() -> list[tuple[str, str]]:
    """Пары (ключ, подпись) для UI."""
    return [
        ("euclidean", "Евклидовы точки"),
        ("manhattan", "Манхэттенские расстояния"),
        ("clustered", "Кластеры"),
        ("symmetric", "Симметричная матрица"),
        ("asymmetric", "Асимметричная матрица"),
    ]


def finite_ratio(instance: Instance) -> float:
    total = instance.n * (instance.n - 1)
    if total <= 0:
        return 1.0
    finite = int(np.isfinite(instance.matrix).sum())
    return finite / total if math.isfinite(finite) else 0.0
