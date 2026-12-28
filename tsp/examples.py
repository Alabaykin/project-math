"""Небольшие встроенные примеры для демонстрации."""

from __future__ import annotations

import numpy as np

from .generate import distance_matrix
from .models import City, Instance


def example_little() -> Instance:
    return Instance(
        name="Литтл · четыре города",
        cities=[City(name) for name in "ABCD"],
        matrix=np.array([
            [np.inf, 1, 5, 7],
            [1, np.inf, 6, 4],
            [5, 6, np.inf, 1],
            [7, 4, 1, np.inf],
        ]),
    )


def example_five() -> Instance:
    """Пять городов в выпуклой конфигурации."""
    coords = [
        (0.0, 0.0),
        (3.0, 0.0),
        (4.0, 2.5),
        (1.5, 4.5),
        (-1.0, 2.5),
    ]
    cities = [
        City(name=name, x=x, y=y)
        for name, (x, y) in zip(["A", "B", "C", "D", "E"], coords)
    ]
    return Instance(
        matrix=distance_matrix(cities),
        name="Пять городов",
        cities=cities,
    )


def example_two_clusters() -> Instance:
    """Два далёких кластера.

    Венгерский алгоритм почти наверняка вернёт два подцикла: ему выгодно
    обслуживать кластеры отдельно, а не платить за два междугородних
    переезда. Это хорошая демонстрация того, почему assignment != TSP.
    """
    coords = [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.8, 0.9),
        (6.0, 0.0),
        (7.0, 0.0),
        (6.8, 0.9),
    ]
    labels = ["A1", "A2", "A3", "B1", "B2", "B3"]
    cities = [
        City(name=label, x=x, y=y)
        for label, (x, y) in zip(labels, coords)
    ]
    return Instance(
        matrix=distance_matrix(cities),
        name="Два кластера (подциклы)",
        cities=cities,
    )


def example_asymmetric() -> Instance:
    """Небольшая асимметричная матрица без координат."""
    matrix = np.array(
        [
            [np.inf, 12.0, 15.0, 20.0],
            [10.0, np.inf, 35.0, 25.0],
            [15.0, 30.0, np.inf, 30.0],
            [20.0, 25.0, 35.0, np.inf],
        ],
        dtype=float,
    )
    cities = [City(name=f"V{i + 1}") for i in range(4)]
    return Instance(
        matrix=matrix,
        name="Асимметричная матрица 4×4",
        cities=cities,
    )


def example_sensitivity() -> Instance:
    """Запрет A → B повышает оптимум с 19 до 27."""
    return Instance(
        name="Устойчивость · пять городов",
        cities=[City(name) for name in "ABCDE"],
        matrix=np.array([
            [np.inf, 3, 9, 11, 12],
            [4, np.inf, 8, 6, 9],
            [4, 7, np.inf, 2, 5],
            [9, 12, 8, np.inf, 5],
            [6, 7, 1, 3, np.inf],
        ]),
    )


def example_list() -> list[tuple[str, object]]:
    return [
        ("Пять городов", example_five),
        ("Литтл · четыре города", example_little),
        ("Два кластера (подциклы)", example_two_clusters),
        ("Асимметричная матрица", example_asymmetric),
        ("Устойчивость · пять городов", example_sensitivity),
    ]
