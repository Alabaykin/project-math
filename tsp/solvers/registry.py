"""Реестр солверов.

Чтобы добавить новый метод, достаточно:
1. создать класс-наследник Solver;
2. импортировать его в tsp/solvers/__init__.py.

UI автоматически увидит новый метод в выпадающем списке.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Type

from ..models import SolverCapabilities, SolverError
from .base import Solver


@dataclass(frozen=True)
class SolverInfo:
    key: str
    display_name: str
    description: str
    capabilities: SolverCapabilities


_REGISTRY: dict[str, Type[Solver]] = {}


def register_solver(solver_cls: Type[Solver]) -> Type[Solver]:
    key = solver_cls.key
    if not key:
        raise ValueError("У солвера должен быть непустой key.")
    if key in _REGISTRY:
        raise ValueError(f"Солвер с key={key!r} уже зарегистрирован.")
    _REGISTRY[key] = solver_cls
    return solver_cls


def get_solver(key: str) -> Solver:
    try:
        solver_cls = _REGISTRY[key]
    except KeyError as exc:
        raise SolverError(f"Неизвестный метод решения: {key!r}.") from exc
    return solver_cls()


def solver_infos() -> list[SolverInfo]:
    return [
        SolverInfo(
            key=cls.key,
            display_name=cls.display_name,
            description=cls.description,
            capabilities=cls.capabilities,
        )
        for cls in _REGISTRY.values()
    ]


def default_solver_key() -> str:
    infos = solver_infos()
    if not infos:
        raise SolverError("Не зарегистрировано ни одного метода решения.")
    return infos[0].key
