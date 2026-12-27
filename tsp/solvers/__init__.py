"""Публичный API слоя солверов."""

from .base import Solver
from .registry import (
    SolverInfo,
    default_solver_key,
    get_solver,
    register_solver,
    solver_infos,
)

# Импорт регистрирует реализации в реестре.
from .hungarian import HungarianSolver  # noqa: E402,F401
from .little import LittleSolver
from .ant_colony import AntColonySolver

__all__ = [
    "Solver",
    "SolverInfo",
    "default_solver_key",
    "get_solver",
    "register_solver",
    "solver_infos",
    "HungarianSolver",
    "LittleSolver",
    "AntColonySolver",
]
