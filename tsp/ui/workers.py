"""Фоновый запуск солвера, чтобы интерфейс не зависал."""

from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, Signal, Slot

from ..models import Instance, SolverOptions
from ..solvers.base import Solver


class SolverWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(
        self,
        solver: Solver,
        instance: Instance,
        options: SolverOptions,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._solver = solver
        self._instance = instance
        self._options = options

    @Slot()
    def run(self) -> None:
        try:
            # Любой солвер может писать прогресс через options.report().
            if self._options.progress_callback is None:
                self._options.progress_callback = self.progress.emit
            self.progress.emit(f"Запуск: {self._solver.display_name}")
            solution = self._solver.solve(self._instance, self._options)
            self.finished.emit(solution)
        except Exception as exc:  # noqa: BLE001 - ошибку нужно показать пользователю
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")
