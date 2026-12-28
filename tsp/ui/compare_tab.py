"""Вкладка сравнения алгоритма Литтла и муравьиного алгоритма (ACO)."""

from __future__ import annotations

import math
import threading
import traceback

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..models import Instance, Solution, SolutionStatus, SolverOptions
from ..solvers import get_solver
from .widgets import TourCanvas

STATUS_LABELS = {
    SolutionStatus.OPTIMAL_TOUR: "Оптимальный тур",
    SolutionStatus.ASSIGNMENT: "Assignment (не тур)",
    SolutionStatus.INFEASIBLE: "Нет решения",
    SolutionStatus.TIMEOUT: "Лимит времени",
    SolutionStatus.CANCELLED: "Поиск остановлен",
    SolutionStatus.NODE_LIMIT: "Лимит узлов",
    SolutionStatus.GAP_REACHED: "Достигнут заданный gap",
    SolutionStatus.HEURISTIC_TOUR: "Эвристический тур (не доказан оптимум)",
    SolutionStatus.NOT_FOUND: "Тур не найден",
    SolutionStatus.ERROR: "Ошибка",
}

SOLVERS = (("little", "Литтл"), ("ant", "ACO"))


class ComparisonWorker(QObject):
    """Последовательно запускает Литтла и ACO на одном экземпляре задачи."""

    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(
        self,
        instance: Instance,
        time_limit: float | None,
        aco_seed: int,
        aco_extra: dict,
        cancel_event: threading.Event,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._instance = instance
        self._time_limit = time_limit
        self._aco_seed = aco_seed
        self._aco_extra = dict(aco_extra)
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        results: dict[str, Solution] = {}
        try:
            for key, label in SOLVERS:
                self.progress.emit(f"{label}: поиск...")
                solver = get_solver(key)
                if key == "little":
                    options = SolverOptions(
                        time_limit=self._time_limit,
                        gap_tolerance=0.0,
                        cancel_event=self._cancel_event,
                    )
                else:
                    options = SolverOptions(
                        time_limit=self._time_limit,
                        seed=self._aco_seed,
                        cancel_event=self._cancel_event,
                        extra=dict(self._aco_extra),
                    )
                results[key] = solver.solve(self._instance, options)
            self.finished.emit(results)
        except Exception as exc:  # noqa: BLE001 - ошибку нужно показать пользователю
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class CompareTab(QWidget):
    littleReady = Signal(object)
    statusMessage = Signal(str)
    busyChanged = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._instance: Instance | None = None
        self._results: dict[str, Solution] = {}
        self._busy = False
        self._thread: QThread | None = None
        self._worker: ComparisonWorker | None = None
        self._cancel_event: threading.Event | None = None
        self._aco_extra_provider = None
        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.instance_label = QLabel("Текущая задача: —")
        self.instance_label.setObjectName("TitleLabel")
        layout.addWidget(self.instance_label)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Лимит времени на метод:"))
        self.time_limit_spin = QDoubleSpinBox()
        self.time_limit_spin.setRange(0.1, 3600.0)
        self.time_limit_spin.setDecimals(1)
        self.time_limit_spin.setSingleStep(0.5)
        self.time_limit_spin.setValue(5.0)
        self.time_limit_spin.setSuffix(" с")
        controls.addWidget(self.time_limit_spin)

        controls.addWidget(QLabel("Seed ACO:"))
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_000_000_000)
        self.seed_spin.setValue(42)
        controls.addWidget(self.seed_spin)

        self.btn_compare = QPushButton("Сравнить")
        self.btn_compare.setProperty("role", "primary")
        self.btn_compare.setMinimumWidth(110)
        self.btn_compare.setEnabled(False)
        controls.addWidget(self.btn_compare)

        self.btn_stop = QPushButton("Стоп")
        self.btn_stop.setProperty("role", "danger")
        self.btn_stop.setEnabled(False)
        controls.addWidget(self.btn_stop)

        controls.addStretch(1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(150)
        self.progress.setVisible(False)
        controls.addWidget(self.progress)
        layout.addLayout(controls)

        self.progress_label = QLabel("")
        self.progress_label.setObjectName("MutedLabel")
        layout.addWidget(self.progress_label)

        note = QLabel(
            "Литтл ищет точный оптимум методом ветвей и границ, ACO — эвристика. "
            "Лимит времени применяется к каждому методу отдельно; методы "
            "запускаются последовательно на одной задаче. Параметры ACO берутся "
            "со вкладки «Решение»."
        )
        note.setWordWrap(True)
        note.setObjectName("MutedLabel")
        layout.addWidget(note)

        self.summary_banner = QLabel()
        self.summary_banner.setWordWrap(True)
        self.summary_banner.setVisible(False)
        layout.addWidget(self.summary_banner)

        splitter = QSplitter(Qt.Orientation.Vertical)
        plots = QWidget()
        plots_layout = QHBoxLayout(plots)
        plots_layout.setContentsMargins(0, 0, 0, 0)
        plots_layout.setSpacing(8)

        self.little_group = QGroupBox("Литтл")
        little_layout = QVBoxLayout(self.little_group)
        self.little_canvas = TourCanvas()
        little_layout.addWidget(self.little_canvas)
        plots_layout.addWidget(self.little_group, 1)

        self.ant_group = QGroupBox("ACO")
        ant_layout = QVBoxLayout(self.ant_group)
        self.ant_canvas = TourCanvas()
        ant_layout.addWidget(self.ant_canvas)
        plots_layout.addWidget(self.ant_group, 1)
        splitter.addWidget(plots)

        self.result_table = QTableWidget(0, 7)
        self.result_table.setHorizontalHeaderLabels(
            [
                "Метод",
                "Статус",
                "Стоимость",
                "Нижняя оценка",
                "Gap к оптимуму",
                "Время",
                "Детали",
            ]
        )
        self.result_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.result_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.result_table.verticalHeader().setVisible(False)
        header = self.result_table.horizontalHeader()
        for column in range(6):
            header.setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.result_table.setMinimumHeight(110)
        splitter.addWidget(self.result_table)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([520, 160])
        layout.addWidget(splitter, 1)

        self.btn_compare.clicked.connect(self.run_comparison)
        self.btn_stop.clicked.connect(self.stop)

    # ------------------------------------------------------------- lifecycle
    @property
    def is_busy(self) -> bool:
        return self._busy

    def set_aco_extra_provider(self, provider) -> None:
        self._aco_extra_provider = provider

    def set_instance(self, instance: Instance | None) -> None:
        self._instance = instance
        if instance is None:
            self.instance_label.setText("Текущая задача: —")
        else:
            symmetry = "симметричная" if instance.is_symmetric() else "асимметричная"
            self.instance_label.setText(
                f"Текущая задача: {instance.name} · {instance.n} городов · {symmetry}"
            )
        self._clear_results()
        self._set_busy(self._busy)

    # --------------------------------------------------------------- actions
    def run_comparison(self) -> None:
        if self._busy or self._instance is None:
            return
        extra = (
            dict(self._aco_extra_provider())
            if self._aco_extra_provider is not None
            else {}
        )
        self._cancel_event = threading.Event()
        self._clear_results()
        self._set_busy(True)
        self.progress_label.setText("Запуск сравнения...")

        thread = QThread(self)
        worker = ComparisonWorker(
            self._instance,
            time_limit=self.time_limit_spin.value() or None,
            aco_seed=self.seed_spin.value(),
            aco_extra=extra,
            cancel_event=self._cancel_event,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_progress)
        worker.finished.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_thread_finished)
        self._thread = thread
        self._worker = worker
        thread.start()

    def stop(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.progress_label.setText("Запрошена остановка...")
            self.btn_stop.setEnabled(False)

    # --------------------------------------------------------------- internal
    def _on_progress(self, message: str) -> None:
        self.progress_label.setText(message)
        self.statusMessage.emit(message)

    def _on_finished(self, results: dict) -> None:
        self._results = dict(results)
        if "little" in results:
            self.littleReady.emit(results["little"])
        self.progress_label.setText("Сравнение завершено.")
        self._display_results()
        self.statusMessage.emit("Сравнение Литтла и ACO завершено.")

    def _on_failed(self, message: str) -> None:
        self.progress_label.setText("")
        self.summary_banner.setStyleSheet(
            "background-color: #fee2e2; color: #991b1b; border: 1px solid #fecaca;"
        )
        self.summary_banner.setText(f"Не удалось выполнить сравнение.\n{message}")
        self.summary_banner.setVisible(True)
        self.statusMessage.emit("Ошибка сравнения.")
        QMessageBox.critical(self, "Ошибка сравнения", message)

    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self._cancel_event = None
        self.progress_label.setText("")
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.time_limit_spin.setEnabled(not busy)
        self.seed_spin.setEnabled(not busy)
        self.btn_compare.setEnabled(not busy and self._instance is not None)
        self.btn_stop.setEnabled(busy)
        self.progress.setVisible(busy)
        self.busyChanged.emit(busy)

    def _clear_results(self) -> None:
        self._results = {}
        self.summary_banner.setVisible(False)
        self.result_table.setRowCount(0)
        self.little_canvas.plot(self._instance, None)
        self.ant_canvas.plot(self._instance, None)

    def _display_results(self) -> None:
        instance = self._instance
        little = self._results.get("little")
        ant = self._results.get("ant")
        if little is not None:
            self.little_canvas.plot(instance, little)
        if ant is not None:
            self.ant_canvas.plot(instance, ant)

        little_optimal = bool(
            little is not None
            and little.status == SolutionStatus.OPTIMAL_TOUR
            and little.is_tour
        )
        optimum = little.cost if little_optimal and little is not None else None

        self.result_table.setRowCount(len(SOLVERS))
        for row, (key, label) in enumerate(SOLVERS):
            solution = self._results.get(key)
            if solution is None:
                values = [label, "—", "—", "—", "—", "—", "—"]
            else:
                status_text = STATUS_LABELS.get(solution.status, solution.status)
                cost_text = self._format_cost(solution.cost)
                lower_text = self._format_cost(solution.lower_bound)
                gap_text = self._gap_text(
                    key, solution, optimum, little_optimal
                )
                time_text = f"{solution.stats.elapsed:.3f} с"
                details = self._details_text(key, solution)
                values = [
                    label,
                    status_text,
                    cost_text,
                    lower_text,
                    gap_text,
                    time_text,
                    details,
                ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column in (0, 2, 3, 4, 5):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                elif column == 1:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                    )
                self.result_table.setItem(row, column, item)

        summary, style = self._summary(little, ant, little_optimal, optimum)
        self.summary_banner.setStyleSheet(style)
        self.summary_banner.setText(summary)
        self.summary_banner.setVisible(bool(summary))

    def _gap_text(
        self,
        key: str,
        solution: Solution,
        optimum: float | None,
        little_optimal: bool,
    ) -> str:
        if key == "little":
            return "0.00 %" if little_optimal else "—"
        if (
            little_optimal
            and optimum is not None
            and solution.is_tour
            and math.isfinite(solution.cost)
            and abs(optimum) > 1e-12
        ):
            gap = (solution.cost - optimum) / abs(optimum) * 100.0
            return f"{gap:.2f} %"
        return "—"

    @staticmethod
    def _details_text(key: str, solution: Solution) -> str:
        stats = solution.stats
        if key == "little":
            return (
                f"узлов: {stats.nodes_explored} · "
                f"назначений: {stats.assignment_solves}"
            )
        extra = stats.extra
        iterations = extra.get("iterations_completed", "—")
        total = extra.get("num_iterations", "—")
        text = f"итераций: {iterations}/{total}"
        if extra.get("stopped_by_stagnation"):
            text += " · стагнация"
        return text

    def _summary(
        self,
        little: Solution | None,
        ant: Solution | None,
        little_optimal: bool,
        optimum: float | None,
    ) -> tuple[str, str]:
        if little is None and ant is None:
            return "", ""

        parts: list[str] = []
        if little_optimal and little is not None and optimum is not None:
            parts.append(
                f"Оптимум (Литтл): {self._format_cost(optimum)} "
                f"за {little.stats.elapsed:.3f} с."
            )
            if ant is not None and ant.is_tour:
                gap = (ant.cost - optimum) / abs(optimum) * 100.0
                parts.append(
                    f"ACO: {self._format_cost(ant.cost)} "
                    f"за {ant.stats.elapsed:.3f} с → отклонение {gap:.2f} %."
                )
                if little.stats.elapsed > 0.0:
                    ratio = ant.stats.elapsed / little.stats.elapsed
                    if ratio >= 1.0:
                        parts.append(f"ACO медленнее в {ratio:.2f} раз.")
                    else:
                        parts.append(f"ACO быстрее в {1.0 / ratio:.2f} раз.")
            elif ant is not None:
                status_text = STATUS_LABELS.get(ant.status, ant.status)
                parts.append(
                    f"ACO не нашёл тур за {ant.stats.elapsed:.3f} с "
                    f"({status_text})."
                )
            style = (
                "background-color: #dcfce7; color: #166534; "
                "border: 1px solid #bbf7d0;"
            )
            return " ".join(parts), style

        if little is not None:
            status_text = STATUS_LABELS.get(little.status, little.status)
            if little.is_tour:
                parts.append(
                    f"Литтл не доказал оптимум за {little.stats.elapsed:.3f} с "
                    f"({status_text}); лучший тур: {self._format_cost(little.cost)}."
                )
            else:
                parts.append(
                    f"Литтл не дал тура за {little.stats.elapsed:.3f} с "
                    f"({status_text})."
                )
        if ant is not None:
            status_text = STATUS_LABELS.get(ant.status, ant.status)
            if ant.is_tour:
                parts.append(
                    f"ACO: {self._format_cost(ant.cost)} "
                    f"за {ant.stats.elapsed:.3f} с."
                )
            else:
                parts.append(
                    f"ACO не дал тура за {ant.stats.elapsed:.3f} с "
                    f"({status_text})."
                )
        if (
            little is not None
            and ant is not None
            and little.is_tour
            and ant.is_tour
            and abs(little.cost) > 1e-12
        ):
            diff = (ant.cost - little.cost) / abs(little.cost) * 100.0
            parts.append(
                f"Разница стоимостей (ACO относительно Литтла): {diff:+.2f} %."
            )
        style = (
            "background-color: #fef3c7; color: #92400e; "
            "border: 1px solid #fde68a;"
        )
        return " ".join(parts), style

    @staticmethod
    def _format_cost(value: float | None) -> str:
        if value is None:
            return "—"
        if math.isinf(value):
            return "∞"
        if abs(value - round(value)) < 1e-9:
            return f"{int(round(value))}"
        return f"{value:.3f}"
