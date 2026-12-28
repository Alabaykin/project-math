"""Вкладка решения: запуск солвера и визуализация результата."""

from __future__ import annotations

import math
import threading
from pathlib import Path

from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..io import save_solution
from ..models import Instance, Solution, SolutionStatus, SolverOptions
from ..solvers import get_solver, solver_infos
from .widgets import TourCanvas
from .workers import SolverWorker


class SolveTab(QWidget):
    statusMessage = Signal(str)
    solutionReady = Signal(object)
    busyChanged = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._instance: Instance | None = None
        self._solution: Solution | None = None
        self._thread: QThread | None = None
        self._worker: SolverWorker | None = None
        self._cancel_event: threading.Event | None = None
        self._busy = False
        self._solver_infos = solver_infos()
        self._build_ui()
        self._populate_solvers()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        top = QHBoxLayout()
        top.addWidget(QLabel("Метод:"))
        self.solver_combo = QComboBox()
        self.solver_combo.setMinimumWidth(280)
        top.addWidget(self.solver_combo)
        self.btn_solve = QPushButton("Решить")
        self.btn_solve.setProperty("role", "primary")
        self.btn_solve.setMinimumWidth(110)
        top.addWidget(self.btn_solve)
        self.btn_stop = QPushButton("Стоп")
        self.btn_stop.setProperty("role", "danger")
        self.btn_stop.setEnabled(False)
        top.addWidget(self.btn_stop)
        top.addStretch(1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(150)
        self.progress.setVisible(False)
        top.addWidget(self.progress)
        layout.addLayout(top)

        self.method_hint = QLabel()
        self.method_hint.setWordWrap(True)
        self.method_hint.setObjectName("MutedLabel")
        layout.addWidget(self.method_hint)

        splitter = QSplitter()
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 10, 0)
        left_layout.setSpacing(6)
        self.canvas = TourCanvas()
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        left_layout.addWidget(self.toolbar)
        left_layout.addWidget(self.canvas, 1)
        splitter.addWidget(left)

        right_content = QWidget()
        right_content.setMinimumWidth(400)
        right_layout = QVBoxLayout(right_content)
        right_layout.setContentsMargins(10, 0, 4, 0)
        right_layout.setSpacing(8)

        self.banner = QLabel()
        self.banner.setObjectName("Banner")
        self.banner.setWordWrap(True)
        self.banner.setVisible(False)
        right_layout.addWidget(self.banner)

        result_group = QGroupBox("Результат")
        result_form = QFormLayout(result_group)
        result_form.setSpacing(6)
        self.lbl_status = QLabel("—")
        self.lbl_cost = QLabel("—")
        self.lbl_lower = QLabel("—")
        self.lbl_cycles = QLabel("—")
        self.lbl_time = QLabel("—")
        self.lbl_nodes = QLabel("—")
        self.lbl_gap = QLabel("—")
        result_form.addRow("Статус:", self.lbl_status)
        result_form.addRow("Стоимость:", self.lbl_cost)
        result_form.addRow("Нижняя оценка:", self.lbl_lower)
        result_form.addRow("Циклов:", self.lbl_cycles)
        result_form.addRow("Время:", self.lbl_time)
        result_form.addRow("Узлов B&B:", self.lbl_nodes)
        result_form.addRow("Gap:", self.lbl_gap)
        right_layout.addWidget(result_group)

        cycles_group = QGroupBox("Маршрут и циклы")
        cycles_layout = QVBoxLayout(cycles_group)
        self.cycles_table = QTableWidget(0, 4)
        self.cycles_table.setHorizontalHeaderLabels(["#", "Длина", "Стоимость", "Маршрут"])
        self.cycles_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.cycles_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.cycles_table.verticalHeader().setVisible(False)
        header = self.cycles_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.cycles_table.setMinimumHeight(130)
        cycles_layout.addWidget(self.cycles_table)
        right_layout.addWidget(cycles_group)

        options_group = QGroupBox("Параметры поиска")
        options_form = QFormLayout(options_group)
        options_form.setSpacing(6)
        self.time_limit_spin = QDoubleSpinBox()
        self.time_limit_spin.setRange(0.0, 3600.0)
        self.time_limit_spin.setDecimals(1)
        self.time_limit_spin.setSuffix(" с")
        self.time_limit_spin.setSpecialValueText("без лимита")
        self.max_nodes_spin = QSpinBox()
        self.max_nodes_spin.setRange(0, 1_000_000_000)
        self.max_nodes_spin.setSpecialValueText("без лимита")
        self.gap_spin = QDoubleSpinBox()
        self.gap_spin.setRange(0.0, 100.0)
        self.gap_spin.setDecimals(2)
        self.gap_spin.setSuffix(" %")
        options_form.addRow("Лимит времени:", self.time_limit_spin)
        options_form.addRow("Лимит узлов:", self.max_nodes_spin)
        options_form.addRow("Допустимый gap:", self.gap_spin)
        self.options_hint = QLabel()
        self.options_hint.setWordWrap(True)
        self.options_hint.setObjectName("MutedLabel")
        options_form.addRow(self.options_hint)
        right_layout.addWidget(options_group)

        self.aco_group = QGroupBox("Параметры ACO")
        aco_form = QFormLayout(self.aco_group)
        aco_form.setSpacing(6)
        self.aco_ants_spin = QSpinBox()
        self.aco_ants_spin.setRange(1, 1000)
        self.aco_ants_spin.setValue(10)
        self.aco_iterations_spin = QSpinBox()
        self.aco_iterations_spin.setRange(1, 100000)
        self.aco_iterations_spin.setValue(100)
        self.aco_alpha_spin = QDoubleSpinBox()
        self.aco_alpha_spin.setRange(0.0, 10.0)
        self.aco_alpha_spin.setDecimals(2)
        self.aco_alpha_spin.setSingleStep(0.1)
        self.aco_alpha_spin.setValue(1.5)
        self.aco_beta_spin = QDoubleSpinBox()
        self.aco_beta_spin.setRange(0.0, 10.0)
        self.aco_beta_spin.setDecimals(2)
        self.aco_beta_spin.setSingleStep(0.1)
        self.aco_beta_spin.setValue(3.0)
        self.aco_rho_spin = QDoubleSpinBox()
        self.aco_rho_spin.setRange(0.0, 0.99)
        self.aco_rho_spin.setDecimals(2)
        self.aco_rho_spin.setSingleStep(0.05)
        self.aco_rho_spin.setValue(0.15)
        self.aco_q_spin = QDoubleSpinBox()
        self.aco_q_spin.setRange(0.01, 10000.0)
        self.aco_q_spin.setDecimals(2)
        self.aco_q_spin.setValue(100.0)
        self.aco_initial_spin = QDoubleSpinBox()
        self.aco_initial_spin.setRange(0.01, 10.0)
        self.aco_initial_spin.setDecimals(2)
        self.aco_initial_spin.setValue(1.0)
        self.aco_stagnation_spin = QSpinBox()
        self.aco_stagnation_spin.setRange(0, 100000)
        self.aco_stagnation_spin.setValue(20)
        self.aco_stagnation_spin.setSpecialValueText("без остановки")
        aco_form.addRow("Муравьёв:", self.aco_ants_spin)
        aco_form.addRow("Итераций:", self.aco_iterations_spin)
        aco_form.addRow("alpha (феромон):", self.aco_alpha_spin)
        aco_form.addRow("beta (близость):", self.aco_beta_spin)
        aco_form.addRow("Испарение rho:", self.aco_rho_spin)
        aco_form.addRow("Отложение Q:", self.aco_q_spin)
        aco_form.addRow("Начальный феромон:", self.aco_initial_spin)
        aco_form.addRow("Стагнация (итер.):", self.aco_stagnation_spin)
        aco_hint = QLabel("Параметры используются муравьиным алгоритмом (ACO).")
        aco_hint.setWordWrap(True)
        aco_hint.setObjectName("MutedLabel")
        aco_form.addRow(aco_hint)
        self.aco_group.setVisible(False)
        right_layout.addWidget(self.aco_group)

        log_group = QGroupBox("Журнал")
        log_layout = QVBoxLayout(log_group)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(190)
        self.log.setMaximumHeight(300)
        self.log.setMaximumBlockCount(2000)
        log_layout.addWidget(self.log)
        right_layout.addWidget(log_group)

        buttons = QHBoxLayout()
        self.btn_export_json = QPushButton("Решение JSON")
        self.btn_export_csv = QPushButton("Решение CSV")
        self.btn_export_json.setEnabled(False)
        self.btn_export_csv.setEnabled(False)
        buttons.addWidget(self.btn_export_json)
        buttons.addWidget(self.btn_export_csv)
        right_layout.addLayout(buttons)
        right_layout.addStretch(1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setWidget(right_content)
        right_scroll.setMinimumWidth(420)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([780, 430])

        self.btn_solve.clicked.connect(self.solve)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_export_json.clicked.connect(lambda: self.export_solution("json"))
        self.btn_export_csv.clicked.connect(lambda: self.export_solution("csv"))
        self.solver_combo.currentIndexChanged.connect(self._on_solver_changed)

    def _populate_solvers(self) -> None:
        self.solver_combo.blockSignals(True)
        self.solver_combo.clear()
        for info in self._solver_infos:
            self.solver_combo.addItem(info.display_name, info.key)
            index = self.solver_combo.count() - 1
            self.solver_combo.setItemData(index, info.description, Qt.ItemDataRole.ToolTipRole)
        self.solver_combo.setCurrentIndex(self.solver_combo.findData("little"))
        self.solver_combo.blockSignals(False)
        self._on_solver_changed()

    # ------------------------------------------------------------- lifecycle
    @property
    def is_busy(self) -> bool:
        return self._busy

    def set_instance(self, instance: Instance | None) -> None:
        self._instance = instance
        self._solution = None
        self.canvas.plot(instance, None)
        self._clear_result()
        self.banner.setVisible(False)
        self.log.clear()
        if instance is None:
            self._append_log("Исправьте ошибки на вкладке «Данные».")
        else:
            self._append_log(f"Данные: {instance.n} городов, {instance.name}.")
        self.btn_solve.setEnabled(instance is not None and not self._busy)
        self.btn_export_json.setEnabled(False)
        self.btn_export_csv.setEnabled(False)

    def solve(self) -> None:
        if self._busy:
            return
        if self._instance is None:
            QMessageBox.warning(self, "Нет данных", "Сначала загрузите или сгенерируйте задачу.")
            return
        info = self._current_solver_info()
        if info is None:
            return
        try:
            solver = get_solver(info.key)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка солвера", str(exc))
            return

        self._cancel_event = threading.Event()
        options = SolverOptions(
            time_limit=self.time_limit_spin.value() or None,
            max_nodes=self.max_nodes_spin.value() or None,
            gap_tolerance=self.gap_spin.value() / 100.0,
            seed=None,
            cancel_event=self._cancel_event,
            extra=self._collect_solver_extra(info),
        )
        self._set_busy(True)
        self.banner.setVisible(False)
        self.log.clear()

        thread = QThread(self)
        worker = SolverWorker(solver, self._instance, options)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._append_log)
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
            self._append_log("Запрошена остановка. Текущий метод завершит шаг и остановится.")
            self.btn_stop.setEnabled(False)

    def export_solution(self, fmt: str) -> None:
        if self._solution is None or self._instance is None:
            return
        suffix = ".json" if fmt == "json" else ".csv"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить решение",
            f"solution{suffix}",
            "JSON (*.json)" if fmt == "json" else "CSV (*.csv)",
        )
        if not path:
            return
        if not path.lower().endswith(suffix):
            path += suffix
        try:
            save_solution(self._solution, self._instance, path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))
            return
        self.statusMessage.emit(f"Решение сохранено: {Path(path).name}.")
        self._append_log(f"Решение сохранено: {path}.")

    # --------------------------------------------------------------- internal
    def _current_solver_info(self):
        index = self.solver_combo.currentIndex()
        if index < 0 or index >= len(self._solver_infos):
            return None
        return self._solver_infos[index]

    def _on_solver_changed(self) -> None:
        info = self._current_solver_info()
        if info is None:
            return
        self.method_hint.setText(info.description)
        caps = info.capabilities
        enabled = not self._busy
        self.time_limit_spin.setEnabled(enabled and caps.supports_time_limit)
        self.max_nodes_spin.setEnabled(enabled and caps.supports_max_nodes)
        self.gap_spin.setEnabled(enabled and caps.supports_gap_tolerance)
        show_ant = bool(caps.supports_ant_parameters)
        self.aco_group.setVisible(show_ant)
        if caps.supports_gap_tolerance:
            self.options_hint.setText(
                "Лимит может остановить поиск до первого тура. При разрыве 0 % Литтл "
                "продолжает поиск до доказательства оптимальности или остановки."
            )
        elif show_ant:
            self.options_hint.setText("Лимит времени действует на все итерации ACO.")
        else:
            self.options_hint.setText("Этот метод не использует параметры поиска.")
        for widget in (
            self.aco_ants_spin,
            self.aco_iterations_spin,
            self.aco_alpha_spin,
            self.aco_beta_spin,
            self.aco_rho_spin,
            self.aco_q_spin,
            self.aco_initial_spin,
            self.aco_stagnation_spin,
        ):
            widget.setEnabled(enabled and show_ant)
        if not caps.supports_time_limit:
            self.time_limit_spin.setToolTip("Этот метод не поддерживает лимит времени.")
        else:
            self.time_limit_spin.setToolTip("Остановить поиск по времени.")
        if not caps.supports_max_nodes:
            self.max_nodes_spin.setToolTip("Этот метод не поддерживает лимит узлов.")
        else:
            self.max_nodes_spin.setToolTip("Остановить поиск после заданного числа узлов.")
        if not caps.supports_cancel:
            self.btn_stop.setToolTip("Этот метод нельзя прервать.")
        else:
            self.btn_stop.setToolTip("Запросить остановку поиска.")

    def aco_parameters(self) -> dict:
        """Текущие параметры ACO из группы «Параметры ACO»."""
        return {
            "num_ants": self.aco_ants_spin.value(),
            "num_iterations": self.aco_iterations_spin.value(),
            "alpha": self.aco_alpha_spin.value(),
            "beta": self.aco_beta_spin.value(),
            "rho": self.aco_rho_spin.value(),
            "q": self.aco_q_spin.value(),
            "initial_level": self.aco_initial_spin.value(),
            "stagnation_limit": self.aco_stagnation_spin.value(),
        }

    def _collect_solver_extra(self, info) -> dict:
        if not info.capabilities.supports_ant_parameters:
            return {}
        return self.aco_parameters()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.solver_combo.setEnabled(not busy)
        self.btn_solve.setEnabled(not busy and self._instance is not None)
        info = self._current_solver_info()
        can_cancel = bool(info and info.capabilities.supports_cancel)
        self.btn_stop.setEnabled(busy and can_cancel)
        self.progress.setVisible(busy)
        self._on_solver_changed()
        self.busyChanged.emit(busy)

    def _on_finished(self, solution: Solution) -> None:
        self._solution = solution
        self._display_solution(solution)
        self.btn_export_json.setEnabled(True)
        self.btn_export_csv.setEnabled(True)
        self.solutionReady.emit(solution)
        self.statusMessage.emit(solution.message or "Решение готово.")

    def _on_failed(self, message: str) -> None:
        self._append_log(f"Ошибка: {message}")
        self.banner.setStyleSheet(
            "background-color: #fee2e2; color: #991b1b; border: 1px solid #fecaca;"
        )
        self.banner.setText(f"Не удалось получить решение.\n{message}")
        self.banner.setVisible(True)
        QMessageBox.critical(self, "Ошибка решения", message)

    def _on_thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self._cancel_event = None
        self._set_busy(False)

    def _display_solution(self, solution: Solution) -> None:
        if self._instance is not None:
            self.canvas.plot(self._instance, solution)

        status_text = {
            SolutionStatus.OPTIMAL_TOUR: "Оптимальный тур",
            SolutionStatus.ASSIGNMENT: "Назначение (не тур)",
            SolutionStatus.INFEASIBLE: "Нет решения",
            SolutionStatus.TIMEOUT: "Лимит времени",
            SolutionStatus.CANCELLED: "Поиск остановлен",
            SolutionStatus.NODE_LIMIT: "Лимит узлов",
            SolutionStatus.GAP_REACHED: "Достигнут заданный gap",
            SolutionStatus.HEURISTIC_TOUR: "Эвристический тур (не доказан оптимум)",
            SolutionStatus.NOT_FOUND: "Тур не найден",
            SolutionStatus.ERROR: "Ошибка",
        }.get(solution.status, solution.status)

        self.lbl_status.setText(status_text)
        self.lbl_cost.setText(self._format_cost(solution.cost))
        self.lbl_lower.setText(self._format_cost(solution.lower_bound))
        self.lbl_cycles.setText(str(solution.cycle_count))
        self.lbl_time.setText(f"{solution.stats.elapsed:.3f} с")
        self.lbl_nodes.setText(str(solution.stats.nodes_explored) if solution.stats.nodes_explored else "—")
        self.lbl_gap.setText(
            "—"
            if solution.gap_percent is None
            else f"{solution.gap_percent:.2f} %"
        )

        self.cycles_table.setRowCount(len(solution.cycles))
        for row, cycle in enumerate(solution.cycles):
            route = cycle.format(self._instance.labels if self._instance else None)
            values = [
                str(row + 1),
                str(cycle.length),
                self._format_cost(cycle.cost),
                route,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                    if column < 3
                    else Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                )
                if column == 3:
                    item.setToolTip(route)
                self.cycles_table.setItem(row, column, item)

        if solution.status == SolutionStatus.INFEASIBLE:
            style = "background-color: #fee2e2; color: #991b1b; border: 1px solid #fecaca;"
        elif solution.status == SolutionStatus.OPTIMAL_TOUR:
            style = "background-color: #dcfce7; color: #166534; border: 1px solid #bbf7d0;"
        else:
            style = "background-color: #fef3c7; color: #92400e; border: 1px solid #fde68a;"
        self.banner.setStyleSheet(style)
        self.banner.setText(solution.message)
        self.banner.setVisible(bool(solution.message))

        self._append_log(solution.message)
        stats = solution.stats
        stats_line = f"Время: {stats.elapsed:.3f} с"
        if stats.nodes_explored:
            stats_line += f" · узлов: {stats.nodes_explored} · отсечено: {stats.nodes_pruned}"
        if stats.assignment_solves:
            stats_line += f" · задач о назначениях: {stats.assignment_solves}"
        if "iterations_completed" in stats.extra:
            stats_line += (
                f" · итераций: {stats.extra['iterations_completed']}"
                f"/{stats.extra.get('num_iterations', '?')}"
            )
        self._append_log(stats_line)

    def _clear_result(self) -> None:
        for label in (
            self.lbl_status,
            self.lbl_cost,
            self.lbl_lower,
            self.lbl_cycles,
            self.lbl_time,
            self.lbl_nodes,
            self.lbl_gap,
        ):
            label.setText("—")
        self.cycles_table.setRowCount(0)

    def _append_log(self, message: str) -> None:
        if not message:
            return
        self.log.appendPlainText(message)
        self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    @staticmethod
    def _format_cost(value: float | None) -> str:
        if value is None:
            return "—"
        if math.isinf(value):
            return "∞"
        if abs(value - round(value)) < 1e-9:
            return f"{int(round(value))}"
        return f"{value:.3f}"
