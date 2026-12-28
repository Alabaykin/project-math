"""Анализ устойчивости тура и проверка сценариев изменения цены дороги."""

from __future__ import annotations

import csv
import math
import threading
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QSignalBlocker, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QProgressBar, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ..models import Instance, Solution, SolutionStatus, SolverOptions
from ..sensitivity import RoadImpact, SensitivityReport, analyze, proven_tour
from .widgets import TourCanvas


def _number(value: float) -> str:
    return "∞" if math.isinf(value) else f"{value:.10g}"


def _label(text: str = "", style: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setObjectName(style)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class _AnalysisThread(QThread):
    progress = Signal(str)

    def __init__(self, instance, optimum, all_edges, both, seconds, parent):
        super().__init__(parent)
        self.instance = instance
        self.optimum = optimum
        self.all_edges = all_edges
        self.both = both
        self.cancel = threading.Event()
        self.options = SolverOptions(
            time_limit=seconds, cancel_event=self.cancel, progress_callback=self.progress.emit
        )
        self.result: SensitivityReport | None = None
        self.error = ""

    def run(self) -> None:
        try:
            self.result = analyze(
                self.instance, self.optimum, all_edges=self.all_edges,
                both_directions=self.both, options=self.options,
            )
        except Exception as exc:
            self.error = f"Ошибка расчёта: {exc}"


class SensitivityTab(QWidget):
    busyChanged = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._instance: Instance | None = None
        self._optimum: Solution | None = None
        self._thread: _AnalysisThread | None = None
        self._rows: list[RoadImpact] = []
        self._total = 0
        self._labels: list[str] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        self.context_label = _label("Устойчивость маршрута", "TitleLabel")
        layout.addWidget(self.context_label)
        controls = QHBoxLayout()
        self.scope = QComboBox()
        self.scope.addItem("Дороги тура", False)
        self.scope.addItem("Все доступные дороги", True)
        self.both = QCheckBox("Оба направления")
        self.both.setToolTip("Изменять цену или закрывать дорогу в обе стороны одновременно.")
        self.time_limit_spin = QDoubleSpinBox()
        self.time_limit_spin.setRange(0, 3600)
        self.time_limit_spin.setDecimals(1)
        self.time_limit_spin.setValue(30)
        self.time_limit_spin.setSuffix(" с")
        self.time_limit_spin.setSpecialValueText("без лимита")
        self.btn_run = QPushButton("Рассчитать")
        self.btn_run.setProperty("role", "primary")
        self.btn_stop = QPushButton("Стоп")
        self.btn_stop.setProperty("role", "danger")
        self.btn_export = QPushButton("Экспорт CSV")
        controls.addWidget(self.scope)
        controls.addWidget(self.both)
        controls.addStretch()
        controls.addWidget(QLabel("Общий лимит:"))
        for widget in (self.time_limit_spin, self.btn_run, self.btn_stop, self.btn_export):
            controls.addWidget(widget)
        layout.addLayout(controls)
        self.summary = _label("", "SelectionSummary")
        layout.addWidget(self.summary)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)

        split = QSplitter()
        layout.addWidget(split, 1)
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 10, 0)
        self.base_label = _label()
        self.base_label.setMaximumHeight(65)
        column.addWidget(self.base_label)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels([
            "Дорога", "В туре", "Цена", "Интервал цены", "Запас", "При закрытии",
        ])
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeaderItem(4).setToolTip("Изменение цены до равенства двух туров")
        self.table.horizontalHeaderItem(5).setToolTip("Минимальная стоимость всего тура после закрытия дороги")
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        header.setMinimumSectionSize(64)
        column.addWidget(self.table, 1)
        column.addWidget(_label(
            "Меняется одна дорога за раз. В интервале исходный тур остаётся оптимальным. "
            "Запас показывает допустимое повышение цены в туре или снижение вне тура. "
            "В последнем столбце указана стоимость всего тура после закрытия дороги.",
            "MutedLabel",
        ))
        split.addWidget(left)

        self.panel = QGroupBox("Проверить изменение")
        right = QVBoxLayout(self.panel)
        self.edge_label = _label("Выберите дорогу в таблице.", "TitleLabel")
        right.addWidget(self.edge_label)
        self.price = QLineEdit()
        self.price.setPlaceholderText("Введите цену")
        self.price.setMinimumWidth(75)
        self.btn_threshold = QPushButton("Порог")
        self.btn_threshold.setToolTip("Подставить цену, при которой оба тура равноценны.")
        self.closed = QCheckBox("Закрыть дорогу")
        price_row = QHBoxLayout()
        price_row.addWidget(QLabel("Новая цена:"))
        price_row.addWidget(self.price, 1)
        price_row.addWidget(self.btn_threshold)
        price_row.addWidget(self.closed)
        right.addLayout(price_row)
        self.detail = _label()
        right.addWidget(self.detail)
        self.outcome = _label("", "SelectionSummary")
        right.addWidget(self.outcome)
        self.canvas = TourCanvas(width=4.5, height=3.0)
        self.canvas.setMinimumHeight(175)
        right.addWidget(self.canvas, 1)
        self.route_label = _label()
        self.route_label.setMaximumHeight(78)
        right.addWidget(self.route_label)
        split.addWidget(self.panel)
        split.setSizes([710, 480])
        split.setChildrenCollapsible(False)

        self.btn_run.clicked.connect(self.run_analysis)
        self.btn_threshold.clicked.connect(self._use_threshold)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_export.clicked.connect(self.export_csv)
        self.scope.currentIndexChanged.connect(self._reset)
        self.both.toggled.connect(self._reset)
        self.table.currentCellChanged.connect(self._select)
        self.price.textChanged.connect(self._preview)
        self.closed.toggled.connect(self._preview)
        self.set_instance(None)

    @property
    def is_busy(self) -> bool:
        return self._thread is not None

    def set_instance(self, instance: Instance | None) -> None:
        self._instance = instance
        self._labels = instance.labels if instance else []
        self._optimum = None
        symmetric = instance is not None and np.array_equal(instance.matrix, instance.matrix.T)
        self.both.blockSignals(True)
        self.both.setChecked(symmetric)
        self.both.blockSignals(False)
        self.both.setVisible(symmetric)
        self.context_label.setText(
            f"{instance.name} · {instance.n} гор." if instance else "Устойчивость маршрута"
        )
        self._reset()

    def set_solution(self, solution: Solution | None) -> None:
        if proven_tour(solution) and self._instance and solution.n == self._instance.n:
            if self._optimum is None or self._optimum.tour != solution.tour:
                self._optimum = solution
                self._reset()
        elif solution is None:
            self._optimum = None
            self._reset()

    def _reset(self) -> None:
        self._rows = []
        self._total = 0
        self.table.setRowCount(0)
        self.panel.setEnabled(False)
        self.edge_label.setText("Выберите дорогу в таблице после расчёта.")
        self.detail.clear()
        self.outcome.clear()
        self.outcome.hide()
        self.route_label.setToolTip("")
        self.route_label.clear()
        self.price.clear()
        self.closed.setChecked(False)
        self.canvas.plot(None, None)
        if self._instance is None:
            message = "Проверьте исходные данные."
        elif self._instance.n < 2:
            message = "Для анализа дорог нужно хотя бы два города."
        else:
            n = self._instance.n
            roads = self._instance.finite_edge_count if self.scope.currentData() else n
            if self.both.isChecked() and (self.scope.currentData() or n == 2):
                roads //= 2
            message = (
                f"Дорог для проверки: {roads}. Для каждой Литтл выполнит отдельный поиск. "
                "Выберите строку после расчёта, чтобы изменить цену или закрыть дорогу."
            )
        self.summary.setText(message)
        self._refresh()

    def _refresh(self) -> None:
        busy = self.is_busy
        ready = self._instance is not None and self._instance.n >= 2
        for widget in (self.scope, self.both, self.time_limit_spin, self.btn_run):
            widget.setEnabled(ready and not busy)
        self.btn_stop.setEnabled(busy)
        self.progress.setVisible(busy)
        self.btn_export.setEnabled(bool(self._rows) and not busy)
        if self._optimum:
            cycle = self._optimum.cycles[0]
            text = f"Исходный оптимум: {_number(cycle.cost)}  ·  {cycle.format(self._labels)}"
        else:
            text = "Литтл сначала найдёт и докажет оптимум для текущей матрицы." if ready else ""
        self.base_label.setText(text)
        self.base_label.setToolTip(text)
        self.btn_run.setText("Рассчитать" if self._optimum else "Найти тур и рассчитать")

    def run_analysis(self) -> None:
        if self.is_busy or self._instance is None or self._instance.n < 2:
            return
        self._reset()
        thread = _AnalysisThread(
            self._instance, self._optimum, self.scope.currentData(), self.both.isChecked(),
            self.time_limit_spin.value() or None, self,
        )
        thread.progress.connect(self.summary.setText)
        thread.finished.connect(self._finished)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        self._refresh()
        self.busyChanged.emit(True)
        thread.start()

    def stop(self) -> None:
        if self._thread:
            self._thread.cancel.set()
            self.btn_stop.setEnabled(False)
            self.summary.setText("Останавливаем расчёт…")

    def _finished(self) -> None:
        worker = self._thread
        self._thread = None
        report: SensitivityReport | None = worker.result
        if worker.instance is self._instance:
            if report is None:
                self.summary.setText(worker.error)
            else:
                self._optimum = report.optimum
                self._total = report.total
                self._rows = report.rows
                self._display(report)
        self._refresh()
        self.busyChanged.emit(False)

    def _display(self, report: SensitivityReport) -> None:
        count = len(report.rows)
        if report.status == SolutionStatus.OPTIMAL_TOUR:
            used = [r for r in report.rows if r.used]
            reserve = min(r.interval[1] - r.price for r in used)
            critical = [self._name(r) for r in used if r.interval[1] - r.price == reserve]
            if math.isinf(reserve):
                message = "Каждая дорога тура обязательна. Закрытие любой из них исключает обход."
            else:
                message = f"Минимальный запас на подорожание: {_number(reserve)} · " + ", ".join(critical[:5])
                if len(critical) > 5:
                    message += f" и ещё {len(critical) - 5}"
        elif report.status == SolutionStatus.INFEASIBLE:
            message = "Единый тур невозможен. Проверьте доступность дорог."
        else:
            reason = "Поиск остановлен" if report.status == SolutionStatus.CANCELLED else "Лимит времени"
            message = f"{reason}. Проверено дорог: {count} из {report.total}." if report.optimum else (
                f"{reason}. Исходный оптимум пока не доказан. Увеличьте лимит времени."
            )
        self.summary.setText(message)
        self.table.setRowCount(count)
        for index, row in enumerate(report.rows):
            low, high = row.interval
            limit = row.threshold
            reserve = abs(limit - row.price) if limit is not None and limit >= 0 else None
            closed = row.scenario(math.inf)
            values = (
                self._name(row), "Да" if row.used else "Нет", _number(row.price),
                f"[{_number(low)}; {_number(high)}" + (")" if math.isinf(high) else "]"),
                _number(reserve) if reserve is not None else ("∞" if row.used else "—"),
                _number(closed.cost) if closed.route else "Нет тура",
            )
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(index, col, item)
        if count:
            self.table.selectRow(0)

    def _name(self, row: RoadImpact) -> str:
        separator = " ↔ " if row.both_directions else " → "
        return self._labels[row.source] + separator + self._labels[row.target]

    def _select(self, index: int) -> None:
        if not 0 <= index < len(self._rows):
            return
        row = self._rows[index]
        self.panel.setEnabled(True)
        self.edge_label.setText(self._name(row))
        with QSignalBlocker(self.closed), QSignalBlocker(self.price):
            self.closed.setChecked(False)
            self.price.setText(str(row.price))
        limit = row.threshold
        self.btn_threshold.setEnabled(limit is not None and limit >= 0)
        if row.alternative is None:
            text = "Без этой дороги нет тура." if row.used else "Ни один тур не проходит по этой дороге."
        elif limit < 0:
            text = "Даже бесплатный проезд не сделает дорогу выгодной."
        else:
            text = f"При цене {_number(limit)} тур с дорогой и тур без неё равноценны."
        if row.alternative is not None:
            mode = "без дороги" if row.used else "с дорогой"
            text += f" Лучший тур {mode} при исходных ценах стоит {_number(row.alternative.cost)}."
        self.detail.setText(text)
        self._preview()

    def _use_threshold(self) -> None:
        road = self._rows[self.table.currentRow()]
        with QSignalBlocker(self.closed):
            self.closed.setChecked(False)
        with QSignalBlocker(self.price):
            self.price.setText(str(road.threshold))
        self._preview()

    def _preview(self) -> None:
        index = self.table.currentRow()
        if not 0 <= index < len(self._rows):
            return
        row = self._rows[index]
        self.price.setEnabled(not self.closed.isChecked())
        self.outcome.show()
        self.route_label.setToolTip("")
        try:
            price = math.inf if self.closed.isChecked() else float(self.price.text().replace(",", "."))
            if not self.closed.isChecked() and not math.isfinite(price):
                raise ValueError
            result = row.scenario(price)
        except (ValueError, OverflowError):
            self.outcome.setText("Введите число от нуля или закройте дорогу.")
            self.route_label.clear()
            self.canvas.plot(self._instance, None)
            return
        if result.route is None:
            self.outcome.setText("После закрытия дороги замкнутого маршрута нет.")
            self.canvas.plot(self._instance, None)
            self.route_label.clear()
            return
        if result.tie:
            verdict = "Оба тура оптимальны"
        elif result.route == row.base:
            verdict = "Исходный тур остаётся оптимальным"
        else:
            verdict = "Выгоднее другой тур"
        delta = result.cost - row.base.cost
        self.outcome.setText(f"{verdict} · стоимость {_number(result.cost)} · изменение {delta:+.7g}")
        route = result.route.format(self._labels)
        if result.tie:
            route += "  /  " + row.alternative.format(self._labels)
        self.route_label.setText(route)
        self.route_label.setToolTip(route)
        preview = replace(self._optimum, cost=result.cost, cycles=[replace(result.route, cost=result.cost)])
        self.canvas.plot(self._instance, preview)

    def export_csv(self) -> None:
        if not self._rows:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт устойчивости", "sensitivity.csv", "CSV (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            with open(path, "w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream, delimiter=";")
                writer.writerow([
                    "Дорога", "В туре", "Цена", "От", "До", "При закрытии", "Исходный тур", "Альтернатива",
                    "Исходная стоимость", "Порог (если достижим)", "Стоимость альтернативы",
                    "Проверено", "Всего в расчёте",
                ])
                initial = self._rows[0].base.format(self._labels)
                for row in self._rows:
                    alternative = row.alternative
                    closure = row.scenario(math.inf)
                    limit = row.threshold
                    writer.writerow([
                        self._name(row), "да" if row.used else "нет", row.price, *row.interval,
                        closure.cost if closure.route else "Нет тура", initial,
                        alternative.format(self._labels) if alternative else "",
                        row.base.cost, limit if limit is not None and limit >= 0 else "",
                        alternative.cost if alternative else "", len(self._rows), self._total,
                    ])
        except OSError as exc:
            self.summary.setText(f"Ошибка записи: {exc}")
            return
        self.summary.setText(f"Экспортировано дорог: {len(self._rows)} из {self._total} · {path}")
