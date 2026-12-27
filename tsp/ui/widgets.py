"""Переиспользуемые виджеты: таблицы и холст с графом."""

from __future__ import annotations

import math

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
)

from ..io import format_number, parse_coordinate, parse_number
from ..models import City, Instance, Solution


class MatrixTableWidget(QTableWidget):
    """Редактируемая матрица стоимостей."""

    matrixEdited = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._updating = False
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        # Автоподбор для каждой строки повторно обходит таблицу при заполнении.
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.verticalHeader().setDefaultSectionSize(max(32, self.fontMetrics().height() + 10))
        self.itemChanged.connect(self._on_item_changed)

    def set_instance(self, instance: Instance) -> None:
        self._updating = True
        try:
            n = instance.n
            self.setRowCount(n)
            self.setColumnCount(n)
            labels = instance.labels
            self.setHorizontalHeaderLabels(labels)
            self.setVerticalHeaderLabels(labels)
            self._apply_header_mode(n)
            for i in range(n):
                for j in range(n):
                    value = instance.matrix[i, j]
                    text = "∞" if math.isinf(value) else format_number(value)
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    if i == j:
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                        item.setForeground(QColor("#94a3b8"))
                        item.setToolTip("Переезд из города в себя запрещён.")
                    self.setItem(i, j, item)
        finally:
            self._updating = False

    def set_labels(self, labels: list[str]) -> None:
        self._updating = True
        try:
            self.setHorizontalHeaderLabels(labels)
            self.setVerticalHeaderLabels(labels)
        finally:
            self._updating = False

    def _apply_header_mode(self, n: int) -> None:
        header = self.horizontalHeader()
        header.setMinimumSectionSize(82)
        if n <= 16:
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        else:
            header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
            header.setDefaultSectionSize(90)

    def matrix(self) -> np.ndarray:
        n = self.rowCount()
        if n == 0:
            raise ValueError("Матрица пуста.")
        result = np.full((n, n), np.inf, dtype=float)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                item = self.item(i, j)
                if item is None:
                    continue
                text = item.text().strip()
                if not text or text in {"∞", "inf", "Inf"}:
                    continue
                try:
                    value = parse_number(text)
                except ValueError as exc:
                    raise ValueError(
                        f"Некорректное число в строке {i + 1}, столбце {j + 1}: {exc}"
                    ) from exc
                result[i, j] = value
        return result

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating:
            return
        if item.row() == item.column():
            return
        # Изменение цвета и подсказки тоже вызывает itemChanged.
        with QSignalBlocker(self):
            try:
                parse_number(item.text())
                item.setBackground(QColor())
                item.setToolTip("")
            except ValueError as exc:
                item.setBackground(QColor("#fee2e2"))
                item.setToolTip(str(exc))
        self.matrixEdited.emit()


class CityTableWidget(QTableWidget):
    """Редактируемый список городов."""

    citiesEdited = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._updating = False
        self.setColumnCount(3)
        self.setHorizontalHeaderLabels(["Название", "X", "Y"])
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header = self.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.itemChanged.connect(self._on_item_changed)

    def set_instance(self, instance: Instance) -> None:
        self._updating = True
        try:
            n = instance.n
            self.setRowCount(n)
            self.setVerticalHeaderLabels([str(i + 1) for i in range(n)])
            for i, city in enumerate(instance.cities):
                name_item = QTableWidgetItem(city.name)
                x_item = QTableWidgetItem("" if city.x is None else format_number(city.x))
                y_item = QTableWidgetItem("" if city.y is None else format_number(city.y))
                for item in (name_item, x_item, y_item):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.setItem(i, 0, name_item)
                self.setItem(i, 1, x_item)
                self.setItem(i, 2, y_item)
        finally:
            self._updating = False

    def cities(self) -> list[City]:
        result: list[City] = []
        for i in range(self.rowCount()):
            name_item = self.item(i, 0)
            x_item = self.item(i, 1)
            y_item = self.item(i, 2)
            name = name_item.text().strip() if name_item else ""
            name = name or f"C{i + 1}"
            x_text = x_item.text().strip() if x_item else ""
            y_text = y_item.text().strip() if y_item else ""
            if bool(x_text) != bool(y_text):
                raise ValueError(
                    f"У города «{name}» должны быть заданы либо обе координаты, либо ни одной."
                )
            if not x_text:
                result.append(City(name=name))
                continue
            try:
                x = parse_coordinate(x_text)
                y = parse_coordinate(y_text)
            except ValueError as exc:
                raise ValueError(f"Ошибка координат города «{name}»: {exc}") from exc
            if math.isinf(x) or math.isinf(y):
                raise ValueError(f"У города «{name}» координаты не могут быть бесконечными.")
            result.append(City(name=name, x=x, y=y))
        return result

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating:
            return
        if item.column() in (1, 2):
            text = item.text().strip()
            with QSignalBlocker(self):
                try:
                    if text:
                        parse_coordinate(text)
                    item.setBackground(QColor())
                    item.setToolTip("")
                except ValueError as exc:
                    item.setBackground(QColor("#fee2e2"))
                    item.setToolTip(str(exc))
        self.citiesEdited.emit()


def node_positions(instance: Instance) -> np.ndarray:
    """Координаты для рисования: реальные или схематичные по кругу."""
    if instance.has_coordinates:
        return np.array(
            [[float(city.x), float(city.y)] for city in instance.cities],
            dtype=float,
        )
    n = instance.n
    if n == 1:
        return np.zeros((1, 2), dtype=float)
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False) + math.pi / 2.0
    return np.column_stack((np.cos(angles), np.sin(angles)))


class TourCanvas(FigureCanvasQTAgg):
    """Холст с городами и циклами назначения/туром."""

    _PALETTE = [
        "#2563eb",
        "#dc2626",
        "#16a34a",
        "#d97706",
        "#7c3aed",
        "#0891b2",
        "#db2777",
        "#4d7c0f",
    ]

    def __init__(self, parent=None, width: float = 7.0, height: float = 5.5) -> None:
        self.figure = Figure(figsize=(width, height), dpi=100, facecolor="#ffffff")
        super().__init__(self.figure)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(340)
        self.ax = self.figure.add_subplot(111)
        self.figure.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.03)
        self.plot(None, None)

    def plot(self, instance: Instance | None, solution: Solution | None) -> None:
        self.ax.clear()
        self.ax.set_facecolor("#ffffff")

        if instance is None:
            self.ax.text(
                0.5,
                0.5,
                "Нет данных",
                ha="center",
                va="center",
                transform=self.ax.transAxes,
                color="#64748b",
                fontsize=13,
            )
            self.ax.set_axis_off()
            self.draw_idle()
            return

        positions = node_positions(instance)
        cycles = solution.cycles if solution is not None else []
        labels = instance.labels

        if cycles:
            self._draw_cycles(positions, cycles)
        self._draw_nodes(positions, labels, instance.n, solution)

        if solution is None or not solution.cycles:
            title = f"Города: {instance.n}"
        elif solution.is_tour:
            title = f"Тур: стоимость {self._format_cost(solution.cost)}"
        else:
            title = f"Assignment: {len(cycles)} циклов (не тур)"
        if not instance.has_coordinates:
            title += " · схематичная раскладка"
        self.ax.set_title(title, fontsize=11, fontweight="bold", color="#0f172a")

        self.ax.set_aspect("equal", adjustable="datalim")
        self.ax.margins(0.12)
        self.ax.set_axis_off()
        if cycles and len(cycles) <= 8:
            self.ax.legend(
                loc="upper right",
                fontsize=8,
                frameon=True,
                facecolor="#ffffff",
                edgecolor="#e2e8f0",
            )
        self.figure.tight_layout(pad=0.8)
        self.draw_idle()

    def _draw_cycles(self, positions: np.ndarray, cycles) -> None:
        for index, cycle in enumerate(cycles):
            color = self._PALETTE[index % len(self._PALETTE)]
            nodes = cycle.nodes
            if len(nodes) == 1:
                continue
            curvature = 0.18 if len(nodes) == 2 else 0.0
            for offset, start in enumerate(nodes):
                end = nodes[(offset + 1) % len(nodes)]
                arrow = FancyArrowPatch(
                    posA=positions[start],
                    posB=positions[end],
                    arrowstyle="-|>",
                    mutation_scale=12,
                    linewidth=2.0,
                    color=color,
                    shrinkA=8,
                    shrinkB=8,
                    connectionstyle=f"arc3,rad={curvature}",
                    zorder=3,
                )
                self.ax.add_patch(arrow)
            label = (
                "Маршрут"
                if len(cycles) == 1
                else f"Цикл {index + 1} ({cycle.length} гор.)"
            )
            self.ax.plot([], [], color=color, linewidth=2.0, label=label)

    def _draw_nodes(
        self,
        positions: np.ndarray,
        labels: list[str],
        n: int,
        solution: Solution | None,
    ) -> None:
        self.ax.scatter(
            positions[:, 0],
            positions[:, 1],
            s=95,
            c="#ffffff",
            edgecolors="#0f172a",
            linewidths=1.4,
            zorder=5,
        )
        if n > 0:
            self.ax.scatter(
                [positions[0, 0]],
                [positions[0, 1]],
                s=170,
                marker="*",
                c="#f59e0b",
                edgecolors="#b45309",
                linewidths=0.8,
                zorder=6,
            )
        if n <= 40:
            for i, label in enumerate(labels):
                self.ax.annotate(
                    label,
                    (positions[i, 0], positions[i, 1]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=8,
                    color="#334155",
                    zorder=7,
                )
        if solution is not None and solution.cycle_count > 1:
            self.ax.text(
                0.01,
                0.01,
                f"Подциклов: {solution.cycle_count}",
                transform=self.ax.transAxes,
                fontsize=8,
                color="#b45309",
            )

    @staticmethod
    def _format_cost(value: float) -> str:
        if math.isinf(value):
            return "∞"
        if abs(value - round(value)) < 1e-9:
            return f"{int(round(value))}"
        return f"{value:.2f}"
