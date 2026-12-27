"""Вкладка данных: загрузка, генерация и ручное редактирование."""

from __future__ import annotations

from pathlib import Path
from secrets import randbelow

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..examples import example_list
from ..generate import distance_matrix, generate_instance, kind_labels
from ..io import (
    load_instance,
    matrix_to_text,
    parse_matrix_text,
    save_instance,
)
from ..models import City, Instance, InstanceError
from .widgets import CityTableWidget, MatrixTableWidget, TourCanvas


class DataTab(QWidget):
    instanceChanged = Signal(object)
    statusMessage = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._instance: Instance | None = None
        self._loading = False
        self._valid = False
        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        toolbar = QHBoxLayout()
        self.btn_load = QPushButton("Загрузить…")
        self.btn_save = QPushButton("Сохранить…")
        self.btn_paste = QPushButton("Вставить матрицу")
        self.btn_example = QToolButton()
        self.btn_example.setText("Примеры")
        self.btn_example.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.btn_example)
        for label, factory in example_list():
            action = menu.addAction(label)
            action.triggered.connect(lambda checked=False, f=factory: self._load_example(f))
        self.btn_example.setMenu(menu)

        toolbar.addWidget(self.btn_load)
        toolbar.addWidget(self.btn_save)
        toolbar.addWidget(self.btn_example)
        toolbar.addWidget(self.btn_paste)
        toolbar.addStretch(1)
        layout.addLayout(toolbar)

        splitter = QSplitter()
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 12, 0)
        controls_layout.setSpacing(10)

        generation = QGroupBox("Случайная генерация")
        generation_form = QFormLayout(generation)
        generation_form.setSpacing(8)

        self.n_spin = QSpinBox()
        self.n_spin.setRange(1, 200)
        self.n_spin.setValue(8)
        self.n_spin.setToolTip("Число городов. Для больших n интерфейс может работать медленнее.")
        generation_form.addRow("Городов:", self.n_spin)

        self.kind_combo = QComboBox()
        for key, label in kind_labels():
            self.kind_combo.addItem(label, key)
        generation_form.addRow("Тип:", self.kind_combo)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(-1, 2_147_483_647)
        self.seed_spin.setSpecialValueText("Авто")
        self.seed_spin.setValue(-1)
        seed_row = QHBoxLayout()
        seed_row.addWidget(self.seed_spin, 1)
        self.btn_auto_seed = QPushButton("Авто")
        self.btn_auto_seed.setToolTip("Выбирать случайный Seed при каждой генерации")
        self.btn_auto_seed.clicked.connect(lambda: self.seed_spin.setValue(-1))
        seed_row.addWidget(self.btn_auto_seed)
        generation_form.addRow("Seed:", seed_row)
        seed_hint = QLabel("В режиме «Авто» каждый раз создаётся новая задача. Введите Seed из сводки для повтора.")
        seed_hint.setWordWrap(True)
        seed_hint.setObjectName("MutedLabel")
        generation_form.addRow(seed_hint)

        self.btn_generate = QPushButton("Сгенерировать")
        self.btn_generate.setProperty("role", "primary")
        generation_form.addRow(self.btn_generate)

        controls_layout.addWidget(generation)

        actions = QGroupBox("Текущая матрица")
        actions_layout = QVBoxLayout(actions)
        actions_layout.setSpacing(8)
        self.btn_resize = QPushButton("Изменить размер")
        self.btn_resize.setToolTip("Изменить размер текущей матрицы, сохранив её левый верхний блок.")
        actions_layout.addWidget(self.btn_resize)

        self.btn_recalc = QPushButton("Пересчитать по X/Y (евклидовы)")
        self.btn_recalc.setToolTip("Заменить матрицу евклидовыми расстояниями по X/Y.")
        actions_layout.addWidget(self.btn_recalc)
        self.btn_clear = QPushButton("Очистить")
        actions_layout.addWidget(self.btn_clear)
        controls_layout.addWidget(actions)

        self.info_label = QLabel()
        self.info_label.setWordWrap(True)
        self.info_label.setObjectName("MutedLabel")
        controls_layout.addWidget(self.info_label)
        controls_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(controls)
        splitter.addWidget(scroll)

        self.tabs = QTabWidget()
        self.summary = QLabel()
        self.summary.setObjectName("SelectionSummary")
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary.setWordWrap(True)
        layout.insertWidget(1, self.summary)
        self.matrix_table = MatrixTableWidget()
        self.city_table = CityTableWidget()
        self.preview_canvas = TourCanvas()
        self.tabs.addTab(self.matrix_table, "Матрица")
        self.tabs.addTab(self.city_table, "Города")
        self.tabs.addTab(self.preview_canvas, "Карта")
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([340, 900])

        self.btn_load.clicked.connect(self.load_dialog)
        self.btn_save.clicked.connect(self.save_dialog)
        self.btn_paste.clicked.connect(self.paste_dialog)
        self.btn_generate.clicked.connect(self.generate)
        self.n_spin.valueChanged.connect(self._update_size_actions)
        self.btn_resize.clicked.connect(self.apply_size)
        self.btn_recalc.clicked.connect(self.recalculate_from_coordinates)
        self.btn_clear.clicked.connect(self.clear)
        self.matrix_table.matrixEdited.connect(self._on_edited)
        self.city_table.citiesEdited.connect(self._on_edited)
        self.btn_save.setEnabled(False)
        self.btn_clear.setEnabled(False)
        self.btn_recalc.setEnabled(False)
        self.btn_resize.setEnabled(False)

    # ------------------------------------------------------------- lifecycle
    def set_instance(self, instance: Instance, *, emit: bool = False) -> None:
        self._loading = True
        try:
            self.matrix_table.set_instance(instance)
            self.city_table.set_instance(instance)
            self.preview_canvas.plot(instance, None)
            self._instance = instance
            self.n_spin.setValue(instance.n)
            self._update_info()
            self._valid = True
            self.btn_save.setEnabled(True)
            self.btn_clear.setEnabled(True)
            self._update_size_actions()
            self.matrix_table.scrollToTop()
            self.matrix_table.horizontalScrollBar().setValue(0)
            self.matrix_table.clearSelection()
        finally:
            self._loading = False
        if emit:
            self.instanceChanged.emit(instance)

    def current_instance(self) -> Instance | None:
        if self._instance is None:
            return None
        try:
            matrix = self.matrix_table.matrix()
            cities = self.city_table.cities()
            if len(cities) != matrix.shape[0]:
                raise InstanceError("Количество городов не совпадает с размером матрицы.")
            return Instance(
                matrix=matrix,
                name=self._instance.name,
                cities=cities,
                metadata=dict(self._instance.metadata),
            )
        except (InstanceError, ValueError) as exc:
            self.statusMessage.emit(f"Ошибка данных: {exc}")
            return None

    # --------------------------------------------------------------- actions
    def _update_size_actions(self) -> None:
        target = self.n_spin.value()
        current = self._instance.n if self._instance else target
        self.btn_generate.setText(f"Сгенерировать {target} × {target}")
        self.btn_resize.setEnabled(current != target and self._valid)
        self.btn_resize.setText(
            f"Изменить размер с {current} до {target}" if current != target
            else "Изменить размер"
        )

    def generate(self) -> None:
        seed = self.seed_spin.value()
        if seed == -1:
            seed = randbelow(self.seed_spin.maximum() + 1)
        try:
            instance = generate_instance(
                self.n_spin.value(),
                kind=str(self.kind_combo.currentData()),
                seed=seed,
            )
            instance.metadata["seed"] = seed
        except (InstanceError, ValueError) as exc:
            QMessageBox.critical(self, "Ошибка генерации", str(exc))
            return
        repeated = (
            self._valid and self._instance is not None
            and self._instance.metadata.get("seed") == seed
            and self._instance.name == instance.name
            and np.array_equal(instance.matrix, self._instance.matrix)
            and instance.cities == self._instance.cities
        )
        if repeated:
            self.statusMessage.emit("Получены те же данные. Выберите Seed «Авто» или укажите другое число.")
            return
        self.set_instance(instance, emit=True)
        self.statusMessage.emit(
            f"Матрица {instance.n} × {instance.n} заполнена. Seed: {seed}."
        )

    def apply_size(self) -> None:
        target = self.n_spin.value()
        current = self._instance.n if self._instance is not None else 0
        if target == current:
            self.statusMessage.emit("Размер матрицы не изменился.")
            return
        if current and target < current:
            answer = QMessageBox.question(
                self,
                "Уменьшить размер",
                f"Уменьшить матрицу с {current} до {target} городов? "
                "Данные о последних городах будут потеряны.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        original = self._instance
        if original is None:
            return
        matrix = np.full((target, target), np.inf, dtype=float)
        keep = min(current, target)
        matrix[:keep, :keep] = original.matrix[:keep, :keep]
        cities = list(original.cities[:target])
        np.fill_diagonal(matrix, np.inf)
        while len(cities) < target:
            cities.append(City(name=f"C{len(cities) + 1}"))
        instance = Instance(
            matrix=matrix,
            name="Матрица после изменения размера",
            cities=cities,
        )
        self.set_instance(instance, emit=True)
        note = " Новые дороги нужно заполнить вручную." if target > current else ""
        self.statusMessage.emit(f"Размер матрицы: {target}×{target}.{note}")

    def load_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Загрузить задачу",
            "",
            "Все поддерживаемые (*.json *.csv *.tsv *.txt);;"
            "JSON (*.json);;CSV (*.csv *.tsv *.txt);;Все файлы (*)",
        )
        if not path:
            return
        try:
            instance = load_instance(path)
        except Exception as exc:  # noqa: BLE001 - показываем пользователю
            QMessageBox.critical(self, "Ошибка загрузки", str(exc))
            return
        self.set_instance(instance, emit=True)
        self.statusMessage.emit(f"Загружено: {Path(path).name}.")

    def save_dialog(self) -> None:
        instance = self.current_instance()
        if instance is None:
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Сохранить задачу",
            f"{instance.name}.json",
            "JSON (*.json);;CSV-матрица (*.csv)",
        )
        if not path:
            return
        if "CSV" in selected_filter and not path.lower().endswith((".csv", ".tsv")):
            path += ".csv"
        elif "JSON" in selected_filter and not path.lower().endswith(".json"):
            path += ".json"
        try:
            save_instance(instance, path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))
            return
        self.statusMessage.emit(f"Сохранено: {Path(path).name}.")

    def paste_dialog(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Вставить матрицу")
        dialog.resize(720, 480)
        layout = QVBoxLayout(dialog)
        layout.addWidget(
            QLabel(
                "Вставьте матрицу из Excel/CSV. Можно использовать табуляцию, "
                "точку с запятой или запятую. Пустая ячейка и ∞ — запрещённое ребро. "
                "Первая строка/столбец могут содержать названия городов."
            )
        )
        editor = QPlainTextEdit()
        editor.setPlaceholderText("Например:\n0\t10\t15\n10\t0\t20\n15\t20\t0")
        if self._instance is not None:
            editor.setPlainText(matrix_to_text(self._instance.matrix))
        layout.addWidget(editor, 1)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            matrix, labels = parse_matrix_text(editor.toPlainText())
            n = matrix.shape[0]
            if labels is not None and len(labels) == n:
                cities = [City(name=label) for label in labels]
            else:
                cities = [City(name=f"C{i + 1}") for i in range(n)]
            instance = Instance(matrix=matrix, name="Вставленная матрица", cities=cities)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка разбора", str(exc))
            return
        self.set_instance(instance, emit=True)
        self.statusMessage.emit(f"Вставлена матрица {n}×{n}.")

    def recalculate_from_coordinates(self) -> None:
        if self._instance is None:
            return
        try:
            cities = self.city_table.cities()
        except ValueError as exc:
            QMessageBox.critical(self, "Ошибка координат", str(exc))
            return
        if not cities or any(city.x is None or city.y is None for city in cities):
            QMessageBox.warning(
                self,
                "Нет координат",
                "Чтобы пересчитать матрицу, задайте X и Y для всех городов.",
            )
            return
        answer = QMessageBox.question(
            self,
            "Пересчитать матрицу",
            "Заменить текущие стоимости евклидовыми расстояниями по координатам?",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        matrix = distance_matrix(cities, metric="euclidean")
        instance = Instance(
            matrix=matrix,
            name=self._instance.name,
            cities=cities,
        )
        self.set_instance(instance, emit=True)
        self.statusMessage.emit("Матрица пересчитана по координатам (евклидова метрика).")

    def clear(self) -> None:
        n = self.matrix_table.rowCount()
        matrix = np.full((n, n), np.inf, dtype=float)
        cities = [City(name=f"C{i + 1}") for i in range(n)]
        instance = Instance(matrix=matrix, name="Новая задача", cities=cities)
        self.set_instance(instance, emit=True)
        self.statusMessage.emit("Матрица очищена. Заполните стоимости или сгенерируйте новую задачу.")

    def _load_example(self, factory) -> None:
        try:
            instance = factory()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Ошибка примера", str(exc))
            return
        self.set_instance(instance, emit=True)
        self.statusMessage.emit(f"Загружен пример: {instance.name}.")

    # --------------------------------------------------------------- details
    def _on_edited(self) -> None:
        if self._loading:
            return
        instance = self.current_instance()
        if instance is None:
            self.summary.setText("Проверьте значения в матрице и координаты городов. Решение временно недоступно.")
            self.info_label.setText("Исправьте данные, чтобы продолжить.")
            self.preview_canvas.plot(None, None)
            self._valid = False
            self.btn_save.setEnabled(False)
            self.btn_resize.setEnabled(False)
            self.btn_recalc.setEnabled(False)
            self.instanceChanged.emit(None)
            return
        instance.metadata.pop("seed", None)
        instance.metadata["symmetric"] = instance.is_symmetric()
        self._instance = instance
        self.matrix_table.set_labels(instance.labels)
        self._valid = True
        self.btn_save.setEnabled(True)
        self._update_info()
        self._update_size_actions()
        self.preview_canvas.plot(instance, None)
        self.instanceChanged.emit(instance)
        self.statusMessage.emit("Данные обновлены.")

    def _update_info(self) -> None:
        instance = self._instance
        if instance is None:
            self.info_label.setText("Данные не загружены.")
            return
        symmetry = "симметричная" if instance.is_symmetric() else "асимметричная"
        coords = "координаты есть" if instance.has_coordinates else "координат нет"
        total = instance.n * (instance.n - 1)
        finite = instance.finite_edge_count
        seed = instance.metadata.get("seed")
        suffix = f"    ·    Seed {seed}" if seed is not None else ""
        self.summary.setText(f"{instance.name}    ·    {instance.n} × {instance.n}{suffix}")
        self.btn_recalc.setEnabled(instance.has_coordinates)
        text = f"{symmetry} · {coords}<br>допустимых рёбер: {finite} из {total}"
        if instance.warnings:
            warnings = "<br>".join(instance.warnings[:2])
            if len(instance.warnings) > 2:
                warnings += f"<br>Ещё предупреждений: {len(instance.warnings) - 2}"
            text += f"<br><span style='color:#b45309'>{warnings}</span>"
        self.info_label.setText(text)
