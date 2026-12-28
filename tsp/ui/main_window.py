"""Главное окно приложения."""

from __future__ import annotations

from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QLabel,
    QMainWindow,
    QMessageBox,
    QTabWidget,
)

from ..examples import example_five
from ..models import Instance, Solution
from .compare_tab import CompareTab
from .data_tab import DataTab
from .sensitivity_tab import SensitivityTab
from .solve_tab import SolveTab


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("TSP Lab — задача коммивояжёра")
        self.resize(1320, 860)
        self.setMinimumSize(1080, 700)

        self._last_solution: Solution | None = None
        self._build_tabs()
        self._build_menu()
        self._build_statusbar()
        self._connect_signals()
        self._load_initial_instance()

    # ------------------------------------------------------------------ UI
    def _build_tabs(self) -> None:
        self.tabs = QTabWidget()
        self.data_tab = DataTab()
        self.solve_tab = SolveTab()
        self.compare_tab = CompareTab()
        self.compare_tab.set_aco_extra_provider(self.solve_tab.aco_parameters)
        self.sensitivity_tab = SensitivityTab()
        self.tabs.addTab(self.data_tab, "Данные")
        self.tabs.addTab(self.solve_tab, "Решение")
        self.tabs.addTab(self.compare_tab, "Сравнение")
        self.tabs.addTab(self.sensitivity_tab, "Устойчивость")
        self.setCentralWidget(self.tabs)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("Файл")

        open_action = QAction("Открыть…", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.data_tab.load_dialog)
        file_menu.addAction(open_action)

        save_action = QAction("Сохранить…", self)
        save_action.setShortcut(QKeySequence.StandardKey.Save)
        save_action.triggered.connect(self.data_tab.save_dialog)
        file_menu.addAction(save_action)

        file_menu.addSeparator()

        export_json_action = QAction("Экспорт решения в JSON…", self)
        export_json_action.triggered.connect(lambda: self.solve_tab.export_solution("json"))
        file_menu.addAction(export_json_action)

        export_csv_action = QAction("Экспорт решения в CSV…", self)
        export_csv_action.triggered.connect(lambda: self.solve_tab.export_solution("csv"))
        file_menu.addAction(export_csv_action)

        file_menu.addSeparator()

        exit_action = QAction("Выход", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        data_menu = self.menuBar().addMenu("Данные")
        generate_action = QAction("Сгенерировать", self)
        generate_action.setShortcut("Ctrl+G")
        generate_action.triggered.connect(self.data_tab.generate)
        data_menu.addAction(generate_action)

        paste_action = QAction("Вставить матрицу…", self)
        paste_action.setShortcut("Ctrl+Shift+V")
        paste_action.triggered.connect(self.data_tab.paste_dialog)
        data_menu.addAction(paste_action)

        solve_menu = self.menuBar().addMenu("Решение")
        solve_action = QAction("Решить", self)
        solve_action.setShortcut("F5")
        solve_action.triggered.connect(self._solve_from_menu)
        solve_menu.addAction(solve_action)

        compare_action = QAction("Сравнить Литтла и ACO", self)
        compare_action.triggered.connect(self._compare_from_menu)
        solve_menu.addAction(compare_action)

        help_menu = self.menuBar().addMenu("Справка")
        about_action = QAction("О программе", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _build_statusbar(self) -> None:
        self.statusBar().showMessage("Готово")
        self.instance_status = QLabel("—")
        self.statusBar().addPermanentWidget(self.instance_status)

    def _connect_signals(self) -> None:
        self.data_tab.instanceChanged.connect(self._on_instance_changed)
        self.data_tab.statusMessage.connect(self._show_status)
        self.solve_tab.statusMessage.connect(self._show_status)
        self.solve_tab.solutionReady.connect(self._on_solution_ready)
        self.solve_tab.busyChanged.connect(self._on_solve_busy)
        self.compare_tab.statusMessage.connect(self._show_status)
        self.compare_tab.busyChanged.connect(self._on_compare_busy)
        self.compare_tab.littleReady.connect(self.sensitivity_tab.set_solution)
        self.sensitivity_tab.busyChanged.connect(self._on_sensitivity_busy)

    def _load_initial_instance(self) -> None:
        instance = example_five()
        instance.name = "Демо: пять городов"
        self.data_tab.set_instance(instance, emit=True)

    # --------------------------------------------------------------- signals
    def _on_instance_changed(self, instance: Instance | None) -> None:
        self._last_solution = None
        self.solve_tab.set_instance(instance)
        self.compare_tab.set_instance(instance)
        self.sensitivity_tab.set_instance(instance)
        if instance is None:
            self.instance_status.setText("Ошибка ввода")
            self.setWindowTitle("TSP Lab — проверьте данные")
            return
        symmetry = "симметричная" if instance.is_symmetric() else "асимметричная"
        self.instance_status.setText(
            f"{instance.n} городов · {symmetry} · {instance.name}"
        )
        self.setWindowTitle(f"TSP Lab — {instance.name}")

    def _on_solution_ready(self, solution: Solution) -> None:
        self._last_solution = solution
        self.sensitivity_tab.set_solution(solution)

    def _on_solve_busy(self, busy: bool) -> None:
        self.compare_tab.setEnabled(not busy)
        self.sensitivity_tab.setEnabled(not busy)
        self._on_busy_changed(busy)

    def _on_compare_busy(self, busy: bool) -> None:
        self.solve_tab.setEnabled(not busy)
        self.sensitivity_tab.setEnabled(not busy)
        self._on_busy_changed(busy)

    def _on_sensitivity_busy(self, busy: bool) -> None:
        self.solve_tab.setEnabled(not busy)
        self.compare_tab.setEnabled(not busy)
        self._on_busy_changed(busy)

    def _on_busy_changed(self, busy: bool) -> None:
        # На время длинного поиска блокируем редактирование данных.
        self.data_tab.setEnabled(not busy)
        self.menuBar().setEnabled(not busy)
        self.statusBar().showMessage(
            "Идёт расчёт…" if busy else "Готово", 0 if busy else 4000
        )

    def _show_status(self, message: str) -> None:
        self.statusBar().showMessage(message, 8000)

    # ---------------------------------------------------------------- actions
    def _solve_from_menu(self) -> None:
        if self.solve_tab.btn_solve.isEnabled():
            self.tabs.setCurrentWidget(self.solve_tab)
            self.solve_tab.solve()
        else:
            self.tabs.setCurrentWidget(self.data_tab)
            self._show_status("Проверьте матрицу и координаты городов.")

    def _compare_from_menu(self) -> None:
        self.tabs.setCurrentWidget(self.compare_tab)
        if self.compare_tab.btn_compare.isEnabled():
            self.compare_tab.run_comparison()
        else:
            self._show_status("Сравнение сейчас недоступно.")

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "О программе TSP Lab",
            "<h3>TSP Lab</h3>"
            "<p>Учебное приложение для задачи коммивояжёра.</p>"
            "<p>Венгерский метод решает задачу о назначениях. Результат может "
            "содержать несколько отдельных циклов.</p>"
            "<p>Алгоритм Литтла ищет единый оптимальный тур методом ветвей и границ. "
            "Пример «Литтл · четыре города» показывает редукцию и ветвление в журнале.</p>"
            "<p>Муравьиный алгоритм (ACO) — эвристика: ищет тур по феромонам и "
            "близости городов, оптимальность не гарантируется.</p>",
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.solve_tab.is_busy or self.compare_tab.is_busy or self.sensitivity_tab.is_busy:
            QMessageBox.information(
                self,
                "Идёт поиск",
                "Дождитесь завершения поиска или нажмите «Стоп».",
            )
            event.ignore()
            return
        event.accept()
