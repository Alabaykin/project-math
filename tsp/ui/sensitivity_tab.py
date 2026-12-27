"""Вкладка анализа устойчивости.

Пока это осознанный placeholder: сначала нужно получить полноценный тур,
а уже затем считать интервалы для рёбер. Архитектура уже готова к тому,
чтобы модуль анализа работал с любым солвером через registry.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..models import Instance, Solution


class SensitivityTab(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._instance: Instance | None = None
        self._solution: Solution | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)

        title = QLabel("Анализ устойчивости")
        title.setObjectName("TitleLabel")
        layout.addWidget(title)

        intro = QLabel(
            "Задача будущего модуля — показать, "
            "как изменения стоимостей рёбер влияют на оптимальный тур: "
            "интервалы для рёбер, параметрические сценарии и Монте-Карло."
        )
        intro.setWordWrap(True)
        intro.setObjectName("MutedLabel")
        layout.addWidget(intro)

        self.context_label = QLabel("Текущая задача: —")
        self.context_label.setWordWrap(True)
        layout.addWidget(self.context_label)

        planned = QGroupBox("Что планируется")
        planned_layout = QVBoxLayout(planned)
        for text in (
            "• Точные интервалы для рёбер оптимального тура: насколько можно изменить стоимость, пока тур не сменится.",
            "• Параметрический анализ: платные дороги, подорожание топлива на участке, закрытие дороги.",
            "• Монте-Карло: случайные возмущения матрицы и частота рёбер в оптимальных турах.",
            "• Структурные сценарии: удаление города, добавление города, изменение размерности.",
            "• Сравнение LP-чувствительности assignment-релаксации с точными интервалами TSP.",
        ):
            label = QLabel(text)
            label.setWordWrap(True)
            planned_layout.addWidget(label)
        layout.addWidget(planned)

        self.btn_placeholder = QPushButton("Рассчитать устойчивость")
        self.btn_placeholder.setEnabled(False)
        layout.addWidget(self.btn_placeholder, alignment=Qt.AlignmentFlag.AlignLeft)

        notice = QLabel(
            "Расчёт устойчивости пока недоступен."
        )
        notice.setWordWrap(True)
        notice.setObjectName("MutedLabel")
        layout.addWidget(notice)
        layout.addStretch(1)

    def set_instance(self, instance: Instance | None) -> None:
        self._instance = instance
        if instance is None:
            self.context_label.setText("Текущая задача: —")
            return
        self.context_label.setText(
            f"Текущая задача: {instance.name} · {instance.n} городов · "
            f"{'симметричная' if instance.is_symmetric() else 'асимметричная'}"
        )

    def set_solution(self, solution: Solution | None) -> None:
        self._solution = solution
        if solution is None:
            self.context_label.setText(self.context_label.text().split("\n")[0])
            return
        if solution.is_tour:
            text = f"Последнее решение: тур, стоимость {solution.cost:.3f}."
        elif solution.cycles:
            text = (
                f"Последнее решение: assignment из {solution.cycle_count} циклов "
                f"(не тур). Устойчивость тура пока не считается."
            )
        else:
            text = solution.message
        self.context_label.setText(self.context_label.text().split("\n")[0] + "\n" + text)
