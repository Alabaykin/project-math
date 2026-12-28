"""Единая визуальная тема приложения."""

from __future__ import annotations

from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import QApplication


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")

    families = set(QFontDatabase.families())
    for family in ("Noto Sans", "Inter", "Segoe UI", "DejaVu Sans", "Arial"):
        if family in families:
            app.setFont(QFont(family, 10))
            break

    app.setStyleSheet(
        """
        QMainWindow, QWidget {
            background-color: #f5f7fb;
            color: #0f172a;
        }
        QMenuBar {
            background-color: #ffffff;
            border-bottom: 1px solid #e2e8f0;
            padding: 2px 6px;
        }
        QMenuBar::item {
            padding: 6px 10px;
            border-radius: 5px;
        }
        QMenuBar::item:selected {
            background-color: #eef2ff;
            color: #1d4ed8;
        }
        QMenu {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            padding: 5px;
        }
        QMenu::item {
            padding: 7px 26px 7px 12px;
            border-radius: 5px;
        }
        QMenu::item:selected {
            background-color: #eef2ff;
            color: #1d4ed8;
        }
        QGroupBox {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            margin-top: 12px;
            padding: 14px 12px 12px 12px;
            font-weight: 600;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 12px;
            padding: 0 6px;
            color: #334155;
            background-color: #ffffff;
        }
        QPushButton {
            background-color: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 7px;
            padding: 7px 14px;
            color: #0f172a;
            font-weight: 500;
        }
        QPushButton:hover {
            background-color: #f8fafc;
            border-color: #94a3b8;
        }
        QPushButton:pressed {
            background-color: #e2e8f0;
        }
        QPushButton:disabled {
            background-color: #f1f5f9;
            color: #94a3b8;
            border-color: #e2e8f0;
        }
        QPushButton[role="primary"] {
            background-color: #2563eb;
            border: 1px solid #2563eb;
            color: #ffffff;
        }
        QPushButton[role="primary"]:hover {
            background-color: #1d4ed8;
            border-color: #1d4ed8;
        }
        QPushButton[role="primary"]:pressed {
            background-color: #1e40af;
        }
        QPushButton[role="primary"]:disabled {
            background-color: #93c5fd;
            border-color: #93c5fd;
            color: #eff6ff;
        }
        QPushButton[role="danger"] {
            background-color: #dc2626;
            border-color: #dc2626;
            color: #ffffff;
        }
        QPushButton[role="danger"]:hover {
            background-color: #b91c1c;
        }
        QPushButton[role="danger"]:disabled {
            background-color: #f1f5f9;
            border-color: #e2e8f0;
            color: #94a3b8;
        }
        QToolButton {
            background-color: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 7px;
            padding: 6px 12px;
            font-weight: 500;
        }
        QToolButton:hover {
            background-color: #f8fafc;
        }
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
            background-color: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            padding: 5px 7px;
            min-height: 20px;
        }
        QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
            border: 1px solid #2563eb;
        }
        QComboBox QAbstractItemView {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            selection-background-color: #eef2ff;
            selection-color: #1d4ed8;
        }
        QPlainTextEdit {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 6px;
            font-family: "DejaVu Sans Mono", "Consolas", monospace;
        }
        QTabWidget::pane {
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            background-color: #ffffff;
            top: -1px;
        }
        QTabBar::tab {
            background-color: transparent;
            color: #64748b;
            padding: 8px 16px;
            margin-right: 2px;
            border-radius: 7px;
            font-weight: 500;
        }
        QTabBar::tab:hover {
            background-color: #f1f5f9;
        }
        QTabBar::tab:selected {
            background-color: #e0e7ff;
            color: #1d4ed8;
            font-weight: 600;
        }
        QTableWidget, QTableView {
            background-color: #ffffff;
            alternate-background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            gridline-color: #eef2f7;
            selection-background-color: #dbeafe;
            selection-color: #0f172a;
        }
        QHeaderView::section {
            background-color: #f1f5f9;
            color: #334155;
            padding: 6px;
            border: none;
            border-right: 1px solid #e2e8f0;
            border-bottom: 1px solid #e2e8f0;
            font-weight: 600;
        }
        QScrollArea {
            border: none;
            background-color: transparent;
        }
        QSplitter::handle {
            background-color: #e2e8f0;
        }
        QStatusBar {
            background-color: #ffffff;
            border-top: 1px solid #e2e8f0;
            color: #475569;
        }
        QProgressBar {
            border: none;
            border-radius: 4px;
            background-color: #e2e8f0;
            height: 8px;
            text-align: center;
        }
        QProgressBar::chunk {
            background-color: #2563eb;
            border-radius: 4px;
        }
        QLabel#TitleLabel {
            font-size: 18px;
            font-weight: 700;
            color: #0f172a;
        }
        QGroupBox QLabel {
            background-color: transparent;
        }
        QLabel#MutedLabel {
            color: #475569;
        }
        QLabel#SelectionSummary {
            background-color: #eff6ff;
            border: 1px solid #bfdbfe;
            color: #1e40af;
            border-radius: 7px;
            padding: 8px 12px;
            font-weight: 600;
        }
        QLabel#Banner {
            border-radius: 8px;
            padding: 10px 12px;
        }
        """
    )
