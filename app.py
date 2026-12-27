#!/usr/bin/env python3
"""Точка входа TSP Lab."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from tsp.ui import MainWindow
from tsp.ui.theme import apply_theme


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("TSP Lab")
    app.setOrganizationName("TSP Lab")
    apply_theme(app)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
