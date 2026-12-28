"""Проверка вкладки устойчивости через Qt и фоновый поток."""

import csv
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QFileDialog

from tsp.examples import example_little, example_sensitivity
from tsp.generate import generate_instance
from tsp.solvers import get_solver
from tsp.ui.main_window import MainWindow


class SensitivityUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        self.tab = self.window.sensitivity_tab
        self.window.tabs.setCurrentWidget(self.tab)
        self.window.data_tab.set_instance(example_sensitivity(), emit=True)
        self.addCleanup(self.close_window)

    def close_window(self):
        self.tab.stop()
        self.wait()
        self.window.close()

    def wait(self):
        end = time.monotonic() + 6
        while self.tab.is_busy and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.005)
        self.app.processEvents()
        self.assertFalse(self.tab.is_busy)

    def test_analysis_and_export(self):
        t = self.tab
        self.assertTrue(t.btn_run.isEnabled())
        self.assertFalse(t.btn_export.isEnabled())
        t.btn_run.click()
        self.assertFalse(self.window.data_tab.isEnabled())
        self.assertFalse(self.window.solve_tab.isEnabled())
        self.assertFalse(self.window.compare_tab.isEnabled())
        self.wait()
        self.assertTrue(self.window.data_tab.isEnabled())
        self.assertEqual(t.table.rowCount(), 5, t.summary.text())
        self.assertEqual(t.table.item(0, 3).text(), "[0; 11]")
        self.assertEqual(t.table.item(0, 5).text(), "27")
        self.assertIn("19", t.outcome.text())
        t.btn_threshold.click()
        self.assertIn("27", t.outcome.text())
        self.assertIn(" / ", t.route_label.text())
        t.price.setText("11,5")
        self.assertIn("A → C", t.route_label.text())
        t.closed.click()
        self.assertFalse(t.price.isEnabled())
        self.assertIn("27", t.outcome.text())
        t.table.selectRow(1)
        self.assertTrue(t.price.isEnabled())
        self.assertFalse(t.closed.isChecked())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.csv"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "CSV")):
                t.btn_export.click()
            with path.open(encoding="utf-8-sig", newline="") as stream:
                contents = list(csv.reader(stream, delimiter=";"))
            self.assertEqual(len(contents), 6)
            self.assertIn("A → B", contents[1])
            self.assertTrue(any("A → C" in cell for cell in contents[1]))
        t.scope.setCurrentIndex(1)
        self.assertFalse(t.btn_export.isEnabled())
        t.btn_run.click()
        self.wait()
        self.assertEqual(t.table.rowCount(), 20)
        t.table.selectRow(5)
        t.price.setText("0")
        self.assertIn("18", t.outcome.text())
        self.assertEqual(self.window.solve_tab._instance.matrix[0, 2], 9)
        self.window.data_tab.set_instance(example_little(), emit=True)
        self.assertEqual(t.table.rowCount(), 0)
        self.assertFalse(t.btn_export.isEnabled())
        self.assertTrue(t.both.isChecked())

    def test_only_reuse_proven_little_result(self):
        task = example_little()
        self.window.data_tab.set_instance(task, emit=True)
        tab = self.tab
        self.window.solve_tab.solutionReady.emit(get_solver("ant").solve(task))
        self.assertIsNone(tab._optimum)
        optimum = get_solver("little").solve(task)
        self.window.compare_tab.littleReady.emit(optimum)
        self.assertIs(tab._optimum, optimum)
        tab.btn_run.click()
        self.wait()
        self.assertEqual(tab.table.rowCount(), 4)
        self.assertEqual(tab.table.item(0, 5).text(), "22")
        tab.both.click()
        tab.btn_run.click()
        self.wait()
        self.assertEqual(tab.table.item(0, 5).text(), "11")
        self.window.data_tab.matrix_table.item(0, 1).setText("-1")
        self.assertIsNone(tab._optimum)
        self.assertFalse(tab.btn_run.isEnabled())

    def test_stop_large_task(self):
        self.window.data_tab.set_instance(generate_instance(90, seed=38), emit=True)
        self.tab.btn_run.click()
        self.tab.btn_stop.click()
        self.wait()
        self.assertTrue(self.tab.btn_run.isEnabled())
        self.assertFalse(self.tab.btn_stop.isEnabled())
        self.assertTrue(self.window.compare_tab.isEnabled())
        self.assertEqual(self.tab.table.rowCount(), 0)

    def test_partial_report_keeps_only_proven_rows(self):
        from tsp.sensitivity import analyze

        def interrupted(instance, optimum, **kwargs):
            options = kwargs["options"]
            def on_progress(message):
                if "3 из 5" in message:
                    options.cancel_event.set()

            options.progress_callback = on_progress
            return analyze(instance, optimum, **kwargs)

        with patch("tsp.ui.sensitivity_tab.analyze", side_effect=interrupted):
            self.tab.btn_run.click()
            self.wait()
        self.assertIn("2 из 5", self.tab.summary.text())
        self.assertEqual(self.tab.table.rowCount(), 2)
        self.assertTrue(self.tab.btn_export.isEnabled())

