"""Проверка вкладки сравнения Литтла и ACO без видимого окна."""

import os
import threading
import time
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from tsp.examples import example_little
from tsp.models import Instance, SolutionStatus, SolverOptions
from tsp.solvers import get_solver
from tsp.ui.compare_tab import CompareTab, ComparisonWorker
from tsp.ui.main_window import MainWindow


class CompareUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        self.tab = self.window.compare_tab

    def test_tab_integrates_with_instance(self):
        titles = [
            self.window.tabs.tabText(i)
            for i in range(self.window.tabs.count())
        ]
        self.assertIn("Сравнение", titles)
        keys = [
            self.window.solve_tab.solver_combo.itemData(i)
            for i in range(self.window.solve_tab.solver_combo.count())
        ]
        self.assertEqual(keys, ["hungarian", "little", "ant"])
        self.assertIn("5 городов", self.tab.instance_label.text())
        self.assertTrue(self.tab.btn_compare.isEnabled())
        self.assertFalse(self.tab.btn_stop.isEnabled())

        empty = CompareTab()
        empty.set_instance(None)
        self.assertFalse(empty.btn_compare.isEnabled())

    def test_worker_returns_both_solutions(self):
        instance = example_little()
        worker = ComparisonWorker(
            instance,
            time_limit=2.0,
            aco_seed=1,
            aco_extra={"num_ants": 2, "num_iterations": 5, "stagnation_limit": 0},
            cancel_event=threading.Event(),
        )
        results = {}
        worker.finished.connect(results.update)
        worker.run()

        self.assertEqual(set(results), {"little", "ant"})
        self.assertEqual(results["little"].status, SolutionStatus.OPTIMAL_TOUR)
        self.assertEqual(results["ant"].status, SolutionStatus.HEURISTIC_TOUR)
        self.assertTrue(results["little"].is_tour)
        self.assertTrue(results["ant"].is_tour)
        self.assertAlmostEqual(results["little"].cost, 11.0)

    def test_display_compares_aco_against_proven_optimum(self):
        instance = example_little()
        little = get_solver("little").solve(instance)
        ant = get_solver("ant").solve(instance, SolverOptions(seed=1))
        self.tab._on_finished({"little": little, "ant": ant})

        self.assertEqual(self.tab.result_table.rowCount(), 2)
        headers = [
            self.tab.result_table.horizontalHeaderItem(i).text()
            for i in range(self.tab.result_table.columnCount())
        ]
        self.assertIn("Gap к оптимуму", headers)

        little_row = [
            self.tab.result_table.item(0, c).text()
            for c in range(self.tab.result_table.columnCount())
        ]
        ant_row = [
            self.tab.result_table.item(1, c).text()
            for c in range(self.tab.result_table.columnCount())
        ]
        self.assertEqual(little_row[0], "Литтл")
        self.assertEqual(little_row[1], "Оптимальный тур")
        self.assertEqual(little_row[4], "0.00 %")
        self.assertEqual(ant_row[0], "ACO")
        self.assertEqual(ant_row[1], "Эвристический тур (не доказан оптимум)")
        self.assertTrue(ant_row[4].endswith("%"))
        self.assertIn("Оптимум (Литтл)", self.tab.summary_banner.text())
        self.assertIn("отклонение", self.tab.summary_banner.text())

    def test_timeout_is_not_reported_as_optimum(self):
        instance = example_little()
        little = get_solver("little").solve(
            instance, SolverOptions(time_limit=1e-12)
        )
        ant = get_solver("ant").solve(instance, SolverOptions(seed=1))
        self.assertEqual(little.status, SolutionStatus.TIMEOUT)
        self.tab._on_finished({"little": little, "ant": ant})

        summary = self.tab.summary_banner.text()
        self.assertNotIn("Оптимум (Литтл)", summary)
        self.assertIn("Литтл не дал тура", summary)
        ant_gap = self.tab.result_table.item(1, 4).text()
        self.assertEqual(ant_gap, "—")

    def test_end_to_end_comparison_in_thread(self):
        self.window.data_tab.btn_example.menu().actions()[1].trigger()
        self.tab.time_limit_spin.setValue(2.0)
        self.tab.seed_spin.setValue(1)
        self.tab.run_comparison()
        deadline = time.time() + 10.0
        while self.tab.is_busy and time.time() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()

        self.assertFalse(self.tab.is_busy)
        self.assertEqual(self.tab.result_table.rowCount(), 2)
        self.assertIn("Оптимум (Литтл)", self.tab.summary_banner.text())
        self.assertEqual(self.tab.result_table.item(0, 1).text(), "Оптимальный тур")


if __name__ == "__main__":
    unittest.main()
