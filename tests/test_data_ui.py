"""Проверка действий на вкладке данных через Qt без видимого окна."""

import os
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from tsp.generate import generate_instance
from tsp.ui.main_window import MainWindow


class DataUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        self.tab = self.window.data_tab

    def test_generate_after_example(self):
        tab = self.tab
        tab.btn_example.menu().actions()[1].trigger()
        self.assertEqual(tab.matrix_table.rowCount(), 4)
        tab.kind_combo.setCurrentIndex(tab.kind_combo.findData("manhattan"))
        tab.seed_spin.setValue(38)
        for n in (19, 16, 17):
            with self.subTest(n=n):
                tab.n_spin.setValue(n)
                tab.btn_generate.click()
                expected = generate_instance(n, "manhattan", 38)
                self.assertEqual(tab.city_table.rowCount(), n)
                self.assertEqual(tab.matrix_table.columnCount(), n)
                np.testing.assert_allclose(tab.matrix_table.matrix(), expected.matrix, rtol=1e-5)
                np.testing.assert_array_equal(self.window.solve_tab._instance.matrix, expected.matrix)
                self.assertIn(f"{n} × {n}", tab.summary.text())
                self.assertIn("Seed 38", tab.summary.text())
                self.assertIn(f"{n} городов", self.window.instance_status.text())

    def test_seed_and_repeat(self):
        tab = self.tab
        tab.btn_generate.click()
        original = tab.current_instance()
        tab.seed_spin.setValue(original.metadata["seed"])
        tab.btn_generate.click()
        self.assertIn("те же данные", self.window.statusBar().currentMessage())
        tab.btn_auto_seed.click()
        self.assertEqual(tab.seed_spin.value(), -1)

    def test_solver_combo_contains_aco(self):
        tab = self.window.solve_tab
        keys = [tab.solver_combo.itemData(i) for i in range(tab.solver_combo.count())]
        self.assertEqual(keys, ["hungarian", "little", "ant"])
        tab.solver_combo.setCurrentIndex(keys.index("ant"))
        self.assertTrue(tab.time_limit_spin.isEnabled())
        self.assertTrue(tab.btn_solve.isEnabled())
        self.assertFalse(tab.max_nodes_spin.isEnabled())
        self.assertFalse(tab.gap_spin.isEnabled())

    def test_aco_parameters_visible_and_collected(self):
        tab = self.window.solve_tab
        keys = [tab.solver_combo.itemData(i) for i in range(tab.solver_combo.count())]
        tab.solver_combo.setCurrentIndex(keys.index("ant"))
        self.assertFalse(tab.aco_group.isHidden())
        self.assertTrue(tab.aco_ants_spin.isEnabled())
        self.assertEqual(tab.aco_ants_spin.value(), 10)
        self.assertEqual(tab.aco_iterations_spin.value(), 100)
        self.assertAlmostEqual(tab.aco_alpha_spin.value(), 1.5)
        self.assertAlmostEqual(tab.aco_beta_spin.value(), 3.0)
        self.assertAlmostEqual(tab.aco_rho_spin.value(), 0.15)
        self.assertAlmostEqual(tab.aco_q_spin.value(), 100.0)
        self.assertAlmostEqual(tab.aco_initial_spin.value(), 1.0)
        self.assertEqual(tab.aco_stagnation_spin.value(), 20)

        tab.aco_ants_spin.setValue(7)
        tab.aco_iterations_spin.setValue(25)
        tab.aco_alpha_spin.setValue(1.2)
        tab.aco_beta_spin.setValue(2.5)
        tab.aco_rho_spin.setValue(0.2)
        tab.aco_q_spin.setValue(50.0)
        tab.aco_initial_spin.setValue(0.5)
        tab.aco_stagnation_spin.setValue(10)
        extra = tab._collect_solver_extra(tab._current_solver_info())
        self.assertEqual(
            extra,
            {
                "num_ants": 7,
                "num_iterations": 25,
                "alpha": 1.2,
                "beta": 2.5,
                "rho": 0.2,
                "q": 50.0,
                "initial_level": 0.5,
                "stagnation_limit": 10,
            },
        )

        tab.solver_combo.setCurrentIndex(keys.index("hungarian"))
        self.assertTrue(tab.aco_group.isHidden())
        self.assertEqual(tab._collect_solver_extra(tab._current_solver_info()), {})

    def test_invalid_edit_and_resize(self):
        tab = self.tab
        cell = tab.matrix_table.item(0, 1)
        cell.setText("-1")
        self.assertFalse(self.window.solve_tab.btn_solve.isEnabled())
        self.assertIsNone(self.window.solve_tab._instance)
        cell.setText("12")
        self.assertTrue(self.window.solve_tab.btn_solve.isEnabled())
        tab.n_spin.setValue(19)
        tab.btn_resize.click()
        self.assertEqual(tab.matrix_table.item(0, 1).text(), "12")
        self.assertTrue(np.isinf(tab.matrix_table.matrix()[18]).all())
        self.assertEqual(self.window.solve_tab._instance.n, 19)

    def test_little_default_and_aco_switch(self):
        tab = self.window.solve_tab
        self.assertEqual(tab.solver_combo.currentData(), "little")
        self.assertTrue(tab.aco_group.isHidden())
        self.assertTrue(tab.max_nodes_spin.isEnabled())
        self.assertTrue(tab.gap_spin.isEnabled())
        tab.solver_combo.setCurrentIndex(tab.solver_combo.findData("ant"))
        tab.aco_ants_spin.setValue(7)
        self.assertFalse(tab.aco_group.isHidden())
        tab.solver_combo.setCurrentIndex(tab.solver_combo.findData("little"))
        self.assertTrue(tab.aco_group.isHidden())
        self.assertEqual(tab._collect_solver_extra(tab._current_solver_info()), {})
        tab.solver_combo.setCurrentIndex(tab.solver_combo.findData("ant"))
        self.assertEqual(tab.aco_ants_spin.value(), 7)
