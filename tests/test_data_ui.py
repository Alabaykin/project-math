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
