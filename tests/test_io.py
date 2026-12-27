from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tsp.examples import example_five
from tsp.models import City, Instance
from tsp.io import (
    load_instance,
    parse_matrix_text,
    save_instance,
    save_solution,
    solution_to_dict,
)
from tsp.solvers import get_solver


class IoTests(unittest.TestCase):
    def test_parse_matrix_with_header_and_labels(self) -> None:
        text = "A\tB\tC\nA\t0\t1\t2\nB\t1\t0\t3\nC\t2\t3\t0"
        matrix, labels = parse_matrix_text(text)
        self.assertEqual(matrix.shape, (3, 3))
        self.assertEqual(labels, ["A", "B", "C"])
        self.assertEqual(matrix[0, 1], 1.0)
        self.assertTrue(matrix[0, 0] == float("inf"))

    def test_parse_matrix_without_header(self) -> None:
        text = "0 1 2\n1 0 3\n2 3 0"
        matrix, labels = parse_matrix_text(text)
        self.assertEqual(matrix.shape, (3, 3))
        self.assertIsNone(labels)

    def test_parse_matrix_with_row_labels_only(self) -> None:
        text = "A;0;1;2\nB;1;0;3\nC;2;3;0"
        matrix, labels = parse_matrix_text(text)
        self.assertEqual(matrix.shape, (3, 3))
        self.assertEqual(labels, ["A", "B", "C"])
        self.assertEqual(matrix[0, 1], 1.0)

    def test_json_roundtrip(self) -> None:
        instance = example_five()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "instance.json"
            save_instance(instance, path)
            loaded = load_instance(path)
        self.assertEqual(loaded.n, instance.n)
        self.assertEqual(loaded.labels, instance.labels)
        self.assertEqual(loaded.is_symmetric(), instance.is_symmetric())
        self.assertTrue((loaded.matrix == instance.matrix).all())

    def test_json_roundtrip_single_city(self) -> None:
        instance = Instance(
            matrix=[[float("inf")]],
            name="one",
            cities=[City(name="A", x=0.0, y=0.0)],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "one.json"
            save_instance(instance, path)
            loaded = load_instance(path)
        self.assertEqual(loaded.n, 1)
        self.assertEqual(loaded.labels, ["A"])

    def test_csv_roundtrip(self) -> None:
        instance = example_five()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "instance.csv"
            save_instance(instance, path)
            loaded = load_instance(path)
        self.assertEqual(loaded.n, instance.n)
        self.assertEqual(loaded.labels, instance.labels)
        self.assertTrue((loaded.matrix == instance.matrix).all())

    def test_coordinates_csv(self) -> None:
        text = "name,x,y\nA,0,0\nB,3,0\nC,4,2\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cities.csv"
            path.write_text(text, encoding="utf-8")
            loaded = load_instance(path)
        self.assertEqual(loaded.n, 3)
        self.assertTrue(loaded.has_coordinates)
        self.assertAlmostEqual(loaded.matrix[0, 1], 3.0)

    def test_solution_export(self) -> None:
        instance = example_five()
        solution = get_solver("hungarian").solve(instance)
        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / "solution.json"
            csv_path = Path(directory) / "solution.csv"
            save_solution(solution, instance, json_path)
            save_solution(solution, instance, csv_path)
            self.assertTrue(json_path.exists())
            self.assertTrue(csv_path.exists())
        payload = solution_to_dict(solution, instance)
        self.assertTrue(payload["is_tour"])
        self.assertEqual(payload["solver"]["key"], "hungarian")


if __name__ == "__main__":
    unittest.main()
