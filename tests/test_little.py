"""Проверка алгоритма Литтла независимым перебором туров."""

import itertools
import math
import threading
import unittest
from unittest.mock import patch

import numpy as np

from tsp.examples import example_little, example_two_clusters
from tsp.generate import generate_instance
from tsp.models import Instance, SolutionStatus, SolverOptions
from tsp.solvers import get_solver


class LittleTests(unittest.TestCase):
    def setUp(self):
        self.solver = get_solver("little")

    def test_four_cities(self):
        instance = example_little()
        original = instance.matrix.copy()
        log = []
        solution = self.solver.solve(instance, SolverOptions(progress_callback=log.append))
        self.assertEqual(solution.status, SolutionStatus.OPTIMAL_TOUR)
        self.assertEqual(solution.cost, 11)
        self.assertIn(solution.tour, [(0, 1, 3, 2), (0, 2, 3, 1)])
        self.assertEqual(solution.lower_bound, 11)
        self.assertEqual(solution.gap_percent, 0)
        self.assertIn("Начальная редукция · H = 4", log[0])
        self.assertIn("штраф за запрет A → B = 7", log[1])
        self.assertIn("Запрещаем A → B · H = 11", log[3])
        np.testing.assert_array_equal(instance.matrix, original)

    def test_clusters(self):
        solution = self.solver.solve(example_two_clusters())
        self.assertEqual(solution.cycle_count, 1)
        self.assertAlmostEqual(solution.cost, 15.126113903608518)

    def test_disconnected_cycles(self):
        matrix = np.full((4, 4), np.inf)
        matrix[[0, 1, 2, 3], [1, 0, 3, 2]] = 1
        result = self.solver.solve(Instance(matrix))
        self.assertEqual(result.status, SolutionStatus.INFEASIBLE)
        self.assertFalse(result.cycles)

    def test_single_city(self):
        result = self.solver.solve(Instance(np.array([[np.inf]])))
        self.assertEqual(result.tour, (0,))
        self.assertEqual(result.cost, 0)

    def test_limits(self):
        event = threading.Event()
        event.set()
        for options, status in [
            (SolverOptions(max_nodes=1), SolutionStatus.NODE_LIMIT),
            (SolverOptions(time_limit=1e-12), SolutionStatus.TIMEOUT),
            (SolverOptions(cancel_event=event), SolutionStatus.CANCELLED),
        ]:
            result = self.solver.solve(example_little(), options)
            self.assertEqual(result.status, status)
            self.assertFalse(result.is_tour)
            self.assertEqual(result.lower_bound, 11 if options.max_nodes else 4)

    def test_gap_keeps_incumbent_without_claiming_optimality(self):
        instance = generate_instance(7, seed=1)
        # При обходе в глубину первый тур может быть дороже оценки соседней ветви.
        with patch("tsp.solvers.little._QUEUE_MATRIX_BUDGET", 1):
            result = self.solver.solve(instance, SolverOptions(gap_tolerance=0.1))
        self.assertEqual(result.status, SolutionStatus.GAP_REACHED)
        self.assertTrue(result.is_tour)
        self.assertGreater(result.gap_percent, 0)
        self.assertLessEqual(result.gap_percent, 10)
        optimum = self.solver.solve(instance)
        self.assertLessEqual(result.lower_bound, optimum.cost)
        self.assertLessEqual(optimum.cost, result.cost)

    def test_large_instance_starts_with_reduction(self):
        instance = generate_instance(90, "euclidean", 38)
        result = self.solver.solve(instance, SolverOptions(max_nodes=1))
        self.assertEqual(result.status, SolutionStatus.NODE_LIMIT)
        self.assertEqual(result.stats.nodes_explored, 1)
        self.assertEqual(result.stats.assignment_solves, 0)
        self.assertFalse(result.is_tour)
        self.assertTrue(math.isfinite(result.lower_bound))

    def test_five_cities_by_hand(self):
        instance = Instance(np.array([
            [0, 3, 9, 11, 12],
            [4, 0, 8, 6, 9],
            [4, 7, 0, 2, 5],
            [9, 12, 8, 0, 5],
            [6, 7, 1, 3, 0],
        ]))
        result = self.solver.solve(instance)
        self.assertEqual(result.tour, (0, 1, 3, 4, 2))
        self.assertEqual(result.cost, 19)
        self.assertEqual(result.lower_bound, 19)
        self.assertEqual(result.stats.assignment_solves, 0)

    def test_depth_first_fallback(self):
        instance = generate_instance(7, seed=0)
        optimum = self.solver.solve(instance)
        with patch("tsp.solvers.little._QUEUE_MATRIX_BUDGET", 1):
            limited = self.solver.solve(instance, SolverOptions(max_nodes=3))
            self.assertLessEqual(limited.lower_bound, optimum.cost)
            self.assertLessEqual(optimum.cost, limited.cost)
            result = self.solver.solve(instance)
            self.assertEqual(result.status, SolutionStatus.OPTIMAL_TOUR)
            self.assertEqual(result.cost, optimum.cost)

    def test_against_enumeration(self):
        rng = np.random.default_rng(42)
        for n in range(2, 9):
            for case in range(12):
                matrix = rng.integers(0, 15, size=(n, n)).astype(float)
                matrix[rng.random((n, n)) < 0.25] = np.inf
                if case % 2:
                    matrix = np.maximum(matrix, matrix.T)
                instance = Instance(matrix)
                expected = min(
                    sum(matrix[i, j] for i, j in zip((0,) + p, p + (0,)))
                    for p in itertools.permutations(range(1, n))
                )
                with self.subTest(n=n, case=case):
                    result = self.solver.solve(instance)
                    self.assertEqual(result.cost, expected)
                    if math.isfinite(expected):
                        self.assertEqual(sorted(result.tour), list(range(n)))
                        self.assertEqual(result.status, SolutionStatus.OPTIMAL_TOUR)
                    else:
                        self.assertEqual(result.status, SolutionStatus.INFEASIBLE)
