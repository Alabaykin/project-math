from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

from tsp.cycles import extract_cycles
from tsp.examples import example_asymmetric, example_five, example_two_clusters
from tsp.generate import generate_instance
from tsp.models import SolutionStatus
from tsp.solvers import get_solver, solver_infos
from tsp.solvers.hungarian_algorithm import solve_assignment


def brute_force_assignment(matrix: np.ndarray) -> tuple[float, tuple[int, ...] | None]:
    n = matrix.shape[0]
    best_cost = math.inf
    best_perm: tuple[int, ...] | None = None
    for perm in itertools.permutations(range(n)):
        cost = sum(matrix[i, perm[i]] for i in range(n))
        if cost < best_cost:
            best_cost = cost
            best_perm = perm
    return best_cost, best_perm


class HungarianAlgorithmTests(unittest.TestCase):
    def test_known_2x2(self) -> None:
        matrix = np.array([[np.inf, 5.0], [3.0, np.inf]])
        result = solve_assignment(matrix)
        self.assertTrue(result.feasible)
        self.assertEqual(result.cost, 8.0)
        self.assertEqual(tuple(result.successor), (1, 0))

    def test_known_3x3(self) -> None:
        matrix = np.array(
            [
                [np.inf, 9.0, 2.0],
                [1.0, np.inf, 8.0],
                [3.0, 4.0, np.inf],
            ]
        )
        result = solve_assignment(matrix)
        self.assertTrue(result.feasible)
        self.assertEqual(result.cost, 7.0)
        self.assertEqual(tuple(result.successor), (2, 0, 1))

    def test_random_against_brute_force(self) -> None:
        rng = np.random.default_rng(2026)
        for n in range(2, 8):
            for _ in range(20):
                matrix = rng.integers(1, 50, size=(n, n)).astype(float)
                np.fill_diagonal(matrix, np.inf)
                expected, _ = brute_force_assignment(matrix)
                result = solve_assignment(matrix)
                self.assertTrue(result.feasible)
                self.assertAlmostEqual(result.cost, expected, places=9)

    def test_forbidden_row_is_infeasible(self) -> None:
        matrix = np.array(
            [
                [np.inf, np.inf, np.inf],
                [1.0, np.inf, 2.0],
                [1.0, 2.0, np.inf],
            ]
        )
        result = solve_assignment(matrix)
        self.assertFalse(result.feasible)
        self.assertTrue(math.isinf(result.cost))

    def test_no_assignment_when_all_forbidden(self) -> None:
        matrix = np.full((3, 3), np.inf)
        result = solve_assignment(matrix)
        self.assertFalse(result.feasible)


class CycleTests(unittest.TestCase):
    def test_two_cycles(self) -> None:
        matrix = np.array(
            [
                [np.inf, 1.0, 10.0, 10.0],
                [1.0, np.inf, 10.0, 10.0],
                [10.0, 10.0, np.inf, 2.0],
                [10.0, 10.0, 2.0, np.inf],
            ]
        )
        successor = np.array([1, 0, 3, 2])
        cycles = extract_cycles(successor, matrix)
        self.assertEqual(len(cycles), 2)
        self.assertEqual(cycles[0].nodes, (0, 1))
        self.assertEqual(cycles[1].nodes, (2, 3))
        self.assertAlmostEqual(cycles[0].cost, 2.0)
        self.assertAlmostEqual(cycles[1].cost, 4.0)

    def test_single_cycle(self) -> None:
        matrix = np.array(
            [
                [np.inf, 1.0, 2.0],
                [2.0, np.inf, 1.0],
                [1.0, 2.0, np.inf],
            ]
        )
        successor = np.array([1, 2, 0])
        cycles = extract_cycles(successor, matrix)
        self.assertEqual(len(cycles), 1)
        self.assertEqual(cycles[0].nodes, (0, 1, 2))
        self.assertAlmostEqual(cycles[0].cost, 3.0)


class SolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.solver = get_solver("hungarian")

    def test_registry_contains_hungarian(self) -> None:
        infos = solver_infos()
        self.assertIn("hungarian", [info.key for info in infos])
        self.assertFalse(infos[0].capabilities.produces_tour)
        self.assertTrue(infos[0].capabilities.provides_lower_bound)

    def test_five_city_example(self) -> None:
        solution = self.solver.solve(example_five())
        self.assertEqual(solution.status, SolutionStatus.OPTIMAL_TOUR)
        self.assertTrue(solution.is_tour)
        self.assertEqual(len(solution.tour or ()), 5)

    def test_two_clusters_produce_subtours(self) -> None:
        solution = self.solver.solve(example_two_clusters())
        self.assertEqual(solution.status, SolutionStatus.ASSIGNMENT)
        self.assertFalse(solution.is_tour)
        self.assertGreaterEqual(solution.cycle_count, 2)

    def test_asymmetric_example(self) -> None:
        solution = self.solver.solve(example_asymmetric())
        self.assertTrue(solution.is_tour)
        self.assertAlmostEqual(solution.cost, 80.0)

    def test_single_city(self) -> None:
        instance = generate_instance(1, kind="euclidean", seed=1)
        solution = self.solver.solve(instance)
        self.assertTrue(solution.is_tour)
        self.assertEqual(solution.cost, 0.0)

    def test_random_two_cities(self) -> None:
        instance = generate_instance(2, kind="asymmetric", seed=2)
        solution = self.solver.solve(instance)
        self.assertTrue(solution.is_tour)
        expected = instance.matrix[0, 1] + instance.matrix[1, 0]
        self.assertAlmostEqual(solution.cost, expected)


if __name__ == "__main__":
    unittest.main()
