"""Проверка солвера муравьиного алгоритма (ACO)."""

import itertools
import math
import threading
import unittest

import numpy as np

from tsp.examples import example_asymmetric, example_five, example_little
from tsp.models import Instance, SolutionStatus, SolverOptions
from tsp.solvers import get_solver, solver_infos


class AntColonyTests(unittest.TestCase):
    def setUp(self):
        self.solver = get_solver("ant")

    def test_registered_as_heuristic_tour_solver(self):
        info = next(info for info in solver_infos() if info.key == "ant")
        self.assertEqual(info.display_name, "Муравьиный алгоритм (ACO)")
        self.assertTrue(info.capabilities.produces_tour)
        self.assertFalse(info.capabilities.provides_lower_bound)
        self.assertTrue(info.capabilities.supports_time_limit)
        self.assertTrue(info.capabilities.supports_cancel)
        self.assertFalse(info.capabilities.supports_max_nodes)
        self.assertFalse(info.capabilities.supports_gap_tolerance)

    def test_examples_give_valid_tours(self):
        for instance in (example_little(), example_five(), example_asymmetric()):
            with self.subTest(instance=instance.name):
                result = self.solver.solve(instance, SolverOptions(seed=1))
                self.assertEqual(result.status, SolutionStatus.HEURISTIC_TOUR)
                self.assertTrue(result.is_tour)
                self.assertIsNone(result.lower_bound)
                self.assertIsNone(result.gap_percent)
                tour = result.tour or ()
                self.assertEqual(sorted(tour), list(range(instance.n)))
                expected = sum(
                    instance.matrix[tour[i], tour[(i + 1) % instance.n]]
                    for i in range(instance.n)
                )
                self.assertAlmostEqual(result.cost, expected)

    def test_seed_is_reproducible(self):
        instance = example_five()
        first = self.solver.solve(instance, SolverOptions(seed=7))
        second = self.solver.solve(instance, SolverOptions(seed=7))
        self.assertEqual(first.tour, second.tour)
        self.assertEqual(first.cost, second.cost)

    def test_construct_tour_starts_at_requested_vertex(self):
        import random

        from tsp.solvers.ant_colony_algorithm import (
            INITIAL_PHEROMONE_LEVEL,
            Graph,
            Pheromones,
            _build_attractiveness,
            _construct_tour,
        )

        matrix = np.array(
            [
                [np.inf, 2.0, 5.0, 4.0],
                [2.0, np.inf, 3.0, 6.0],
                [5.0, 3.0, np.inf, 1.0],
                [4.0, 6.0, 1.0, np.inf],
            ]
        )
        graph = Graph.from_matrix(matrix)
        pheromones = Pheromones(graph, initial_level=INITIAL_PHEROMONE_LEVEL)
        weights = _build_attractiveness(graph, 3.0)
        for start in range(graph.vertex_count):
            with self.subTest(start=start):
                tour = _construct_tour(
                    graph, weights, random.Random(1), start
                )
                self.assertIsNotNone(tour)
                path, _ = tour
                self.assertEqual(path[0], start)
                self.assertEqual(path[-1], start)
                self.assertEqual(sorted(path[:-1]), list(range(graph.vertex_count)))

    def test_never_better_than_exact_optimum(self):
        rng = np.random.default_rng(42)
        for n in range(2, 8):
            for case in range(3):
                matrix = rng.integers(1, 20, size=(n, n)).astype(float)
                np.fill_diagonal(matrix, np.inf)
                instance = Instance(matrix)
                optimum = min(
                    sum(matrix[i, j] for i, j in zip((0,) + p, p + (0,)))
                    for p in itertools.permutations(range(1, n))
                )
                with self.subTest(n=n, case=case):
                    result = self.solver.solve(
                        instance,
                        SolverOptions(
                            seed=100 + n + case,
                            extra={"num_iterations": 30, "stagnation_limit": 0},
                        ),
                    )
                    self.assertEqual(result.status, SolutionStatus.HEURISTIC_TOUR)
                    self.assertTrue(result.is_tour)
                    self.assertGreaterEqual(result.cost, optimum)
                    self.assertEqual(
                        result.stats.extra["iterations_completed"], 30
                    )

    def test_no_tour_is_not_called_infeasible(self):
        matrix = np.full((4, 4), np.inf)
        matrix[[0, 1, 2, 3], [1, 0, 3, 2]] = 1
        result = self.solver.solve(Instance(matrix), SolverOptions(seed=1))
        self.assertEqual(result.status, SolutionStatus.NOT_FOUND)
        self.assertFalse(result.is_tour)
        self.assertEqual(result.cycles, [])
        self.assertTrue(math.isinf(result.cost))
        self.assertIsNone(result.lower_bound)

    def test_single_city(self):
        result = self.solver.solve(Instance(np.array([[np.inf]])), SolverOptions(seed=1))
        self.assertEqual(result.status, SolutionStatus.OPTIMAL_TOUR)
        self.assertEqual(result.tour, (0,))
        self.assertEqual(result.cost, 0.0)

    def test_zero_weight_edges_do_not_divide_by_zero(self):
        matrix = np.array([[np.inf, 0.0], [0.0, np.inf]])
        result = self.solver.solve(Instance(matrix), SolverOptions(seed=1))
        self.assertEqual(result.status, SolutionStatus.HEURISTIC_TOUR)
        self.assertEqual(result.cost, 0.0)

    def test_limits(self):
        event = threading.Event()
        event.set()
        cancelled = self.solver.solve(
            example_little(), SolverOptions(seed=1, cancel_event=event)
        )
        self.assertEqual(cancelled.status, SolutionStatus.CANCELLED)
        self.assertFalse(cancelled.is_tour)
        self.assertIsNone(cancelled.lower_bound)

        timed_out = self.solver.solve(
            example_little(), SolverOptions(seed=1, time_limit=1e-12)
        )
        self.assertEqual(timed_out.status, SolutionStatus.TIMEOUT)
        self.assertFalse(timed_out.is_tour)
        self.assertIsNone(timed_out.lower_bound)

    def test_extra_parameters_control_iterations(self):
        result = self.solver.solve(
            example_little(),
            SolverOptions(
                seed=1,
                extra={"num_ants": 2, "num_iterations": 3},
            ),
        )
        self.assertEqual(result.stats.extra["num_ants"], 2)
        self.assertEqual(result.stats.extra["num_iterations"], 3)
        self.assertEqual(result.stats.extra["iterations_completed"], 3)

    def test_stagnation_stops_early(self):
        result = self.solver.solve(
            example_little(),
            SolverOptions(
                seed=1,
                extra={"num_iterations": 100, "stagnation_limit": 2},
            ),
        )
        self.assertEqual(result.status, SolutionStatus.HEURISTIC_TOUR)
        self.assertTrue(result.is_tour)
        self.assertTrue(result.stats.extra["stopped_by_stagnation"])
        self.assertLess(result.stats.extra["iterations_completed"], 100)
        self.assertIn("стагнации", result.message)


if __name__ == "__main__":
    unittest.main()
