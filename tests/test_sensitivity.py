"""Анализ устойчивости. Независимая проверка по всем перестановкам городов."""

import itertools
import math
import threading
import unittest
from dataclasses import replace

import numpy as np

from tsp.examples import example_little, example_sensitivity
from tsp.models import Instance, SolutionStatus, SolverOptions
from tsp.sensitivity import analyze
from tsp.solvers import get_solver


def enumerate_tours(matrix):
    for middle in itertools.permutations(range(1, len(matrix))):
        path = (0,) + middle + (0,)
        arcs = set(zip(path, path[1:]))
        cost = sum(matrix[i, j] for i, j in arcs)
        if math.isfinite(cost):
            yield arcs, cost


class SensitivityTests(unittest.TestCase):
    def test_example_and_scenarios(self):
        instance = example_sensitivity()
        original = instance.matrix.copy()
        result = analyze(instance, all_edges=True)
        self.assertEqual(result.status, SolutionStatus.OPTIMAL_TOUR)
        self.assertEqual(result.optimum.cost, 19)
        self.assertEqual(len(result.rows), 20)
        roads = {(r.source, r.target): r for r in result.rows}
        ab = roads[0, 1]
        self.assertEqual(ab.interval, (0, 11))
        self.assertEqual(ab.scenario(10).cost, 26)
        self.assertEqual(ab.scenario(10).route, ab.base)
        self.assertTrue(ab.scenario(11).tie)
        self.assertEqual(ab.scenario(12).route, ab.alternative)
        self.assertEqual(ab.scenario(math.inf).cost, 27)
        ac = roads[0, 2]
        self.assertEqual(ac.interval, (1, math.inf))
        self.assertEqual(ac.scenario(0).cost, 18)
        self.assertTrue(ac.scenario(1).tie)
        self.assertEqual(ac.scenario(math.inf).cost, 19)
        self.assertEqual(roads[1, 0].interval, (0, math.inf))
        with self.assertRaises(ValueError):
            ab.scenario(-1)
        np.testing.assert_array_equal(original, instance.matrix)

    def test_symmetric_modes(self):
        task = example_little()
        tour = get_solver("little").solve(task)
        directed = analyze(task, tour).rows[0]
        self.assertEqual(directed.threshold, directed.price)
        both = analyze(task, tour, both_directions=True, all_edges=True)
        self.assertEqual(len(both.rows), 6)
        self.assertEqual(both.rows[0].interval, (0, 12))
        self.assertEqual(both.rows[0].scenario(math.inf).cost, 22)
        with self.assertRaises(ValueError):
            analyze(example_sensitivity(), both_directions=True)

    def test_impossible_closure_and_forced_arc(self):
        a = np.full((4, 4), np.inf)
        a[[0, 1, 2, 3], [1, 2, 3, 0]] = 2
        a[0, 2] = 0
        result = analyze(Instance(a), all_edges=True)
        self.assertEqual(result.total, 5)
        for row in result.rows:
            self.assertIsNone(row.alternative)
            self.assertEqual(row.interval, (0.0, math.inf))
            self.assertEqual(row.scenario(math.inf).route is None, row.used)
        a[0, 1] = np.inf
        report = analyze(Instance(a))
        self.assertIsNone(report.optimum)
        self.assertEqual(report.status, SolutionStatus.INFEASIBLE)

    def test_small_instances(self):
        with self.assertRaises(ValueError):
            analyze(Instance([[np.inf]]))
        report = analyze(Instance([[0, 1], [1, 0]]), both_directions=True)
        self.assertEqual(len(report.rows), 1)
        self.assertEqual(report.rows[0].scenario(3).cost, 6)
        self.assertIsNone(report.rows[0].scenario(math.inf).route)
        for row in analyze(Instance(np.zeros((4, 4))), all_edges=True).rows:
            self.assertTrue(row.scenario(0).tie)
            self.assertEqual(row.scenario(1).cost, 0)

    def test_proof_and_limits(self):
        task = example_sensitivity()
        tour = get_solver("little").solve(task)
        for solution in [
            replace(tour, solver_key="ant", status=SolutionStatus.HEURISTIC_TOUR),
            replace(tour, status=SolutionStatus.TIMEOUT),
            replace(tour, status=SolutionStatus.GAP_REACHED),
            replace(tour, status=SolutionStatus.NODE_LIMIT),
        ]:
            with self.assertRaises(ValueError):
                analyze(task, solution)
        limited = analyze(task, tour, options=SolverOptions(time_limit=1e-12))
        self.assertEqual(limited.status, SolutionStatus.TIMEOUT)
        self.assertEqual(limited.rows, [])

        stop = threading.Event()
        visited = []
        def cancel_on_second(message):
            visited.append(message)
            if len(visited) == 2:
                stop.set()

        options = SolverOptions(cancel_event=stop, progress_callback=cancel_on_second)
        result = analyze(task, tour, options=options)
        self.assertEqual(result.status, SolutionStatus.CANCELLED)
        self.assertEqual(len(result.rows), 1)
        self.assertEqual(result.total, 5)
        self.assertEqual(result.rows[0].threshold, 11)

    def test_against_enumeration(self):
        rng = np.random.default_rng(42)
        for n in range(3, 7):
            for both in [True, False]:
                a = rng.integers(0, 20, size=(n, n)).astype(float)
                a[rng.random((n, n)) < 0.18] = np.inf
                a[np.arange(n), np.roll(np.arange(n), -1)] = 4
                if both:
                    a = np.minimum(a, a.T)
                task = Instance(a)
                tours = list(enumerate_tours(task.matrix))
                result = analyze(task, both_directions=both, all_edges=True)
                self.assertEqual(len(result.rows), np.isfinite(task.matrix).sum() // (2 if both else 1))
                for row in result.rows:
                    edges = {(row.source, row.target)}
                    if both:
                        edges.add((row.target, row.source))
                    lo, hi = row.interval
                    prices = {0, 1, 100, lo, row.price, math.inf}
                    if math.isfinite(hi):
                        prices.update([hi, hi+1])
                    if lo > 0:
                        prices.add(lo/2)
                    for price in prices:
                        with self.subTest(n=n, both=both, edges=edges, price=price):
                            best = min(
                                cost + (price - row.price) if arcs & edges else cost
                                for arcs, cost in tours
                            )
                            self.assertEqual(row.scenario(price).cost, best)
                            if price < math.inf:
                                original = row.base.cost + (price - row.price if row.used else 0)
                                self.assertEqual(lo <= price <= hi, best == original)
