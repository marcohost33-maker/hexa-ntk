"""
test_hex_neumann_hex_v3.py
==========================
Contract tests for the no-flux heat layer on the unit triangle (spec/HEX_NEUMANN_v1.md).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np

import heat_operator_task_hex_v3 as task
import hex_fv_solver_hex_v3 as fv
import hex_neumann_hex_v3 as nm
from hex_neumann_hex_v3 import (
    NeumannMode,
    apply_neumann_laplacian,
    assemble_neumann_operator,
    cell_integral,
    interior_node_index,
    neumann_crank_nicolson_heat,
    neumann_edge_conductances,
    neumann_explicit_euler_heat,
    neumann_triangle_lattice,
)


def _kappa(x: np.ndarray) -> np.ndarray:
    """Positive on the triangle, with a normal derivative that is not zero on the boundary."""
    return 1.0 + 0.3 * np.sin(2.0 * x[:, 0]) + 0.2 * x[:, 1]


def _matrix(lattice: nm.NeumannTriangleLattice, kappa=1.0) -> np.ndarray:
    return np.stack([apply_neumann_laplacian(e, lattice, kappa) for e in np.eye(lattice.num_nodes)], axis=1)


def _all_modes(n: int) -> list:
    return [NeumannMode(a, b, parity) for a in range(n + 1) for b in range(a, n + 1 - a)
            for parity in (("cos",) if a == b else ("cos", "sin"))]


def _field(lattice: nm.NeumannTriangleLattice, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(lattice.num_nodes)


class TestLattice(unittest.TestCase):
    def test_nodes_cells_and_faces(self) -> None:
        for n in (3, 4, 7, 32):
            with self.subTest(n=n):
                lattice = neumann_triangle_lattice(n)
                self.assertEqual(lattice.num_nodes, (n + 1) * (n + 2) // 2)
                counts = [int((lattice.cell_sixths == k).sum()) for k in (6, 3, 1)]
                self.assertEqual(counts, [(n - 1) * (n - 2) // 2, 3 * (n - 1), 3])
                self.assertAlmostEqual(float(lattice.cell_areas.sum()), math.sqrt(3.0) / 4.0, places=14)
                # Every cell has 6, 4 or 2 neighbours and faces that add up to its share of the hexagon.
                self.assertTrue(np.array_equal((lattice.neighbors >= 0).sum(axis=1),
                                               np.select([lattice.cell_sixths == 6, lattice.cell_sixths == 3],
                                                         [6, 4], 2)))
                self.assertTrue(np.array_equal(lattice.face_fraction.sum(axis=1), np.minimum(lattice.cell_sixths, 6)))

    def test_neighbours_are_one_step_away_and_mutual(self) -> None:
        lattice = neumann_triangle_lattice(6)
        for slot in range(6):
            rows = np.nonzero(lattice.neighbors[:, slot] >= 0)[0]
            other = lattice.neighbors[rows, slot]
            np.testing.assert_allclose(lattice.coords[other] - lattice.coords[rows],
                                       np.tile(lattice.h * fv.SLOT_DIRECTIONS[slot], (rows.size, 1)), atol=1e-15)
            opposite = (slot + 3) % 6
            self.assertTrue(np.array_equal(lattice.neighbors[other, opposite], rows))
            self.assertTrue(np.array_equal(lattice.face_fraction[other, opposite], lattice.face_fraction[rows, slot]))

    def test_interior_nodes_are_the_dirichlet_unknowns(self) -> None:
        for n in (3, 5, 32):
            lattice = neumann_triangle_lattice(n)
            index = interior_node_index(lattice)
            self.assertTrue(np.array_equal(lattice.coords[index], fv.triangle_hex_lattice(n).coords))
            self.assertTrue(np.array_equal(index, np.nonzero(lattice.cell_sixths == 6)[0]))
            self.assertFalse(index.flags.writeable)

    def test_invalid_size(self) -> None:
        for bad in (2, 0, -1):
            self.assertRaises(ValueError, neumann_triangle_lattice, bad)
        for bad in (True, 4.0, "4"):
            self.assertRaises(TypeError, neumann_triangle_lattice, bad)

    def test_only_the_factory_lattice_is_accepted(self) -> None:
        lattice = neumann_triangle_lattice(4)
        u = np.ones(lattice.num_nodes)
        for change in ({"n": 5}, {"n": 4.0}, {"n": True}, {"n": 2}, {"h": 0.3}, {"h": "x"},
                       {"coords": lattice.coords + 1e-16 + 1e-3}, {"neighbors": np.zeros_like(lattice.neighbors)},
                       {"face_fraction": np.ones_like(lattice.face_fraction)},
                       {"cell_sixths": np.full_like(lattice.cell_sixths, 6)}):
            with self.subTest(change=list(change)):
                self.assertRaises(ValueError, cell_integral, u, dataclasses.replace(lattice, **change))
        self.assertRaises(TypeError, cell_integral, u, fv.triangle_hex_lattice(4))
        for name in ("coords", "neighbors", "face_fraction", "cell_sixths"):
            self.assertFalse(getattr(lattice, name).flags.writeable)

    def test_consumers_of_the_dirichlet_lattice_refuse_it(self) -> None:
        # Slot -1 means "value 0" there: read that way, this lattice would silently lose heat.
        lattice = neumann_triangle_lattice(8)
        u = np.ones(lattice.num_nodes)
        self.assertRaises(TypeError, fv.apply_hex_laplacian, u, lattice)
        self.assertRaises(TypeError, fv.crank_nicolson_heat, u, lattice, kappa=1.0, dt=1e-3, steps=1)
        self.assertRaises((TypeError, ValueError), task.relative_l2, u, u, lattice)
        self.assertRaises((TypeError, ValueError), task.evaluate_sample, task.HeatOperatorTaskConfig(), [0.0], lattice)


class TestOperator(unittest.TestCase):
    def test_equals_the_lumped_p1_finite_element_operator(self) -> None:
        # Built from the triangles alone: stiffness of linear elements, a third of each area per corner.
        n = 5
        lattice = neumann_triangle_lattice(n)
        triangles = []
        for node, row in enumerate(lattice.neighbors):
            triangles += [(node, row[a], row[a + 1]) for a in (0, 1) if row[a] >= 0 and row[a + 1] >= 0]
        unique = {tuple(sorted(int(v) for v in t)) for t in triangles}
        self.assertEqual(len(unique), n * n)
        stiffness = np.zeros((lattice.num_nodes, lattice.num_nodes))
        mass = np.zeros(lattice.num_nodes)
        for corners in unique:
            p = lattice.coords[list(corners)]
            edges = np.stack([p[2] - p[1], p[0] - p[2], p[1] - p[0]])
            area = 0.5 * abs(float(edges[0][0] * edges[1][1] - edges[0][1] * edges[1][0]))
            stiffness[np.ix_(corners, corners)] += edges @ edges.T / (4.0 * area)
            mass[list(corners)] += area / 3.0
        np.testing.assert_allclose(lattice.cell_areas, mass, rtol=1e-13)
        np.testing.assert_allclose(_matrix(lattice), -stiffness / mass[:, None], atol=1e-11)

    def test_closed_form_modes_are_the_complete_spectrum(self) -> None:
        for n in (3, 4, 9):
            with self.subTest(n=n):
                lattice = neumann_triangle_lattice(n)
                modes = _all_modes(n)
                self.assertEqual(len(modes), lattice.num_nodes)
                phi = lattice.cell_sixths / 6.0
                values = np.stack([mode.evaluate(lattice.coords) for mode in modes])
                gram = values @ (phi[:, None] * values.T)
                np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=1e-11 * float(gram.max()))
                self.assertGreater(float(np.diag(gram).min()), 1.0)
                for mode, value in zip(modes, values):
                    np.testing.assert_allclose(apply_neumann_laplacian(value, lattice, 0.7),
                                               -0.7 * mode.discrete_eigenvalue(lattice.h) * value, atol=1e-9)

    def test_symmetry_constants_and_conservation(self) -> None:
        lattice = neumann_triangle_lattice(6)
        phi = lattice.cell_sixths / 6.0
        for kappa in (1.0, neumann_edge_conductances(lattice, _kappa)):
            matrix = _matrix(lattice, kappa)
            weighted = phi[:, None] * matrix
            np.testing.assert_allclose(weighted, weighted.T, atol=1e-13 * float(np.abs(matrix).max()))
            self.assertGreater(float(np.abs(matrix - matrix.T).max()), 1.0)
            self.assertTrue(np.all(apply_neumann_laplacian(np.full(lattice.num_nodes, 0.1), lattice, kappa) == 0.0))
            u = _field(lattice)
            self.assertLess(abs(cell_integral(apply_neumann_laplacian(u, lattice, kappa), lattice)), 1e-12)

    def test_assembled_operator_is_the_applied_one(self) -> None:
        lattice = neumann_triangle_lattice(6)
        u = _field(lattice)
        kappa = neumann_edge_conductances(lattice, _kappa)
        diag, off = assemble_neumann_operator(lattice, kappa)
        applied = diag * u + (off * u[np.maximum(lattice.neighbors, 0)]).sum(axis=1)
        np.testing.assert_allclose(applied, apply_neumann_laplacian(u, lattice, kappa), rtol=1e-12, atol=1e-11)
        # Constant kappa: edge and corner nodes have the diagonal of the interior, -6 w (even mirror image).
        diag, _ = assemble_neumann_operator(lattice, 1.0)
        np.testing.assert_allclose(diag, np.full(lattice.num_nodes, -4.0 / lattice.h**2), rtol=1e-14)

    def test_second_order_for_a_variable_coefficient(self) -> None:
        # u - div(kappa grad u) = f, unique with no-flux data; the normal derivative of kappa is not 0.
        parts = ((1.0, NeumannMode(1, 0)), (0.5, NeumannMode(1, 2, "sin")), (0.3, NeumannMode(2, 2)))
        errors = []
        for n in (12, 24):
            lattice = neumann_triangle_lattice(n)
            x = lattice.coords
            u = sum(a * mode.evaluate(x) for a, mode in parts)
            grad = sum(a * mode.gradient(x) for a, mode in parts)
            laplace = sum(-a * mode.eigenvalue * mode.evaluate(x) for a, mode in parts)
            grad_kappa = np.stack([0.6 * np.cos(2.0 * x[:, 0]), np.full(len(x), 0.2)], axis=1)
            f = u - (grad_kappa * grad).sum(axis=1) - _kappa(x) * laplace
            matrix = np.eye(len(x)) - _matrix(lattice, neumann_edge_conductances(lattice, _kappa))
            errors.append(float(np.max(np.abs(np.linalg.solve(matrix, f) - u))))
        self.assertAlmostEqual(math.log2(errors[0] / errors[1]), 2.0, delta=0.1)


class TestCoefficients(unittest.TestCase):
    def test_midpoints_symmetry_and_missing_edges(self) -> None:
        lattice = neumann_triangle_lattice(5)
        seen = []

        def kappa(x: np.ndarray) -> np.ndarray:
            seen.append(x)
            return _kappa(x)

        c = neumann_edge_conductances(lattice, kappa)
        edge = lattice.neighbors >= 0
        self.assertTrue(np.all(c[~edge] == 0.0))
        self.assertFalse(c.flags.writeable)
        for slot in range(6):
            rows = np.nonzero(edge[:, slot])[0]
            other = lattice.neighbors[rows, slot]
            self.assertTrue(np.array_equal(c[rows, slot], c[other, (slot + 3) % 6]))
            np.testing.assert_allclose(c[rows, slot], _kappa(0.5 * (lattice.coords[rows] + lattice.coords[other])),
                                       rtol=1e-14)
        # kappa may be undefined outside the domain: no midpoint lies there.
        points = np.concatenate(seen)
        self.assertGreaterEqual(float(points[:, 1].min()), 0.0)
        self.assertGreaterEqual(float((math.sqrt(3.0) * points[:, 0] - points[:, 1]).min()), -1e-15)
        self.assertGreaterEqual(float((math.sqrt(3.0) * (1.0 - points[:, 0]) - points[:, 1]).min()), -1e-15)

    def test_a_scalar_is_the_constant_array(self) -> None:
        lattice = neumann_triangle_lattice(5)
        u = _field(lattice)
        constant = neumann_edge_conductances(lattice, lambda x: np.full(len(x), 0.3))
        self.assertTrue(np.array_equal(apply_neumann_laplacian(u, lattice, 0.3),
                                       apply_neumann_laplacian(u, lattice, constant)))

    def test_invalid(self) -> None:
        lattice = neumann_triangle_lattice(4)
        u = np.ones(lattice.num_nodes)
        good = np.array(neumann_edge_conductances(lattice, _kappa))
        edge = lattice.neighbors >= 0
        boundary = tuple(np.argwhere(~edge)[0])
        inside = tuple(np.argwhere(edge)[0])
        for name, where, value in (("asymmetric", inside, 9.0), ("zero", inside, 0.0), ("negative", inside, -1.0),
                                   ("nan", inside, math.nan), ("inf", inside, math.inf),
                                   ("flux through the boundary", boundary, 1.0), ("nan outside", boundary, math.nan)):
            with self.subTest(name):
                bad = good.copy()
                bad[where] = value
                self.assertRaises(ValueError, apply_neumann_laplacian, u, lattice, bad)
        both = good.copy()   # symmetric, but not positive
        both[inside] = both[lattice.neighbors[inside], (inside[1] + 3) % 6] = -1.0
        self.assertRaises(ValueError, apply_neumann_laplacian, u, lattice, both)
        self.assertRaises(ValueError, apply_neumann_laplacian, u, lattice, good[:-1])
        for bad_scalar in (0.0, -1.0, math.nan, math.inf):
            self.assertRaises(ValueError, apply_neumann_laplacian, u, lattice, bad_scalar)
        self.assertRaises(TypeError, apply_neumann_laplacian, u, lattice, "1")
        self.assertRaises(TypeError, neumann_edge_conductances, lattice, 1.0)
        for bad_kappa in (lambda x: np.zeros(len(x)), lambda x: np.full(len(x), math.nan), lambda x: 1.0):
            self.assertRaises(ValueError, neumann_edge_conductances, lattice, bad_kappa)
        for field in (u[:-1], u[:, None], np.where(np.arange(u.size) == 2, math.nan, u)):
            self.assertRaises(ValueError, apply_neumann_laplacian, field, lattice)


class TestHeat(unittest.TestCase):
    def test_a_mode_decays_with_the_scheme_factor(self) -> None:
        lattice = neumann_triangle_lattice(8)
        phi = lattice.cell_sixths / 6.0
        dt, steps, kappa = 1e-3, 7, 0.5
        for mode in (NeumannMode(0, 0), NeumannMode(0, 1), NeumannMode(1, 3, "sin"), NeumannMode(0, 8)):
            with self.subTest(mode.key):
                u0 = mode.evaluate(lattice.coords)
                z = dt * kappa * mode.discrete_eigenvalue(lattice.h)
                euler = neumann_explicit_euler_heat(u0, lattice, kappa=kappa, dt=dt, steps=steps)
                np.testing.assert_allclose(euler, (1.0 - z) ** steps * u0, atol=1e-12)
                u, info = neumann_crank_nicolson_heat(u0, lattice, kappa=kappa, dt=dt, steps=steps)
                np.testing.assert_allclose(u, ((1.0 - z / 2.0) / (1.0 + z / 2.0)) ** steps * u0, atol=1e-10)
                self.assertEqual(info["steps"], steps)
                self.assertLessEqual(info["max_relative_residual"], 1e-12)
        self.assertGreater(float(phi @ u0**2), 1.0)

    def test_integral_is_kept_and_the_field_tends_to_its_mean(self) -> None:
        lattice = neumann_triangle_lattice(8)
        c = neumann_edge_conductances(lattice, _kappa)
        u0 = 1.0 + 0.5 * _field(lattice)
        total = cell_integral(u0, lattice)
        mean = total / (math.sqrt(3.0) / 4.0)
        dt = fv.positivity_max_dt(*assemble_neumann_operator(lattice, c))
        euler = neumann_explicit_euler_heat(u0, lattice, kappa=c, dt=dt, steps=1500)
        self.assertAlmostEqual(cell_integral(euler, lattice), total, places=12)
        np.testing.assert_allclose(euler, np.full(lattice.num_nodes, mean), atol=1e-9)
        u, _ = neumann_crank_nicolson_heat(u0, lattice, kappa=c, dt=dt, steps=20)
        self.assertAlmostEqual(cell_integral(u, lattice), total, places=10)

    def test_a_constant_is_kept_bit_for_bit(self) -> None:
        lattice = neumann_triangle_lattice(8)
        u0 = np.full(lattice.num_nodes, 0.1)
        c = neumann_edge_conductances(lattice, _kappa)
        self.assertTrue(np.array_equal(neumann_explicit_euler_heat(u0, lattice, kappa=c, dt=1e-3, steps=5), u0))
        u, info = neumann_crank_nicolson_heat(u0, lattice, kappa=c, dt=1e-3, steps=5)
        self.assertTrue(np.array_equal(u, u0))
        self.assertEqual(info["cg_iterations"], 0)

    def test_positivity_bound(self) -> None:
        lattice = neumann_triangle_lattice(8)
        bound = fv.positivity_max_dt(*assemble_neumann_operator(lattice, 1.0))
        self.assertAlmostEqual(bound, lattice.h**2 / 4.0, places=15)
        for node in (0, 1, lattice.num_nodes // 2, lattice.num_nodes - 1):
            u0 = np.zeros(lattice.num_nodes)
            u0[node] = 1.0
            u = neumann_explicit_euler_heat(u0, lattice, kappa=1.0, dt=bound, steps=3)
            self.assertGreaterEqual(float(u.min()), 0.0)
        with self.assertRaisesRegex(ValueError, "positivity bound"):
            neumann_explicit_euler_heat(u0, lattice, kappa=1.0, dt=1.001 * bound, steps=1)

    def test_no_flux_and_zero_boundary_values_differ(self) -> None:
        # The same field and mesh; only the boundary condition differs.
        lattice = neumann_triangle_lattice(16)
        index = interior_node_index(lattice)
        dirichlet = fv.triangle_hex_lattice(16)
        u0 = fv.apply_hex_laplacian(np.ones(dirichlet.num_nodes), dirichlet) * -1.0
        full = np.zeros(lattice.num_nodes)
        full[index] = u0
        zero, _ = fv.crank_nicolson_heat(u0, dirichlet, kappa=1.0, dt=1e-3, steps=20)
        none, _ = neumann_crank_nicolson_heat(full, lattice, kappa=1.0, dt=1e-3, steps=20)
        self.assertGreater(float(np.linalg.norm(none[index] - zero) / np.linalg.norm(none[index])), 0.5)

    def test_invalid(self) -> None:
        lattice = neumann_triangle_lattice(4)
        u0 = np.ones(lattice.num_nodes)
        for solver in (neumann_explicit_euler_heat, neumann_crank_nicolson_heat):
            for dt in (0.0, -1e-3, math.nan, math.inf):
                self.assertRaises(ValueError, solver, u0, lattice, kappa=1.0, dt=dt, steps=1)
            self.assertRaises(ValueError, solver, u0, lattice, kappa=1.0, dt=1e-3, steps=-1)
            for steps in (True, 1.5):
                self.assertRaises(TypeError, solver, u0, lattice, kappa=1.0, dt=1e-3, steps=steps)
            self.assertRaises(ValueError, solver, u0[:-1], lattice, kappa=1.0, dt=1e-3, steps=1)
        huge = np.where(np.arange(u0.size) % 2 == 0, 1.7e308, -1.7e308)
        with self.assertRaisesRegex(ValueError, "not representable"):
            neumann_explicit_euler_heat(huge, lattice, kappa=1.0, dt=1e-3, steps=1)
        with self.assertRaises(fv.ConvergenceError):
            neumann_crank_nicolson_heat(_field(lattice), lattice, kappa=1.0, dt=1.0, steps=1, maxiter=1)

    def test_zero_steps_return_a_copy(self) -> None:
        lattice = neumann_triangle_lattice(4)
        u0 = _field(lattice)
        for u in (neumann_explicit_euler_heat(u0, lattice, kappa=1.0, dt=1e-3, steps=0),
                  neumann_crank_nicolson_heat(u0, lattice, kappa=1.0, dt=1e-3, steps=0)[0]):
            self.assertTrue(np.array_equal(u, u0))
            self.assertFalse(np.shares_memory(u, u0))


class TestNeumannMode(unittest.TestCase):
    def test_no_flux_on_every_side(self) -> None:
        s = np.linspace(0.0, 1.0, 17)[:, None]
        corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]])
        for mode in (NeumannMode(0, 1), NeumannMode(1, 1), NeumannMode(1, 2, "sin"), NeumannMode(4, 1)):
            for a in range(3):
                p, q = corners[a], corners[(a + 1) % 3]
                normal = np.array([q[1] - p[1], p[0] - q[0]])
                flux = mode.gradient(p + s * (q - p)) @ normal
                self.assertLess(float(np.max(np.abs(flux))), 1e-11, (mode.key, a))
                self.assertGreater(float(np.max(np.abs(mode.evaluate(p + s * (q - p))))), 0.5)

    def test_eigenvalue_and_gradient_by_differences(self) -> None:
        x = np.array([[0.4, 0.2], [0.55, 0.31]])
        for mode in (NeumannMode(0, 1), NeumannMode(1, 2, "sin"), NeumannMode(2, 2)):
            self.assertAlmostEqual(float(mode.wavevector @ mode.wavevector) / mode.eigenvalue, 1.0, places=13)
            e = 1e-5
            for axis in range(2):
                step = e * np.eye(2)[axis]
                np.testing.assert_allclose((mode.evaluate(x + step) - mode.evaluate(x - step)) / (2.0 * e),
                                           mode.gradient(x)[:, axis], atol=1e-5)
            # The discrete eigenvalue tends to the continuous one with h^2.
            gaps = [mode.eigenvalue - mode.discrete_eigenvalue(1.0 / n) for n in (64, 128)]
            self.assertAlmostEqual(gaps[0] / gaps[1], 4.0, delta=0.05)

    def test_constant_and_swapped_indices(self) -> None:
        x = neumann_triangle_lattice(5).coords
        np.testing.assert_allclose(NeumannMode(0, 0).evaluate(x), 6.0, atol=0.0)
        np.testing.assert_allclose(NeumannMode(1, 3).evaluate(x), NeumannMode(3, 1).evaluate(x), atol=1e-13)
        np.testing.assert_allclose(NeumannMode(1, 3, "sin").evaluate(x), -NeumannMode(3, 1, "sin").evaluate(x),
                                   atol=1e-13)
        self.assertEqual(NeumannMode(np.int64(1), 3, "sin").key, "1,3,sin")
        self.assertIs(type(NeumannMode(np.int64(1), 3).m), int)

    def test_invalid(self) -> None:
        for args in ((-1, 0), (0, -1), (1, 1, "sin"), (0, 0, "sin"), (0, 1, "tan")):
            self.assertRaises(ValueError, NeumannMode, *args)
        for args in ((True, 0), (0, 1.0)):
            self.assertRaises(TypeError, NeumannMode, *args)


class TestBoundaryShiftBound(unittest.TestCase):
    """The bound of spec section 6 (scripts/oracles/neumann_boundary_shift_oracle.py)."""

    def setUp(self) -> None:
        path = Path(__file__).resolve().parents[2] / "scripts" / "oracles" / "neumann_boundary_shift_oracle.py"
        spec = importlib.util.spec_from_file_location("neumann_boundary_shift_oracle", path)
        self.oracle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.oracle)

    def test_the_bound_of_the_means_is_below_the_mean_of_the_bounds(self) -> None:
        # One sample is cheap to get wrong on A, the other on B: both means are 0.05, although no
        # sample alone allows less than 0.09.
        a, b = np.array([0.1, 1.0]), np.array([1.0, 0.1])
        got = self.oracle.smallest_worst_mean(a, b)
        self.assertAlmostEqual(got["value"], 0.05, places=14)
        self.assertAlmostEqual(got["certificate"], 0.05, places=14)
        self.assertGreater(float((a * b / (a + b)).mean()), 0.09)

    def test_against_all_choices(self) -> None:
        rng = np.random.default_rng(3)
        for _ in range(20):
            a, b = rng.uniform(0.1, 2.0, (2, 6))
            got = self.oracle.smallest_worst_mean(a, b)
            self.assertAlmostEqual(got["value"], got["certificate"], places=13)
            # At an optimum at most one sample is split: try every one, with every choice for the others.
            best = math.inf
            for split in range(6):
                for mask in range(64):
                    s = np.array([(mask >> i) & 1 for i in range(6)], dtype=float)
                    s[split] = 0.0
                    on_a, on_b = float(s @ a), float((1.0 - s) @ b)
                    s[split] = min(max((on_b - on_a) / (a[split] + b[split]), 0.0), 1.0)
                    best = min(best, max(float(s @ a), float((1.0 - s) @ b)) / 6.0)
            self.assertAlmostEqual(got["value"], best, places=13)

    def test_errors_of_one_answer_to_two_equations(self) -> None:
        rng = np.random.default_rng(4)
        u_a, u_b = rng.standard_normal((2, 5, 9))
        got = self.oracle.compare(u_a, u_b)
        d = np.linalg.norm(u_a - u_b, axis=1)
        self.assertAlmostEqual(got["exact_on_a_error_on_b"]["mean"], float((d / np.linalg.norm(u_b, axis=1)).mean()))
        self.assertAlmostEqual(got["exact_on_b_error_on_a"]["mean"], float((d / np.linalg.norm(u_a, axis=1)).mean()))
        self.assertLess(got["bound_attained_to"], 1e-14)


if __name__ == "__main__":
    unittest.main()
