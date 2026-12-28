"""
test_hex_fv_solver_hex_v3.py
============================
Contract tests for the mechanistic hex FV layer (spec/HEX_FV_SOLVER_v1.md):
lattices, operator, conductances, positivity gate (issue #60 item 1), explicit
Euler and conjugate gradients.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import FrozenInstanceError
from unittest import mock

import numpy as np

import hex_fv_solver_hex_v3 as fv
from hex_fv_solver_hex_v3 import (
    ConvergenceError,
    HexLattice,
    apply_hex_laplacian,
    assemble_hex_operator,
    conjugate_gradient,
    crank_nicolson_heat,
    edge_conductances,
    explicit_euler_heat,
    nested_node_index,
    positivity_max_dt,
    prolongate_linear,
    solve_steady_diffusion,
    torus_hex_lattice,
    triangle_hex_lattice,
)

_SQRT3 = math.sqrt(3.0)


def _boundary_coords(n: int) -> np.ndarray:
    h = 1.0 / n
    pts = [(h * (i + j / 2), h * j * _SQRT3 / 2)
           for j in range(n + 1) for i in range(n + 1 - j) if i == 0 or j == 0 or i + j == n]
    return np.asarray(pts)


def _smooth_kappa(xy: np.ndarray) -> np.ndarray:
    return 1.0 + 0.4 * np.sin(2 * np.pi * xy[:, 0] + 0.3) * np.cos(3 * np.pi * xy[:, 1])


class TestTriangleLattice(unittest.TestCase):
    def test_node_count_spacing_and_domain(self) -> None:
        for n in (3, 4, 7, 16, 33):
            with self.subTest(n=n):
                lat = triangle_hex_lattice(n)
                self.assertEqual(lat.num_nodes, (n - 1) * (n - 2) // 2)
                self.assertEqual(lat.h, 1.0 / n)
                self.assertEqual(lat.domain, "triangle_dirichlet")
                self.assertEqual(lat.neighbors.shape, (lat.num_nodes, 6))
                self.assertAlmostEqual(lat.cell_area, _SQRT3 / 2 / n**2, places=15)

    def test_smallest_lattice_has_only_dirichlet_neighbours(self) -> None:
        self.assertEqual(triangle_hex_lattice(3).neighbors.tolist(), [[-1] * 6])

    def test_neighbour_geometry_and_symmetry(self) -> None:
        lat = triangle_hex_lattice(9)
        for s in range(6):
            step = lat.h * fv.SLOT_DIRECTIONS[s]
            rows = np.nonzero(lat.neighbors[:, s] >= 0)[0]
            nb = lat.neighbors[rows, s]
            np.testing.assert_allclose(lat.coords[nb] - lat.coords[rows], np.tile(step, (rows.size, 1)), atol=1e-14)
            np.testing.assert_array_equal(lat.neighbors[nb, (s + 3) % 6], rows)

    def test_dirichlet_slots_point_to_boundary_nodes(self) -> None:
        lat = triangle_hex_lattice(8)
        boundary = {tuple(np.round(p, 12)) for p in _boundary_coords(8)}
        for s in range(6):
            for row in np.nonzero(lat.neighbors[:, s] < 0)[0]:
                self.assertIn(tuple(np.round(lat.coords[row] + lat.h * fv.SLOT_DIRECTIONS[s], 12)), boundary)

    def test_slot_offsets_match_slot_directions(self) -> None:
        for (di, dj), direction in zip(fv.LATTICE_SLOTS, fv.SLOT_DIRECTIONS):
            np.testing.assert_allclose([di + dj / 2, dj * _SQRT3 / 2], direction, atol=1e-15)

    def test_arrays_are_read_only(self) -> None:
        lat = triangle_hex_lattice(5)
        for arr in (lat.neighbors, lat.coords, fv.SLOT_DIRECTIONS):
            with self.assertRaises(ValueError):
                arr[0, 0] = 0

    def test_invalid_n(self) -> None:
        for bad, exc in ((2, ValueError), (0, ValueError), (True, TypeError), (16.0, TypeError), ("16", TypeError)):
            with self.subTest(n=bad), self.assertRaises(exc):
                triangle_hex_lattice(bad)


class TestTorusLattice(unittest.TestCase):
    PERIODS = np.array([[1.0, 0.0], [0.0, _SQRT3 / 2]])

    def _reduced(self, d: np.ndarray) -> np.ndarray:
        """Reduce displacements modulo the torus periods into (-1/2, 1/2] x (-sqrt3/4, sqrt3/4]."""
        out = d.copy()
        out[:, 1] -= np.round(out[:, 1] / self.PERIODS[1, 1]) * self.PERIODS[1, 1]
        out[:, 0] -= np.round(out[:, 0])
        return out

    def test_counts_domain_and_coordinates(self) -> None:
        for n in (4, 6, 16):
            with self.subTest(n=n):
                lat = torus_hex_lattice(n)
                self.assertEqual(lat.num_nodes, n * n)
                self.assertEqual(lat.domain, "torus_periodic")
                self.assertTrue(np.all(lat.neighbors >= 0))
                self.assertTrue(np.all((lat.coords[:, 0] >= 0) & (lat.coords[:, 0] < 1)))
                self.assertTrue(np.all((lat.coords[:, 1] >= 0) & (lat.coords[:, 1] < _SQRT3 / 2)))
                self.assertAlmostEqual(lat.num_nodes * lat.cell_area, _SQRT3 / 2, places=12)

    def test_neighbours_are_the_six_lattice_steps_modulo_the_periods(self) -> None:
        for n in (4, 8, 12):
            lat = torus_hex_lattice(n)
            for s in range(6):
                with self.subTest(n=n, slot=s):
                    d = self._reduced(lat.coords[lat.neighbors[:, s]] - lat.coords)
                    np.testing.assert_allclose(d, np.tile(lat.h * fv.SLOT_DIRECTIONS[s], (lat.num_nodes, 1)),
                                               atol=1e-12)
                    np.testing.assert_array_equal(lat.neighbors[lat.neighbors[:, s], (s + 3) % 6],
                                                  np.arange(lat.num_nodes))

    def test_six_distinct_neighbours(self) -> None:
        lat = torus_hex_lattice(6)
        for row in range(lat.num_nodes):
            self.assertEqual(len(set(lat.neighbors[row].tolist()) | {row}), 7)

    def test_even_n_is_required(self) -> None:
        for bad, exc in ((5, ValueError), (2, ValueError), (7, ValueError), (8.0, TypeError)):
            with self.subTest(n=bad), self.assertRaises(exc):
                torus_hex_lattice(bad)


class TestNestedNodeIndex(unittest.TestCase):
    """Section 2, nesting (amendment 2026-11-05, D-T1-2): node (i, j) of N is node (k i, k j) of k N."""

    FACTORIES = (("triangle_dirichlet", triangle_hex_lattice, (3, 5, 8, 16)),
                 ("torus_periodic", torus_hex_lattice, (4, 6, 8, 16)))

    def test_bitwise_nested_coordinates_for_powers_of_two(self):
        for domain, factory, sizes in self.FACTORIES:
            for n in sizes:
                coarse = factory(n)
                for k in (1, 2, 4, 8):
                    with self.subTest(domain=domain, n=n, k=k):
                        fine = factory(k * n)
                        index = nested_node_index(coarse, fine)
                        self.assertEqual(index.dtype, np.int64)
                        self.assertEqual(index.shape, (coarse.num_nodes,))
                        self.assertEqual(len(np.unique(index)), coarse.num_nodes)
                        # Bitwise, not close: h_f = h_c / 2^m and k (i + j/2) are exact.
                        np.testing.assert_array_equal(fine.coords[index], coarse.coords)
                        self.assertFalse(index.flags.writeable)
                        if k == 1:
                            np.testing.assert_array_equal(index, np.arange(coarse.num_nodes))

    def test_injection_of_a_fine_field_is_its_value_at_the_coarse_nodes(self):
        # Metamorphic: a field evaluated on the fine nodes and injected equals the field on the coarse nodes.
        for domain, factory, _ in self.FACTORIES:
            coarse, fine = factory(8), factory(32)

            def field(xy):
                return np.sin(2 * math.pi * xy[:, 0]) * np.cos(4 * math.pi * xy[:, 1] / _SQRT3) + xy[:, 1]

            with self.subTest(domain=domain):
                np.testing.assert_array_equal(field(fine.coords)[nested_node_index(coarse, fine)],
                                              field(coarse.coords))

    def test_neighbours_of_a_coarse_node_are_k_fine_steps_away(self):
        # The fine node k slots along slot s of a nested node is the nested image of its coarse neighbour.
        for domain, factory, _ in self.FACTORIES:
            coarse, fine, k = factory(8), factory(32), 4
            index = nested_node_index(coarse, fine)
            for slot in range(6):
                walk = index.copy()
                for _ in range(k):
                    walk = np.where(walk >= 0, fine.neighbors[np.maximum(walk, 0), slot], -1)
                expected = np.where(coarse.neighbors[:, slot] >= 0, index[np.maximum(coarse.neighbors[:, slot], 0)], -1)
                with self.subTest(domain=domain, slot=slot):
                    # A boundary neighbour on the coarse lattice is a boundary node of the fine walk too.
                    np.testing.assert_array_equal(walk >= 0, expected >= 0)
                    np.testing.assert_array_equal(walk[walk >= 0], expected[expected >= 0])

    def test_refusals(self):
        tri8 = triangle_hex_lattice(8)
        with self.assertRaisesRegex(ValueError, "not a power of two"):
            nested_node_index(tri8, triangle_hex_lattice(24))
        with self.assertRaisesRegex(ValueError, "not a power of two"):
            nested_node_index(torus_hex_lattice(4), torus_hex_lattice(12))
        with self.assertRaisesRegex(ValueError, "not a multiple"):
            nested_node_index(tri8, triangle_hex_lattice(12))
        with self.assertRaisesRegex(ValueError, "not a multiple"):
            nested_node_index(tri8, triangle_hex_lattice(4))      # coarser "fine" lattice
        with self.assertRaisesRegex(ValueError, "different domains"):
            nested_node_index(tri8, torus_hex_lattice(16))
        with self.assertRaises(TypeError):
            nested_node_index(tri8, "triangle_dirichlet")
        forged = HexLattice(n=16, h=1.0 / 16, domain="triangle_dirichlet",
                            coords=np.zeros_like(triangle_hex_lattice(16).coords),
                            neighbors=triangle_hex_lattice(16).neighbors)
        with self.assertRaisesRegex(ValueError, "canonical"):          # lattice contract (W9-F01)
            nested_node_index(tri8, forged)


class TestProlongateLinear(unittest.TestCase):
    """Section 2, prolongation (amendment 2026-11-05, D-T1-2): the P1 interpolant on the coarse triangulation."""

    FACTORIES = (("triangle_dirichlet", triangle_hex_lattice), ("torus_periodic", torus_hex_lattice))

    @staticmethod
    def _parity_oracle(u, coarse, fine):
        """Independent implementation by index parity: even/even nested, else the midpoint of a coarse edge."""
        n = coarse.n
        ci, cj = fv._node_ij(coarse.domain, n)
        fi, fj = fv._node_ij(fine.domain, fine.n)
        table = {(int(i), int(j)): idx for idx, (i, j) in enumerate(zip(ci, cj))}

        def value(i, j):
            if coarse.domain == "torus_periodic":      # (i, j) ~ (i + n, j) ~ (i - n/2, j + n)
                while j >= n:
                    i, j = i - n // 2, j - n
                while j < 0:
                    i, j = i + n // 2, j + n
                return u[table[(i % n, j)]]
            return u[table[(i, j)]] if (i, j) in table else 0.0    # Dirichlet boundary node

        out = np.empty(fine.num_nodes)
        for f, (ii, jj) in enumerate(zip(fi, fj)):
            ii, jj = int(ii), int(jj)
            if ii % 2 == 0 and jj % 2 == 0:
                out[f] = value(ii // 2, jj // 2)
            elif ii % 2 == 1 and jj % 2 == 0:
                out[f] = 0.5 * (value(ii // 2, jj // 2) + value(ii // 2 + 1, jj // 2))
            elif ii % 2 == 0:
                out[f] = 0.5 * (value(ii // 2, jj // 2) + value(ii // 2, jj // 2 + 1))
            else:
                out[f] = 0.5 * (value(ii // 2, jj // 2 + 1) + value(ii // 2 + 1, jj // 2))
        return out

    def test_matches_the_parity_oracle_bitwise(self):
        rng = np.random.default_rng(0)
        for domain, factory in self.FACTORIES:
            for n in (4, 8, 16):
                coarse, fine = factory(n), factory(2 * n)
                u = rng.standard_normal(coarse.num_nodes)
                with self.subTest(domain=domain, n=n):
                    np.testing.assert_array_equal(prolongate_linear(u, coarse, fine),
                                                  self._parity_oracle(u, coarse, fine))

    def test_nested_nodes_keep_their_values_and_k4_is_the_iterated_interpolant(self):
        rng = np.random.default_rng(1)
        for domain, factory in self.FACTORIES:
            coarse, mid, fine = factory(8), factory(16), factory(32)
            u = rng.standard_normal(coarse.num_nodes)
            direct = prolongate_linear(u, coarse, fine)
            with self.subTest(domain=domain):
                np.testing.assert_array_equal(direct[nested_node_index(coarse, fine)], u)
                # Linear interpolation of a linear function changes nothing: the k = 4 interpolant restricted
                # to the 2N nodes is the k = 2 interpolant, bitwise.
                np.testing.assert_array_equal(direct[nested_node_index(mid, fine)], prolongate_linear(u, coarse, mid))
                np.testing.assert_array_equal(prolongate_linear(u, coarse, coarse), u)

    def test_second_order_for_a_smooth_field(self):
        def triangle_field(xy):          # vanishes on all three edges of the unit triangle
            x, y = xy[:, 0], xy[:, 1] / _SQRT3
            return x * xy[:, 1] * (1.0 - x - y) * (x - y)

        def torus_field(xy):
            return np.sin(2 * math.pi * xy[:, 0]) * np.cos(4 * math.pi * xy[:, 1] / _SQRT3)

        for domain, factory, field in (("triangle_dirichlet", triangle_hex_lattice, triangle_field),
                                       ("torus_periodic", torus_hex_lattice, torus_field)):
            errors = []
            for n in (8, 16, 32, 64):
                coarse, fine = factory(n), factory(2 * n)
                truth = field(fine.coords)
                errors.append(np.linalg.norm(prolongate_linear(field(coarse.coords), coarse, fine) - truth)
                              / np.linalg.norm(truth))
            with self.subTest(domain=domain):
                for coarse_e, fine_e in zip(errors, errors[1:]):
                    self.assertGreater(coarse_e / fine_e, 3.8)
                    self.assertLess(coarse_e / fine_e, 4.2)

    def test_boundary_edges_interpolate_to_zero(self):
        # Triangle: a fine node between an interior and a boundary coarse node gets half the interior value;
        # the three corner-adjacent fine nodes (both ends on the boundary) get 0.
        coarse, fine = triangle_hex_lattice(4), triangle_hex_lattice(8)     # coarse: 3 interior nodes
        u = np.array([2.0, 4.0, 6.0])
        out = prolongate_linear(u, coarse, fine)
        fi, fj = fv._node_ij("triangle_dirichlet", 8)
        corner = [k for k, (i, j) in enumerate(zip(fi, fj)) if (i, j) in ((1, 1), (6, 1), (1, 6))]
        self.assertEqual(len(corner), 3)
        np.testing.assert_array_equal(out[corner], 0.0)
        self.assertEqual(sorted(set(np.round(out, 12))), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    def test_refusals(self):
        tri8, tri16 = triangle_hex_lattice(8), triangle_hex_lattice(16)
        with self.assertRaises(ValueError):
            prolongate_linear(np.zeros(tri8.num_nodes), tri8, triangle_hex_lattice(24))
        with self.assertRaises(ValueError):
            prolongate_linear(np.zeros(tri8.num_nodes), tri8, torus_hex_lattice(16))
        with self.assertRaises(ValueError):
            prolongate_linear(np.zeros(tri16.num_nodes), tri8, tri16)         # wrong field length
        with self.assertRaises(ValueError):
            prolongate_linear(np.full(tri8.num_nodes, np.nan), tri8, tri16)
        with self.assertRaises(TypeError):
            prolongate_linear(np.zeros(tri8.num_nodes), "triangle_dirichlet", tri16)


class TestOperator(unittest.TestCase):
    def test_weight_comes_from_the_engine(self) -> None:
        lat = triangle_hex_lattice(6)
        u = np.linspace(-1.0, 2.0, lat.num_nodes)
        with mock.patch.object(fv._engine(), "hex_laplacian_stencil_weight", return_value=1.0) as weight:
            unit = apply_hex_laplacian(u, lat)
        weight.assert_called_once_with(lat.h)
        expected = np.where(lat.neighbors >= 0, u[np.clip(lat.neighbors, 0, None)], 0.0).sum(1) - 6 * u
        np.testing.assert_allclose(unit, expected, rtol=0, atol=0)
        np.testing.assert_allclose(apply_hex_laplacian(u, lat), unit * 2 / (3 * lat.h**2), rtol=1e-14)

    def test_scalar_and_unit_conductance_paths_agree(self) -> None:
        for lat in (triangle_hex_lattice(11), torus_hex_lattice(10)):
            u = np.random.default_rng(1).standard_normal(lat.num_nodes)
            ones = np.ones(lat.neighbors.shape)
            with self.subTest(domain=lat.domain):
                np.testing.assert_allclose(apply_hex_laplacian(u, lat, ones), apply_hex_laplacian(u, lat), rtol=1e-12,
                                           atol=1e-9)
                np.testing.assert_allclose(apply_hex_laplacian(u, lat, 2.5), 2.5 * apply_hex_laplacian(u, lat),
                                           rtol=1e-14)
                diag, off = assemble_hex_operator(lat, ones)
                nb = np.clip(lat.neighbors, 0, None)
                np.testing.assert_allclose(diag * u + (off * u[nb]).sum(1), apply_hex_laplacian(u, lat), rtol=1e-12,
                                           atol=1e-9)

    def test_operator_is_symmetric_and_conservative_on_the_torus(self) -> None:
        lat = torus_hex_lattice(12)
        c = edge_conductances(lat, _smooth_kappa)
        rng = np.random.default_rng(2)
        u, v = rng.standard_normal((2, lat.num_nodes))
        for kappa in (1.0, c):
            lu, lv = apply_hex_laplacian(u, lat, kappa), apply_hex_laplacian(v, lat, kappa)
            self.assertAlmostEqual(float(v @ lu), float(u @ lv), delta=1e-9 * abs(float(v @ lu)))
            self.assertLess(abs(float(lu.sum())), 1e-10 * float(np.abs(lu).sum()))

    def test_field_and_lattice_contract(self) -> None:
        lat = triangle_hex_lattice(5)
        with self.assertRaises(ValueError):
            apply_hex_laplacian(np.zeros(lat.num_nodes + 1), lat)
        with self.assertRaises(ValueError):
            apply_hex_laplacian(np.full(lat.num_nodes, np.nan), lat)
        with self.assertRaises(TypeError):
            apply_hex_laplacian(np.zeros(lat.num_nodes), object())
        with self.assertRaises(ValueError):
            apply_hex_laplacian(np.zeros(lat.num_nodes), lat, 0.0)
        with self.assertRaises(TypeError):
            apply_hex_laplacian(np.zeros(lat.num_nodes), lat, "1")


class TestEdgeConductances(unittest.TestCase):
    def test_values_are_kappa_at_the_edge_midpoints(self) -> None:
        lat = triangle_hex_lattice(13)
        c = edge_conductances(lat, _smooth_kappa)
        for s in range(6):
            with self.subTest(slot=s):
                midpoints = lat.coords + 0.5 * lat.h * fv.SLOT_DIRECTIONS[s]
                np.testing.assert_allclose(c[:, s], _smooth_kappa(midpoints), rtol=1e-14)

    def test_exact_symmetry_and_read_only(self) -> None:
        for lat in (triangle_hex_lattice(17), torus_hex_lattice(14)):
            c = edge_conductances(lat, _smooth_kappa)
            for s in range(3):
                rows = np.nonzero(lat.neighbors[:, s] >= 0)[0]
                np.testing.assert_array_equal(c[rows, s], c[lat.neighbors[rows, s], s + 3])
            with self.assertRaises(ValueError):
                c[0, 0] = 1.0

    def test_invalid_kappa_is_rejected(self) -> None:
        lat = triangle_hex_lattice(7)
        for bad in (lambda xy: np.zeros(len(xy)), lambda xy: -np.ones(len(xy)),
                    lambda xy: np.full(len(xy), np.nan), lambda xy: np.ones(len(xy) + 1)):
            with self.assertRaises(ValueError):
                edge_conductances(lat, bad)
        with self.assertRaises(TypeError):
            edge_conductances(lat, 1.0)

    def test_asymmetric_or_malformed_arrays_are_rejected(self) -> None:
        lat = triangle_hex_lattice(7)
        c = np.array(edge_conductances(lat, _smooth_kappa))
        row = int(np.nonzero(lat.neighbors[:, 0] >= 0)[0][0])
        c[row, 0] *= 1.0 + 1e-15
        u = np.ones(lat.num_nodes)
        with self.assertRaisesRegex(ValueError, "symmetric"):
            apply_hex_laplacian(u, lat, c)
        with self.assertRaisesRegex(ValueError, "symmetric"):
            assemble_hex_operator(lat, c)
        with self.assertRaises(ValueError):
            apply_hex_laplacian(u, lat, np.ones((lat.num_nodes, 5)))
        with self.assertRaises(ValueError):
            apply_hex_laplacian(u, lat, np.full(lat.neighbors.shape, np.inf))

    def test_non_positive_conductance_arrays_are_rejected(self) -> None:
        # Codex P2 on #61: finite + symmetric is not enough; c <= 0 is
        # anti-diffusive and breaks the SPD claim of Crank-Nicolson.
        lat = triangle_hex_lattice(7)
        base = np.array(edge_conductances(lat, _smooth_kappa))
        row = int(np.nonzero(lat.neighbors[:, 0] >= 0)[0][0])
        partner = int(lat.neighbors[row, 0])
        one_zero = base.copy()
        one_zero[row, 0] = one_zero[partner, 3] = 0.0
        boundary_negative = base.copy()
        boundary_row = int(np.nonzero(lat.neighbors[:, 0] < 0)[0][0])
        boundary_negative[boundary_row, 0] = -1.0
        u = np.ones(lat.num_nodes)
        for name, c in (("all negative", -base), ("one symmetric zero edge", one_zero),
                        ("negative Dirichlet slot", boundary_negative)):
            with self.subTest(case=name):
                with self.assertRaisesRegex(ValueError, "> 0"):
                    apply_hex_laplacian(u, lat, c)
                with self.assertRaisesRegex(ValueError, "> 0"):
                    assemble_hex_operator(lat, c)
                with self.assertRaisesRegex(ValueError, "> 0"):
                    crank_nicolson_heat(u, lat, kappa=c, dt=1e-3, steps=1)


class TestPositivityGateIssue60(unittest.TestCase):
    def test_bound_matches_the_engine_positivity_contract(self) -> None:
        engine = fv._engine()
        for n in (8, 16, 33):
            for kappa in (1.0, 0.3, 7.5):
                with self.subTest(n=n, kappa=kappa):
                    lat = triangle_hex_lattice(n)
                    dt = positivity_max_dt(*assemble_hex_operator(lat, kappa))
                    ref = engine.hex_positivity_max_dt(lat.h, kappa)
                    self.assertLessEqual(abs(dt - ref), 4 * np.finfo(float).eps * ref)

    def test_variable_kappa_bound_is_row_dependent(self) -> None:
        lat = triangle_hex_lattice(20)
        c = edge_conductances(lat, _smooth_kappa)
        diag, off = assemble_hex_operator(lat, c)
        w = 2 / (3 * lat.h**2)
        expected = 1.0 / float(np.max(w * c.sum(1)))
        self.assertAlmostEqual(positivity_max_dt(diag, off), expected, delta=1e-14 * expected)

    def test_sign_structure_violations_raise(self) -> None:
        diag, off = assemble_hex_operator(triangle_hex_lattice(6))
        bad_off = off.copy()
        bad_off[0, 0] = -1e-9
        with self.assertRaisesRegex(ValueError, "M-matrix"):
            positivity_max_dt(diag, bad_off)
        bad_diag = diag.copy()
        bad_diag[-1] = 0.0
        with self.assertRaisesRegex(ValueError, "diagonal"):
            positivity_max_dt(bad_diag, off)
        with self.assertRaises(ValueError):
            positivity_max_dt(diag, off[:-1])
        with self.assertRaises(ValueError):
            positivity_max_dt(np.array([]), np.zeros((0, 6)))
        with self.assertRaises(ValueError):
            positivity_max_dt(diag, np.full(off.shape, np.nan))

    def test_bound_is_safe_in_binary64(self) -> None:
        diag, off = assemble_hex_operator(triangle_hex_lattice(27), 3.3)
        dt = positivity_max_dt(diag, off)
        self.assertGreaterEqual(1.0 + dt * float(np.min(diag)), 0.0)

    def test_positive_data_stays_non_negative_at_the_bound(self) -> None:
        for lat in (triangle_hex_lattice(16), torus_hex_lattice(16)):
            rng = np.random.default_rng(0)
            u0 = rng.random(lat.num_nodes)
            u0[rng.random(lat.num_nodes) < 0.5] = 0.0  # rough, non-smooth data
            for kappa in (2.0, edge_conductances(lat, _smooth_kappa)):
                with self.subTest(domain=lat.domain, scalar=not isinstance(kappa, np.ndarray)):
                    dt = positivity_max_dt(*assemble_hex_operator(lat, kappa))
                    u = explicit_euler_heat(u0, lat, kappa=kappa, dt=dt, steps=200)
                    self.assertGreaterEqual(float(u.min()), 0.0)
                    self.assertLessEqual(float(u.max()), float(u0.max()))

    def test_mass_is_conserved_on_the_torus(self) -> None:
        lat = torus_hex_lattice(16)
        c = edge_conductances(lat, _smooth_kappa)
        u0 = np.random.default_rng(3).random(lat.num_nodes)
        dt = positivity_max_dt(*assemble_hex_operator(lat, c))
        u = explicit_euler_heat(u0, lat, kappa=c, dt=dt, steps=100)
        self.assertAlmostEqual(float(u.sum()), float(u0.sum()), delta=1e-10 * float(u0.sum()))

    def test_step_above_the_bound_is_refused(self) -> None:
        lat = triangle_hex_lattice(16)
        u0 = np.ones(lat.num_nodes)
        bound = positivity_max_dt(*assemble_hex_operator(lat))
        with self.assertRaisesRegex(ValueError, "positivity bound"):
            explicit_euler_heat(u0, lat, kappa=1.0, dt=bound * (1 + 1e-9), steps=1)
        # Without the positivity requirement the engine's sharp L2 bound applies.
        u = explicit_euler_heat(u0, lat, kappa=1.0, dt=bound * 1.2, steps=3, require_positivity=False)
        self.assertTrue(np.all(np.isfinite(u)))
        l2 = fv._engine().hex_cfl_max_dt(lat.h, 1.0, safety=1.0)
        with self.assertRaisesRegex(ValueError, "L2 stability bound"):
            explicit_euler_heat(u0, lat, kappa=1.0, dt=l2 * (1 + 1e-9), steps=1, require_positivity=False)
        c = edge_conductances(lat, _smooth_kappa)
        with self.assertRaisesRegex(ValueError, "require_positivity=True"):
            explicit_euler_heat(u0, lat, kappa=c, dt=bound / 10, steps=1, require_positivity=False)

    def test_single_positive_node_shows_the_bound_is_sharp(self) -> None:
        lat = triangle_hex_lattice(16)
        diag, off = assemble_hex_operator(lat)
        bound = positivity_max_dt(diag, off)
        u0 = np.zeros(lat.num_nodes)
        u0[lat.num_nodes // 2] = 1.0
        nb = np.clip(lat.neighbors, 0, None)
        above = u0 + 1.01 * bound * (diag * u0 + (off * u0[nb]).sum(1))
        self.assertLess(float(above.min()), 0.0)  # the bound is necessary, not only sufficient

    def test_euler_converges_first_order_in_time(self) -> None:
        lat = triangle_hex_lattice(16)
        k = 2 * math.pi * np.array([1.0, 1 / _SQRT3])  # Lame fundamental, exact discrete eigenvector
        group = [np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]) for t in (0, 2 * math.pi / 3,
                                                                                            4 * math.pi / 3)]
        phi = sum(np.sin(lat.coords @ (g @ k)) for g in group)
        phi -= sum(np.sin(lat.coords @ (g @ np.array([k[0], -k[1]]))) for g in group)
        lam_h = -float(phi @ apply_hex_laplacian(phi, lat)) / float(phi @ phi)
        np.testing.assert_allclose(apply_hex_laplacian(phi, lat), -lam_h * phi, atol=1e-9 * lam_h)
        t_final = 0.02
        dt0 = fv._engine().hex_positivity_max_dt(lat.h, 1.0)
        errors = []
        for k_level in range(3):
            steps = math.ceil(t_final / dt0) * 2**k_level
            u = explicit_euler_heat(phi, lat, kappa=1.0, dt=t_final / steps, steps=steps)
            errors.append(np.linalg.norm(u - math.exp(-lam_h * t_final) * phi))
        for coarse, fine in zip(errors, errors[1:]):
            self.assertAlmostEqual(math.log2(coarse / fine), 1.0, delta=0.05)

    def test_euler_argument_contract(self) -> None:
        lat = triangle_hex_lattice(5)
        u0 = np.zeros(lat.num_nodes)
        for kwargs, exc in (({"kappa": 0.0, "dt": 1e-3, "steps": 1}, ValueError),
                            ({"kappa": 1.0, "dt": -1e-3, "steps": 1}, ValueError),
                            ({"kappa": 1.0, "dt": 1e-3, "steps": -1}, ValueError),
                            ({"kappa": 1.0, "dt": 1e-3, "steps": 1.5}, TypeError),
                            ({"kappa": 1.0, "dt": 1e-3, "steps": True}, TypeError),
                            ({"kappa": 1.0, "dt": 1e-3, "steps": 1, "require_positivity": 1}, TypeError)):
            with self.subTest(kwargs=kwargs), self.assertRaises(exc):
                explicit_euler_heat(u0, lat, **kwargs)


def _lame_fundamental(lat):
    """Lame mode (1,1,sin) on the triangle lattice and its discrete eigenvalue (exact eigenvector)."""
    k = 2 * math.pi * np.array([1.0, 1 / _SQRT3])
    rotations = [np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
                 for t in (0, 2 * math.pi / 3, 4 * math.pi / 3)]
    phi = sum(np.sin(lat.coords @ (g @ k)) for g in rotations)
    phi -= sum(np.sin(lat.coords @ (g @ np.array([k[0], -k[1]]))) for g in rotations)
    lam_h = 16 / (3 * lat.h**2) * math.sin(math.pi * lat.h) ** 2
    return phi, lam_h


class TestCrankNicolson(unittest.TestCase):
    def test_one_step_factor_on_exact_eigenvectors(self) -> None:
        tri = triangle_hex_lattice(24)
        phi, lam_h = _lame_fundamental(tri)
        torus = torus_hex_lattice(24)
        k = 2 * math.pi * np.array([1.0, 2 / _SQRT3])
        wave = np.cos(torus.coords @ k)
        lam_t = 8 / (3 * torus.h**2) * sum(math.sin(torus.h * float(k @ fv.SLOT_DIRECTIONS[s]) / 2) ** 2
                                           for s in range(3))
        for lat, mode, lam in ((tri, phi, lam_h), (torus, wave, lam_t)):
            for dt in (1e-4, 1e-2):
                with self.subTest(domain=lat.domain, dt=dt):
                    u, info = crank_nicolson_heat(mode, lat, kappa=1.0, dt=dt, steps=5)
                    factor = (1 - dt * lam / 2) / (1 + dt * lam / 2)
                    np.testing.assert_allclose(u, factor**5 * mode, atol=1e-10 * np.max(np.abs(mode)))
                    self.assertEqual(info["steps"], 5)
                    self.assertLessEqual(info["max_relative_residual"], 1e-12)

    def test_second_order_in_time(self) -> None:
        lat = triangle_hex_lattice(16)
        phi, lam_h = _lame_fundamental(lat)
        t_final = 0.02
        errors = []
        for steps in (4, 8, 16, 32):
            u, _ = crank_nicolson_heat(phi, lat, kappa=1.0, dt=t_final / steps, steps=steps)
            errors.append(np.linalg.norm(u - math.exp(-lam_h * t_final) * phi))
        orders = [math.log2(a / b) for a, b in zip(errors, errors[1:])]
        for order in orders[-2:]:
            self.assertAlmostEqual(order, 2.0, delta=0.05)

    def test_unconditionally_l2_stable_and_conservative(self) -> None:
        lat = torus_hex_lattice(16)
        c = edge_conductances(lat, _smooth_kappa)
        u0 = np.random.default_rng(7).standard_normal(lat.num_nodes)
        dt = 100 * positivity_max_dt(*assemble_hex_operator(lat, c))  # far beyond any explicit bound
        u, info = crank_nicolson_heat(u0, lat, kappa=c, dt=dt, steps=20)
        self.assertLessEqual(np.linalg.norm(u), np.linalg.norm(u0))
        self.assertAlmostEqual(float(u.sum()), float(u0.sum()), delta=1e-9 * float(np.abs(u0).sum()))
        self.assertGreater(info["cg_iterations"], 0)

    def test_zero_steps_and_contract(self) -> None:
        lat = triangle_hex_lattice(6)
        u0 = np.arange(lat.num_nodes, dtype=float)
        u, info = crank_nicolson_heat(u0, lat, kappa=1.0, dt=1e-3, steps=0)
        np.testing.assert_array_equal(u, u0)
        self.assertEqual(info, {"steps": 0, "cg_iterations": 0, "max_relative_residual": 0.0})
        for kwargs, exc in (({"kappa": 1.0, "dt": 0.0, "steps": 1}, ValueError),
                            ({"kappa": 1.0, "dt": 1e-3, "steps": -1}, ValueError),
                            ({"kappa": 1.0, "dt": 1e-3, "steps": 1.5}, TypeError),
                            ({"kappa": 1.0, "dt": 1e-3, "steps": True}, TypeError),
                            ({"kappa": -1.0, "dt": 1e-3, "steps": 1}, ValueError)):
            with self.subTest(kwargs=kwargs), self.assertRaises(exc):
                crank_nicolson_heat(u0, lat, **kwargs)


class TestTimeStepperInputs(unittest.TestCase):
    """Shape, finiteness and magnitude of u0, for both time steppers."""

    def setUp(self) -> None:
        self.lat = triangle_hex_lattice(8)
        self.u0 = 1.0 + np.random.default_rng(11).random(self.lat.num_nodes)
        self.steppers = {
            "euler": lambda u: explicit_euler_heat(u, self.lat, kappa=1.0, dt=1e-3, steps=5),
            "crank_nicolson": lambda u: crank_nicolson_heat(u, self.lat, kappa=1.0, dt=1e-3, steps=5)[0],
        }

    def test_a_column_or_a_batch_is_not_a_field(self) -> None:
        for name, step in self.steppers.items():
            for u in (self.u0[:, None], self.u0[None], self.u0[:1]):
                with self.subTest(stepper=name, shape=u.shape), self.assertRaisesRegex(ValueError, "must have shape"):
                    step(u)

    def test_non_finite_values_are_refused(self) -> None:
        for name, step in self.steppers.items():
            for bad in (np.nan, np.inf, -np.inf):
                u = self.u0.copy()
                u[3] = bad
                with self.subTest(stepper=name, bad=bad), self.assertRaisesRegex(ValueError, "u0 must be finite"):
                    step(u)

    def test_the_schemes_are_linear_at_extreme_finite_scales(self) -> None:
        for name, step in self.steppers.items():
            reference = step(self.u0)
            for scale in (1e-300, 1e300):
                with self.subTest(stepper=name, scale=scale):
                    try:
                        got = step(scale * self.u0)
                    except (ValueError, ConvergenceError) as exc:
                        self.fail(f"a representable result was refused: {exc}")
                    np.testing.assert_allclose(got / scale, reference, rtol=1e-11)

    def test_an_overflowing_operator_is_refused(self) -> None:
        # u0 is finite and the exact result is too (a stable step does not grow it), but L_c u overflows.
        for name, step in self.steppers.items():
            for scale in (1e306, 5e307):
                with self.subTest(stepper=name, scale=scale), np.errstate(all="ignore"):
                    self.assertTrue(np.all(np.isfinite(scale * self.u0)))
                    with self.assertRaises(ValueError):
                        step(scale * self.u0)


class TestConjugateGradient(unittest.TestCase):
    @staticmethod
    def _spd(n: int, seed: int) -> np.ndarray:
        a = np.random.default_rng(seed).standard_normal((n, n))
        return a @ a.T + n * np.eye(n)

    def test_solves_a_dense_spd_system(self) -> None:
        a = self._spd(40, 0)
        b = np.random.default_rng(1).standard_normal(40)
        x, info = conjugate_gradient(lambda v: a @ v, b, rtol=1e-13, maxiter=400)
        np.testing.assert_allclose(x, np.linalg.solve(a, b), rtol=1e-10, atol=1e-12)
        self.assertLessEqual(info["relative_residual"], 1e-13)
        self.assertLessEqual(np.linalg.norm(b - a @ x), 2e-13 * np.linalg.norm(b))
        self.assertGreater(info["iterations"], 0)

    def test_warm_start_converges_with_fewer_iterations(self) -> None:
        a = self._spd(50, 3)
        b = np.random.default_rng(4).standard_normal(50)
        cold, info_cold = conjugate_gradient(lambda v: a @ v, b, rtol=1e-12, maxiter=500)
        near = cold + 1e-6 * np.random.default_rng(5).standard_normal(50)
        warm, info_warm = conjugate_gradient(lambda v: a @ v, b, rtol=1e-12, maxiter=500, x0=near)
        np.testing.assert_allclose(warm, cold, rtol=1e-9, atol=1e-11)
        self.assertLess(info_warm["iterations"], info_cold["iterations"])
        exact = np.linalg.solve(a, b)
        _, info_done = conjugate_gradient(lambda v: a @ v, b, rtol=1e-8, maxiter=5, x0=exact)
        self.assertEqual(info_done["iterations"], 0)
        with self.assertRaises(ValueError):
            conjugate_gradient(lambda v: a @ v, b, rtol=1e-8, maxiter=5, x0=np.ones(49))

    def test_zero_rhs_returns_zero_without_iterations(self) -> None:
        x, info = conjugate_gradient(lambda v: v, np.zeros(5), rtol=1e-10, maxiter=1)
        self.assertEqual(info, {"iterations": 0, "relative_residual": 0.0})
        self.assertTrue(np.all(x == 0.0))

    def test_indefinite_operator_raises(self) -> None:
        a = np.diag([1.0, -1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "not SPD"):
            conjugate_gradient(lambda v: a @ v, np.array([0.0, 1.0, 0.0]), rtol=1e-10, maxiter=10)

    def test_non_convergence_raises(self) -> None:
        a = self._spd(60, 2)
        with self.assertRaises(ConvergenceError):
            conjugate_gradient(lambda v: a @ v, np.ones(60), rtol=1e-14, maxiter=2)

    @staticmethod
    def _poisson(n: int):
        lat = triangle_hex_lattice(n)
        diag, off = assemble_hex_operator(lat, edge_conductances(lat, _smooth_kappa))

        def apply_a(v: np.ndarray) -> np.ndarray:
            return -fv._apply_assembled(diag, off, lat.neighbors, v)

        return lat, apply_a

    def test_stopping_rule_is_decided_on_the_true_residual(self) -> None:
        # spec section 5: ||b - A x||_2 <= rtol ||b||_2. On these systems the
        # recursive residual passes 1e-13 while the true one is still above it
        # (measured with the old rule: 1.12e-13 and 1.34e-13).
        lat, apply_a = self._poisson(48)
        x_coord, y_coord = lat.coords[:, 0], lat.coords[:, 1]
        for name, b in (("ones", np.ones(lat.num_nodes)),
                        ("sin", np.sin(np.pi * x_coord) * np.sin(2 * np.pi * y_coord) + 1.0)):
            with self.subTest(rhs=name):
                x, info = conjugate_gradient(apply_a, b, rtol=1e-13, maxiter=10 * lat.num_nodes + 100)
                true_relative = float(np.linalg.norm(b - apply_a(x)) / np.linalg.norm(b))
                self.assertLessEqual(true_relative, 1e-13)
                self.assertAlmostEqual(info["relative_residual"] / true_relative, 1.0, places=9)

    def test_stagnating_true_residual_raises_with_the_best_iterate(self) -> None:
        # rtol = 1e-15 lies below the binary64 floor of ||b - A x|| here.
        lat, apply_a = self._poisson(48)
        b = np.ones(lat.num_nodes)
        maxiter = 10 * lat.num_nodes + 100
        with self.assertRaisesRegex(ConvergenceError, "stagnated") as caught:
            conjugate_gradient(apply_a, b, rtol=1e-15, maxiter=maxiter)
        exc = caught.exception
        self.assertLess(exc.iterations, maxiter)
        best_true = float(np.linalg.norm(b - apply_a(exc.best)) / np.linalg.norm(b))
        self.assertAlmostEqual(exc.best_relative_residual / best_true, 1.0, places=9)
        self.assertGreater(exc.best_relative_residual, 1e-15)

    def test_fifty_checks_without_a_new_minimum_end_the_solve(self) -> None:
        # An operator that is the identity where CG asks for A p and answers a constant where CG asks for the true
        # residual: every number below is a power of two or a sum of two, so the run is the same on every machine.
        # Check 1 finds the residual 2^-10 (the first minimum), checks 2 to 51 find it again: 50 without a new one.
        calls = []

        def apply_a(v: np.ndarray) -> np.ndarray:
            calls.append(v.copy())
            return v.copy() if len(calls) % 2 else np.array([0.5 - 2.0**-11])

        with self.assertRaises(ConvergenceError) as caught:
            conjugate_gradient(apply_a, np.array([1.0]), rtol=2.0**-20, maxiter=1000)
        exc = caught.exception
        self.assertEqual(str(exc), "conjugate_gradient: true residual stagnated at 9.766e-04 > "
                                   "rtol=9.5367431640625e-07 (no new minimum in 50 checks, 51 iterations)")
        self.assertEqual((exc.iterations, len(calls), exc.best_relative_residual), (51, 102, 2.0**-10))
        np.testing.assert_array_equal(exc.best, [1.0])  # the first iterate: an equal residual is no new minimum

    def test_the_cheap_check_and_the_true_residual_use_the_same_scale(self) -> None:
        # A = diag(1, 2), b = ones: after one step the residual is a third of ||b||, after two it is rounding.
        # The solver scales b so that its largest entry is 0.5; then ||b|| is below 1 for two entries and above 1
        # for eight. A tolerance times ||b|| and one divided by it part there, in opposite directions.
        for copies, rtol, iterations in ((1, 0.25, 2), (4, 0.5, 1)):
            with self.subTest(entries=2 * copies):
                diagonal, calls = np.repeat([1.0, 2.0], copies), []

                def apply_a(v: np.ndarray, diagonal: np.ndarray = diagonal, calls: list = calls) -> np.ndarray:
                    calls.append(1)
                    return diagonal * v

                x, info = conjugate_gradient(apply_a, np.ones(2 * copies), rtol=rtol, maxiter=50)
                self.assertEqual(info["iterations"], iterations)
                self.assertEqual(len(calls), iterations + 1)       # A p per step, and the true residual once
                self.assertLessEqual(info["relative_residual"], rtol)
                expected = 1.0 / diagonal if iterations == 2 else np.full(2 * copies, 2.0 / 3.0)
                np.testing.assert_allclose(x, expected, rtol=1e-14)

    def test_unrepresentable_rhs_norm_is_solved_by_exact_rescaling(self) -> None:
        # Codex P2 on #61: ||b||_2 of finite entries can overflow (1e200 -> inf:
        # x = 0 after 0 iterations with a NaN residual) or underflow (1e-200 ->
        # 0: the zero vector returned as "converged").
        a = self._spd(30, 7)
        v = np.random.default_rng(8).standard_normal(30)
        x_ref, info_ref = conjugate_gradient(lambda w: a @ w, v, rtol=1e-12, maxiter=300)
        for scale in (2.0**700, 1e200, 1e-200, 2.0**-1000):
            with self.subTest(scale=scale):
                b = scale * v
                self.assertTrue(np.all(np.isfinite(b)) and np.all(b != 0.0))
                try:
                    x, info = conjugate_gradient(lambda w: a @ w, b, rtol=1e-12, maxiter=300)
                except Exception as exc:  # the solve itself is the contract under test
                    self.fail(f"finite b of scale {scale!r} is not solved: {type(exc).__name__}: {exc}")
                self.assertGreater(info["iterations"], 0)
                self.assertTrue(math.isfinite(info["relative_residual"]))
                self.assertLessEqual(info["relative_residual"], 1e-12)
                np.testing.assert_allclose(x / scale, x_ref, rtol=1e-12, atol=0.0)
                if math.frexp(scale)[0] == 0.5:  # exact power of two: bit-identical to the unscaled solve
                    self.assertTrue(np.array_equal(x, scale * x_ref))
                    self.assertEqual(info, info_ref)

    def test_solution_outside_binary64_raises(self) -> None:
        # A = 1e-300 I, b = 1e10: x = 1e310 overflows; x = 1e-320 would be subnormal.
        b = np.full(4, 1e10)
        with self.assertRaisesRegex(ConvergenceError, "not representable"):
            conjugate_gradient(lambda w: 1e-300 * w, b, rtol=1e-12, maxiter=10)
        with self.assertRaisesRegex(ConvergenceError, "not representable"):
            conjugate_gradient(lambda w: 1e300 * w, np.full(4, 1e-20), rtol=1e-12, maxiter=10)
        with self.assertRaisesRegex(ValueError, "x0 is not representable"):
            conjugate_gradient(lambda w: w, np.full(4, 1e-300), rtol=1e-12, maxiter=10, x0=np.full(4, 1e300))

    def test_true_residual_norm_does_not_underflow(self) -> None:
        # Codex P2 on #61 @266900e: A = diag(1, 2), b = [1, 1e-200], rtol = 1e-250.
        # After one step the residual is ~5e-201 (scaled system), r . r underflows
        # to 0 and the old rule returned "converged" with relative_residual 0.
        a = np.diag([1.0, 2.0])
        b = np.array([1.0, 1e-200])
        try:
            x, info = conjugate_gradient(lambda v: a @ v, b, rtol=1e-250, maxiter=10)
        except Exception as exc:  # any other exception type is a failed contract, not a crash
            self.assertIsInstance(exc, ConvergenceError, f"{type(exc).__name__}: {exc}")
            self.assertIn("below the binary64 range", str(exc))
            true_relative = float(np.linalg.norm(b - a @ exc.best) / np.linalg.norm(b))
            self.assertGreater(exc.best_relative_residual, 1e-250)
            self.assertGreaterEqual(true_relative, 0.0)
        else:
            true = b - a @ x
            scale = float(np.max(np.abs(true)))
            true_relative = 0.0 if scale == 0.0 else scale * float(np.linalg.norm(true / scale)) / float(
                np.linalg.norm(b))
            self.fail(f"reported convergence (relative_residual={info['relative_residual']!r}) although the "
                      f"true relative residual is {true_relative!r} > rtol 1e-250")

    def test_an_underflow_seen_by_the_true_residual_only_is_not_convergence(self) -> None:
        # The recursive residual is exactly 0 after one step; the true one is 1e-200 (r . r
        # underflows) because the operator answers its second call differently, as a
        # rounded one may. Without this exit the next step calls the operator "not SPD".
        calls = []

        def apply_a(v):
            calls.append(v.copy())
            return v if len(calls) == 1 else v + np.array([0.0, 1e-200 * v[0]])

        with self.assertRaisesRegex(ConvergenceError, "below the binary64 range") as caught:
            conjugate_gradient(apply_a, np.array([1.0, 0.0]), rtol=1e-250, maxiter=10)
        self.assertEqual(caught.exception.iterations, 1)
        self.assertEqual(caught.exception.best.tolist(), [1.0, 0.0])
        self.assertAlmostEqual(caught.exception.best_relative_residual / 1e-200, 1.0, places=12)

    def test_scaled_norm_agrees_bitwise_with_the_unscaled_one_in_range(self) -> None:
        # The pre-check and the true-residual decision keep their old arithmetic
        # wherever r . r is safely in range, so converged solves are unchanged.
        v = np.random.default_rng(3).standard_normal(500)
        for scale in (1.0, 2.0**-300, 2.0**-440):
            with self.subTest(scale=scale):
                w = scale * v
                squared = float(w @ w)
                self.assertGreaterEqual(squared, fv._CG_SAFE_SQUARED_NORM)
                self.assertEqual(fv._norm2(w, squared), math.sqrt(squared))
        tiny = 2.0**-600 * v  # r . r underflows: the scaled norm takes over
        self.assertEqual(float(tiny @ tiny), 0.0)
        self.assertEqual(fv._norm2(tiny, 0.0), math.ldexp(float(np.linalg.norm(v)), -600))
        self.assertEqual(fv._norm2(np.zeros(3), 0.0), 0.0)

    def test_maxiter_error_carries_the_true_residual_of_the_start(self) -> None:
        a = self._spd(60, 2)
        b = np.ones(60)
        with self.assertRaises(ConvergenceError) as caught:
            conjugate_gradient(lambda v: a @ v, b, rtol=1e-14, maxiter=2)
        self.assertEqual(caught.exception.iterations, 2)
        self.assertTrue(np.all(caught.exception.best == 0.0))
        self.assertEqual(caught.exception.best_relative_residual, 1.0)

    def test_argument_contract(self) -> None:
        for kwargs, exc in (({"rtol": 1.0, "maxiter": 5}, ValueError), ({"rtol": 0.0, "maxiter": 5}, ValueError),
                            ({"rtol": 1e-8, "maxiter": 0}, ValueError), ({"rtol": 1e-8, "maxiter": 2.0}, TypeError)):
            with self.subTest(kwargs=kwargs), self.assertRaises(exc):
                conjugate_gradient(lambda v: v, np.ones(3), **kwargs)
        with self.assertRaises(ValueError):
            conjugate_gradient(lambda v: v, np.array([1.0, np.nan]), rtol=1e-8, maxiter=5)
        with self.assertRaises(TypeError):
            conjugate_gradient(np.eye(2), np.ones(2), rtol=1e-8, maxiter=5)


class TestSteadySolve(unittest.TestCase):
    def test_recovers_a_discrete_solution(self) -> None:
        lat = triangle_hex_lattice(30)
        c = edge_conductances(lat, _smooth_kappa)
        u_true = np.random.default_rng(4).standard_normal(lat.num_nodes)
        f = -apply_hex_laplacian(u_true, lat, c)
        u, info = solve_steady_diffusion(lat, c, f)
        np.testing.assert_allclose(u, u_true, atol=1e-9)
        self.assertLessEqual(info["relative_residual"], 1e-13)

    def test_torus_is_refused(self) -> None:
        lat = torus_hex_lattice(8)
        with self.assertRaisesRegex(ValueError, "singular"):
            solve_steady_diffusion(lat, 1.0, np.zeros(lat.num_nodes))

    def test_contract(self) -> None:
        lat = triangle_hex_lattice(6)
        with self.assertRaises(ValueError):
            solve_steady_diffusion(lat, 1.0, np.zeros(lat.num_nodes + 1))
        with self.assertRaises(TypeError):
            solve_steady_diffusion(object(), 1.0, np.zeros(3))
        with self.assertRaises(ConvergenceError):
            solve_steady_diffusion(triangle_hex_lattice(40), 1.0, np.ones(triangle_hex_lattice(40).num_nodes),
                                   maxiter=3)

    def test_forged_lattice_topology_is_rejected_w9_f01(self) -> None:
        # GPT6 W9-F01: HexLattice is a plain dataclass; a lattice whose
        # neighbours all point to node 0 was accepted by the operator.
        lat = triangle_hex_lattice(8)
        u = np.random.default_rng(9).standard_normal(lat.num_nodes)

        def forged(**fields):
            values = {"n": lat.n, "h": lat.h, "domain": lat.domain, "coords": lat.coords, "neighbors": lat.neighbors}
            values.update(fields)
            return HexLattice(**values)

        other = triangle_hex_lattice(9)
        swapped = np.array(lat.neighbors)
        swapped[[0, 1]] = swapped[[1, 0]]
        cases = {
            "neighbours all node 0": forged(neighbors=np.zeros_like(lat.neighbors)),
            "two rows swapped": forged(neighbors=swapped),
            "neighbours as a list": forged(neighbors=lat.neighbors.tolist()),
            "neighbours int32": forged(neighbors=lat.neighbors.astype(np.int32)),
            "shifted coords": forged(coords=lat.coords + 1e-12),
            "wrong h": forged(h=0.1),
            "nan h": forged(h=float("nan")),
            "arrays of n=9": forged(coords=other.coords, neighbors=other.neighbors),
            "n as float": forged(n=8.0),
            "n as bool": forged(n=True),
            "n too small": forged(n=2),
            "torus with odd n": HexLattice(n=7, h=1 / 7, domain="torus_periodic", coords=lat.coords,
                                           neighbors=lat.neighbors),
        }
        for name, fake in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    apply_hex_laplacian(u, fake)
                with self.assertRaises(ValueError):
                    assemble_hex_operator(fake)
                with self.assertRaises(ValueError):
                    edge_conductances(fake, _smooth_kappa)
                with self.assertRaises(ValueError):
                    solve_steady_diffusion(fake, 1.0, np.ones(lat.num_nodes))
        # An equal lattice (numpy int n, fresh arrays) is accepted and gives the same operator.
        twin = forged(n=np.int64(8), coords=lat.coords.copy(), neighbors=lat.neighbors.copy())
        self.assertTrue(np.array_equal(apply_hex_laplacian(u, twin), apply_hex_laplacian(u, lat)))

    def test_lattice_mutated_after_construction_is_rejected(self) -> None:
        lat = triangle_hex_lattice(8)
        u = np.ones(lat.num_nodes)
        apply_hex_laplacian(u, lat)
        original = int(lat.neighbors[0, 0])
        lat.neighbors.flags.writeable = True  # owned array: the read-only flag is advisory
        lat.neighbors[0, 0] = -1 if original != -1 else 0
        with self.assertRaisesRegex(ValueError, "canonical"):
            apply_hex_laplacian(u, lat)
        with self.assertRaisesRegex(ValueError, "canonical"):
            explicit_euler_heat(u, lat, kappa=1.0, dt=1e-6, steps=1)
        with self.assertRaisesRegex(ValueError, "canonical"):
            crank_nicolson_heat(u, lat, kappa=1.0, dt=1e-3, steps=1)
        self.assertEqual(int(triangle_hex_lattice(8).neighbors[0, 0]), original)  # factory output unaffected

    def test_lattice_type_is_checked(self) -> None:
        fake = HexLattice(n=3, h=1 / 3, domain="hexagon", coords=np.zeros((1, 2)), neighbors=-np.ones((1, 6), int))
        with self.assertRaises(TypeError):
            apply_hex_laplacian(np.zeros(1), fake)


_U = 2.0**-53

#: An rtol that CG must NOT reach on the n = 12 systems below, so V1 gives up
#: and V2 has to decide at the rounding floor. 1e-16 (~0.9 u) is not safe:
#: the attainable true relative residual is itself ~1e-16 and depends on the
#: summation order of the BLAS ddot kernel. Measured on PR #61 head 6d219d9
#: with OPENBLAS_CORETYPE in {SkylakeX, Sandybridge, Haswell, Zen, Prescott}:
#: with rtol=1e-16, V1 CONVERGES on Haswell/Zen/Prescott (9.9e-17 / 9.8e-17;
#: the CI run of 6d219d9 failed exactly these tests) and stagnates only on
#: SkylakeX/Sandybridge. With
#: 1e-17 (~u/11) every kernel stagnates (best 9.4e-17 .. 3.8e-16, at most 683
#: of 2000 iterations), i.e. the premise holds with a margin of ~10.
_RTOL_BELOW_ROUNDING = 1e-17


def _hex_system(n: int, *, seed: int = 3):
    """-L u = f on the n-triangle (kappa = 1): (apply_a, apply_abs_a, f)."""
    lat = triangle_hex_lattice(n)
    diag, off = assemble_hex_operator(lat, 1.0)
    nb = lat.neighbors

    def apply_a(v: np.ndarray) -> np.ndarray:
        return -fv._apply_assembled(diag, off, nb, v)

    def apply_abs_a(v: np.ndarray) -> np.ndarray:
        return fv._apply_assembled(np.abs(diag), np.abs(off), nb, v)

    return apply_a, apply_abs_a, np.random.default_rng(seed).standard_normal(lat.num_nodes)


class TestConjugateGradientV2(unittest.TestCase):
    """CG stopping rule V2 (spec/HEX_FV_SOLVER_v2.md, E1012-07)."""

    def _v2(self, apply_a, apply_abs_a, b, *, rtol, maxiter=2000, c=fv.HEX_RESIDUAL_FLOOR_FACTOR, **kwargs):
        return conjugate_gradient(apply_a, b, rtol=rtol, maxiter=maxiter, stopping="v2", apply_abs_a=apply_abs_a,
                                  floor_factor=c, **kwargs)

    def _expected_terms(self, apply_abs_a, x, b, relative, c):
        """Independent recomputation of the V2 terms in the original scale."""
        s = float(np.linalg.norm(apply_abs_a(np.abs(x))))
        bn = float(np.linalg.norm(b))
        return c * _U * (s + bn) / bn, relative * bn / (s + bn)

    def test_converged_is_bit_identical_to_v1_and_reports_eta(self) -> None:
        apply_a, apply_abs_a, f = _hex_system(9)
        x1, i1 = conjugate_gradient(apply_a, f, rtol=1e-12, maxiter=500)
        x2, i2 = self._v2(apply_a, apply_abs_a, f, rtol=1e-12, maxiter=500)
        self.assertTrue(np.array_equal(x1, x2))
        self.assertEqual((i2["iterations"], i2["relative_residual"]), (i1["iterations"], i1["relative_residual"]))
        self.assertEqual(i2["status"], "converged")
        self.assertNotIn("status", i1)  # V1 output is unchanged
        floor, eta = self._expected_terms(apply_abs_a, x2, f, i2["relative_residual"], 8)
        np.testing.assert_allclose([i2["rounding_floor"], i2["backward_error"]], [floor, eta], rtol=1e-12)
        self.assertEqual(i2["tol_eff"], max(1e-12, i2["rounding_floor"]))
        np.testing.assert_allclose(np.linalg.norm(f - apply_a(x2)) / np.linalg.norm(f), i2["relative_residual"],
                                   rtol=1e-12)

    def test_v2_checks_the_last_iterate_before_maxiter_give_up(self) -> None:
        # Codex P2 on #61 (dd24538): the recursive residual of the final iterate stayed
        # above a tiny rtol, so its true residual was never computed and give_up judged
        # the initial iterate (best_relative = 1) instead of the far better last one.
        d = np.array([1.0, 1.0 + 2.0**-50])
        apply_a = lambda v: d * v  # noqa: E731
        apply_abs_a = lambda v: np.abs(d) * v  # noqa: E731
        b = np.array([1.0, 1.0])
        x, info = self._v2(apply_a, apply_abs_a, b, rtol=1e-20, maxiter=1)
        self.assertEqual((info["status"], info["stop_reason"]), ("at_rounding_floor", "maxiter"))
        self.assertLess(info["relative_residual"], 1e-12)
        np.testing.assert_allclose(x, b / d, rtol=1e-12)

    def test_at_rounding_floor_where_v1_stagnates(self) -> None:
        apply_a, apply_abs_a, f = _hex_system(12)
        with self.assertRaisesRegex(ConvergenceError, "stagnated") as ctx:
            conjugate_gradient(apply_a, f, rtol=_RTOL_BELOW_ROUNDING, maxiter=2000)
        x, info = self._v2(apply_a, apply_abs_a, f, rtol=_RTOL_BELOW_ROUNDING)
        self.assertEqual((info["status"], info["stop_reason"]), ("at_rounding_floor", "stagnation"))
        # The returned iterate is V1's best iterate, and rtol was NOT reached.
        self.assertTrue(np.array_equal(x, ctx.exception.best))
        self.assertEqual(info["relative_residual"], ctx.exception.best_relative_residual)
        self.assertGreater(info["relative_residual"], _RTOL_BELOW_ROUNDING)
        self.assertLessEqual(info["relative_residual"], info["tol_eff"])
        self.assertLessEqual(info["backward_error"], 8 * _U)  # at_rounding_floor implies eta <= c u
        floor, eta = self._expected_terms(apply_abs_a, x, f, info["relative_residual"], 8)
        np.testing.assert_allclose([info["rounding_floor"], info["backward_error"]], [floor, eta], rtol=1e-12)

    def test_maxiter_and_underflow_give_ups_also_consult_the_floor(self) -> None:
        apply_a, apply_abs_a, f = _hex_system(9)
        with self.assertRaisesRegex(ConvergenceError, "no convergence"):
            conjugate_gradient(apply_a, f, rtol=1e-18, maxiter=380)
        _, info = self._v2(apply_a, apply_abs_a, f, rtol=1e-18, maxiter=380)
        self.assertEqual((info["status"], info["stop_reason"]), ("at_rounding_floor", "maxiter"))
        # maxiter before any true-residual check: the best iterate is x0 = 0, far above the floor.
        with self.assertRaisesRegex(ConvergenceError, "no convergence"):
            self._v2(apply_a, apply_abs_a, f, rtol=1e-12, maxiter=2)
        # r . r underflow: V2 accepts only through the floor test as well.
        b = np.array([1.0, 2.0**-600])
        _, info = self._v2(lambda v: v, lambda v: v, b, rtol=1e-300, x0=np.array([1.0, 0.0]))
        self.assertEqual((info["status"], info["stop_reason"]), ("at_rounding_floor", "underflow"))
        self.assertEqual(info["iterations"], 0)  # r . r underflows for x0 itself: no step was taken

    def test_a_real_residual_above_the_floor_is_rejected(self) -> None:
        # Defect: the operator is applied in float32. The true residual then
        # stagnates near 1e-8, far above the binary64 rounding floor: V2 must
        # keep V1's ConvergenceError.
        apply_a, apply_abs_a, f = _hex_system(9)

        def apply_a32(v: np.ndarray) -> np.ndarray:
            return apply_a(v).astype(np.float32).astype(np.float64)

        with self.assertRaisesRegex(ConvergenceError, "stagnated"):
            self._v2(apply_a32, apply_abs_a, f, rtol=1e-10)

    def test_the_acceptance_boundary_is_pinned(self) -> None:
        # Choose c so that tol_eff sits 1e-6 (relative) below / above the best
        # residual: below must reject, above must accept (obere Grenze genagelt).
        apply_a, apply_abs_a, f = _hex_system(9)

        def apply_a32(v: np.ndarray) -> np.ndarray:
            return apply_a(v).astype(np.float32).astype(np.float64)

        with self.assertRaises(ConvergenceError) as ctx:
            conjugate_gradient(apply_a32, f, rtol=1e-10, maxiter=2000)
        best, relative = ctx.exception.best, ctx.exception.best_relative_residual
        s, bn = float(np.linalg.norm(apply_abs_a(np.abs(best)))), float(np.linalg.norm(f))
        c_crit = relative * bn / (_U * (s + bn))
        self.assertGreater(c_crit, 1.0)
        with self.assertRaisesRegex(ConvergenceError, "stagnated"):
            self._v2(apply_a32, apply_abs_a, f, rtol=1e-10, c=c_crit * (1 - 1e-6))
        _, info = self._v2(apply_a32, apply_abs_a, f, rtol=1e-10, c=c_crit * (1 + 1e-6))
        self.assertEqual(info["status"], "at_rounding_floor")

    def test_status_is_invariant_under_power_of_two_scaling(self) -> None:
        # One case per V2 outcome; the status is pinned so that a platform on
        # which rtol becomes reachable cannot silently test the wrong path.
        for n, rtol, status in ((9, 1e-12, "converged"), (12, _RTOL_BELOW_ROUNDING, "at_rounding_floor")):
            apply_a, apply_abs_a, f = _hex_system(n)
            x_ref, ref = self._v2(apply_a, apply_abs_a, f, rtol=rtol)
            self.assertEqual(ref["status"], status)
            for k, j in ((0, 600), (0, -600), (-300, 200), (250, -250), (40, 3)):
                with self.subTest(n=n, k=k, j=j):
                    def scaled_a(v, k=k, base=apply_a):
                        return np.ldexp(base(v), k)

                    def scaled_abs(v, k=k, base=apply_abs_a):
                        return np.ldexp(base(v), k)

                    x, info = self._v2(scaled_a, scaled_abs, np.ldexp(f, j), rtol=rtol)
                    for key in ("status", "iterations", "relative_residual", "tol_eff", "rounding_floor",
                                "backward_error"):
                        self.assertEqual(info[key], ref[key], key)
                    self.assertTrue(np.array_equal(x, np.ldexp(x_ref, j - k)))

    def test_non_finite_inputs_fail_closed(self) -> None:
        apply_a, apply_abs_a, f = _hex_system(9)
        for bad in (np.nan, np.inf, -np.inf):
            for pos in (0, -1):
                with self.subTest(bad=bad, pos=pos):
                    b = f.copy()
                    b[pos] = bad
                    with self.assertRaises(ValueError):
                        self._v2(apply_a, apply_abs_a, b, rtol=1e-12)
                    x0 = np.zeros_like(f)
                    x0[pos] = bad
                    with self.assertRaises(ValueError):
                        self._v2(apply_a, apply_abs_a, f, rtol=1e-12, x0=x0)

    def test_a_non_finite_floor_never_accepts(self) -> None:
        apply_a, apply_abs_a, f = _hex_system(12)
        for bad in (np.nan, np.inf):
            with self.subTest(bad=bad):
                def poisoned(v, bad=bad):
                    out = apply_abs_a(v)
                    out[-1] = bad
                    return out

                # on the floor path (rtol unreachable) and on the converged path
                for rtol in (_RTOL_BELOW_ROUNDING, 1e-10):
                    # Any exception type is caught, so a wrong class fails by assertion, not by crash.
                    with self.assertRaises(Exception) as ctx:
                        self._v2(apply_a, poisoned, f, rtol=rtol)
                    self.assertIsInstance(ctx.exception, ConvergenceError)
                    self.assertIn("not computable", str(ctx.exception))
        # || |A||x| || overflowing despite finite entries
        with self.assertRaisesRegex(ConvergenceError, "not computable"):
            self._v2(apply_a, lambda v: np.full_like(v, 1e308), f, rtol=_RTOL_BELOW_ROUNDING)

    def test_acceptance_hangs_on_true_comparisons(self) -> None:
        # NaN orientation: if the floor terms were NaN, the floor branch must not accept.
        apply_a, apply_abs_a, f = _hex_system(12)
        nan_terms = {"rounding_floor": math.nan, "tol_eff": math.nan, "backward_error": math.nan}
        with mock.patch.object(fv, "_floor_terms", return_value=nan_terms):
            with self.assertRaisesRegex(ConvergenceError, "stagnated"):
                self._v2(apply_a, apply_abs_a, f, rtol=_RTOL_BELOW_ROUNDING)
        # A floor >= 1 carries no information and never accepts.
        with mock.patch.object(fv, "_floor_terms", return_value={"rounding_floor": 1.0, "tol_eff": 1.0,
                                                                   "backward_error": 0.0}):
            with self.assertRaisesRegex(ConvergenceError, "stagnated"):
                self._v2(apply_a, apply_abs_a, f, rtol=_RTOL_BELOW_ROUNDING)

    def test_abs_operator_contract(self) -> None:
        apply_a, apply_abs_a, f = _hex_system(9)
        with self.assertRaisesRegex(ValueError, "shape"):
            self._v2(apply_a, lambda v: apply_abs_a(v)[:-1], f, rtol=1e-12)
        with self.assertRaisesRegex(ValueError, ">= 0"):
            self._v2(apply_a, lambda v: -apply_abs_a(v), f, rtol=1e-12)

    def test_zero_rhs_is_exact(self) -> None:
        apply_a, apply_abs_a, f = _hex_system(9)
        x, info = self._v2(apply_a, apply_abs_a, np.zeros_like(f), rtol=1e-12)
        self.assertTrue(np.array_equal(x, np.zeros_like(f)))
        self.assertEqual(info, {"iterations": 0, "relative_residual": 0.0, "status": "converged",
                                "rounding_floor": 0.0, "tol_eff": 1e-12, "backward_error": 0.0})

    def test_argument_contract(self) -> None:
        apply_a, apply_abs_a, f = _hex_system(9)
        for stopping in ("v3", "V2", "", None, 2):
            with self.subTest(stopping=stopping), self.assertRaises(ValueError):
                conjugate_gradient(apply_a, f, rtol=1e-12, maxiter=50, stopping=stopping)
        with self.assertRaises(TypeError):
            conjugate_gradient(apply_a, f, rtol=1e-12, maxiter=50, stopping="v2", floor_factor=8)
        for c in (None, 0, -1.0, 0.5, math.nan, math.inf, True, "8"):
            with self.subTest(c=c), self.assertRaises((TypeError, ValueError)):
                self._v2(apply_a, apply_abs_a, f, rtol=1e-12, c=c)
        for extra in ({"apply_abs_a": apply_abs_a}, {"floor_factor": 8}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "v2"):
                conjugate_gradient(apply_a, f, rtol=1e-12, maxiter=50, **extra)

    def test_steady_solve_v2_on_the_hex_operator(self) -> None:
        lat = triangle_hex_lattice(12)
        c = edge_conductances(lat, _smooth_kappa)
        f = np.random.default_rng(5).standard_normal(lat.num_nodes)
        with self.assertRaises(ConvergenceError):
            solve_steady_diffusion(lat, c, f, rtol=_RTOL_BELOW_ROUNDING)
        u, info = solve_steady_diffusion(lat, c, f, rtol=_RTOL_BELOW_ROUNDING, stopping="v2")
        self.assertEqual(info["status"], "at_rounding_floor")
        self.assertGreater(info["relative_residual"], _RTOL_BELOW_ROUNDING)
        diag, off = assemble_hex_operator(lat, c)
        abs_au = (np.abs(diag) * np.abs(u) + (np.abs(off) * np.abs(u)[np.clip(lat.neighbors, 0, None)]).sum(axis=1))
        expected = 8 * _U * (np.linalg.norm(abs_au) + np.linalg.norm(f)) / np.linalg.norm(f)
        np.testing.assert_allclose(info["rounding_floor"], expected, rtol=1e-12)
        u1, i1 = solve_steady_diffusion(lat, c, f, rtol=1e-10)
        u2, i2 = solve_steady_diffusion(lat, c, f, rtol=1e-10, stopping="v2")
        self.assertTrue(np.array_equal(u1, u2))
        self.assertEqual(i2["status"], "converged")
        with self.assertRaises(ValueError):
            solve_steady_diffusion(lat, c, f, stopping="v3")


class TestOperatorMutantGaps(unittest.TestCase):
    """Gaps found by scripts/operator_mutants.py on 2026-12-23: 83 of 574 mutants survived here.

    Not every survivor is a gap. ``positivity_max_dt`` ends in a loop that shrinks dt while
    1 - dt * |a_ii| < 0: for round-to-nearest x * (1 / x) is 1 or 1 - 2^-53, never above 1, so
    the loop body is unreachable and its mutants are equivalent. The same holds for index
    shifts by n / 2 with either sign on the torus (they agree modulo n).
    """

    def test_symmetry_holds_on_the_edges_into_node_zero(self) -> None:
        # On the triangle no slot 0-2 edge ends in node 0, on the torus three do.
        lattice = torus_hex_lattice(6)
        calls = iter(range(6))
        conductance = edge_conductances(lattice, lambda xy: np.full(len(xy), 1.0 + next(calls)))
        for slot in range(3):
            node = int(np.flatnonzero(lattice.neighbors[:, slot] == 0)[0])
            self.assertEqual(conductance[node, slot], conductance[0, slot + 3])
            with self.subTest(slot=slot):
                asymmetric = np.ones(lattice.neighbors.shape)
                asymmetric[0, slot + 3] = 2.0
                with self.assertRaisesRegex(ValueError, "must be symmetric"):
                    assemble_hex_operator(lattice, asymmetric)

    def test_lattices_are_read_only_records(self) -> None:
        for lattice in (torus_hex_lattice(4), triangle_hex_lattice(4)):
            with self.subTest(domain=lattice.domain):
                self.assertFalse(lattice.coords.flags.writeable or lattice.neighbors.flags.writeable)
                with self.assertRaises(FrozenInstanceError):
                    lattice.n = 5
                self.assertEqual(len({lattice, lattice}), 1)  # identity semantics: arrays have no truth value

    def test_the_bound_is_exact_where_binary64_is(self) -> None:
        self.assertEqual(positivity_max_dt([-4.0, -2.0], np.ones((2, 6))), 0.25)
        for x in np.random.default_rng(5).uniform(1.0, 2.0, 2000):  # the fact quoted in the class docstring
            self.assertLessEqual((1.0 / float(x)) * float(x), 1.0)

    def test_refusals_name_the_broken_rule(self) -> None:
        lattice = triangle_hex_lattice(4)
        b, identity = np.ones(3), (lambda v: v)
        for call, exc, text in (
            (lambda: edge_conductances(lattice, 1.0), TypeError, "kappa must be callable"),
            (lambda: edge_conductances(lattice, lambda xy: 1.0), ValueError, "kappa must return shape"),
            (lambda: assemble_hex_operator(lattice, 10**400), ValueError, "kappa must fit in a finite float"),
            (lambda: positivity_max_dt(np.ones((2, 2)), np.ones((2, 6))), ValueError, "non-empty 1-D"),
            (lambda: positivity_max_dt([], np.ones((0, 6))), ValueError, "non-empty 1-D"),
            (lambda: conjugate_gradient(1.0, b, rtol=1e-6, maxiter=5), TypeError, "apply_a must be callable"),
            (lambda: conjugate_gradient(identity, b, rtol=1e-6, maxiter=5, stopping="v2", floor_factor=8), TypeError,
             "needs a callable apply_abs_a"),
            (lambda: conjugate_gradient(identity, [], rtol=1e-6, maxiter=5), ValueError, "b must be a non-empty"),
            (lambda: conjugate_gradient(identity, b, rtol=1e-6, maxiter=5, x0=np.ones(1)), ValueError, "x0 must be"),
            (lambda: conjugate_gradient(identity, b, rtol=1e-6, maxiter=5, x0=b * np.nan), ValueError, "x0 must be"),
            (lambda: conjugate_gradient(np.zeros_like, b, rtol=1e-6, maxiter=5), ValueError, "non-positive curvature"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(exc, text):
                call()

    def test_floor_factor_one_is_allowed(self) -> None:
        for factor in (1.0, 1.5):
            _, info = conjugate_gradient(lambda v: v, np.ones(3), rtol=1e-6, maxiter=5, stopping="v2",
                                         apply_abs_a=lambda v: v, floor_factor=factor)
            self.assertEqual(info["status"], "converged")

    def test_a_non_finite_residual_is_reported_wherever_it_appears(self) -> None:
        def answers(*values: np.ndarray):
            queue = iter(values)
            return lambda v: next(queue)

        b = np.array([1.0, 0.0])  # scaled by CG to [0.5, 0]
        inf = np.full(2, np.inf)
        for name, apply_a, x0, iterations in (
            ("start", answers(inf), np.ones(2), None),
            ("recursion", answers(np.array([1.0, 1e200])), None, 1),  # curvature 0.5, but (alpha 1e200)^2 = inf
            ("true residual", answers(np.array([0.5, 0.0]), inf), None, 1),
        ):
            with self.subTest(at=name), np.errstate(all="ignore"):
                with self.assertRaisesRegex(ConvergenceError, "non-finite residual") as caught:
                    conjugate_gradient(apply_a, b, rtol=1e-6, maxiter=5, x0=x0)
                self.assertEqual(caught.exception.iterations, iterations)
                if iterations:
                    np.testing.assert_array_equal(caught.exception.best, [0.0, 0.0])
                    self.assertEqual(caught.exception.best_relative_residual, 1.0)

    def test_a_start_exactly_at_the_tolerance_is_converged(self) -> None:
        x, info = conjugate_gradient(lambda v: v, np.ones(1), rtol=2.0**-10, maxiter=5, x0=np.array([1 - 2.0**-10]))
        self.assertEqual((x[0], info["iterations"], info["relative_residual"]), (1 - 2.0**-10, 0, 2.0**-10))

    def test_stagnation_is_declared_after_fifty_checks_without_progress(self) -> None:
        # The recursion believes in the identity; the true residual never moves from its start.
        calls = iter(range(10**6))

        def apply_a(v: np.ndarray) -> np.ndarray:
            return v if next(calls) % 2 == 0 else np.zeros_like(v)  # even: search direction, odd: true residual

        with self.assertRaisesRegex(ConvergenceError, "no new minimum in 50 checks, 50 iterations"):
            conjugate_gradient(apply_a, np.array([1.0, 0.5]), rtol=1e-6, maxiter=1000)
        self.assertEqual(next(calls), 100)

    def test_v2_reports_the_true_residual_of_the_last_iterate(self) -> None:
        a = np.diag([1.0, 2.0, 5.0, 11.0])
        b = np.array([3.0, 1.0, 4.0, 1.0])
        with self.assertRaisesRegex(ConvergenceError, "in 2 iterations") as caught:
            conjugate_gradient(lambda v: a @ v, b, rtol=1e-12, maxiter=2, stopping="v2",
                               apply_abs_a=lambda v: a @ v, floor_factor=1.0)
        best = caught.exception.best
        self.assertAlmostEqual(caught.exception.best_relative_residual,
                               float(np.linalg.norm(b - a @ best) / np.linalg.norm(b)), places=14)

    def test_v2_accepts_a_last_iterate_whose_true_residual_has_converged(self) -> None:
        # The recursion ends at residual (0, -1/2), the true residual of the same iterate is 0.
        answers = iter([np.array([0.5, 0.5]), np.array([0.5, 0.0])])
        x, info = conjugate_gradient(lambda v: next(answers), np.array([1.0, 0.0]), rtol=1e-6, maxiter=1, stopping="v2",
                                     apply_abs_a=np.abs, floor_factor=1.0)
        np.testing.assert_array_equal(x, [1.0, 0.0])
        self.assertEqual((info["status"], info["iterations"], info["relative_residual"]), ("converged", 1, 0.0))

    def test_default_iteration_limit(self) -> None:
        lattice = triangle_hex_lattice(5)
        limits = []

        def record(apply_a, b, *, maxiter, **kwargs):
            limits.append(maxiter)
            return np.zeros_like(b), {"iterations": 0, "relative_residual": 0.0}

        with mock.patch.object(fv, "conjugate_gradient", record):
            crank_nicolson_heat(np.ones(lattice.num_nodes), lattice, kappa=1.0, dt=0.1, steps=1)
            solve_steady_diffusion(lattice, 1.0, np.ones(lattice.num_nodes))
        self.assertEqual(limits, [10 * lattice.num_nodes + 100] * 2)

    def test_zero_euler_steps_return_a_copy(self) -> None:
        lattice = triangle_hex_lattice(4)
        u0 = np.ones(lattice.num_nodes)
        u = explicit_euler_heat(u0, lattice, kappa=1.0, dt=1e-6, steps=0)
        np.testing.assert_array_equal(u, u0)
        self.assertFalse(np.shares_memory(u, u0))


if __name__ == "__main__":
    unittest.main()
