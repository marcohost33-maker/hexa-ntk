"""
test_heat_operator_task_hex_v3.py
=================================
Contract tests for the Phase 1 instrument T1 ``hex-heat-operator``
(spec/HEAT_OPERATOR_TASK_v1.md): basis, prior, exact truth, manifest and
digests, split compatibility, the three metrics and the mechanistic baseline.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
import unittest
from fractions import Fraction
from unittest import mock

import numpy as np
import torch
from torch.utils.data import DataLoader

import heat_operator_task_hex_v3 as task
from dataset_split_hex_v3 import split_dataset_by_trajectory, summarize_group_split
from hex_fv_solver_hex_v3 import HexLattice, apply_hex_laplacian, torus_hex_lattice, triangle_hex_lattice
from heat_operator_task_hex_v3 import (
    HeatOperatorDataset,
    HeatOperatorTaskConfig,
    dataset_manifest,
    evaluate_predictions,
    evaluate_sample,
    generate_dataset,
    mechanistic_baseline,
    mode_basis,
    relative_h1_seminorm,
    relative_l2,
    relative_max,
    sample_coefficients,
    verify_dataset,
)
from reference_case_hex_v3 import LameMode, TorusMode

TRI = HeatOperatorTaskConfig()
TORUS = HeatOperatorTaskConfig(domain="torus_periodic")


class TestBasis(unittest.TestCase):
    def test_triangle_basis_is_complete_sorted_and_without_duplicates(self) -> None:
        basis = mode_basis(TRI)
        expected = []
        for m in range(1, 12):
            for n in range(m, 12):
                for parity in (("sin",) if m == n else ("sin", "cos")):
                    mode = LameMode(m, n, parity)
                    if mode.eigenvalue <= TRI.lambda_cutoff:
                        expected.append(mode.key)
        self.assertEqual(sorted(m.key for m in basis), sorted(expected))
        self.assertEqual(len(basis), 15)
        eigenvalues = [m.eigenvalue for m in basis]
        self.assertEqual(eigenvalues, sorted(eigenvalues))
        lat = triangle_hex_lattice(48)
        gram = np.array([[a.evaluate(lat.coords) @ b.evaluate(lat.coords) for b in basis] for a in basis])
        d = np.sqrt(np.diag(gram))
        np.testing.assert_allclose(gram / np.outer(d, d), np.eye(len(basis)), atol=1e-9)

    def test_torus_basis_uses_the_half_plane_and_excludes_the_constant(self) -> None:
        basis = mode_basis(TORUS)
        self.assertEqual(len(basis), 40)
        keys = {(m.p, m.q) for m in basis}
        self.assertNotIn((0, 0), keys)
        for p, q in keys:
            self.assertTrue(p > 0 or (p == 0 and q > 0))
            self.assertNotIn((-p, -q), keys)
        self.assertTrue(all(isinstance(m, TorusMode) and m.eigenvalue <= TORUS.lambda_cutoff for m in basis))

    def test_config_contract(self) -> None:
        for kwargs, exc in (({"domain": "square"}, ValueError), ({"kappa": 0.0}, ValueError),
                            ({"t_final": float("nan")}, ValueError), ({"lambda_cutoff": 10.0}, ValueError),
                            ({"spectral_decay": "1"}, TypeError), ({"kappa": True}, TypeError)):
            with self.subTest(kwargs=kwargs), self.assertRaises(exc):
                HeatOperatorTaskConfig(**kwargs)
        self.assertEqual(len(TRI.digest()), 64)
        self.assertNotEqual(TRI.digest(), TORUS.digest())


class TestPriorAndTruth(unittest.TestCase):
    def test_coefficients_depend_only_on_seed_and_sample_id(self) -> None:
        a = sample_coefficients(TRI, 7, 3)
        np.testing.assert_array_equal(a, sample_coefficients(TRI, 7, 3))
        self.assertFalse(np.array_equal(a, sample_coefficients(TRI, 7, 4)))
        self.assertFalse(np.array_equal(a, sample_coefficients(TRI, 8, 3)))
        d1 = generate_dataset(TRI, n=16, sample_ids=[5, 3, 9], dataset_seed=7)
        d2 = generate_dataset(TRI, n=32, sample_ids=[3], dataset_seed=7)
        np.testing.assert_array_equal(d1["coefficients"][1], d2["coefficients"][0])

    def test_prior_scale_follows_the_spectral_decay(self) -> None:
        basis = mode_basis(TRI)
        lam = np.array([m.eigenvalue for m in basis])
        sigma = lam.min() / lam
        draws = np.stack([sample_coefficients(TRI, 1, s) for s in range(4000)])
        np.testing.assert_allclose(draws.std(axis=0) / sigma, 1.0, atol=0.06)
        for bad in (-1, 1.5, True):
            with self.assertRaises((TypeError, ValueError)):
                sample_coefficients(TRI, bad, 0)

    def test_truth_is_the_exact_semigroup_in_the_mode_basis(self) -> None:
        lat = triangle_hex_lattice(20)
        a = sample_coefficients(TRI, 2, 11)
        u0, u_t = evaluate_sample(TRI, a, lat)
        basis = mode_basis(TRI)
        phis = np.stack([m.evaluate(lat.coords) for m in basis])
        np.testing.assert_allclose(u0, a @ phis, atol=1e-12)
        decay = np.exp(-np.array([m.eigenvalue for m in basis]) * TRI.t_final)
        np.testing.assert_allclose(u_t, (a * decay) @ phis, atol=1e-12)
        with self.assertRaises(ValueError):
            evaluate_sample(TRI, a[:-1], lat)
        with self.assertRaises(ValueError):
            evaluate_sample(TRI, a, torus_hex_lattice(8))

    def test_forged_lattice_is_not_exact_truth(self) -> None:
        # Codex P2 on #61: a correctly sized triangle lattice with all-zero coordinates
        # produced all-zero u0/u(T) presented as exact T1 truth.
        import dataclasses
        lat = triangle_hex_lattice(20)
        a = sample_coefficients(TRI, 2, 11)
        u0, _ = evaluate_sample(TRI, a, lat)  # positive control: the factory lattice
        self.assertGreater(float(np.abs(u0).max()), 0.0)
        forged = dataclasses.replace(lat, coords=np.zeros_like(lat.coords))
        with self.assertRaises((ValueError, TypeError)):
            evaluate_sample(TRI, a, forged)
        rewired = dataclasses.replace(lat, neighbors=np.zeros_like(lat.neighbors))
        with self.assertRaises((ValueError, TypeError)):
            evaluate_sample(TRI, a, rewired)

    def test_resolution_axis_samples_the_same_function(self) -> None:
        coarse = generate_dataset(TRI, n=16, sample_ids=[0, 1], dataset_seed=3)
        fine = generate_dataset(TRI, n=32, sample_ids=[0, 1], dataset_seed=3)
        index = {tuple(np.round(c, 10)): k for k, c in enumerate(fine["lattice"].coords)}
        rows = [index[tuple(np.round(c, 10))] for c in coarse["lattice"].coords]
        np.testing.assert_allclose(coarse["u0"], fine["u0"][:, rows], atol=1e-12)
        np.testing.assert_allclose(coarse["uT"], fine["uT"][:, rows], atol=1e-12)


class TestAliasing(unittest.TestCase):
    """The nodes have to tell the modes apart, or one u0 belongs to several u(T) (spec section 2)."""

    @staticmethod
    def _full_rank(config: HeatOperatorTaskConfig, n: int) -> bool:
        """The oracle: rank of the sampled basis, without the integers the module decides by."""
        lattice = triangle_hex_lattice(n) if config.domain == "triangle_dirichlet" else torus_hex_lattice(n)
        phi = np.stack([mode.evaluate(lattice.coords) for mode in mode_basis(config)], axis=1)
        return int(np.linalg.matrix_rank(phi)) == phi.shape[1]

    def test_two_waves_with_the_same_nodes_have_another_future(self) -> None:
        slow, fast = LameMode(1, 1), LameMode(33, 33)
        for n in (16, 32):
            coords = triangle_hex_lattice(n).coords
            np.testing.assert_allclose(slow.evaluate(coords), fast.evaluate(coords), atol=1e-11)
        coords = triangle_hex_lattice(34).coords                         # positive control: other nodes differ
        self.assertGreater(np.max(np.abs(slow.evaluate(coords) - fast.evaluate(coords))), 1.0)
        self.assertAlmostEqual(math.exp(-0.01 * slow.eigenvalue), 0.59074, places=5)
        self.assertLess(math.exp(-0.01 * fast.eigenvalue), 1e-248)

    def test_a_dataset_exists_exactly_where_the_sampled_basis_has_full_rank(self) -> None:
        accepted = refused = 0
        for domain, sizes in (("triangle_dirichlet", (*range(3, 13), 16)), ("torus_periodic", (4, 6, 8, 10, 12, 16))):
            for cutoff in (60.0, 120.0, 200.0, 230.0, 300.0, 473.0, 500.0, 600.0, 1200.0, 2000.0, 5000.0):
                config = HeatOperatorTaskConfig(domain=domain, lambda_cutoff=cutoff)
                for n in sizes:
                    with self.subTest(domain=domain, cutoff=cutoff, n=n):
                        if self._full_rank(config, n):
                            accepted += 1
                            try:
                                data = generate_dataset(config, n=n, sample_ids=[0], dataset_seed=1)
                            except ValueError as refusal:
                                self.fail(f"a basis of full rank is refused: {refusal}")
                            self.assertEqual(data["manifest"]["n"], n)
                        else:
                            refused += 1
                            with self.assertRaisesRegex(ValueError, f"alias on the n={n} {domain} nodes"):
                                generate_dataset(config, n=n, sample_ids=[0], dataset_seed=1)
        self.assertGreater(min(accepted, refused), 40)

    def test_the_default_task_has_a_dataset_on_every_lattice_of_the_spec(self) -> None:
        for config, smallest in ((TRI, 7), (TORUS, 8)):
            for n in (smallest, 16, 32, 64, 128):
                self.assertTrue(task._modes_distinct_on_nodes(config, n), (config.domain, n))
            self.assertFalse(task._modes_distinct_on_nodes(config, smallest - (1 if config is TRI else 2)))

    def test_a_manifest_of_an_aliased_dataset_does_not_verify(self) -> None:
        with mock.patch.object(task, "_modes_distinct_on_nodes", return_value=True):
            data = generate_dataset(TRI, n=6, sample_ids=[0], dataset_seed=1)
            self.assertTrue(verify_dataset(data["manifest"], data)["integrity"])          # nothing else is wrong
        with self.assertRaisesRegex(ValueError, "alias on the n=6 "):
            verify_dataset(data["manifest"], data)


class TestManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = generate_dataset(TRI, n=24, sample_ids=range(12), dataset_seed=5)

    def test_manifest_fields_and_reproducibility(self) -> None:
        m = self.data["manifest"]
        self.assertEqual(m["task_id"], "hex-heat-operator/v1")
        self.assertEqual((m["n"], m["num_nodes"], m["dataset_seed"]), (24, 253, 5))
        self.assertEqual(len(m["sample_sha256"]), 12)
        self.assertEqual(m["config_sha256"], TRI.digest())
        self.assertEqual(len(m["generator_sha256"]), 64)
        report = verify_dataset(m, self.data)
        self.assertTrue(report["integrity"] and report["reproducible"])
        self.assertLessEqual(report["max_relative_deviation"], 1e-12)

    def test_any_changed_byte_breaks_integrity(self) -> None:
        tampered = dict(self.data, uT=self.data["uT"].copy())
        tampered["uT"][3, 7] = np.nextafter(tampered["uT"][3, 7], np.inf)
        report = verify_dataset(self.data["manifest"], tampered)
        self.assertFalse(report["integrity"])
        self.assertTrue(report["reproducible"])  # one ulp is within the reproducibility tolerance
        tampered["uT"][3, 7] += 1e-6
        self.assertFalse(verify_dataset(self.data["manifest"], tampered)["reproducible"])

    def test_lattice_and_coefficients_are_integrity_bound(self) -> None:
        tampered_coeff = dict(self.data, coefficients=self.data["coefficients"].copy())
        tampered_coeff["coefficients"][0, 0] = np.nextafter(
            tampered_coeff["coefficients"][0, 0], np.inf
        )
        report = verify_dataset(self.data["manifest"], tampered_coeff)
        self.assertFalse(report["integrity"])
        self.assertTrue(report["reproducible"])

        lattice = self.data["lattice"]
        coords = lattice.coords.copy()
        coords[0, 0] += 1e-6
        coords.flags.writeable = False
        tampered_lattice = HexLattice(
            n=lattice.n,
            h=lattice.h,
            domain=lattice.domain,
            coords=coords,
            neighbors=lattice.neighbors,
        )
        report = verify_dataset(
            self.data["manifest"],
            dict(self.data, lattice=tampered_lattice),
        )
        self.assertFalse(report["integrity"])
        self.assertFalse(report["reproducible"])

    def test_sample_ids_are_verified_exactly(self) -> None:
        # Codex P2 on #61 @266900e: int() turned a changed id 0.2 back into 0, and
        # integrity, digest and regeneration all agreed again.
        manifest = self.data["manifest"]
        self.assertTrue(verify_dataset(manifest, self.data)["integrity"])
        for label, ids in (
            ("non-integral id", np.concatenate([[0.2], np.arange(1, 12)])),
            ("integral float ids", np.arange(12, dtype=np.float64)),
            ("bool id", [True] + list(range(1, 12))),
        ):
            with self.subTest(data_ids=label):
                report = verify_dataset(manifest, dict(self.data, sample_ids=ids))
                self.assertFalse(report["integrity"], report)
                self.assertFalse(report["reproducible"], report)
        for field, value in (("sample_ids", [0.2] + list(range(1, 12))),
                             ("sample_ids", [0.0] + list(range(1, 12))),
                             ("dataset_seed", 5.0), ("dataset_seed", 5.2)):
            with self.subTest(manifest_field=field, value=value), self.assertRaises(TypeError):
                verify_dataset(dict(manifest, **{field: value}), self.data)
        with self.assertRaises(TypeError):
            dataset_manifest(TRI, dict(self.data, sample_ids=np.concatenate([[0.2], np.arange(1, 12)])),
                             dataset_seed=5)
        with self.assertRaises(TypeError):
            HeatOperatorDataset(dict(self.data, sample_ids=np.concatenate([[0.2], np.arange(1, 12)])))

    def test_manifest_for_another_task_is_rejected(self) -> None:
        # Codex P2 on #61 @266900e: task_id is in no digest, so a manifest relabelled
        # for another task verified with full integrity and reproducibility.
        for task_id in ("hex-heat-operator/v2", "other-task/v1", None):
            with self.subTest(task_id=task_id), self.assertRaisesRegex(ValueError, "task_id"):
                verify_dataset(dict(self.data["manifest"], task_id=task_id), self.data)
        missing = {k: v for k, v in self.data["manifest"].items() if k != "task_id"}
        with self.assertRaisesRegex(ValueError, "task_id"):
            verify_dataset(missing, self.data)

    def test_digests_are_order_and_resolution_sensitive(self) -> None:
        reordered = generate_dataset(TRI, n=24, sample_ids=list(range(12))[::-1], dataset_seed=5)
        self.assertNotEqual(reordered["manifest"]["dataset_sha256"], self.data["manifest"]["dataset_sha256"])
        self.assertEqual(reordered["manifest"]["sample_sha256"][::-1], self.data["manifest"]["sample_sha256"])
        other_n = generate_dataset(TRI, n=12, sample_ids=range(12), dataset_seed=5)
        self.assertNotEqual(other_n["manifest"]["dataset_sha256"], self.data["manifest"]["dataset_sha256"])

    def test_manifest_contract(self) -> None:
        with self.assertRaises(ValueError):
            verify_dataset({"schema": "other"}, self.data)
        bad = dict(self.data["manifest"], config_sha256="0" * 64)
        with self.assertRaises(ValueError):
            verify_dataset(bad, self.data)
        for ids in ([], [1, 1], [-1]):
            with self.assertRaises((ValueError, TypeError)):
                generate_dataset(TRI, n=8, sample_ids=ids, dataset_seed=0)
        with self.assertRaises(TypeError):
            generate_dataset({"domain": "triangle_dirichlet"}, n=8, sample_ids=[0], dataset_seed=0)
        self.assertEqual(dataset_manifest(TRI, self.data, dataset_seed=5), self.data["manifest"])


class TestSplitAndLoader(unittest.TestCase):
    def test_dataset_requires_one_finite_field_per_sample(self) -> None:
        # Codex P2 on #61: [S] and [S, M, C] arrays used to pass the equal-shape check.
        data = generate_dataset(TRI, n=8, sample_ids=range(3), dataset_seed=1)
        self.assertEqual(len(HeatOperatorDataset(data)), 3)  # positive control: [S, M]
        u0, u_t = np.asarray(data["u0"]), np.asarray(data["uT"])
        for label, a, b in (("flat [S]", u0[:, 0], u_t[:, 0]),
                            ("channels [S, M, C]", u0[:, :, None], u_t[:, :, None])):
            with self.subTest(label), self.assertRaises(ValueError):
                HeatOperatorDataset(dict(data, u0=a, uT=b))
        bad = u0.copy()
        bad[1, 2] = np.nan
        with self.assertRaises(ValueError):
            HeatOperatorDataset(dict(data, u0=bad))

    def test_leakage_safe_split_and_dataloader(self) -> None:
        data = generate_dataset(TRI, n=12, sample_ids=range(20), dataset_seed=1)
        ds = HeatOperatorDataset(data)
        train, val = split_dataset_by_trajectory(ds, val_fraction=0.25, seed=0)
        self.assertEqual(len(train) + len(val), 20)
        self.assertEqual(summarize_group_split(train, val)["overlap_trajectory_ids"], [])
        batch = next(iter(DataLoader(train, batch_size=4)))
        self.assertEqual(tuple(batch["u0"].shape), (4, data["lattice"].num_nodes))
        self.assertEqual(batch["u0"].dtype, torch.float64)
        with self.assertRaises(ValueError):
            HeatOperatorDataset(dict(data, uT=data["uT"][:-1]))


class TestMetrics(unittest.TestCase):
    def test_simple_values(self) -> None:
        lat = triangle_hex_lattice(16)
        truth = np.stack([LameMode(1, 1).evaluate(lat.coords), LameMode(1, 2, "cos").evaluate(lat.coords)])
        for fn in (relative_l2, relative_h1_seminorm, relative_max):
            with self.subTest(metric=fn.__name__):
                np.testing.assert_allclose(fn(truth, truth, lat), 0.0, atol=1e-15)
                np.testing.assert_allclose(fn(1.1 * truth, truth, lat), 0.1, rtol=1e-12)
        report = evaluate_predictions(0.9 * truth, truth, lat)
        self.assertEqual(sorted(report), ["rel_h1", "rel_l2", "rel_max"])
        np.testing.assert_allclose(report["rel_l2"], [0.1, 0.1], rtol=1e-12)

    def test_h1_is_the_energy_form_with_dirichlet_edges(self) -> None:
        lat = triangle_hex_lattice(13)
        v = np.random.default_rng(3).standard_normal(lat.num_nodes)
        total = 0.0
        for row in range(lat.num_nodes):
            for slot in range(6):
                j = lat.neighbors[row, slot]
                if j < 0:
                    total += v[row] ** 2  # edge to a Dirichlet node (value 0), seen once
                elif j > row:
                    total += (v[row] - v[j]) ** 2
        energy = task._h1_seminorm(v[None], lat)[0] ** 2
        self.assertAlmostEqual(energy, total / math.sqrt(3.0), delta=1e-9 * energy)
        phi = LameMode(1, 1).evaluate(lat.coords)
        h1_sq = task._h1_seminorm(phi[None], lat)[0] ** 2
        self.assertAlmostEqual(h1_sq / (lat.cell_area * float(phi @ phi)), LameMode(1, 1).discrete_eigenvalue(lat.h),
                               delta=1e-9)
        for lattice in (triangle_hex_lattice(3), triangle_hex_lattice(12), torus_hex_lattice(4), torus_hex_lattice(12)):
            with self.subTest(domain=lattice.domain, n=lattice.n):
                w = np.random.default_rng(4).standard_normal(lattice.num_nodes)
                form = -lattice.cell_area * float(w @ apply_hex_laplacian(w, lattice))
                self.assertAlmostEqual(task._h1_seminorm(w[None], lattice)[0] ** 2 / form, 1.0, places=12)

    def test_h1_agrees_with_exact_arithmetic_on_top_of_a_constant(self) -> None:
        # v . (L_h v) rounds relative to |v|^2: noise on top of a constant, or a negative energy (2026-12-29).
        for lattice in (triangle_hex_lattice(9), torus_hex_lattice(8)):
            noise = np.random.default_rng(5).standard_normal(lattice.num_nodes)
            for offset, size in ((0.0, 1.0), (1.0, 1e-6), (0.1, 1e-12), (300.0, 1e-9)):
                v = offset + size * noise
                exact = [Fraction(float(x)) for x in v]
                total = sum(((exact[i] - (exact[j] if j >= 0 else 0)) ** 2 for i in range(lattice.num_nodes)
                             for j in lattice.neighbors[i].tolist() if j < 0 or j > i), Fraction(0))
                with self.subTest(domain=lattice.domain, offset=offset, size=size):
                    got = task._h1_seminorm(v[None], lattice)[0]
                    self.assertGreater(got, 0.0)
                    self.assertAlmostEqual(got / math.sqrt(total / Fraction(math.sqrt(3.0))), 1.0, places=14)

    def test_h1_of_a_constant_on_the_torus(self) -> None:
        # Until 2026-12-29 a quarter of these predictions was refused as "negative energy", and 0.1 was a valid truth.
        data = generate_dataset(TORUS, n=16, sample_ids=range(4), dataset_seed=1)
        lattice, truth = data["lattice"], data["uT"]
        for c in (1.0, 0.1, 0.5, 3.0, 300.0, -0.7, 1e-3):
            constant = np.full_like(truth, c)
            with self.subTest(constant=c):
                self.assertEqual(task._h1_seminorm(constant, lattice).tolist(), [0.0] * 4)
                with self.assertRaisesRegex(ValueError, "H1 seminorm of the truth is zero"):
                    relative_h1_seminorm(truth, constant, lattice)
                try:
                    got = relative_h1_seminorm(truth + constant, truth, lattice)
                except ValueError as exc:
                    self.fail(f"a constant offset was refused: {exc}")
                peak = float(np.max(np.abs(truth + constant)))  # truth + c is rounded once per node
                self.assertLess(float(np.max(got)), 1e-14 * max(1.0, peak))
                np.testing.assert_allclose(relative_h1_seminorm(constant, truth, lattice), 1.0, rtol=1e-12)

    def test_one_constant_truth_in_a_batch_is_refused(self) -> None:
        lattice = torus_hex_lattice(8)
        good = TorusMode(1, 0, "sin").evaluate(lattice.coords)
        with self.assertRaisesRegex(ValueError, "H1 seminorm of the truth is zero"):
            relative_h1_seminorm(np.stack([good, good]), np.stack([good, np.full_like(good, 0.1)]), lattice)

    def test_every_metric_checks_the_lattice(self) -> None:
        # One forged slot only: without the check this is a plausible number, not another ValueError.
        lattice = triangle_hex_lattice(8)
        neighbors = lattice.neighbors.copy()
        neighbors[0, np.flatnonzero(neighbors[0] >= 0)[0]] = neighbors.shape[0] - 1
        forged = HexLattice(n=lattice.n, h=lattice.h, domain=lattice.domain, coords=lattice.coords,
                            neighbors=neighbors)
        good = LameMode(1, 1).evaluate(lattice.coords)
        for fn in (relative_l2, relative_h1_seminorm, relative_max):
            with self.subTest(metric=fn.__name__), self.assertRaisesRegex(ValueError, "lattice"):
                fn(good, 2.0 * good, forged)

    def test_fail_closed(self) -> None:
        lat = triangle_hex_lattice(8)
        good = LameMode(1, 1).evaluate(lat.coords)
        for pred, truth in ((good[:-1], good), (np.full_like(good, np.nan), good), (good, np.zeros_like(good))):
            for fn in (relative_l2, relative_h1_seminorm, relative_max):
                with self.subTest(metric=fn.__name__), self.assertRaises(ValueError):
                    fn(pred, truth, lat)

    def test_inputs_with_extra_dimensions_are_rejected(self) -> None:
        # Codex P2 on #61 @266900e: [S, M, C] passed the shape[1] check and the
        # metrics returned C values per sample instead of one.
        lat = triangle_hex_lattice(8)
        good = np.stack([LameMode(1, 1).evaluate(lat.coords), LameMode(1, 2, "cos").evaluate(lat.coords)])
        extra = np.repeat(good[:, :, None], 3, axis=2)
        for fn in (relative_l2, relative_h1_seminorm, relative_max):
            with self.subTest(metric=fn.__name__):
                with self.assertRaisesRegex(ValueError, "same shape"):
                    fn(1.1 * extra, extra, lat)
                with self.assertRaisesRegex(ValueError, "same shape"):
                    fn(1.1 * good[None], good[None], lat)
                self.assertEqual(fn(1.1 * good[0], good[0], lat).shape, (1,))  # one 1-D field = one sample
        with self.assertRaisesRegex(ValueError, "same shape"):
            evaluate_predictions(1.1 * extra, extra, lat)

    def test_a_column_or_a_batch_is_not_broadcast(self) -> None:
        # [3, 1] against [3] would broadcast to [3, 3], one truth against a batch to [2, 3].
        lat = triangle_hex_lattice(4)
        field = np.array([1.0, 2.0, 4.0])
        self.assertEqual(lat.num_nodes, 3)
        batch = np.stack([field, field])
        for fn in (relative_l2, relative_h1_seminorm, relative_max):
            for pred, truth in ((field[:, None], field), (field, field[:, None]), (field[:, None], field[:, None]),
                                (batch, field), (field, batch)):
                with self.subTest(metric=fn.__name__, pred=pred.shape, truth=truth.shape):
                    with self.assertRaisesRegex(ValueError, "same shape"):
                        fn(1.5 * pred, truth, lat)
            np.testing.assert_allclose(fn(1.5 * field[None], field, lat), [0.5], rtol=1e-12)  # the same shape [1, 3]

    def test_non_finite_values_are_refused_on_either_side(self) -> None:
        lat = triangle_hex_lattice(8)
        good = LameMode(1, 1).evaluate(lat.coords)
        for value in (np.nan, np.inf, -np.inf):
            bad = good.copy()
            bad[2] = value
            for fn in (relative_l2, relative_h1_seminorm, relative_max):
                for side, pred, truth in (("pred", bad, good), ("truth", good, bad), ("both", bad, bad)):
                    with self.subTest(metric=fn.__name__, value=value, side=side):
                        with self.assertRaisesRegex(ValueError, "pred and truth must be finite"):
                            fn(pred, truth, lat)

    def test_one_zero_truth_in_a_batch_is_refused(self) -> None:
        lat = triangle_hex_lattice(8)
        good = LameMode(1, 1).evaluate(lat.coords)
        for fn in (relative_l2, relative_h1_seminorm, relative_max):
            for truth in (np.stack([good, 0.0 * good]), np.stack([0.0 * good, good])):
                with self.subTest(metric=fn.__name__), self.assertRaisesRegex(ValueError, "truth is zero"):
                    fn(np.stack([good, good]), truth, lat)

    def test_metrics_are_exact_at_extreme_finite_scales(self) -> None:
        # Codex P2 on #61 @266900e: norm(axis=1) underflowed a nonzero truth to 0
        # (1e-300: "zero truth") or overflowed numerator and denominator to inf
        # (1e308: inf / inf = NaN); p - t itself overflows for p = -t = 1e308.
        # The H1 energy is quadratic and lost fields below 1e-160 and above 1e154 (2026-12-29).
        lat = triangle_hex_lattice(8)
        truth = np.stack([LameMode(1, 1).evaluate(lat.coords), LameMode(1, 2, "cos").evaluate(lat.coords)])
        reference = {fn: fn(1.1 * truth, truth, lat) for fn in (relative_l2, relative_h1_seminorm, relative_max)}
        for scale in (2.0**-990, 1e-300, 1e300, 2.0**1000, 1e308 / float(np.max(np.abs(truth)))):
            for fn, expected in reference.items():
                with self.subTest(scale=scale, metric=fn.__name__):
                    t = scale * truth
                    self.assertTrue(np.all(np.isfinite(t)) and np.all(np.isfinite(1.1 * t)))
                    got = fn(1.1 * t, t, lat)
                    self.assertTrue(np.all(np.isfinite(got)), got)
                    np.testing.assert_allclose(got, expected, rtol=1e-12)
        big = 1e308 * np.sign(truth + 0.5)
        for fn in (relative_l2, relative_h1_seminorm, relative_max):
            with self.subTest(case="p = -t near the overflow threshold", metric=fn.__name__):
                got = fn(-big, big, lat)
                np.testing.assert_allclose(got, 2.0, rtol=1e-12)
        # A ratio that binary64 cannot hold fails closed instead of reporting inf.
        for fn in (relative_l2, relative_h1_seminorm, relative_max):
            with self.subTest(case="unrepresentable ratio", metric=fn.__name__):
                with self.assertRaisesRegex(ValueError, "not representable"):
                    fn(1e300 * truth, 1e-300 * truth, lat)


class TestMechanisticBaseline(unittest.TestCase):
    def test_second_order_in_space_and_time(self) -> None:
        errors = []
        for n, steps in ((16, 4), (32, 8), (64, 16)):
            data = generate_dataset(TRI, n=n, sample_ids=range(3), dataset_seed=9)
            preds, infos = zip(*(mechanistic_baseline(TRI, u0, data["lattice"], steps=steps) for u0 in data["u0"]))
            errors.append(float(np.mean(relative_l2(np.stack(preds), data["uT"], data["lattice"]))))
            self.assertEqual(infos[0]["n"], n)
            self.assertGreaterEqual(infos[0]["wall_time_s"], 0.0)
            self.assertGreater(infos[0]["cg_iterations"], 0)
        for coarse, fine in zip(errors, errors[1:]):
            self.assertAlmostEqual(math.log2(coarse / fine), 2.0, delta=0.1)

    def test_torus_baseline_and_contract(self) -> None:
        data = generate_dataset(TORUS, n=16, sample_ids=[0], dataset_seed=2)
        pred, _ = mechanistic_baseline(TORUS, data["u0"][0], data["lattice"], steps=8)
        self.assertLess(relative_l2(pred, data["uT"][0], data["lattice"])[0], 0.05)
        with self.assertRaises(ValueError):
            mechanistic_baseline(TRI, data["u0"][0], data["lattice"], steps=8)
        tri = generate_dataset(TRI, n=8, sample_ids=[0], dataset_seed=2)
        for steps, exc in ((0, ValueError), (-1, ValueError), (2.0, TypeError), (True, TypeError)):
            with self.subTest(steps=steps), self.assertRaises(exc):
                mechanistic_baseline(TRI, tri["u0"][0], tri["lattice"], steps=steps)


class TestOperatorMutantGaps(unittest.TestCase):
    """Gaps found by scripts/operator_mutants.py on 2026-12-23: 73 of 290 mutants survived here."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = generate_dataset(TRI, n=8, sample_ids=[4, 2], dataset_seed=5)

    def test_defaults_are_the_registered_task(self) -> None:
        self.assertEqual(TRI.canonical(), {"domain": "triangle_dirichlet", "kappa": 1.0, "t_final": 0.01,
                                           "lambda_cutoff": 600.0, "spectral_decay": 1.0})

    def test_basis_is_complete_for_every_cutoff(self) -> None:
        def brute(domain: str, cutoff: float) -> list:
            if domain == "triangle_dirichlet":
                modes = [LameMode(m, n, p) for m in range(1, 16) for n in range(m, 16)
                         for p in (("sin",) if m == n else ("sin", "cos"))]
            else:
                modes = [TorusMode(p, q, s) for p in range(9) for q in range(-16, 17) if p > 0 or q > 0
                         for s in ("cos", "sin")]
            return sorted(mode.key for mode in modes if mode.eigenvalue <= cutoff)

        for domain, exact in (("triangle_dirichlet", LameMode(1, 4, "sin").eigenvalue),
                              ("torus_periodic", TorusMode(0, 3, "sin").eigenvalue),
                              ("torus_periodic", TorusMode(3, 0, "sin").eigenvalue)):
            # an eigenvalue itself (<= is inclusive), just below it, and a sweep over the shells
            for cutoff in (exact, math.nextafter(exact, 0.0), *np.linspace(60.0, 1500.0, 25)):
                with self.subTest(domain=domain, cutoff=cutoff):
                    config = HeatOperatorTaskConfig(domain=domain, lambda_cutoff=float(cutoff))
                    self.assertEqual(sorted(mode.key for mode in mode_basis(config)), brute(domain, cutoff))

    def test_spectral_decay_is_an_exponent(self) -> None:
        # Only decay = 1 was tested, where a factor and an exponent agree.
        lam = np.array([mode.eigenvalue for mode in mode_basis(TRI)])
        flat = sample_coefficients(TRI, 3, 1) * lam / lam.min()
        steep = sample_coefficients(HeatOperatorTaskConfig(spectral_decay=2.5), 3, 1)
        np.testing.assert_allclose(steep, flat * (lam.min() / lam) ** 2.5, rtol=1e-13)

    def test_digests_cover_what_the_spec_lists(self) -> None:
        # spec/HEAT_OPERATOR_TASK_v1.md section 4, recomputed here field by field.
        lattice, m = self.data["lattice"], self.data["manifest"]
        payload = (lattice.domain.encode() + b"\0" + struct.pack("<qd", lattice.n, lattice.h)
                   + lattice.coords.astype("<f8").tobytes() + lattice.neighbors.astype("<i8").tobytes())
        self.assertEqual(m["lattice_sha256"], hashlib.sha256(payload).hexdigest())
        samples = [hashlib.sha256(b"".join(self.data[key][i].astype("<f8").tobytes()
                                           for key in ("coefficients", "u0", "uT"))).hexdigest() for i in range(2)]
        self.assertEqual(m["sample_sha256"], samples)

        def canonical(value: object) -> str:
            return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

        self.assertEqual(m["config_sha256"], canonical(TRI.canonical()))
        self.assertEqual(m["dataset_sha256"], canonical({
            "config_sha256": m["config_sha256"], "dataset_seed": 5, "sample_ids": [4, 2],
            "lattice_sha256": m["lattice_sha256"], "samples": samples}))
        with self.assertRaises(ValueError):
            task._sha256_json({"x": math.nan})

    def test_malformed_content_is_reported_not_raised(self) -> None:
        lattice = self.data["lattice"]

        def forged(**changes: object) -> HexLattice:
            fields = {name: getattr(lattice, name) for name in ("n", "h", "domain", "coords", "neighbors")}
            return HexLattice(**{**fields, **changes})

        beyond, below = lattice.neighbors.copy(), lattice.neighbors.copy()
        beyond[0, 0], below[0, 0] = lattice.num_nodes, -2
        nan_coords = lattice.coords.copy()
        nan_coords[0, 0] = math.nan
        refused = {"integrity": False, "reproducible": False, "max_relative_deviation": math.inf,
                   "bitwise_identical": False}
        cases = {
            "3-D coordinates": {"lattice": forged(coords=np.zeros((lattice.num_nodes, 3)))},
            "coordinates of rank 1": {"lattice": forged(coords=np.zeros(lattice.num_nodes))},
            "coordinates of rank 3": {"lattice": forged(coords=np.zeros((lattice.num_nodes, 2, 1)))},
            "nan coordinate": {"lattice": forged(coords=nan_coords)},
            "five neighbours": {"lattice": forged(neighbors=lattice.neighbors[:, :5])},
            "float neighbours": {"lattice": forged(neighbors=lattice.neighbors.astype(float))},
            "neighbour out of range": {"lattice": forged(neighbors=beyond)},
            "neighbour below -1": {"lattice": forged(neighbors=below)},
            "repeated sample id": {"sample_ids": [4, 4]},
            "u0 of one sample": {"u0": self.data["u0"][:1]},
            "uT of one sample": {"uT": self.data["uT"][:1]},
            "one coefficient less": {"coefficients": self.data["coefficients"][:, 1:]},
            "nan in u0": {"u0": np.full_like(self.data["u0"], math.nan)},
            "inf in uT": {"uT": np.full_like(self.data["uT"], math.inf)},
        }
        for name, changes in cases.items():
            with self.subTest(case=name):
                self.assertEqual(verify_dataset(self.data["manifest"], {**self.data, **changes}), refused)
        # A valid index at the wrong place: same outcome, but found by comparison with the fresh lattice.
        swapped = lattice.neighbors[:, ::-1].copy()
        self.assertEqual(verify_dataset(self.data["manifest"], {**self.data, "lattice": forged(neighbors=swapped)}),
                         refused)
        for manifest, data, text in ((None, self.data, "manifest must be"), ([], self.data, "manifest must be"),
                                     (self.data["manifest"], {**self.data, "lattice": None}, "must contain a HexLat")):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, text):
                verify_dataset(manifest, data)

    def test_a_lost_sample_is_no_reproduction(self) -> None:
        # Consistent among themselves, but one sample short of the manifest.
        short = {**self.data, "sample_ids": [4], **{k: self.data[k][:1] for k in ("coefficients", "u0", "uT")}}
        self.assertEqual(verify_dataset(self.data["manifest"], short),
                         {"integrity": False, "reproducible": False, "max_relative_deviation": math.inf,
                          "bitwise_identical": False})

    def test_deviation_is_relative_to_the_sample_peak(self) -> None:
        manifest = self.data["manifest"]
        clean = verify_dataset(manifest, self.data)
        self.assertEqual(clean, {"integrity": True, "reproducible": True, "max_relative_deviation": 0.0,
                                 "bitwise_identical": True})  # same process, same machine
        for key in ("u0", "uT", "coefficients"):
            for size, same in ((0.9e-12, True), (1.5e-12, False), (1e-6, False)):
                with self.subTest(key=key, size=size):
                    changed = self.data[key].copy()
                    peak = np.max(np.abs(changed[1]))
                    at = int(np.argmin(np.abs(changed[1])))
                    changed[1, at] += size * peak
                    got = verify_dataset(manifest, {**self.data, key: changed})
                    self.assertAlmostEqual(got["max_relative_deviation"] / size, 1.0, places=2)
                    self.assertEqual((got["integrity"], got["reproducible"]), (False, same))
        lattice = self.data["lattice"]
        moved = lattice.coords.copy()
        moved[0, 0] += 1e-3 * np.max(np.abs(moved))
        got = verify_dataset(manifest, {**self.data, "lattice": HexLattice(
            n=lattice.n, h=lattice.h, domain=lattice.domain, coords=moved, neighbors=lattice.neighbors)})
        self.assertAlmostEqual(got["max_relative_deviation"], 1e-3, places=12)

    def test_a_manifest_with_another_digest_is_not_bitwise_identical(self) -> None:
        got = verify_dataset({**self.data["manifest"], "dataset_sha256": "0" * 64}, self.data)
        self.assertEqual((got["integrity"], got["reproducible"], got["bitwise_identical"]), (False, True, False))

    def test_refusals_name_the_broken_rule(self) -> None:
        lat = self.data["lattice"]
        ones = np.ones((1, lat.num_nodes))
        for call, text in (
            (lambda: HeatOperatorTaskConfig(lambda_cutoff=math.nan), "lambda_cutoff must be finite"),
            (lambda: HeatOperatorTaskConfig(lambda_cutoff=-1.0), "lambda_cutoff must be finite and > 0"),
            (lambda: sample_coefficients(TRI, -1, 0), "dataset_seed must be >= 0"),
            (lambda: generate_dataset(TRI, n=8, sample_ids=[], dataset_seed=0), "must not be empty"),
            (lambda: relative_l2(ones * math.nan, ones, lat), "pred and truth must be finite"),
            (lambda: relative_l2(ones, ones * math.inf, lat), "pred and truth must be finite"),
            (lambda: relative_l2(ones, 0.0 * ones, lat), "L2 norm of the truth is zero"),
            (lambda: relative_h1_seminorm(ones, 0.0 * ones, lat), "H1 seminorm of the truth is zero"),
            (lambda: relative_h1_seminorm(ones, 1e-310 * ones, lat), "H1 seminorm is not representable"),
        ):
            with self.subTest(text=text), np.errstate(all="ignore"), self.assertRaisesRegex(ValueError, text):
                call()

    def test_small_and_constant_truths_are_scored(self) -> None:
        # H1 seminorm far below 1, and a field that is 1.0 everywhere: neither is a zero truth.
        lat = self.data["lattice"]
        truth = np.ones((1, lat.num_nodes))
        for scale in (1.0, 1e-6):
            for metric in (relative_l2, relative_h1_seminorm, relative_max):
                with self.subTest(scale=scale, metric=metric.__name__):
                    np.testing.assert_allclose(metric(1.5 * scale * truth, scale * truth, lat), [0.5], rtol=1e-12)

    def test_baseline_reports_an_elapsed_time(self) -> None:
        started = time.perf_counter()
        _, info = mechanistic_baseline(TRI, self.data["u0"][0], self.data["lattice"], steps=2)
        self.assertTrue(0.0 <= info["wall_time_s"] <= time.perf_counter() - started)


if __name__ == "__main__":
    unittest.main()
