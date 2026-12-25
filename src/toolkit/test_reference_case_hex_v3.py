"""
test_reference_case_hex_v3.py
=============================
Contract tests for the Reality Anchor Phase 0 reference cases:
``hex-heat-tri`` (spec/REFERENCE_CASE_HEX_HEAT_TRI_v1.md), ``hex-heat-torus``
and ``hex-mms-tri`` (spec/REFERENCE_CASES_HEX_PHASE0B_v1.md). The full default
studies run in a few seconds, so CI re-derives every gate on every run. The
lattice, operator, positivity gate and CG tests live in
test_hex_fv_solver_hex_v3.py.
"""

from __future__ import annotations

import dataclasses
import json
import math
import unittest
from unittest import mock

import numpy as np

import hex_fv_solver_hex_v3 as fv
import reference_case_hex_v3 as rc
from hex_fv_solver_hex_v3 import apply_hex_laplacian, torus_hex_lattice, triangle_hex_lattice
from reference_case_hex_v3 import (
    HexHeatTorusConfig,
    HexHeatTriConfig,
    HexMmsTriConfig,
    LameMode,
    TorusMode,
    celik_three_grid,
    hex_heat_torus_reference_spec,
    hex_heat_tri_reference_spec,
    hex_mms_tri_reference_specs,
    observed_order,
    run_hex_heat_torus_study,
    run_hex_heat_tri_study,
    run_hex_mms_tri_study,
)
from reference_spec_hex_v3 import ClaimCeiling, EvidenceStatus, ReferenceKind

_SQRT3 = math.sqrt(3.0)


def _boundary_coords(n: int) -> np.ndarray:
    h = 1.0 / n
    pts = [(h * (i + j / 2), h * j * _SQRT3 / 2)
           for j in range(n + 1) for i in range(n + 1 - j) if i == 0 or j == 0 or i + j == n]
    return np.asarray(pts)


class TestLameModesAreExactDiscreteEigenvectors(unittest.TestCase):
    MODES = (LameMode(1, 1, "sin"), LameMode(1, 2, "sin"), LameMode(1, 2, "cos"),
             LameMode(2, 3, "sin"), LameMode(3, 1, "cos"))

    def test_modes_vanish_on_the_boundary(self) -> None:
        for n in (8, 15):
            pts = _boundary_coords(n)
            for mode in self.MODES:
                with self.subTest(n=n, mode=mode):
                    self.assertLess(np.max(np.abs(mode.evaluate(pts))), 1e-12)

    def test_exact_eigen_residual_on_odd_and_even_lattices(self) -> None:
        for n in (7, 15, 16, 31):
            lat = triangle_hex_lattice(n)
            for mode in self.MODES:
                with self.subTest(n=n, mode=mode):
                    phi = mode.evaluate(lat.coords)
                    lam_h = mode.discrete_eigenvalue(lat.h)
                    residual = apply_hex_laplacian(phi, lat) + lam_h * phi
                    self.assertLess(np.max(np.abs(residual)) / (lam_h * np.max(np.abs(phi))), 1e-12)

    def test_continuous_eigenvalue_formula(self) -> None:
        # lambda = |k|^2 = (16 pi^2 / 9)(m^2 + mn + n^2); fundamental 16 pi^2 / 3
        self.assertAlmostEqual(LameMode(1, 1).eigenvalue, 16 * math.pi**2 / 3, places=12)
        for mode in self.MODES:
            with self.subTest(mode=mode):
                self.assertAlmostEqual(float(mode.wavevector @ mode.wavevector), mode.eigenvalue, places=9)

    def test_isotropic_leading_error_term(self) -> None:
        for mode in self.MODES:
            for h in (1 / 64, 1 / 256):
                with self.subTest(mode=mode, h=h):
                    lam = mode.eigenvalue
                    ratio = (lam - mode.discrete_eigenvalue(h)) / (h * h * lam * lam / 16)
                    self.assertAlmostEqual(ratio, 1.0, delta=0.02 if h == 1 / 64 else 0.002)

    def test_fundamental_matches_the_form_in_issue_60(self) -> None:
        lat = triangle_hex_lattice(32)
        x, y = lat.coords[:, 0], lat.coords[:, 1]
        issue60 = np.sin(4 * np.pi * y / _SQRT3) - np.sin(2 * np.pi * (x + y / _SQRT3)) \
            + np.sin(2 * np.pi * (x - y / _SQRT3))
        np.testing.assert_allclose(LameMode(1, 1).evaluate(lat.coords), -2.0 * issue60, atol=1e-12)

    def test_fundamental_has_one_sign(self) -> None:
        phi = LameMode(1, 1).evaluate(triangle_hex_lattice(40).coords)
        self.assertTrue(np.all(phi < 0.0))

    def test_invalid_modes(self) -> None:
        for args, exc in (((1, 1, "cos"), ValueError), ((0, 1), ValueError), ((1, 0), ValueError),
                          ((1, 1, "tan"), ValueError), ((True, 1), TypeError), ((1.0, 1), TypeError)):
            with self.subTest(args=args), self.assertRaises(exc):
                LameMode(*args)


class TestConvergenceAnalysis(unittest.TestCase):
    def test_observed_order_and_gci_on_synthetic_second_order_data(self) -> None:
        f0, c = 3.0, 0.7
        f = [f0 + c * h**2 for h in (0.25, 0.5, 1.0)]  # finest first
        out = celik_three_grid(*f, ratio=2.0)
        self.assertAlmostEqual(out["observed_order"], 2.0, places=12)
        self.assertFalse(out["oscillatory"])
        self.assertAlmostEqual(out["extrapolated"], f0, places=12)
        e_a21 = abs((f[0] - f[1]) / f[0])
        self.assertAlmostEqual(out["gci_fine"], 1.25 * e_a21 / 3.0, places=15)
        self.assertAlmostEqual(observed_order(4.0, 1.0, 2.0), 2.0, places=15)

    def test_oscillatory_convergence_is_flagged(self) -> None:
        self.assertTrue(celik_three_grid(1.0, 1.1, 0.7)["oscillatory"])
        out = celik_three_grid(1.0, 2.0, 0.0)  # eps32/eps21 = -2: flagged, not an error
        self.assertTrue(out["oscillatory"])
        self.assertAlmostEqual(out["observed_order"], 1.0, places=15)

    def test_degenerate_inputs_fail_closed(self) -> None:
        for args in ((1.0, 1.0, 2.0), (1.0, 2.0, 2.0), (0.0, 1.0, 3.0), (1.0, 2.0, 3.0, 1.0),
                     (float("nan"), 1.0, 2.0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                celik_three_grid(*args)
        for args in ((0.0, 1.0), (1.0, -1.0), (1.0, 2.0, 1.0), (float("inf"), 1.0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                observed_order(*args)


class TestHexHeatTriStudyGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.study = run_hex_heat_tri_study()

    def test_default_study_passes_every_criterion(self) -> None:
        self.assertEqual(len(self.study["criteria"]), 9)
        self.assertEqual([k for k, ok in self.study["criteria"].items() if not ok], [])
        self.assertTrue(self.study["code_verification_pass"])
        self.assertTrue(self.study["solution_verification_pass"])
        self.assertTrue(self.study["passed"])

    def test_reproduces_the_numbers_decided_in_issue_60(self) -> None:
        # #60 (2026-10-06): lambda_h = 51.9649 / 52.4690 / 52.5956 / 52.6273,
        # observed order 1.994 / 1.999 / 2.000, three-grid Richardson 1.993 / 1.998.
        lams = [round(level["lambda_rq"], 4) for level in self.study["levels"]]
        self.assertEqual(lams, [51.9649, 52.469, 52.5956, 52.6273])
        exact_orders = [observed_order(a["lambda_exact"] - a["lambda_rq"], b["lambda_exact"] - b["lambda_rq"])
                        for a, b in zip(self.study["levels"], self.study["levels"][1:])]
        self.assertEqual([round(p, 3) for p in exact_orders], [1.994, 1.999, 2.0])
        self.assertEqual(round(self.study["celik_coarse"]["observed_order"], 3), 1.993)
        self.assertEqual(round(self.study["celik_fine"]["observed_order"], 3), 1.998)

    def test_gci_is_conservative_against_the_exact_error(self) -> None:
        gci = self.study["celik_fine"]["gci_fine"]
        self.assertGreaterEqual(gci, self.study["qoi_exact_rel_error_fine"])
        self.assertLess(gci, 2 * self.study["qoi_exact_rel_error_fine"])  # informative, not vacuous

    def test_evidence_is_strict_json(self) -> None:
        payload = json.dumps(self.study, allow_nan=False, sort_keys=True)
        self.assertEqual(json.loads(payload)["reference_id"], "hex-heat-tri/v1")

    def test_reference_spec_derives_the_verified_ceiling(self) -> None:
        spec = hex_heat_tri_reference_spec(self.study, evidence_ref="results/hex-heat-tri.json")
        self.assertEqual(spec.claim_ceiling(), ClaimCeiling.VERIFIED_NUMERICAL_REFERENCE)
        self.assertEqual(spec.spatial_study.level_count, 4)
        self.assertEqual([lv.level_id for lv in spec.spatial_study.levels], ["N=128", "N=64", "N=32", "N=16"])
        self.assertTrue(spec.spatial_study.supports_verified_reference)
        self.assertIs(spec.temporal_verification.status, EvidenceStatus.NOT_APPLICABLE)
        self.assertIn("N = 16, 32, 64, 128", spec.context_of_use)
        self.assertEqual(spec.to_dict()["claim_ceiling"], "verified_numerical_reference")

    def test_reference_spec_rejects_foreign_input(self) -> None:
        with self.assertRaises(ValueError):
            hex_heat_tri_reference_spec({"schema": "other"}, evidence_ref="x")


class TestGateDiscrimination(unittest.TestCase):
    """A wrong operator must fail the gate and cap the claim at comparison_only."""

    def _assert_capped(self, study, failing: str) -> None:
        self.assertFalse(study["passed"])
        self.assertFalse(study["criteria"][failing])
        spec = hex_heat_tri_reference_spec(study, evidence_ref="results/x.json")
        self.assertEqual(spec.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)

    def test_wrong_stencil_weight_fails(self) -> None:
        engine = fv._engine()
        true_weight = engine.hex_laplacian_stencil_weight
        with mock.patch.object(engine, "hex_laplacian_stencil_weight", side_effect=lambda h: 1.01 * true_weight(h)):
            study = run_hex_heat_tri_study()
        self._assert_capped(study, "C1_eigen_residual")
        self.assertFalse(study["code_verification_pass"])

    def test_first_order_weight_error_fails_the_order_gate(self) -> None:
        # w * (1 + h): consistent, but only first-order accurate.
        engine = fv._engine()
        true_weight = engine.hex_laplacian_stencil_weight
        with mock.patch.object(engine, "hex_laplacian_stencil_weight",
                               side_effect=lambda h: (1 + h) * true_weight(h)):
            study = run_hex_heat_tri_study()
        self._assert_capped(study, "C5_observed_order")
        self.assertFalse(study["criteria"]["C4_heat_error_order"])

    def test_neumann_like_boundary_handling_fails(self) -> None:
        # Dropping Dirichlet slots (the benchmark H1 convention) is a different operator.
        def dropped(u, lattice):
            arr = np.asarray(u, dtype=np.float64)
            w = 2.0 / (3.0 * lattice.h**2)
            valid = lattice.neighbors >= 0
            gathered = np.where(valid, arr[np.clip(lattice.neighbors, 0, None)], 0.0)
            return w * (gathered.sum(1) - valid.sum(1) * arr)

        with mock.patch.object(rc, "apply_hex_laplacian", side_effect=dropped):
            study = run_hex_heat_tri_study()
        self._assert_capped(study, "C1_eigen_residual")

    def test_gci_that_does_not_cover_the_exact_error_fails(self) -> None:
        with mock.patch.object(rc, "_GCI_SAFETY_FACTOR", 0.5):
            study = run_hex_heat_tri_study()
        self._assert_capped(study, "C9_gci_covers_exact_error")
        self.assertTrue(study["code_verification_pass"])

    def test_oscillatory_finest_triplet_is_serialised_as_negative_evidence(self) -> None:
        # Codex P2 on #61 @266900e: celik_three_grid returns a finite p with
        # C6_monotone=False, and passing it on made ConvergenceStudy raise instead
        # of yielding the required comparison_only spec.
        study = json.loads(json.dumps(run_hex_heat_tri_study()))
        levels = study["levels"]
        f2, f3 = levels[-2]["lambda_rq"], levels[-3]["lambda_rq"]
        f1 = f2 - 0.1 * (f2 - f3)  # finest value on the other side of f2: sign change
        levels[-1]["lambda_rq"] = f1
        study["celik_fine"] = celik_three_grid(f1, f2, f3, 2.0)
        self.assertTrue(study["celik_fine"]["oscillatory"])
        self.assertTrue(math.isfinite(study["celik_fine"]["observed_order"]))
        study["criteria"]["C6_monotone"] = False
        try:
            spec = hex_heat_tri_reference_spec(study, evidence_ref="results/x.json")
        except ValueError as exc:
            self.fail(f"an oscillatory study must serialise as negative evidence, not raise: {exc}")
        self.assertEqual(spec.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)
        self.assertIsNone(spec.spatial_study.observed_order)
        self.assertEqual(spec.spatial_study.level_count, 4)
        self.assertEqual(spec.spatial_study.levels[0].quantity_value, f1)
        self.assertIs(spec.spatial_verification.status, EvidenceStatus.FAIL)
        self.assertIn("C6_monotone", spec.spatial_verification.rationale)
        self.assertEqual(spec.to_dict()["claim_ceiling"], "comparison_only")

    def test_each_failed_criterion_caps_the_ceiling(self) -> None:
        passing = run_hex_heat_tri_study()
        code_keys = {"C1_eigen_residual", "C2_rayleigh_matches_closed_form", "C3_isotropic_coefficient",
                     "C4_heat_error_order"}
        for key in passing["criteria"]:
            with self.subTest(criterion=key):
                study = json.loads(json.dumps(passing))
                study["criteria"][key] = False
                spec = hex_heat_tri_reference_spec(study, evidence_ref="results/x.json")
                self.assertEqual(spec.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)
                check = spec.code_verification if key in code_keys else spec.spatial_verification
                self.assertIs(check.status, EvidenceStatus.FAIL)
                self.assertIn(key, check.rationale)


class TestConfigContract(unittest.TestCase):
    def test_invalid_configs(self) -> None:
        for kwargs in ({"levels": (16, 32, 64)}, {"levels": (16, 32, 64, 100)}, {"levels": [16, 32, 64, 128]},
                       {"levels": (16, 20, 25, 31.25)}, {"levels": (64, 80, 100, 125)},
                       {"levels": (2, 4, 8, 16)}, {"kappa": 0.0}, {"t_final": float("inf")}, {"modes": ()},
                       {"modes": ((LameMode(1, 1), 0.0),)}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                HexHeatTriConfig(**kwargs)
        with self.assertRaises(TypeError):
            HexHeatTriConfig(modes=((LameMode(1, 1), True),))
        with self.assertRaises(TypeError):
            run_hex_heat_tri_study(config={"levels": (16, 32, 64, 128)})

    def test_other_valid_levels_and_data_still_pass(self) -> None:
        modes = ((LameMode(1, 1), 2.0), (LameMode(2, 1, "cos"), -1.0))
        study = run_hex_heat_tri_study(HexHeatTriConfig(levels=(12, 24, 48, 96), kappa=0.5, t_final=0.05, modes=modes))
        self.assertTrue(study["passed"], study["criteria"])
        self.assertEqual(study["config"]["levels"], [12, 24, 48, 96])



def _fd_gradient(func, coords: np.ndarray, step: float = 1e-5) -> np.ndarray:
    out = np.zeros_like(coords)
    for axis in range(2):
        e = np.zeros(2)
        e[axis] = step
        out[:, axis] = (func(coords + e) - func(coords - e)) / (2 * step)
    return out


class TestModeGradients(unittest.TestCase):
    def test_lame_gradient_matches_central_differences(self) -> None:
        xy = np.random.default_rng(5).random((40, 2)) * [0.8, 0.6] + [0.1, 0.05]
        for mode in (LameMode(1, 1), LameMode(1, 2, "cos"), LameMode(2, 3, "sin")):
            with self.subTest(mode=mode):
                np.testing.assert_allclose(mode.gradient(xy), _fd_gradient(mode.evaluate, xy),
                                           atol=1e-6 * mode.eigenvalue)


class TestTorusModes(unittest.TestCase):
    MODES = (TorusMode(1, 0, "sin"), TorusMode(1, 1, "cos"), TorusMode(2, -1, "sin"), TorusMode(0, 2, "cos"),
             TorusMode(3, 2, "sin"))

    def test_plane_waves_are_exact_discrete_eigenvectors(self) -> None:
        for n in (6, 16, 30):
            lat = torus_hex_lattice(n)
            for mode in self.MODES:
                with self.subTest(n=n, mode=mode):
                    phi = mode.evaluate(lat.coords)
                    lam_h = mode.discrete_eigenvalue(lat.h)
                    residual = apply_hex_laplacian(phi, lat) + lam_h * phi
                    self.assertLess(np.max(np.abs(residual)) / (lam_h * np.max(np.abs(phi))), 1e-12)

    def test_constant_mode_is_in_the_kernel(self) -> None:
        lat = torus_hex_lattice(12)
        const = TorusMode(0, 0, "cos")
        self.assertEqual(const.eigenvalue, 0.0)
        self.assertEqual(const.discrete_eigenvalue(lat.h), 0.0)
        np.testing.assert_allclose(apply_hex_laplacian(const.evaluate(lat.coords), lat), 0.0, atol=1e-9)

    def test_eigenvalue_and_wavevector(self) -> None:
        for mode in self.MODES:
            with self.subTest(mode=mode):
                k = mode.wavevector
                self.assertAlmostEqual(float(k @ k), mode.eigenvalue, places=9)
                # periodic under both torus periods
                self.assertAlmostEqual(math.cos(k[0]), 1.0, places=12)
                self.assertAlmostEqual(math.cos(k[1] * _SQRT3 / 2), 1.0, places=12)

    def test_invalid_modes(self) -> None:
        for args, exc in (((0, 0, "sin"), ValueError), ((1, 1, "tan"), ValueError), ((1.0, 1), TypeError),
                          ((1, True), TypeError)):
            with self.subTest(args=args), self.assertRaises(exc):
                TorusMode(*args)


class TestHexHeatTorusStudyGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.study = run_hex_heat_torus_study()

    def test_default_study_passes_every_criterion(self) -> None:
        self.assertEqual(len(self.study["criteria"]), 10)
        self.assertEqual([k for k, ok in self.study["criteria"].items() if not ok], [])
        self.assertTrue(self.study["passed"])

    def test_isotropy_across_non_equivalent_directions(self) -> None:
        # Reduced into the fundamental sector [0, 30] degrees the default
        # modes point at 0, 10.9 and 30 degrees; each coefficient ratio -> 1.
        sectors = set()
        for mode, _ in HexHeatTorusConfig().modes:
            if mode.eigenvalue == 0.0:
                continue
            angle = math.degrees(math.atan2(mode.wavevector[1], mode.wavevector[0])) % 60.0
            sectors.add(round(min(angle, 60.0 - angle), 1))
        self.assertEqual(sectors, {0.0, 10.9, 30.0})
        ratios = [c for c in self.study["levels"][-1]["coefficient_ratio"].values() if c is not None]
        self.assertEqual(len(ratios), 3)
        for ratio in ratios:
            self.assertAlmostEqual(ratio, 1.0, delta=1e-3)

    def test_conservation_and_strict_json(self) -> None:
        for level in self.study["levels"]:
            self.assertLessEqual(level["conservation_residual"], 1e-12)
        self.assertEqual(json.loads(json.dumps(self.study, allow_nan=False))["reference_id"], "hex-heat-torus/v1")

    def test_reference_spec_derives_the_verified_ceiling(self) -> None:
        spec = hex_heat_torus_reference_spec(self.study, evidence_ref="results/torus.json")
        self.assertEqual(spec.claim_ceiling(), ClaimCeiling.VERIFIED_NUMERICAL_REFERENCE)
        self.assertIn("periodic hex torus", spec.context_of_use)
        with self.assertRaises(ValueError):
            hex_heat_torus_reference_spec(run_hex_heat_tri_study(), evidence_ref="x")

    def test_non_conservative_operator_fails_c10(self) -> None:
        real = rc.apply_hex_laplacian

        def leaky(u, lattice):  # adds a uniform sink: the column sums no longer vanish
            return real(u, lattice) - 1e-9 * np.asarray(u) * 2.0 / (3.0 * lattice.h**2)

        with mock.patch.object(rc, "apply_hex_laplacian", side_effect=leaky):
            study = run_hex_heat_torus_study()
        self.assertFalse(study["criteria"]["C10_conservation"])
        spec = hex_heat_torus_reference_spec(study, evidence_ref="x")
        self.assertEqual(spec.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)
        self.assertIn("C10_conservation", spec.code_verification.rationale)

    def test_config_contract(self) -> None:
        for kwargs in ({"levels": (15, 30, 60, 120)}, {"levels": (16, 32, 64)}, {"modes": ((LameMode(1, 1), 1.0),)},
                       {"modes": ((TorusMode(0, 0), 1.0),)}, {"kappa": -1.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                HexHeatTorusConfig(**kwargs)
        with self.assertRaises(TypeError):
            run_hex_heat_torus_study(HexHeatTriConfig())


class TestHexMmsTriStudyGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.study = run_hex_mms_tri_study()

    def test_default_study_passes_every_criterion(self) -> None:
        # I1 is judged by V2 (E1012-07); the V1 verdict is pinned separately as
        # negative evidence (TestMmsI1V1Historical).
        self.assertEqual(self.study["thresholds"]["cg_stopping"], "v2")
        self.assertTrue(self.study["i1_contract"].startswith("I1 V2"))
        self.assertEqual(len(self.study["criteria"]), 12)
        self.assertEqual([k for k, ok in self.study["criteria"].items() if not ok], [])
        for key in ("oracle_verification_pass", "code_verification_pass", "solution_verification_pass",
                    "iterative_verification_pass", "passed"):
            self.assertTrue(self.study[key], key)

    def test_i1_v2_reports_each_level_honestly(self) -> None:
        levels = self.study["levels"]
        self.assertEqual([level["n"] for level in levels], [24, 48, 96, 192])
        # Measured 2026-10-12: N=192 stagnates above 1e-13 and is accepted only at the rounding floor.
        self.assertEqual([level["cg_status"] for level in levels],
                         ["converged", "converged", "converged", "at_rounding_floor"])
        self.assertEqual(self.study["thresholds"]["cg_floor_factor"], 8)
        # "converged" only where rtol was reached by both solves (no converged label at the floor).
        self.assertEqual([level["cg_converged"] for level in levels], [True, True, True, False])
        self.assertEqual([level["cg_returned"] for level in levels], [True] * 4)
        for level in levels:
            with self.subTest(n=level["n"]):
                self.assertEqual(level["cg_status_loose"], "converged")
                self.assertLessEqual(level["cg_relative_residual"], level["cg_tol_eff"])
                self.assertEqual(level["cg_tol_eff"], max(1e-13, level["cg_rounding_floor"]))
                # spec v2 section 2: eta <= max(rtol ||b|| / (|| |A||x| || + ||b||), c u),
                # where rtol ||b|| / (...) = rtol * c u / rounding_floor.
                cu = 8 * 2.0**-53
                bound = max(1e-13 * cu / level["cg_rounding_floor"], cu)
                self.assertLessEqual(level["cg_backward_error"], bound * (1 + 1e-12))
                if level["cg_status"] == "converged":
                    self.assertLessEqual(level["cg_relative_residual"], 1e-13)
                else:  # rtol was NOT reached: no "1e-13" claim for this level
                    self.assertGreater(level["cg_relative_residual"], 1e-13)
                    self.assertGreater(level["cg_tol_eff"], 1e-13)
                    self.assertLessEqual(level["cg_backward_error"], cu)

    def test_i1_level_rule_fails_closed(self) -> None:
        ok = {"cg_returned": True, "cg_status": "at_rounding_floor", "cg_relative_residual": 2e-13,
              "cg_tol_eff": 4e-12, "iterative_to_discretisation_ratio": 1e-6}
        # assertIs: the answer goes into the gate's JSON, where None would read "not decided" and not "failed"
        self.assertIs(rc._i1_level_holds(ok, "v2"), True)
        self.assertIs(rc._i1_level_holds(ok, "v1"), False)  # V1 accepts only "converged" at rtol
        for change in ({"cg_relative_residual": 5e-12}, {"cg_relative_residual": math.nan},
                       {"cg_tol_eff": math.nan}, {"cg_status": "not_converged"}, {"cg_returned": False},
                       {"iterative_to_discretisation_ratio": math.nan},
                       {"iterative_to_discretisation_ratio": 2e-3}):
            with self.subTest(change=change):
                self.assertIs(rc._i1_level_holds({**ok, **change}, "v2"), False)
        v1_ok = {**ok, "cg_status": "converged", "cg_relative_residual": 9e-14, "cg_tol_eff": 1e-13}
        self.assertIs(rc._i1_level_holds(v1_ok, "v1"), True)
        self.assertIs(rc._i1_level_holds({**v1_ok, "cg_relative_residual": 1.1e-13}, "v1"), False)

    def test_manufactured_solution_and_source(self) -> None:
        cfg = HexMmsTriConfig()
        boundary = _boundary_coords(48)
        self.assertLess(np.max(np.abs(cfg.solution(boundary))), 1e-12)
        self.assertLess(self.study["oracle"]["source_rel_error_vs_fd"], 1e-10)
        xy = np.random.default_rng(6).random((30, 2)) * [0.6, 0.4] + [0.2, 0.1]
        np.testing.assert_allclose(cfg.kappa_gradient(xy), _fd_gradient(cfg.kappa, xy), atol=1e-7)
        np.testing.assert_allclose(cfg.solution_gradient(xy), _fd_gradient(cfg.solution, xy), atol=1e-6)

    def test_second_order_error_and_negligible_iterative_error(self) -> None:
        for p in self.study["rel_l2_error_orders"][-2:] + self.study["max_error_orders"][-2:]:
            self.assertAlmostEqual(p, 2.0, delta=0.05)
        for level in self.study["levels"]:
            self.assertLess(level["iterative_to_discretisation_ratio"], 1e-3)
            self.assertTrue(level["conductance_symmetric"])
            self.assertAlmostEqual(level["kappa_min"], 0.6, delta=0.01)
        self.assertGreaterEqual(self.study["celik_fine"]["gci_fine"], self.study["qoi_exact_rel_error_fine"])
        self.assertAlmostEqual(self.study["qoi_exact"], 1.5 * _SQRT3, places=12)  # -1/2 * phi_11(centroid)

    def test_reference_specs_derive_oracle_and_verified_ceilings(self) -> None:
        oracle, solver = hex_mms_tri_reference_specs(self.study, evidence_ref="results/mms.json")
        self.assertIs(oracle.kind, ReferenceKind.MANUFACTURED)
        self.assertEqual(oracle.claim_ceiling(), ClaimCeiling.MATHEMATICAL_ORACLE)
        self.assertEqual(solver.claim_ceiling(), ClaimCeiling.VERIFIED_NUMERICAL_REFERENCE)
        self.assertIs(solver.iterative_verification.status, EvidenceStatus.PASS)
        self.assertIn("kappa in [0.6, 1.4]", solver.context_of_use)
        self.assertEqual(json.loads(json.dumps(self.study, allow_nan=False))["oracle_id"], "hex-mms-tri/oracle")
        with self.assertRaises(ValueError):
            hex_mms_tri_reference_specs(run_hex_heat_tri_study(), evidence_ref="x")

    def test_each_failed_criterion_caps_the_solver_ceiling(self) -> None:
        oracle_keys = {"O1_boundary_zero", "O2_source_matches_flux_divergence", "O3_kappa_positive"}
        for key in self.study["criteria"]:
            with self.subTest(criterion=key):
                study = json.loads(json.dumps(self.study))
                study["criteria"][key] = False
                oracle, solver = hex_mms_tri_reference_specs(study, evidence_ref="x")
                self.assertEqual(solver.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)
                expected = ClaimCeiling.COMPARISON_ONLY if key in oracle_keys else ClaimCeiling.MATHEMATICAL_ORACLE
                self.assertEqual(oracle.claim_ceiling(), expected)

    def test_config_contract(self) -> None:
        for kwargs in ({"levels": (16, 32, 64, 128)}, {"levels": (24, 48, 96)}, {"kappa_amplitude": 1.0},
                       {"kappa_amplitude": float("nan")}, {"kappa_amplitude": True}, {"modes": ()},
                       {"modes": ((TorusMode(1, 1), 1.0),)}, {"cg_stopping": "v3"}, {"cg_stopping": None},
                       {"cg_stopping": "V2"}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                HexMmsTriConfig(**kwargs)
        with self.assertRaises(TypeError):
            run_hex_mms_tri_study(HexHeatTriConfig())


class TestMmsI1V1Historical(unittest.TestCase):
    """Negative evidence (E1012-07): the V1 contract of I1 stays red; it is not reinterpreted."""

    def test_v1_contract_stays_blocked_on_n192(self) -> None:
        study = run_hex_mms_tri_study(HexMmsTriConfig(cg_stopping="v1"))
        self.assertTrue(study["i1_contract"].startswith("I1 V1"))
        self.assertIsNone(study["thresholds"]["cg_floor_factor"])
        self.assertEqual([k for k, ok in study["criteria"].items() if not ok], ["I1_iterative_error_negligible"])
        self.assertFalse(study["iterative_verification_pass"])
        self.assertFalse(study["passed"])
        levels = study["levels"]
        self.assertEqual([level["cg_status"] for level in levels],
                         ["converged", "converged", "converged", "not_converged"])
        finest = levels[-1]
        self.assertGreater(finest["cg_relative_residual"], 1e-13)  # measured 2026-10-12: 2.344e-13
        self.assertIsNone(finest["cg_tol_eff"])
        _, solver = hex_mms_tri_reference_specs(study, evidence_ref="x")
        self.assertIs(solver.iterative_verification.status, EvidenceStatus.FAIL)
        self.assertEqual(solver.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)
        json.dumps(study, allow_nan=False)


class TestMmsGateDiscrimination(unittest.TestCase):
    """Realistic defects must fail the MMS gate; a valid alternative must not."""

    LEVELS = (12, 24, 48, 96)

    def _study(self):
        return run_hex_mms_tri_study(HexMmsTriConfig(levels=self.LEVELS))

    def test_kappa_at_the_node_instead_of_the_midpoint_fails(self) -> None:
        def node_kappa(lattice, kappa):
            c = np.empty(lattice.neighbors.shape)
            for s in range(6):
                c[:, s] = kappa(lattice.coords)
            for s in range(3):
                rows = np.nonzero(lattice.neighbors[:, s] >= 0)[0]
                c[lattice.neighbors[rows, s], s + 3] = c[rows, s]
            return c

        with mock.patch.object(rc, "edge_conductances", side_effect=node_kappa):
            study = self._study()
        self.assertFalse(study["criteria"]["M1_error_order"])  # first order only
        self.assertTrue(study["oracle_verification_pass"])
        oracle, solver = hex_mms_tri_reference_specs(study, evidence_ref="x")
        self.assertEqual(solver.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)
        self.assertEqual(oracle.claim_ceiling(), ClaimCeiling.MATHEMATICAL_ORACLE)

    def test_source_without_the_kappa_gradient_term_fails_the_oracle(self) -> None:
        def incomplete(self, coords):
            xy = np.asarray(coords, dtype=float)
            return self.kappa(xy) * sum(float(a) * m.eigenvalue * m.evaluate(xy) for m, a in self.modes)

        with mock.patch.object(HexMmsTriConfig, "source", incomplete):
            study = self._study()
        self.assertFalse(study["criteria"]["O2_source_matches_flux_divergence"])
        oracle, solver = hex_mms_tri_reference_specs(study, evidence_ref="x")
        self.assertEqual(oracle.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)
        self.assertEqual(solver.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)

    def test_wrong_stencil_weight_fails(self) -> None:
        engine = fv._engine()
        true_weight = engine.hex_laplacian_stencil_weight
        with mock.patch.object(engine, "hex_laplacian_stencil_weight", side_effect=lambda h: 1.01 * true_weight(h)):
            study = self._study()
        self.assertFalse(study["criteria"]["M1_error_order"])
        self.assertFalse(study["passed"])

    def test_non_converged_cg_fails_i1_instead_of_crashing(self) -> None:
        # spec Phase 0b I1: "On every level CG converges at rtol = 1e-13". A
        # ConvergenceError is evidence (I1 false), not a passed level.
        real = rc.solve_steady_diffusion

        def stalls_on_the_finest(lattice, kappa, source, *, rtol, stopping):
            self.assertEqual(stopping, "v2")  # the study solves with the I1 V2 rule
            u, info = real(lattice, kappa, source, rtol=rtol, stopping=stopping)
            if lattice.n == self.LEVELS[-1] and rtol == rc._MMS_CG_RTOL:
                raise fv.ConvergenceError("stalled", best=u, best_relative_residual=info["relative_residual"],
                                          iterations=info["iterations"])
            return u, info

        with mock.patch.object(rc, "solve_steady_diffusion", side_effect=stalls_on_the_finest):
            try:
                study = self._study()
            except fv.ConvergenceError as exc:
                self.fail(f"a non-converged level crashed the study instead of failing I1: {exc}")
        self.assertEqual([level["cg_returned"] for level in study["levels"]], [True, True, True, False])
        self.assertEqual(study["levels"][-1]["cg_status"], "not_converged")
        self.assertEqual([k for k, ok in study["criteria"].items() if not ok], ["I1_iterative_error_negligible"])
        _, solver = hex_mms_tri_reference_specs(study, evidence_ref="x")
        self.assertIs(solver.iterative_verification.status, EvidenceStatus.FAIL)
        with mock.patch.object(rc, "solve_steady_diffusion", side_effect=fv.ConvergenceError("no iterate")):
            with self.assertRaisesRegex(fv.ConvergenceError, "no iterate"):
                self._study()

    def test_early_cg_stop_fails_the_iterative_criterion(self) -> None:
        with mock.patch.object(rc, "_MMS_CG_RTOL", 1e-3):
            study = self._study()
        self.assertFalse(study["criteria"]["I1_iterative_error_negligible"])
        _, solver = hex_mms_tri_reference_specs(study, evidence_ref="x")
        self.assertIs(solver.iterative_verification.status, EvidenceStatus.FAIL)
        self.assertEqual(solver.claim_ceiling(), ClaimCeiling.COMPARISON_ONLY)

    def test_arithmetic_mean_conductance_is_a_valid_second_order_alternative(self) -> None:
        def mean_kappa(lattice, kappa):
            c = np.empty(lattice.neighbors.shape)
            for s in range(6):
                c[:, s] = 0.5 * (kappa(lattice.coords) + kappa(lattice.coords + lattice.h * fv.SLOT_DIRECTIONS[s]))
            for s in range(3):
                rows = np.nonzero(lattice.neighbors[:, s] >= 0)[0]
                c[lattice.neighbors[rows, s], s + 3] = c[rows, s]
            return c

        with mock.patch.object(rc, "edge_conductances", side_effect=mean_kappa):
            study = run_hex_mms_tri_study()
        self.assertTrue(study["criteria"]["M1_error_order"])  # the gate is not over-fitted to one scheme
        self.assertTrue(study["passed"], [k for k, ok in study["criteria"].items() if not ok])


def _heat_levels(ns, *, rate=5.0, error=0.01, order=2.0):
    """Synthetic evidence that meets every heat criterion: second order in h, all residuals zero."""
    levels = []
    for n in ns:
        h = ns[0] / n
        levels.append({
            "n": n, "h": 1.0 / n, "num_nodes": n, "eigen_residual_max": 0.0, "lambda_rq": rate * (1 - error * h**order),
            "lambda_h_closed_form": rate * (1 - error * h**order), "lambda_exact": rate,
            "coefficient_ratio": {"constant": None, "wave": 1.0}, "heat_rel_l2_error": h**2, "heat_max_error": h**2,
            "conservation_residual": 0.0})
    return levels


class TestOperatorMutantGaps(unittest.TestCase):
    """Faults no test noticed until 2026-12-24 (scripts/operator_mutants.py: 139 of 754 mutants survived)."""

    # -- the numbers of the specs -------------------------------------

    def test_thresholds_and_default_data_are_those_of_the_specs(self) -> None:
        heat = {"order_band": [1.95, 2.05], "eigen_residual_tol": 1e-10, "rayleigh_tol": 1e-10,
                "coefficient_band": [0.99, 1.01], "asymptotic_tol": 0.05, "gci_safety_factor": 1.25}
        small = (4, 8, 16, 32)
        tri = run_hex_heat_tri_study(HexHeatTriConfig(levels=small))
        self.assertEqual(tri["thresholds"], heat)
        self.assertEqual({k: v for k, v in tri["config"].items() if k != "levels"}, {
            "refinement_ratio": 2.0, "kappa": 1.0, "t_final": 0.01, "qoi_mode": [1, 1, "sin"],
            "modes": [[1, 1, "sin", 1.0], [1, 2, "sin", 0.5], [1, 2, "cos", 0.25]]})
        torus = run_hex_heat_torus_study(HexHeatTorusConfig(levels=(6, 12, 24, 48)))
        self.assertEqual(torus["thresholds"], {**heat, "conservation_tol": 1e-12})
        self.assertEqual({k: v for k, v in torus["config"].items() if k != "levels"}, {
            "refinement_ratio": 2.0, "kappa": 1.0, "t_final": 0.01, "qoi_mode": [1, 1, "cos"],
            "modes": [[0, 0, "cos", 0.3], [1, 1, "cos", 1.0], [2, -1, "sin", 0.5], [1, 0, "sin", 0.25]]})
        mms = run_hex_mms_tri_study(HexMmsTriConfig(levels=(3, 6, 12, 24)))
        self.assertEqual({k: v for k, v in mms["thresholds"].items() if not k.startswith("cg_")}, {
            "order_band": [1.95, 2.05], "asymptotic_tol": 0.05, "gci_safety_factor": 1.25, "boundary_tol": 1e-12,
            "source_tol": 1e-8, "fd_step": 1e-4, "fd_points": 64, "iterative_ratio": 1e-3})
        self.assertEqual((mms["thresholds"]["cg_rtol"], mms["thresholds"]["cg_rtol_loose"]), (1e-13, 1e-10))
        self.assertEqual(mms["config"]["modes"], [[1, 1, "sin", -0.5], [1, 2, "cos", 0.2]])
        self.assertEqual(mms["config"]["qoi_point"], [0.5, math.sqrt(3.0) / 6.0])

    # -- the config ---------------------------------------------------

    def test_numpy_numbers_give_the_evidence_of_python_numbers(self) -> None:
        # Defect (2026-12-24): they passed the check, were not stored, and the evidence was no JSON.
        def modes(kind, *numbers):
            return tuple((kind(np.int64(a), np.int32(b), parity), np.float32(0.5)) for a, b, parity in numbers)

        def plain(kind, *numbers):
            return tuple((kind(a, b, parity), 0.5) for a, b, parity in numbers)

        lame, waves = ((1, 1, "sin"), (1, 2, "cos")), ((1, 1, "cos"), (2, -1, "sin"))
        for run, config, small, kind, numbers, extra in (
                (run_hex_heat_tri_study, HexHeatTriConfig, (4, 8, 16, 32), LameMode, lame, ("kappa", "t_final")),
                (run_hex_heat_torus_study, HexHeatTorusConfig, (6, 12, 24, 48), TorusMode, waves, ("kappa", "t_final")),
                (run_hex_mms_tri_study, HexMmsTriConfig, (3, 6, 12, 24), LameMode, lame, ("kappa_amplitude",))):
            with self.subTest(config=config.__name__):
                converted = config(levels=tuple(np.array(small)), modes=modes(kind, *numbers),
                                   **{name: np.float32(0.25) for name in extra})
                study = run(converted)
                self.assertEqual({type(getattr(converted, name)) for name in extra}, {float})
                expected = run(config(levels=small, modes=plain(kind, *numbers), **dict.fromkeys(extra, 0.25)))
                self.assertEqual(json.dumps(study, allow_nan=False), json.dumps(expected, allow_nan=False))

    def test_a_checked_config_cannot_be_changed_afterwards(self) -> None:
        for config, name in ((LameMode(1, 1), "m"), (TorusMode(1, 1), "p"), (HexHeatTriConfig(), "levels"),
                             (HexHeatTorusConfig(), "kappa"), (HexMmsTriConfig(), "kappa_amplitude")):
            with self.subTest(config=type(config).__name__), self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(config, name, -1)

    def test_the_smallest_lattices_and_odd_levels_are_accepted(self) -> None:
        for config, levels in ((HexHeatTriConfig, (3, 6, 12, 24)), (HexHeatTriConfig, (5, 10, 20, 40)),
                               (HexHeatTorusConfig, (4, 8, 16, 32)), (HexMmsTriConfig, (3, 6, 12, 24))):
            with self.subTest(config=config.__name__, levels=levels):
                self.assertEqual(config(levels=levels).levels, levels)

    def test_the_refinement_ratio_must_exceed_1_3(self) -> None:
        self.assertEqual(HexHeatTriConfig(levels=(27, 36, 48, 64)).refinement_ratio, 4 / 3)
        with self.assertRaisesRegex(ValueError, "refinement ratio > 1.3"):
            HexHeatTriConfig(levels=(1000, 1300, 1690, 2197))

    def test_every_number_of_a_config_is_checked(self) -> None:
        for build, error, message in (
                (lambda: HexHeatTorusConfig(t_final=0.0), ValueError, "t_final"),
                (lambda: HexHeatTorusConfig(kappa=True), TypeError, "kappa must be a real number"),
                (lambda: HexHeatTriConfig(kappa="1"), TypeError, "kappa must be a real number"),
                (lambda: HexHeatTriConfig(t_final=10**400), ValueError, "t_final must fit in a finite float"),
                (lambda: HexMmsTriConfig(kappa_amplitude=False), TypeError, "kappa_amplitude"),
                (lambda: HexMmsTriConfig(kappa_amplitude="0.4"), TypeError, "kappa_amplitude")):
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                build()

    # -- Celik's formulas ---------------------------------------------

    def test_celik_with_a_ratio_whose_powers_and_products_differ(self) -> None:
        # f(h) = 1 + h^3 at h = 1/9, 1/3, 1: order 3, r^p = 27 (with r = 2 and p = 2, r^p and r * p are both 4)
        f1, f2, f3 = 1 + 1 / 729, 1 + 1 / 27, 2.0
        result = celik_three_grid(f1, f2, f3, 3.0)
        self.assertAlmostEqual(result["observed_order"], 3.0, places=12)
        self.assertAlmostEqual(result["gci_fine"], 1.25 * ((f2 - f1) / f1) / 26, places=14)
        self.assertAlmostEqual(result["extrapolated"], 1.0, places=12)

    def test_celik_flags_only_a_sign_change_and_refuses_order_zero(self) -> None:
        # a finest value of exactly 1 is a value like any other; differences that grow are not oscillation
        self.assertFalse(celik_three_grid(1.0, 2.0, 2.5)["oscillatory"])
        self.assertTrue(celik_three_grid(1.0, 2.0, 1.5)["oscillatory"])
        with self.assertRaisesRegex(ValueError, "observed order is zero"):
            celik_three_grid(1.0, 2.0, 3.0)

    def test_a_sequence_that_runs_away_from_its_limit_is_no_convergence(self) -> None:
        # Defect (2026-12-24): the error grows fourfold with every refinement, and |ln| made order 2 of it:
        # C5, C6, C7 and C8 held, only C9 failed, and the ReferenceSpec raised instead of reporting it.
        exact = 5.0
        away = [exact * (1 - 1e-4 * 4**k) for k in range(4)]
        fine, _, criteria, _ = rc._solution_criteria(away, exact, 2.0)
        self.assertAlmostEqual(fine["observed_order"], 2.0, places=9)
        self.assertTrue(fine["diverging"])
        self.assertFalse(criteria["C6_monotone"])
        towards, _, criteria, _ = rc._solution_criteria(away[::-1], exact, 2.0)
        self.assertFalse(towards["diverging"])
        self.assertTrue(all(criteria.values()), criteria)
        # differences that grow, that grow and alternate, that shrink (also slowly), that shrink and alternate
        cases = ((1, 2, 2.5), (1, 2, 1.5), (1, 2, 4), (1, 2, 3.5), (1, 2, 0))
        self.assertEqual([celik_three_grid(*f)["diverging"] for f in cases], [True, True, False, False, False])
        changes = {index: {"lambda_rq": value, "lambda_h_closed_form": value} for index, value in enumerate(away)}
        self.assertEqual(self._heat(changes),
                         ["C6_monotone", "C7_asymptotic_range", "C9_gci_covers_exact_error"])

    def test_the_asymptotic_range_needs_a_coarse_triplet_that_converges(self) -> None:
        # Review 2026-12-24: both sequences have |p| = 2 on both triplets, so C5 to C9 all held.
        for coarsest, holds in ((106.0, False), (89.0, False), (121.0, True)):  # changes 1, -16, 16 after 4 and 1
            with self.subTest(coarsest=coarsest):
                _, coarse, criteria, _ = rc._solution_criteria([coarsest, 105.0, 101.0, 100.0], 100 - 1 / 3, 2.0)
                self.assertAlmostEqual(coarse["observed_order"], 2.0, places=12)
                self.assertEqual([name for name, held in criteria.items() if not held],
                                 [] if holds else ["C7_asymptotic_range"])

    def test_the_gci_criteria_on_both_sides_of_their_thresholds(self) -> None:
        qoi, exact = [1.0, 2.0, 2.5, 3.0], 4.0  # the finest value is off by exactly a quarter
        for gci, reported, covers in ((0.25, True, True), (0.2499, True, False), (0.0, True, False),
                                      (-0.1, False, False), (math.nan, False, False), (math.inf, False, True)):
            celik = {"observed_order": 2.0, "oscillatory": False, "diverging": False, "gci_fine": gci}
            with self.subTest(gci=gci), mock.patch.object(rc, "celik_three_grid", return_value=celik):
                criteria = rc._solution_criteria(qoi, exact, 2.0)[2]
                self.assertEqual((criteria["C8_gci_reported"], criteria["C9_gci_covers_exact_error"]),
                                 (reported, covers))

    def test_the_band_includes_its_ends(self) -> None:
        values = (1.9499999, 1.95, 2.0, 2.05, 2.0500001, math.nan, math.inf)
        self.assertEqual([rc._within(value, rc.ORDER_BAND) for value in values],
                         [False, True, True, True, False, False, False])

    # -- the evidence of one level ------------------------------------

    def test_shapes_other_than_m_by_2_are_refused(self) -> None:
        for coords in (np.zeros(2), np.zeros((2, 3)), np.zeros((1, 2, 2))):
            with self.subTest(shape=coords.shape), self.assertRaisesRegex(ValueError, r"shape \(M, 2\)"):
                LameMode(1, 1).evaluate(coords)

    def test_residuals_are_normalised_as_the_spec_says(self) -> None:
        # an operator that is off by a known field: residual = max|field| / (scale of the operator * max|phi|)
        for lattice, mode in ((triangle_hex_lattice(8), LameMode(1, 2, "cos")), (torus_hex_lattice(8), TorusMode(1, 1)),
                              (torus_hex_lattice(8), TorusMode(0, 0))):
            phi = mode.evaluate(lattice.coords)
            rate = mode.discrete_eigenvalue(lattice.h) if mode.eigenvalue else 2 / (3 * lattice.h**2)
            with self.subTest(mode=mode), mock.patch.object(
                    rc, "apply_hex_laplacian", lambda u, g: apply_hex_laplacian(u, g) - 3.0):
                got = rc._mode_evidence(mode, lattice)["eigen_residual"]
                self.assertAlmostEqual(got * rate * np.abs(phi).max(), 3.0, places=9)

        def leaky(u, lattice):
            return apply_hex_laplacian(u, lattice) + 1.0

        lattice = torus_hex_lattice(8)
        seen = []
        with mock.patch.object(rc, "apply_hex_laplacian", lambda u, g: seen.append(u) or leaky(u, g)):
            residual = rc._conservation_residual(lattice)
        self.assertAlmostEqual(residual, 64 / (2 / (3 / 64) * np.abs(seen[0]).sum()), places=12)

    def test_the_worst_mode_counts_not_only_the_one_of_interest(self) -> None:
        lattice, config = triangle_hex_lattice(16), HexHeatTriConfig()
        for worst in range(3):
            residuals = {mode: 1e-3 if index == worst else 1e-6 for index, (mode, _) in enumerate(config.modes)}
            original = rc._mode_evidence
            with mock.patch.object(rc, "_mode_evidence", lambda mode, grid: {
                    **original(mode, grid), "eigen_residual": residuals[mode]}):  # noqa: B023 - called in this round
                level = rc._heat_level_evidence(lattice, LameMode(1, 1), config, False)
            self.assertEqual(level["eigen_residual_max"], 1e-3)

    def test_a_mode_that_vanishes_on_the_lattice_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "vanishes on the N=3 lattice"):
            run_hex_heat_tri_study(HexHeatTriConfig(levels=(3, 6, 12, 24), modes=((LameMode(1, 2), 1.0),)))

    # -- the gates, each on both sides of its threshold ---------------

    def _heat(self, changes, *, conservation=True):
        levels = _heat_levels((8, 16, 32, 64))
        for index, change in changes.items():
            for name, value in change.items():
                levels[index][name] = value(levels[index][name]) if callable(value) else value
        with mock.patch.object(rc, "_heat_level_evidence", side_effect=levels):
            study = rc._heat_study(HexHeatTorusConfig(levels=(8, 16, 32, 64)), lattice_fn=lambda n: n,
                                   qoi_mode=TorusMode(1, 1), schema="s", reference_id="r", spec="s",
                                   conservation=conservation, mode_fields=lambda mode: [])
        failed = [name for name, holds in study["criteria"].items() if not holds]
        self.assertEqual(study["passed"], not failed)
        return failed

    def test_every_heat_criterion_on_both_sides_of_its_threshold(self) -> None:
        def times(factor):
            return lambda value: value * factor

        c = ["C1_eigen_residual", "C2_rayleigh_matches_closed_form", "C3_isotropic_coefficient", "C4_heat_error_order"]
        for changes, failed in (
                ({}, []),
                ({0: {"eigen_residual_max": 1e-10}}, []), ({0: {"eigen_residual_max": 1.5e-10}}, c[:1]),
                ({1: {"lambda_h_closed_form": times(1 + 0.9e-10)}}, []),
                ({1: {"lambda_h_closed_form": times(1 + 1.5e-10)}}, c[1:2]),
                ({1: {"lambda_h_closed_form": times(1 - 1.5e-10)}}, c[1:2]),
                ({3: {"coefficient_ratio": {"a": 0.991, "b": None, "c": 1.009}}}, []),
                ({3: {"coefficient_ratio": {"a": 0.985}}}, c[2:3]), ({3: {"coefficient_ratio": {"a": 1.015}}}, c[2:3]),
                ({2: {"coefficient_ratio": {"a": 0.5}}}, []),           # only the finest level counts
                ({0: {"heat_rel_l2_error": times(1.2)}}, []),           # only the two finest pairs count
                ({1: {"heat_rel_l2_error": times(1.2)}}, c[3:4]), ({3: {"heat_rel_l2_error": times(0.9)}}, c[3:4]),
                ({2: {"conservation_residual": 1e-12}}, []),
                ({2: {"conservation_residual": 1.5e-12}}, ["C10_conservation"])):
            with self.subTest(changes=str(changes)[:80]):
                self.assertEqual(self._heat(changes), failed)
        self.assertEqual(self._heat({2: {"conservation_residual": 1.0}}, conservation=False), [])

    def test_the_asymptotic_range_on_both_sides_of_its_threshold(self) -> None:
        # The coarse triplet alone reads the first level: shift it until its order differs by 0.03 or 0.07.
        for difference, failed in ((0.03, []), (-0.03, []), (0.07, ["C7_asymptotic_range"]),
                                   (-0.07, ["C7_asymptotic_range"])):
            f1, f2 = (level["lambda_rq"] for level in _heat_levels((8, 16, 32, 64))[2:0:-1])
            coarse = f2 + (f2 - f1) * 2 ** (2 + difference)
            with self.subTest(difference=difference):
                self.assertEqual(self._heat({0: {"lambda_rq": coarse, "lambda_h_closed_form": coarse}}), failed)

    def test_only_usable_orders_and_estimates_reach_the_reference_spec(self) -> None:
        def study(order, gci, oscillatory=False, diverging=False):
            usable = math.isfinite(order) and order > 0
            return {"celik_fine": {"observed_order": order, "gci_fine": gci, "oscillatory": oscillatory,
                                   "diverging": diverging}, "criteria": {"C7_asymptotic_range": True},
                    "levels": _heat_levels((8, 16, 32, 64), order=order if usable else 2.0)}

        for order, gci, expected in ((0.5, 0.25, (0.5, 0.25)), (2.0, 0.0, (2.0, 0.0)), (0.0, 0.1, (None, 0.1)),
                                     (-1.0, -0.1, (None, None)), (math.inf, math.inf, (None, None)),
                                     (math.nan, math.nan, (None, None))):
            with self.subTest(order=order, gci=gci):
                result = rc._spatial_study(study(order, gci), "q", "lambda_rq", "log")
                self.assertEqual((result.observed_order, result.fine_grid_relative_error_estimate), expected)
                statement = rc._uncertainty(study(order, gci), "log")
                self.assertEqual(None if statement is None else statement.value, expected[1])
        oscillating, diverging = study(2.0, 0.1, True), study(2.0, 0.1, False, True)
        result = rc._spatial_study(oscillating, "q", "lambda_rq", "log")
        self.assertEqual((result.observed_order, result.fine_grid_relative_error_estimate), (None, 0.1))
        result = rc._spatial_study(diverging, "q", "lambda_rq", "log")
        self.assertEqual((result.observed_order, result.fine_grid_relative_error_estimate), (None, None))
        self.assertIsNone(rc._uncertainty(diverging, "log"))

    def test_every_mms_criterion_on_both_sides_of_its_threshold(self) -> None:
        ns, config = (3, 6, 12, 24), HexMmsTriConfig(levels=(3, 6, 12, 24))
        exact = float(config.solution(np.array([[0.5, math.sqrt(3) / 6]]))[0])

        def run(changes):
            levels = [{"n": n, "h": 1 / n, "kappa_min": 0.5, "conductance_symmetric": True, "positivity_dt_bound": 0.1,
                       "cg_returned": True, "cg_status": "converged", "cg_relative_residual": 1e-14,
                       "cg_tol_eff": 1e-13, "iterative_to_discretisation_ratio": 1e-6, "rel_l2_error": (3 / n)**2,
                       "max_error": (3 / n)**2, "u_centroid": exact * (1 + 0.1 * (3 / n)**2)} for n in ns]
            for index, change in changes.items():
                levels[index].update(change)
            with mock.patch.object(rc, "_mms_level_evidence", side_effect=levels):
                study = run_hex_mms_tri_study(config)
            failed = [name for name, holds in study["criteria"].items() if not holds]
            self.assertEqual(study["passed"], not failed)
            return failed

        order, iterative = ["M1_error_order"], ["I1_iterative_error_negligible"]
        for changes, failed in (
                ({}, []), ({0: {"kappa_min": 1e-300}}, []), ({0: {"kappa_min": 0.0}}, ["O3_kappa_positive"]),
                ({1: {"conductance_symmetric": False}}, ["M2_conductance_symmetric"]),
                ({1: {"positivity_dt_bound": None}}, ["M3_positivity_gate"]),
                ({0: {"rel_l2_error": 1.2, "max_error": 1.2}}, []),     # only the two finest pairs count
                ({1: {"rel_l2_error": 0.3}}, order), ({1: {"max_error": 0.3}}, order),
                ({3: {"rel_l2_error": 0.02}}, order), ({3: {"max_error": 0.02}}, order),
                ({2: {"cg_relative_residual": 1e-13}}, []), ({2: {"cg_relative_residual": 1.1e-13}}, iterative),
                ({2: {"iterative_to_discretisation_ratio": 1e-3}}, []),
                ({2: {"iterative_to_discretisation_ratio": 1.1e-3}}, iterative)):
            with self.subTest(changes=changes):
                self.assertEqual(run(changes), failed)

    # -- the oracle of the manufactured solution ----------------------

    def test_boundary_points_are_the_whole_boundary(self) -> None:
        for n in (3, 7):
            points = rc._triangle_boundary_coords(n)
            corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3) / 2]])
            expected = {tuple(np.round(corners[a] + k / n * (corners[(a + 1) % 3] - corners[a]), 9) + 0.0)
                        for a in range(3) for k in range(n)}
            self.assertEqual(len(points), 3 * n)
            self.assertEqual({tuple(np.round(p, 9) + 0.0) for p in points}, expected)

    def test_interior_points_lie_inside_at_the_stated_distance(self) -> None:
        points = rc._interior_sample_points(400)
        self.assertEqual(points.shape, (400, 2))
        self.assertTrue(np.array_equal(points[:64], rc._interior_sample_points(64)))
        corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3) / 2]])
        distances = []
        for a in range(3):  # signed distance to each edge, positive on the side of the triangle
            edge, offset = corners[(a + 1) % 3] - corners[a], points - corners[a]
            distances.append(edge[0] * offset[:, 1] - edge[1] * offset[:, 0])
        distances = np.array(distances)
        self.assertGreaterEqual(distances.min(), 0.05)
        # they fill the allowed region up to its three edges instead of a part of it
        self.assertTrue((distances.min(axis=1) < 0.07).all(), distances.min(axis=1))

    def test_the_boundary_check_is_relative_to_the_solution(self) -> None:
        config = HexMmsTriConfig(levels=(3, 6, 12, 24))
        inside = np.array([[0.5, 0.2], [0.4, 0.3]])
        largest = np.abs(config.solution(triangle_hex_lattice(24).coords)).max()
        with mock.patch.object(rc, "_triangle_boundary_coords", return_value=inside) as boundary:
            study = run_hex_mms_tri_study(config)
        boundary.assert_called_once_with(24)
        self.assertAlmostEqual(study["oracle"]["boundary_ratio"], np.abs(config.solution(inside)).max() / largest,
                               places=12)
        self.assertFalse(study["criteria"]["O1_boundary_zero"])

    def test_the_centroid_must_be_a_node(self) -> None:
        lattice = triangle_hex_lattice(6)
        self.assertTrue(np.allclose(lattice.coords[rc._centroid_index(lattice)], [0.5, math.sqrt(3) / 6]))
        for n in (4, 5):
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, f"not a node of the N={n} lattice"):
                rc._centroid_index(triangle_hex_lattice(n))

    def test_a_solve_without_an_iterate_is_an_error_not_evidence(self) -> None:
        lattice, best = triangle_hex_lattice(3), np.zeros(1)
        for known in ({}, {"best": best}, {"best_relative_residual": 0.1}):
            error = fv.ConvergenceError("stalled", iterations=3, **known)
            with self.subTest(known=list(known)), mock.patch.object(rc, "solve_steady_diffusion", side_effect=error), \
                    self.assertRaises(fv.ConvergenceError):
                rc._mms_solve(lattice, np.ones((1, 6)), np.ones(1), 1e-13, "v2")


if __name__ == "__main__":
    unittest.main()
