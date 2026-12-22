"""
test_abstain_gate_hex_v3.py
===========================
Contract tests for the split-conformal ABSTAIN gate (spec/ABSTAIN_GATE_v1.md).

The central oracle is exact, not statistical: for n + 1 distinct group scores,
holding each one out in turn and calibrating on the other n must accept exactly
k = ceil((n + 1)(1 - alpha)) of the n + 1 held-out groups, which is the
exchangeability argument behind P(accept) = k / (n + 1) >= 1 - alpha.
"""

from __future__ import annotations

import itertools
import json
import math
import unittest
from fractions import Fraction
from unittest import mock

import numpy as np

import abstain_gate_hex_v3 as gate_module
from abstain_gate_hex_v3 import (
    GATE_SCHEMA,
    REASONS,
    AbstainGate,
    GateContractError,
    GateDecision,
    GroupLeakageError,
    InsufficientCalibrationError,
    alpha_fraction,
    aurc,
    calibrate_abstain_gate,
    calibrate_mondrian,
    calibration_groups_for_conditional_validity,
    check_disjoint_groups,
    component_scales_from_reference,
    conditional_miscoverage_probability,
    conformal_rank,
    decide_mondrian,
    group_maxima,
    knn_novelty_scores,
    min_calibration_groups,
    one_sample_per_group,
    optimal_aurc,
    risk_coverage_curve,
    selective_report,
)


def exact_rank(n: int, alpha: Fraction) -> int:
    return math.ceil((n + 1) * (1 - alpha))


def brute_knn(reference, query, k, normalize, leave_one_out=False):
    ref = np.asarray(reference, dtype=np.float64)
    q = ref if leave_one_out else np.asarray(query, dtype=np.float64)
    if normalize:
        ref = ref / (np.linalg.norm(ref, axis=1, keepdims=True) + 1e-8)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    out = []
    for i, row in enumerate(q):
        dist = [math.sqrt(sum((a - b) ** 2 for a, b in zip(row, other)))
                for j, other in enumerate(ref) if not (leave_one_out and i == j)]
        dist.sort()
        out.append(sum(dist[:min(k, len(dist))]) / min(k, len(dist)))
    return np.array(out)


def calibrate(scores, groups=None, alpha="1/10", **kwargs) -> AbstainGate:
    scores = np.asarray(scores, dtype=np.float64)
    groups = list(range(scores.shape[0])) if groups is None else groups
    return calibrate_abstain_gate(scores, groups, alpha, **kwargs)


class TestAlphaAndRank(unittest.TestCase):
    def test_rank_matches_exact_formula(self) -> None:
        for alpha in ("1/20", "1/10", "3/10", "1/3", 0.05, 0.1, 0.3, Fraction(1, 7)):
            a = alpha_fraction(alpha)
            for n in range(1, 160):
                with self.subTest(alpha=alpha, n=n):
                    k = exact_rank(n, a)
                    if k > n:
                        with self.assertRaises(InsufficientCalibrationError):
                            conformal_rank(n, alpha)
                    else:
                        self.assertEqual(conformal_rank(n, alpha), k)

    def test_minimum_group_counts(self) -> None:
        self.assertEqual(min_calibration_groups("0.05"), 19)
        self.assertEqual(min_calibration_groups(0.05), 19)
        self.assertEqual(min_calibration_groups("0.1"), 9)
        self.assertEqual(min_calibration_groups("1/2"), 1)
        self.assertEqual(conformal_rank(19, "0.05"), 19)
        self.assertEqual(conformal_rank(19, 0.05), 19)
        with self.assertRaises(InsufficientCalibrationError):
            conformal_rank(18, "0.05")
        for alpha in ("1/20", "1/10", "2/7", 0.05, 0.3):
            n_min = min_calibration_groups(alpha)
            conformal_rank(n_min, alpha)
            if n_min > 1:
                with self.assertRaises(InsufficientCalibrationError):
                    conformal_rank(n_min - 1, alpha)

    def test_float_alpha_is_read_as_its_shortest_decimal(self) -> None:
        # The binary value of 0.3 is 0.29999999999999998889...: taken at that value, (n + 1)(1 - alpha)
        # is slightly above 7 for n = 9 and the rank 8, one above the rank of the decimal 0.3 that a
        # config or JSON file states and that Q-Forge computes (GPT review of #138, 2026-12-21).
        self.assertEqual(alpha_fraction("0.3"), Fraction(3, 10))
        self.assertEqual(alpha_fraction(0.3), Fraction(3, 10))
        self.assertEqual(conformal_rank(9, "0.3"), 7)
        self.assertEqual(conformal_rank(9, 0.3), 7)
        self.assertEqual(alpha_fraction(0.1 + 0.2), Fraction("0.30000000000000004"))
        self.assertEqual(alpha_fraction(np.float64(0.25)), Fraction(1, 4))
        self.assertEqual(alpha_fraction(np.float32(0.3)), Fraction("0.30000001192092896"))
        self.assertEqual(alpha_fraction(" 1/20 "), Fraction(1, 20))
        # Percent grid alpha = 1 % .. 99 %, n = 1 .. 200: float and decimal str give the same rank or both
        # refuse (374 refusals). Taken at the binary value the float differed in 256 of these 19 800 cases,
        # always one rank higher (conservative, never below the decimal rank).
        for p in range(1, 100):
            as_float, as_str = float(f"0.{p:02d}"), f"{p}/100"
            self.assertEqual(alpha_fraction(as_float), alpha_fraction(as_str))
            for n in range(1, 201):
                k = math.ceil((n + 1) * (1 - Fraction(p, 100)))
                if k > n:
                    with self.assertRaises(InsufficientCalibrationError):
                        conformal_rank(n, as_float)
                else:
                    self.assertEqual(conformal_rank(n, as_float), k)

    def test_invalid_alpha_and_n_fail_closed(self) -> None:
        for alpha in (True, np.bool_(False), 1j, math.nan, math.inf, 0, 1, 0.0, 1.0, -0.1, "abc", "1/0", None,
                      "nan", [0.1]):
            with self.subTest(alpha=alpha), self.assertRaises(GateContractError):
                alpha_fraction(alpha)
        for n in (0, -3, True, 2.0, "5"):
            with self.subTest(n=n), self.assertRaises(GateContractError):
                conformal_rank(n, "0.1")

    def test_input_rule_min_one_is_invalid_below_n_min(self) -> None:
        # Input section 3.5: q = min(1, ceil((n+1)(1-alpha))/n) takes the maximum when k > n.
        # n = 10, alpha = 0.05: P(accept) = 10/11 = 0.909 < 0.95; the gate refuses instead.
        n, alpha = 10, Fraction(1, 20)
        self.assertGreater(exact_rank(n, alpha), n)
        self.assertLess(Fraction(n, n + 1), 1 - alpha)
        with self.assertRaises(InsufficientCalibrationError):
            calibrate(np.arange(n, dtype=float), alpha="1/20")


class TestExactExchangeability(unittest.TestCase):
    def leave_one_out_accepts(self, values, groups_of, alpha) -> int:
        """Hold out each group, calibrate on the others, count accepted held-out groups."""
        labels = sorted(set(groups_of))
        accepted = 0
        for held in labels:
            cal = [i for i, g in enumerate(groups_of) if g != held]
            test = [i for i, g in enumerate(groups_of) if g == held]
            gate = calibrate_abstain_gate(values[cal], [groups_of[i] for i in cal], alpha)
            decision = gate.decide(values[test])
            accepted += int(not decision.abstain.any())
        return accepted

    def test_exactly_k_of_n_plus_one_singletons(self) -> None:
        rng = np.random.default_rng(11)
        for alpha in ("1/10", "1/20", "1/4", 0.1):
            for n in (min_calibration_groups(alpha), 20, 29, 40):
                with self.subTest(alpha=alpha, n=n):
                    values = rng.permutation(n + 1).astype(float) + rng.uniform(0, 0.5)
                    k = conformal_rank(n, alpha)
                    self.assertEqual(self.leave_one_out_accepts(values, list(range(n + 1)), alpha), k)
                    self.assertGreaterEqual(Fraction(k, n + 1), 1 - alpha_fraction(alpha))
                    self.assertLessEqual(Fraction(k, n + 1), 1 - alpha_fraction(alpha) + Fraction(1, n + 1))

    def test_exactly_k_of_n_plus_one_groups(self) -> None:
        rng = np.random.default_rng(12)
        n = 24
        sizes = rng.integers(1, 5, size=n + 1)
        groups_of = [f"b{g}" for g, size in enumerate(sizes) for _ in range(size)]
        values = rng.normal(size=len(groups_of))
        k = conformal_rank(n, "1/10")
        self.assertEqual(self.leave_one_out_accepts(values, groups_of, "1/10"), k)

    def test_input_quantile_higher_is_one_rank_too_high(self) -> None:
        # Input section 3.5 used torch.quantile(scores, k/n, interpolation="higher"); numpy's
        # method="higher" has the same definition. It reads the (k+1)-th smallest score when
        # k < n, so the leave-one-out count is k + 1 instead of k: valid, but a looser threshold.
        n, alpha = 29, Fraction(1, 10)
        k = exact_rank(n, alpha)
        self.assertLess(k, n)
        values = np.arange(n + 1, dtype=float)
        accepted = 0
        for held in range(n + 1):
            cal = np.delete(values, held)
            tau = np.quantile(cal, min(1.0, k / n), method="higher")
            self.assertEqual(tau, np.sort(cal)[k])
            accepted += int(values[held] <= tau)
        self.assertEqual(accepted, k + 1)


class TestConditionalValidity(unittest.TestCase):
    def test_matches_exact_binomial_tail(self) -> None:
        for n, alpha, eps in ((20, "1/10", 0.0), (40, "1/10", 0.05), (99, "1/20", 0.02), (9, "1/10", 0.1)):
            with self.subTest(n=n, alpha=alpha, eps=eps):
                k = conformal_rank(n, alpha)
                x = Fraction(float(1 - alpha_fraction(alpha)) - eps)
                exact = sum(Fraction(math.comb(n, j)) * x ** j * (1 - x) ** (n - j) for j in range(k, n + 1))
                self.assertAlmostEqual(conditional_miscoverage_probability(n, alpha, eps), float(exact), places=12)

    def test_uniform_case_and_monotone_in_epsilon(self) -> None:
        # n = 1, alpha = 1/2: k = 1, the acceptance rate is Beta(1, 1) = uniform.
        self.assertAlmostEqual(conditional_miscoverage_probability(1, "1/2", 0.1), 0.4, places=14)
        values = [conditional_miscoverage_probability(50, "1/10", e) for e in (0.0, 0.02, 0.05, 0.1)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_planning_returns_the_n_from_which_every_larger_n_holds(self) -> None:
        n = calibration_groups_for_conditional_validity("1/20", 0.02, 0.1, n_max=600)
        for later in range(n, 601):
            self.assertLessEqual(conditional_miscoverage_probability(later, "1/20", 0.02), 0.1 + 1e-12)
        self.assertGreater(conditional_miscoverage_probability(n - 1, "1/20", 0.02), 0.1)
        # the sawtooth: n = 32..38 meet delta with k = n (threshold = maximum), n = 39 (k = 38) does not
        for single in range(32, 39):
            self.assertEqual(conformal_rank(single, "1/20"), single)
            self.assertLessEqual(conditional_miscoverage_probability(single, "1/20", 0.02), 0.1)
        self.assertGreater(conditional_miscoverage_probability(39, "1/20", 0.02), 0.1)
        self.assertGreater(n, 39)
        self.assertEqual(calibration_groups_for_conditional_validity("1/2", 0.4, 0.5, n_max=10), 1)
        with self.assertRaises(GateContractError):
            calibration_groups_for_conditional_validity("1/10", 0.0, 1e-9, n_max=50)
        with self.assertRaises(GateContractError):
            calibration_groups_for_conditional_validity("1/20", 0.05, 0.1, n_max=10)

    def test_invalid_epsilon_and_delta(self) -> None:
        for eps in (-0.01, 0.9, math.nan, True, "0.1"):
            with self.subTest(eps=eps), self.assertRaises(GateContractError):
                conditional_miscoverage_probability(20, "1/10", eps)
        for delta in (0, 1, -1, math.inf, False):
            with self.subTest(delta=delta), self.assertRaises(GateContractError):
                calibration_groups_for_conditional_validity("1/10", 0.05, delta)


class TestKnnNoveltyScores(unittest.TestCase):
    def test_physicsnemo_docstring_example(self) -> None:
        scores = knn_novelty_scores([[0.0, 0.0], [2.0, 0.0]], [[1.0, 0.0]], k=1, normalize=False)
        np.testing.assert_array_equal(scores, [1.0])

    def test_matches_brute_force(self) -> None:
        rng = np.random.default_rng(3)
        ref = rng.normal(size=(17, 3))
        ref[5] = ref[2]  # duplicate rows stay neighbours under leave-one-out
        query = rng.normal(size=(9, 3)) * 2.0
        for normalize in (True, False):
            for k in (1, 3, 16, 17, 50):
                with self.subTest(normalize=normalize, k=k):
                    np.testing.assert_allclose(knn_novelty_scores(ref, query, k, normalize=normalize),
                                               brute_knn(ref, query, k, normalize), rtol=1e-12, atol=1e-14)
                    np.testing.assert_allclose(knn_novelty_scores(ref, k=k, normalize=normalize, leave_one_out=True),
                                               brute_knn(ref, None, k, normalize, True), rtol=1e-12, atol=1e-14)

    def test_blocking_does_not_change_the_result(self) -> None:
        rng = np.random.default_rng(4)
        ref, query = rng.normal(size=(23, 4)), rng.normal(size=(11, 4))
        full = knn_novelty_scores(ref, query, 5)
        full_loo = knn_novelty_scores(ref, k=5, leave_one_out=True)
        for budget in (1, 4, 7, 30, 100):
            with self.subTest(budget=budget), mock.patch.object(gate_module, "_KNN_BLOCK_ELEMENTS", budget):
                np.testing.assert_allclose(knn_novelty_scores(ref, query, 5), full, rtol=1e-13)
                np.testing.assert_allclose(knn_novelty_scores(ref, k=5, leave_one_out=True), full_loo, rtol=1e-13)

    def test_leave_one_out_excludes_only_the_row_itself(self) -> None:
        ref = [[0.0, 0.0], [0.0, 0.0], [3.0, 0.0]]
        np.testing.assert_array_equal(knn_novelty_scores(ref, k=1, normalize=False, leave_one_out=True),
                                      [0.0, 0.0, 3.0])
        np.testing.assert_array_equal(knn_novelty_scores(ref, ref, k=1, normalize=False), [0.0, 0.0, 0.0])

    def test_bad_query_rows_abstain_alone(self) -> None:
        ref = np.eye(3)
        query = np.array([[1.0, 0.0, 0.0], [np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0], [1e200, 1e200, 0.0]])
        for normalize in (True, False):
            with self.subTest(normalize=normalize):
                scores = knn_novelty_scores(ref, query, 2, normalize=normalize)
                self.assertTrue(np.isfinite(scores[0]))
                self.assertTrue(np.isinf(scores[1:]).all())

    def test_normalize_hides_a_pure_magnitude_shift(self) -> None:
        # Blind spot of the default normalize=True (PhysicsNeMo semantics): a row scaled by
        # 1000 lands on the same unit direction and looks in-distribution.
        rng = np.random.default_rng(5)
        ref = rng.normal(size=(40, 4))
        shifted = 1000.0 * ref[:3]
        self.assertTrue((knn_novelty_scores(ref, shifted, 1) < 1e-6).all())
        self.assertTrue((knn_novelty_scores(ref, shifted, 1, normalize=False) > 100.0).all())

    def test_zero_vector_stays_zero(self) -> None:
        scores = knn_novelty_scores([[0.0, 0.0], [1.0, 0.0]], [[0.0, 0.0]], k=1)
        self.assertEqual(scores[0], 0.0)

    def test_invalid_inputs(self) -> None:
        ref = np.eye(3)
        cases = [
            dict(reference=ref, query=ref, k=0), dict(reference=ref, query=ref, k=True),
            dict(reference=ref, query=ref, k=2.0), dict(reference=[[np.nan, 0, 0]], query=ref),
            dict(reference=[[1e200, 1e200, 0.0]], query=ref), dict(reference=ref, query=np.eye(2)),
            dict(reference=ref), dict(reference=ref, query=ref, leave_one_out=True),
            dict(reference=ref[:1], leave_one_out=True), dict(reference=ref, query=ref, normalize=1),
            dict(reference=np.zeros((0, 3)), query=ref), dict(reference=ref[0], query=ref),
            dict(reference=ref.astype(bool), query=ref), dict(reference=[["a", "b"]], query=ref),
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(GateContractError):
                knn_novelty_scores(**kwargs)


class TestScalesAndGroups(unittest.TestCase):
    def test_scales_are_reference_medians(self) -> None:
        np.testing.assert_array_equal(component_scales_from_reference([[1.0, 10.0], [3.0, 30.0], [2.0, 20.0]]),
                                      [2.0, 20.0])
        for bad in ([[0.0, 1.0], [0.0, 2.0]], [[np.nan, 1.0]], np.zeros((0, 2))):
            with self.subTest(bad=bad), self.assertRaises(GateContractError):
                component_scales_from_reference(bad)

    def test_group_maxima(self) -> None:
        ids, maxima = group_maxima([1.0, 5.0, 2.0, np.inf, 0.5], ["b", 7, "b", "7", 3])
        self.assertEqual(ids, ("b", "7", "3"))
        np.testing.assert_array_equal(maxima, [2.0, np.inf, 0.5])
        with self.assertRaises(GateContractError):
            group_maxima([1.0, np.nan], [1, 1])

    def test_labels_are_canonical_and_typed(self) -> None:
        with self.assertRaises(GroupLeakageError):
            check_disjoint_groups(calibration=[7], test=["7"])
        check_disjoint_groups(reference=["r1"], calibration=np.array([1, 2]), test=None)
        for bad in ([True], [1.0], [""], [None], "abc", 5):
            with self.subTest(bad=bad), self.assertRaises(GateContractError):
                group_maxima([1.0] * (len(bad) if isinstance(bad, list) else 3), bad)

    def test_one_sample_per_group(self) -> None:
        groups = ["a", "a", "a", "b", 7, "b", "c"]
        counts = {0: 0, 1: 0, 2: 0, 3: 0, 5: 0}
        for seed in range(300):
            picked = one_sample_per_group(groups, seed)
            self.assertEqual(len(picked), 4)
            self.assertEqual(sorted({groups[i] if i != 4 else "7" for i in picked}), ["7", "a", "b", "c"])
            np.testing.assert_array_equal(picked, one_sample_per_group(groups, seed))
            for i in picked:
                if i in counts:
                    counts[i] += 1
        self.assertTrue(all(c > 60 for c in counts.values()), counts)
        for seed in (-1, True, 1.5, None):
            with self.subTest(seed=seed), self.assertRaises(GateContractError):
                one_sample_per_group(groups, seed)

    def test_leakage_names_both_splits(self) -> None:
        with self.assertRaisesRegex(GroupLeakageError, "'b2'.*'reference'.*'test'"):
            check_disjoint_groups(reference=["b1", "b2"], calibration=["b3"], test=["b2"])


class TestCalibrateAndDecide(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(21)
        self.groups = [g for g in range(30) for _ in range(2)]
        self.scores = rng.gamma(2.0, size=60)
        self.gate = calibrate(self.scores, self.groups, "1/10", reference_groups=["r1", "r2"])

    def test_threshold_is_kth_smallest_group_maximum(self) -> None:
        _, maxima = group_maxima(self.scores, self.groups)
        k = conformal_rank(30, "1/10")
        self.assertEqual(self.gate.rank, k)
        self.assertEqual(self.gate.n_groups, 30)
        self.assertEqual(self.gate.threshold, np.sort(maxima)[k - 1])
        self.assertEqual(self.gate.group_size_range, (2, 2))

    def test_equality_accepts_and_next_float_abstains(self) -> None:
        tau = self.gate.threshold
        decision = self.gate.decide([tau, np.nextafter(tau, np.inf), np.nextafter(tau, -np.inf)])
        self.assertEqual(decision.reasons, ("accept", "novelty", "accept"))
        np.testing.assert_array_equal(decision.thresholds, [tau] * 3)

    def test_accept_iff_p_value_above_alpha(self) -> None:
        maxima = np.asarray(self.gate.calibration_maxima)
        probes = np.r_[maxima, maxima + 1e-9, maxima - 1e-9, -1.0, 1e9]
        decision = self.gate.decide(probes)
        n = self.gate.n_groups
        for s, p, abstain in zip(probes, decision.p_values, decision.abstain):
            count = int((maxima >= s).sum())
            self.assertEqual(p, (1 + count) / (n + 1))
            self.assertEqual(not abstain, Fraction(1 + count, n + 1) > self.gate.alpha)

    def test_reasons_priority_and_p_values(self) -> None:
        tau = self.gate.threshold
        decision = self.gate.decide([np.nan, np.inf, tau * 10, tau * 10, tau / 2],
                                    hard_reject=np.array([True, False, True, False, False]))
        self.assertEqual(decision.reasons, ("non_finite", "non_finite", "hard_reject", "novelty", "accept"))
        np.testing.assert_array_equal(decision.abstain, [True, True, True, True, False])
        self.assertTrue(np.isnan(decision.p_values[:2]).all())
        self.assertTrue(np.isfinite(decision.p_values[2:]).all())
        self.assertEqual(decision.reason_counts(),
                         {"non_finite": 2, "hard_reject": 1, "unknown_stratum": 0, "novelty": 1, "accept": 1})
        self.assertAlmostEqual(decision.coverage, 0.2)
        self.assertTrue(math.isnan(self.gate.decide(np.zeros(0)).coverage))
        with self.assertRaises(GateContractError):
            self.gate.p_values(np.ones((2, 2)))

    def test_multi_component_combination(self) -> None:
        cal = np.array([[1.0, 10.0], [2.0, 5.0], [0.5, 40.0]] * 4)
        gate = calibrate_abstain_gate(cal, list(range(12)), "1/4", component_names=["knn", "residual"],
                                      component_scales=[1.0, 20.0])
        np.testing.assert_array_equal(gate.combined_scores(cal[:3]), [1.0, 2.0, 2.0])
        decision = gate.decide([[0.1, 100.0], [np.nan, 0.0]])
        self.assertEqual(decision.reasons, ("novelty", "non_finite"))
        self.assertEqual(decision.combined_scores[0], 5.0)

    def test_calibration_contract(self) -> None:
        with self.assertRaises(GateContractError):
            calibrate([1.0, np.nan] * 10)
        with self.assertRaises(GateContractError):
            calibrate(np.ones((20, 2)))
        with self.assertRaises(GateContractError):
            calibrate(np.ones((20, 2)), component_scales=[1.0, 0.0])
        with self.assertRaises(GateContractError):
            calibrate(np.ones((20, 2)), component_scales=[1.0, 1.0], component_names=["a"])
        with self.assertRaises(GateContractError):
            calibrate(np.ones((20, 2)), component_scales=[1.0, 1.0], component_names=["a", "a"])
        with self.assertRaises(GateContractError):
            calibrate(np.full(20, 1e300), component_scales=[1e-300])
        with self.assertRaises(GateContractError):
            calibrate(np.ones(20), groups=list(range(19)))
        with self.assertRaises(InsufficientCalibrationError):
            calibrate(np.ones(20), groups=[0, 1] * 10)
        with self.assertRaises(InsufficientCalibrationError):
            calibrate(np.zeros(0))
        with self.assertRaises(GateContractError):
            calibrate(np.ones(20), reference_groups=[])
        with self.assertRaises(GroupLeakageError):
            calibrate(np.ones(20), reference_groups=["5"])

    def test_decide_contract(self) -> None:
        with self.assertRaises(GateContractError):
            self.gate.decide(np.ones((3, 2)))
        with self.assertRaises(GateContractError):
            self.gate.decide(np.ones(3), hard_reject=[1, 0, 1])
        np.testing.assert_array_equal(self.gate.decide(np.zeros(3), hard_reject=[True, False, True]).abstain,
                                      [True, False, True])
        with self.assertRaises(GateContractError):
            self.gate.decide(np.ones(3), hard_reject=np.zeros(2, dtype=bool))
        with self.assertRaises(GateContractError):
            self.gate.decide(np.ones(3, dtype=bool))

    def test_at_alpha_equals_fresh_calibration(self) -> None:
        for alpha in ("1/20", "1/5", 0.3):
            with self.subTest(alpha=alpha):
                fresh = calibrate(self.scores, self.groups, alpha, reference_groups=["r1", "r2"])
                self.assertEqual(self.gate.at_alpha(alpha), fresh)
        with self.assertRaises(InsufficientCalibrationError):
            self.gate.at_alpha("1/100")

    def test_test_group_leakage(self) -> None:
        self.gate.check_test_groups(["t1", 99])
        for leaked in ([3], ["r2"], ["t1", "0"]):
            with self.subTest(leaked=leaked), self.assertRaises(GroupLeakageError):
                self.gate.check_test_groups(leaked)
        bare = AbstainGate.from_dict(self.gate.to_dict())
        with self.assertRaises(GateContractError):
            bare.check_test_groups(["t1"])

    def test_serialization_round_trip(self) -> None:
        for labels in (False, True):
            with self.subTest(labels=labels):
                record = json.loads(json.dumps(self.gate.to_dict(include_group_labels=labels)))
                self.assertEqual(record["schema"], GATE_SCHEMA)
                self.assertEqual(record["alpha"], "1/10")
                restored = AbstainGate.from_dict(record)
                np.testing.assert_array_equal(restored.decide(self.scores).abstain,
                                              self.gate.decide(self.scores).abstain)
                self.assertEqual(restored.threshold, self.gate.threshold)
                if labels:
                    self.assertEqual(restored, self.gate)
                else:
                    self.assertIsNone(restored.calibration_groups)
                    with self.assertRaises(GateContractError):
                        restored.to_dict(include_group_labels=True)
        self.assertNotIn("calibration_groups", self.gate.to_dict())

    def test_tampered_records_fail_closed(self) -> None:
        good = self.gate.to_dict(include_group_labels=True)
        tampering = {
            "schema": "other/v1", "alpha": "1/0", "rank": good["rank"] - 1, "n_groups": True,
            "threshold": float(self.gate.threshold * 2).hex(), "alpha_float": 0.2, "threshold_float": -1.0,
            "calibration_maxima": list(reversed(good["calibration_maxima"])), "component_names": "score",
            "component_scales": [(-1.0).hex()], "calibration_digest": "0" * 64, "reference_digest": "xyz",
            "calibration_groups": good["calibration_groups"][:-1], "reference_groups": ["r1"],
            "group_size_range": [3, 2],
        }
        for key, value in tampering.items():
            with self.subTest(key=key), self.assertRaises(GateContractError):
                AbstainGate.from_dict({**good, key: value})
        moved = float(self.gate.calibration_maxima[self.gate.rank])  # consistent pair, wrong rank
        with self.assertRaisesRegex(GateContractError, "record threshold"):
            AbstainGate.from_dict({**good, "threshold": moved.hex(), "threshold_float": moved})
        for key in ("alpha", "calibration_maxima", "threshold", "group_size_range"):
            with self.subTest(missing=key), self.assertRaises(GateContractError):
                AbstainGate.from_dict({k: v for k, v in good.items() if k != key})
        with self.assertRaises(GateContractError):
            AbstainGate.from_dict([good])


class TestContractEdges(unittest.TestCase):
    def test_remaining_input_shapes_and_names(self) -> None:
        with self.assertRaises(GateContractError):
            calibrate_abstain_gate([[1.0, 2.0], [3.0]], [0, 1], "1/2")
        with self.assertRaises(GateContractError):
            calibrate(np.zeros((20, 0)))
        for names in ([""], [1]):
            with self.subTest(names=names), self.assertRaises(GateContractError):
                calibrate(np.ones(20), component_names=names)
        with self.assertRaises(GateContractError):
            calibrate(np.ones(20), component_names=["a", "b"], component_scales=[1.0, 1.0])
        np.testing.assert_array_equal(knn_novelty_scores(np.eye(2), [[np.nan, 0.0]], 1), [np.inf])

    def test_labels_without_reference_round_trip(self) -> None:
        gate = calibrate(np.arange(20, dtype=float))
        record = gate.to_dict(include_group_labels=True)
        self.assertNotIn("reference_groups", record)
        self.assertIsNone(record["reference_digest"])
        self.assertEqual(AbstainGate.from_dict(record), gate)


class TestMondrian(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(31)
        self.groups = list(range(40))
        self.strata = ["slab"] * 20 + ["tower"] * 20
        self.scores = np.r_[rng.uniform(0, 1, 20), rng.uniform(5, 6, 20)]
        self.gates = calibrate_mondrian(self.scores, self.groups, self.strata, "1/10")

    def test_each_stratum_gets_its_own_threshold(self) -> None:
        self.assertEqual(set(self.gates), {"slab", "tower"})
        for name, rows in (("slab", slice(0, 20)), ("tower", slice(20, 40))):
            fresh = calibrate_abstain_gate(self.scores[rows], self.groups[rows], "1/10")
            self.assertEqual(self.gates[name], fresh)
        # A pooled gate would accept a slab at a tower-sized score; the Mondrian gate does not.
        decision = decide_mondrian(self.gates, [5.5, 5.5, 0.5], ["slab", "tower", "slab"])
        self.assertEqual(decision.reasons, ("novelty", "accept", "accept"))

    def test_unknown_stratum_abstains_per_row(self) -> None:
        decision = decide_mondrian(self.gates, [0.5, np.nan, 0.5, 0.5], ["dome", "dome", "dome", 7],
                                   hard_reject=np.array([False, True, True, False]))
        self.assertEqual(decision.reasons, ("unknown_stratum", "non_finite", "hard_reject", "unknown_stratum"))
        self.assertTrue(decision.abstain.all())
        self.assertTrue(np.isnan(decision.p_values).all())
        self.assertTrue(np.isnan(decision.thresholds).all())

    def test_contract(self) -> None:
        spanning = list(range(40))
        spanning[20] = 0  # group 0 in both strata; each stratum alone would still calibrate
        with self.assertRaisesRegex(GateContractError, "group '0' lies in strata 'slab' and 'tower'"):
            calibrate_mondrian(self.scores, spanning, self.strata, "1/10")
        with self.assertRaisesRegex(InsufficientCalibrationError, "'tower'"):
            calibrate_mondrian(self.scores[:28], self.groups[:28], self.strata[:28], "1/10")
        other = calibrate_abstain_gate(self.scores[:20], self.groups[:20], "1/10", component_names=["x"])
        with self.assertRaises(GateContractError):
            decide_mondrian({"slab": self.gates["slab"], "tower": other}, [1.0], ["slab"])
        for bad in ({}, {"slab": 1}, [self.gates["slab"]]):
            with self.subTest(bad=bad), self.assertRaises(GateContractError):
                decide_mondrian(bad, [1.0], ["slab"])
        for strata in (["slab", ""], ["slab", True], ["slab"], "ab"):
            with self.subTest(strata=strata), self.assertRaises(GateContractError):
                decide_mondrian(self.gates, [1.0, 1.0], strata)


class TestRiskCoverage(unittest.TestCase):
    def test_curve_groups_ties(self) -> None:
        thresholds, coverage, risk = risk_coverage_curve([0.3, 0.1, 0.3, 0.2], [1.0, 0.0, 3.0, 2.0])
        np.testing.assert_array_equal(thresholds, [0.1, 0.2, 0.3])
        np.testing.assert_array_equal(coverage, [0.25, 0.5, 1.0])
        np.testing.assert_allclose(risk, [0.0, 1.0, 1.5])

    def test_aurc_without_ties_is_the_mean_selective_risk(self) -> None:
        rng = np.random.default_rng(41)
        score, loss = rng.permutation(30).astype(float), rng.gamma(1.0, size=30)
        ordered = loss[np.argsort(score)]
        expected = np.mean(np.cumsum(ordered) / np.arange(1, 31))
        self.assertAlmostEqual(aurc(score, loss), expected, places=14)
        self.assertAlmostEqual(optimal_aurc(loss), np.mean(np.cumsum(np.sort(loss)) / np.arange(1, 31)), places=14)

    def test_aurc_with_ties_is_the_mean_over_tie_orders(self) -> None:
        score = np.array([0.0, 1.0, 1.0, 1.0, 2.0, 2.0])
        loss = np.array([0.5, 3.0, 0.0, 1.0, 2.0, 0.25])
        values = []
        for left in itertools.permutations([1, 2, 3]):
            for right in itertools.permutations([4, 5]):
                order = loss[[0, *left, *right]]
                values.append(np.mean(np.cumsum(order) / np.arange(1, 7)))
        self.assertAlmostEqual(aurc(score, loss), float(np.mean(values)), places=14)
        perm = np.array([5, 3, 0, 4, 1, 2])
        self.assertAlmostEqual(aurc(score[perm], loss[perm]), aurc(score, loss), places=14)

    def test_perfect_ranking_has_zero_e_aurc(self) -> None:
        # A first draft scored the oracle with tie blocks closed at their end: for losses (0, 1, 1)
        # it gave optimal 4/9 above the perfect ranking's 7/18, i.e. E-AURC = -1/18.
        score, loss = [0.0, 1.0, 2.0], [0.0, 1.0, 1.0]
        self.assertAlmostEqual(aurc(score, loss), 7 / 18, places=15)
        self.assertAlmostEqual(optimal_aurc(loss), 7 / 18, places=15)
        self.assertEqual(aurc(score, loss) - optimal_aurc(loss), 0.0)

    def test_e_aurc_is_never_negative(self) -> None:
        rng = np.random.default_rng(43)
        for trial in range(200):
            n = int(rng.integers(1, 25))
            score = np.round(rng.normal(size=n), int(rng.integers(0, 2)))
            loss = rng.choice([0.0, 1.0], size=n) if trial % 2 else rng.gamma(1.0, size=n)
            self.assertGreaterEqual(aurc(score, loss) - optimal_aurc(loss), -1e-12)

    def test_constant_score_gives_the_mean_over_all_orders(self) -> None:
        loss = np.array([1.0, 0.0, 0.0, 2.0])
        values = [np.mean(np.cumsum(loss[list(p)]) / np.arange(1, 5)) for p in itertools.permutations(range(4))]
        self.assertAlmostEqual(aurc(np.zeros(4), loss), float(np.mean(values)), places=14)

    def test_invalid_inputs(self) -> None:
        for score, loss in (([np.nan, 1.0], [0.0, 0.0]), ([0.0, 1.0], [-1.0, 0.0]), ([0.0, 1.0], [np.inf, 0.0]),
                            ([0.0], [0.0, 1.0]), ([], [])):
            with self.subTest(score=score, loss=loss), self.assertRaises(GateContractError):
                aurc(score, loss)
        self.assertEqual(aurc([np.inf, 0.0], [1.0, 0.0]), 0.25)


class TestSelectiveReport(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = calibrate(np.arange(20, dtype=float), list(range(20)), "1/10", reference_groups=["r"])
        self.decision = self.gate.decide([1.0, 2.0, 50.0, 3.0, np.nan, 60.0])
        self.strata = ["slab", "slab", "slab", "tower", "tower", "tower"]

    def test_per_stratum_coverage_beside_risk(self) -> None:
        losses = [0.1, 0.3, 9.0, 0.2, np.nan, 7.0]
        report = selective_report(self.decision, losses, self.strata)
        slab, tower = report["slab"], report["tower"]
        self.assertEqual((slab["n"], slab["accepted"]), (3, 2))
        self.assertAlmostEqual(slab["coverage"], 2 / 3)
        self.assertAlmostEqual(slab["selective_risk"], 0.2)
        self.assertAlmostEqual(slab["full_risk"], 9.4 / 3)
        self.assertAlmostEqual(slab["aurc"], aurc([1.0, 2.0, 50.0], [0.1, 0.3, 9.0]))
        self.assertGreaterEqual(slab["e_aurc"], 0.0)
        self.assertEqual(tower["abstain_reasons"], {"non_finite": 1, "hard_reject": 0, "unknown_stratum": 0,
                                                    "novelty": 1})
        self.assertIsNone(tower["full_risk"])
        self.assertIsNone(tower["aurc"])
        pooled = selective_report(self.decision, [0.1, 0.3, 9.0, 0.2, 1.0, 7.0])
        self.assertEqual(list(pooled), ["all"])
        self.assertIsNotNone(pooled["all"]["aurc"])

    def test_nothing_accepted_has_no_selective_risk(self) -> None:
        decision = self.gate.decide([100.0, 200.0])
        report = selective_report(decision, [1.0, 2.0])
        self.assertEqual(report["all"]["coverage"], 0.0)
        self.assertIsNone(report["all"]["selective_risk"])

    def test_contract(self) -> None:
        with self.assertRaises(GateContractError):
            selective_report(self.decision, [np.nan, 0.3, 9.0, 0.2, 0.0, 7.0])
        with self.assertRaises(GateContractError):
            selective_report(self.decision, [-1.0, 0.3, 9.0, 0.2, 0.0, 7.0])
        with self.assertRaises(GateContractError):
            selective_report("decision", [0.0] * 6)
        with self.assertRaises(GateContractError):
            selective_report(self.decision, [0.0] * 6, test_groups=["t"] * 6)
        with self.assertRaises(GroupLeakageError):
            selective_report(self.decision, [0.0] * 6, test_groups=["t", "t", "3", "u", "u", "u"], gate=self.gate)
        with self.assertRaises(GroupLeakageError):
            selective_report(self.decision, [0.0] * 6, test_groups=["r"] * 6, gate={"all": self.gate})
        report = selective_report(self.decision, [0.0] * 6, test_groups=["t"] * 6, gate=self.gate)
        self.assertEqual(report["all"]["n"], 6)

    def test_decision_type(self) -> None:
        self.assertIsInstance(self.decision, GateDecision)
        self.assertEqual(REASONS[-1], "accept")


class TestIndependentAudit(unittest.TestCase):
    def setUp(self):
        self.g = calibrate(range(9), reference_groups=["held"])
        self.r = self.g.to_dict(include_group_labels=True)

    def test_reference_marker_mandatory(self):
        del self.r["reference_groups"], self.r["reference_digest"]
        with self.assertRaises(GateContractError):
            AbstainGate.from_dict(self.r)

    def test_external_split_prevents_null_downgrade(self):
        del self.r["reference_groups"]
        self.r["reference_digest"] = None
        with self.assertRaises(GateContractError):
            AbstainGate.from_split_record(self.r, expected_calibration=range(9), expected_reference=["held"])

    def test_external_groups_checked(self):
        for cal, ref in [(range(1, 10), ["held"]), (range(9), ["wrong"]), (range(9), None)]:
            with self.subTest(cal=cal, ref=ref), self.assertRaises(GateContractError):
                AbstainGate.from_split_record(self.r, expected_calibration=cal, expected_reference=ref)
        g = AbstainGate.from_split_record(self.r, expected_calibration=[*range(9), "0"],
                                          expected_reference=["held"])
        g.check_test_groups(["fresh"])
        with self.assertRaises(GroupLeakageError):
            g.check_test_groups(["held"])

    def test_reference_free_design(self):
        g = calibrate(range(9))
        record = g.to_dict(include_group_labels=True)
        self.assertEqual(g, AbstainGate.from_split_record(record, expected_calibration=range(9),
                                                          expected_reference=None))
        with self.assertRaises(GateContractError):
            AbstainGate.from_split_record(g.to_dict(), expected_calibration=range(9), expected_reference=None)

    def test_dropped_reference_labels(self):
        del self.r["reference_groups"]
        with self.assertRaises(GateContractError):
            AbstainGate.from_dict(self.r).check_test_groups(["held"])

    def test_dropped_calibration_labels(self):
        del self.r["calibration_groups"]
        with self.assertRaises(GateContractError):
            AbstainGate.from_dict(self.r)

    def test_duplicated_labels_in_record(self):
        self.r["calibration_groups"].append("0")
        with self.assertRaises(GateContractError):
            AbstainGate.from_dict(self.r)

    def test_reassembled_overlap(self):
        self.r.update(reference_groups=["0"], reference_digest=gate_module._labels_digest(["0"]))
        with self.assertRaises(GroupLeakageError):
            AbstainGate.from_dict(self.r)

    def test_invalid_record_scalars(self):
        for field, bad in (("rank", 9.0), ("n_groups", 9.0), ("threshold", "0x1p2000"),
                           ("component_names", [[]])):
            with self.subTest(field=field), self.assertRaises(GateContractError):
                AbstainGate.from_dict(dict(self.r, **{field: bad}))

    def test_group_metadata_preserves_unicode(self):
        g = calibrate([1, 2], ["a", "a\0"], "1/2")
        self.assertEqual(g.group_size_range, (1, 1))

    def test_empty_mondrian(self):
        with self.assertRaises(InsufficientCalibrationError):
            calibrate_mondrian([], [], [], "1/10")

    def test_mondrian_inconsistent_alpha(self):
        with self.assertRaises(GateContractError):
            decide_mondrian({"a": self.g, "b": self.g.at_alpha("1/5")}, [1], ["a"])

    def test_mondrian_duplicate_groups(self):
        with self.assertRaises(GroupLeakageError):
            decide_mondrian({"a": self.g, "b": self.g}, [1], ["a"])

    def test_risk_overflow(self):
        with np.errstate(over="raise", invalid="raise"):
            v = np.finfo(float).max
            for x in ([1, 1], [1, 2]):
                r = selective_report(self.g.decide(x), [v, v])["all"]
                self.assertEqual([r[k] for k in ("selective_risk", "full_risk", "aurc", "e_aurc")], [v, v, v, 0.0])
                self.assertEqual(risk_coverage_curve(x, [v, v])[-1][-1], v)
            self.assertEqual(risk_coverage_curve([1, 2], [1e-300, v])[-1][0], 1e-300)

    def test_rounding_does_not_decide(self):
        g = calibrate([1, 2], alpha="0.66666666666666666")
        d = g.decide([2])
        self.assertEqual(d.p_values[0], float(g.alpha))
        self.assertEqual(d.reasons, ("accept",))
        self.assertEqual(g.at_alpha("2/3").decide([2]).reasons, ("novelty",))

    def test_inf_is_not_tied_to_largest_float(self):
        d = self.g.decide([np.finfo(float).max, np.inf])
        self.assertEqual(selective_report(d, [0, 1])["all"]["aurc"], 0.25)

    def test_group_coverage_differs_from_pooled_rows(self):
        d = self.g.decide([0, 0, 9, 1])
        result = selective_report(d, [1] * 4, test_groups=["x", "x", "x", "y"], gate=self.g)["all"]
        self.assertEqual(result["coverage"], 0.75)
        self.assertEqual(result["group_coverage"], 0.5)
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["groups_all_accepted"], 1)

    def test_zero_dimensional_labels(self):
        with self.assertRaises(GateContractError):
            self.g.check_test_groups(np.array(5))


if __name__ == "__main__":
    unittest.main()
