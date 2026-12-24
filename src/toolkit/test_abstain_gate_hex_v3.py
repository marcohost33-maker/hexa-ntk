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

import dataclasses
import enum
import hashlib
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
    KnnScorer,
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
    kwargs.setdefault("scorer", None)  # hand-written scores: explicitly unbound
    return calibrate_abstain_gate(scores, groups, alpha, **kwargs)


def named(gate, stratum):
    """A gate that names its stratum: decide_mondrian takes no other (spec section 6)."""
    return dataclasses.replace(gate, stratum=stratum)


def reseal(record):
    """The record with a digest that fits its content, so that the check behind the digest is the one tested."""
    return {**record, "record_digest": gate_module._record_digest(record)}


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

    def test_alpha_must_stay_inside_zero_one_as_a_float(self) -> None:
        # Equalita F2 / Gemini HX138-F4 (2026-12-23): 1 - 1e-17 is below 1, but float(alpha) == 1.0, and
        # p > float(alpha) could never hold while the gate accepted.
        for alpha in (Fraction(1) - Fraction(1, 10**17), Fraction(1, 10**400), "0.99999999999999999999"):
            with self.subTest(alpha=alpha), self.assertRaisesRegex(GateContractError, "also as a float"):
                alpha_fraction(alpha)
        edge = math.nextafter(1.0, 0.0)
        self.assertEqual(float(alpha_fraction(edge)), edge)
        gate = calibrate(np.arange(19.0), alpha=Fraction(19, 20) + Fraction(1, 10**12))
        self.assertEqual(gate.decide([0.0, 1e9]).reasons, ("accept", "novelty"))
        self.assertTrue(gate.p_values([0.0])[0] > float(gate.alpha))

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
            gate = calibrate_abstain_gate(values[cal], [groups_of[i] for i in cal], alpha, scorer=None)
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
        for budget in (1, 4, 7, 30, 100):  # the same bits, not only close (fixed order of every sum)
            with self.subTest(budget=budget), mock.patch.object(gate_module, "_KNN_BLOCK_ELEMENTS", budget):
                np.testing.assert_array_equal(knn_novelty_scores(ref, query, 5), full)
                np.testing.assert_array_equal(knn_novelty_scores(ref, k=5, leave_one_out=True), full_loo)

    def test_scores_follow_the_fixed_order_of_summation(self) -> None:
        # Plain Python floats in the order the spec states (section 10): squares added feature by
        # feature, the k nearest distances added exactly (math.fsum). Bit-equal on any IEEE machine;
        # 12 features, so numpy's pairwise sum (8 accumulators) would already differ.
        def unit(row, normalize):
            row = [float(v) for v in row]
            if not normalize:
                return row
            total = 0.0
            for v in row:
                total += v * v
            return [v / (math.sqrt(total) + 1e-8) for v in row]

        def fixed_order(ref, query, k, normalize, leave_one_out=False):
            refs = [unit(r, normalize) for r in ref]
            out = []
            for i, q in enumerate(refs if leave_one_out else [unit(r, normalize) for r in query]):
                dists = []
                for j, r in enumerate(refs):
                    if not (leave_one_out and i == j):
                        total = 0.0
                        for a, b in zip(q, r):
                            total += (a - b) * (a - b)
                        dists.append(math.sqrt(total))
                nearest = sorted(dists)[:k]
                out.append(math.fsum(nearest) / len(nearest))
            return out

        rng = np.random.default_rng(12)
        ref, query = rng.normal(size=(31, 12)) * 3.0, rng.normal(size=(13, 12)) * 3.0
        for normalize in (True, False):
            for k in (1, 5, 30, 40):
                with self.subTest(normalize=normalize, k=k):
                    np.testing.assert_array_equal(knn_novelty_scores(ref, query, k, normalize=normalize),
                                                  fixed_order(ref, query, k, normalize))
                    np.testing.assert_array_equal(knn_novelty_scores(ref, k=k, normalize=normalize, leave_one_out=True),
                                                  fixed_order(ref, None, k, normalize, leave_one_out=True))

    def test_the_mean_does_not_rely_on_the_order_partition_returns(self) -> None:
        # numpy leaves the order inside a partition undefined (2.5.3 happens to return it sorted).
        # A partition that hands the k nearest back in descending order must not change a bit.
        partition = np.partition

        def descending(a, kth, axis=-1):
            out = np.sort(a, axis=axis)
            out[:, :kth + 1] = out[:, kth::-1]
            return out

        # Distances over 16 orders of magnitude, so that the order of a plain sum changes its bits.
        rng = np.random.default_rng(13)
        ref = (rng.uniform(1.0, 2.0, size=40) * 10.0 ** rng.integers(-8, 9, size=40))[:, None]
        query = rng.uniform(-1e-9, 1e-9, size=(25, 1))
        exact = [math.fsum(sorted(abs(q - r) for r in ref[:, 0])[:30]) / 30 for q in query[:, 0]]
        self.assertGreater(sum(sum(sorted(abs(q - r) for r in ref[:, 0])[:30][::-1]) / 30 != e
                               for q, e in zip(query[:, 0], exact)), 0)  # a plain sum would differ
        np.testing.assert_array_equal(knn_novelty_scores(ref, query, 30, normalize=False), exact)
        with mock.patch.object(np, "partition", descending):
            self.assertIsNot(np.partition, partition)
            np.testing.assert_array_equal(knn_novelty_scores(ref, query, 30, normalize=False), exact)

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
    def test_a_label_is_its_characters_or_its_int(self) -> None:
        # Equalita N3 (2026-12-23): str() made the str Enum member E.A == "geb1" the label "E.A", so the
        # leakage check missed "geb1". Gemini HX138-F1: str.__str__ must not reach int labels.
        class Building(str, enum.Enum):
            A = "geb1"

        class Number(enum.IntEnum):
            B = 7

        self.assertEqual((str(Building.A), Building.A), ("Building.A", "geb1"))
        gate = calibrate(np.arange(19.0), [Building.A, *range(100, 118)], "1/20", reference_groups=["ref"])
        self.assertIn("geb1", gate.calibration_groups)
        with self.assertRaisesRegex(GroupLeakageError, "'geb1'"):
            gate.check_test_groups(["geb1"])
        with self.assertRaisesRegex(GroupLeakageError, "'geb1'"):
            check_disjoint_groups(reference=[Building.A], test=["geb1"])
        with self.assertRaisesRegex(GroupLeakageError, "'7'"):
            calibrate(np.arange(19.0), [Number.B, *range(100, 118)], "1/20").check_test_groups([7])
        with self.assertRaisesRegex(GroupLeakageError, "'0'"):  # Gemini's input: ints, no TypeError
            calibrate_abstain_gate(range(9), range(9), "1/10", reference_groups=[0], scorer=None)
        gates = calibrate_mondrian(np.arange(19.0), range(19), [Building.A] * 19, "1/20", scorer=None)
        self.assertEqual(set(gates), {"geb1"})
        self.assertEqual(decide_mondrian(gates, [1.0, 1.0], ["geb1", Building.A]).reasons, ("accept", "accept"))
        self.assertEqual(decide_mondrian({Building.A: gates["geb1"]}, [1.0], ["geb1"]).reasons, ("accept",))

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
        self.assertTrue(np.isnan(decision.p_values[:3]).all())
        self.assertTrue(np.isfinite(decision.p_values[3:]).all())
        # The novelty p-value of the hard-rejected row stays available on request.
        self.assertTrue(np.isfinite(self.gate.p_values(decision.combined_scores)[2]))
        self.assertEqual(decision.reason_counts(),
                         {"non_finite": 2, "hard_reject": 1, "unknown_stratum": 0, "novelty": 1, "accept": 1})
        self.assertAlmostEqual(decision.coverage, 0.2)
        self.assertTrue(math.isnan(self.gate.decide(np.zeros(0)).coverage))
        with self.assertRaises(GateContractError):
            self.gate.p_values(np.ones((2, 2)))

    def test_multi_component_combination(self) -> None:
        cal = np.array([[1.0, 10.0], [2.0, 5.0], [0.5, 40.0]] * 4)
        gate = calibrate_abstain_gate(cal, list(range(12)), "1/4", component_names=["knn", "residual"],
                                      component_scales=[1.0, 20.0], scorer=None)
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
        tampering = {  # each resealed: the named check has to refuse it, not the digest
            "schema": ("other/v1", "not a"), "alpha": ("1/0", "malformed"), "rank": (good["rank"] - 1, "rank 27"),
            "n_groups": (True, "n_groups must be an int"), "alpha_float": (0.2, "alpha_float"),
            "threshold": (float(self.gate.threshold * 2).hex(), "threshold_float"),
            "threshold_float": (-1.0, "threshold_float"),
            "calibration_maxima": (list(reversed(good["calibration_maxima"])), "finite and sorted"),
            "component_names": ("score", "component_names must be a list"),
            "component_scales": ([(-1.0).hex()], "scales must be finite and > 0"),
            "calibration_digest": ("0" * 64, "calibration_groups do not match"),
            "reference_digest": ("xyz", "64 lower-case hex digits"),
            "calibration_groups": (good["calibration_groups"][:-1], "calibration_groups do not match"),
            "reference_groups": (["r1"], "reference_groups do not match"),
            "group_size_range": ([3, 2], "group_size_range must be"),
        }
        for key, (value, message) in tampering.items():
            with self.subTest(key=key), self.assertRaisesRegex(GateContractError, message):
                AbstainGate.from_dict(reseal({**good, key: value}))
        moved = float(self.gate.calibration_maxima[self.gate.rank])  # consistent pair, wrong rank
        with self.assertRaisesRegex(GateContractError, "threshold .* != recomputed"):
            AbstainGate.from_dict(reseal({**good, "threshold": moved.hex(), "threshold_float": moved}))
        with self.assertRaises(GateContractError):
            AbstainGate.from_dict([good])


class TestContractEdges(unittest.TestCase):
    def test_remaining_input_shapes_and_names(self) -> None:
        with self.assertRaises(GateContractError):
            calibrate_abstain_gate([[1.0, 2.0], [3.0]], [0, 1], "1/2", scorer=None)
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
        self.gates = calibrate_mondrian(self.scores, self.groups, self.strata, "1/10", scorer=None)

    def test_each_stratum_gets_its_own_threshold(self) -> None:
        self.assertEqual(set(self.gates), {"slab", "tower"})
        for name, rows in (("slab", slice(0, 20)), ("tower", slice(20, 40))):
            fresh = calibrate_abstain_gate(self.scores[rows], self.groups[rows], "1/10", scorer=None)
            self.assertEqual(self.gates[name], dataclasses.replace(fresh, stratum=name))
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

    def test_hard_reject_abstains_in_a_known_stratum(self) -> None:
        decision = decide_mondrian(self.gates, [0.5, 0.5, 5.5], ["slab", "slab", "tower"],
                                   hard_reject=[True, False, True])
        self.assertEqual(decision.reasons, ("hard_reject", "accept", "hard_reject"))
        np.testing.assert_array_equal(decision.abstain, [True, False, True])
        np.testing.assert_array_equal(np.isnan(decision.p_values), [True, False, True])

    def test_equals_the_stratum_gate_row_by_row(self) -> None:
        rng = np.random.default_rng(32)
        scores = np.r_[rng.uniform(0, 7, 200), np.nan, np.inf, -np.inf, self.gates["slab"].threshold]
        strata = [("slab", "tower")[i % 2] for i in range(203)] + ["slab"]
        hard = rng.uniform(size=204) < 0.2
        together = decide_mondrian(self.gates, scores, strata, hard_reject=hard)
        for i, stratum in enumerate(strata):
            alone = self.gates[stratum].decide(scores[i:i + 1], hard_reject=hard[i:i + 1], stratum=stratum)
            self.assertEqual((together.reasons[i], together.abstain[i]), (alone.reasons[0], alone.abstain[0]))
            np.testing.assert_array_equal([together.p_values[i], together.thresholds[i]],
                                          [alone.p_values[0], alone.thresholds[0]])

    def test_a_gate_is_refused_under_another_stratum(self) -> None:
        records = {key: json.loads(json.dumps(g.to_dict())) for key, g in self.gates.items()}
        loaded = {key: AbstainGate.from_dict(record) for key, record in records.items()}
        self.assertEqual(decide_mondrian(loaded, [5.5, 5.5], ["slab", "tower"]).reasons, ("novelty", "accept"))
        with self.assertRaisesRegex(GateContractError, "stratum 'tower' is filed under 'slab'"):
            decide_mondrian({"slab": loaded["tower"], "tower": loaded["slab"]}, [5.5], ["slab"])
        for bad in ("", 7):
            with self.subTest(bad=bad), self.assertRaisesRegex(GateContractError, "stratum must be"):
                AbstainGate.from_dict(reseal({**records["slab"], "stratum": bad}))

    def test_every_gate_names_its_stratum_and_decides_only_its_rows(self) -> None:
        # Equalita N2 (2026-12-23): unnamed gates under swapped keys decided, and a named gate's decide()
        # took rows of any stratum.
        slab, tower = (calibrate(self.scores[rows], self.groups[rows]) for rows in (slice(0, 20), slice(20, 40)))
        for gates in ({"slab": tower, "tower": slab}, {"slab": tower}):
            with self.subTest(keys=list(gates)), self.assertRaisesRegex(GateContractError, "names no stratum"):
                decide_mondrian(gates, [5.5], ["slab"])
        for wrong in (None, "tower", 7):
            with self.subTest(stratum=wrong), self.assertRaisesRegex(
                    GateContractError, "given to the gate of stratum 'slab'"):
                self.gates["slab"].decide([0.5], stratum=wrong)
        self.assertEqual(self.gates["slab"].decide([0.5, 5.5], stratum="slab").reasons, ("accept", "novelty"))
        with self.assertRaisesRegex(GateContractError, "given to the gate of stratum None"):
            slab.decide([0.5], stratum="slab")
        seven = named(slab, "7")  # keys follow the label rule: 7 and "7" are one stratum
        self.assertEqual(decide_mondrian({7: seven}, [0.5, 0.5], [7, "7"]).reasons, ("accept", "accept"))
        self.assertEqual(seven.decide([0.5], stratum=7).reasons, ("accept",))
        with self.assertRaisesRegex(GateContractError, "two gates under one stratum"):
            decide_mondrian({7: seven, "7": seven}, [0.5], [7])

    def test_gates_of_another_reference_are_refused(self) -> None:
        # Equalita R20 (2026-12-23): without the reference comparison every earlier test stayed green.
        def gate(rows, stratum, reference):
            return named(calibrate(self.scores[rows], self.groups[rows], reference_groups=reference), stratum)

        slab = gate(slice(0, 20), "slab", ["r1"])
        for reference in (["r2"], None, ["r1", "r2"]):
            with self.subTest(reference=reference), self.assertRaisesRegex(
                    GateContractError, "common alpha and reference"):
                decide_mondrian({"slab": slab, "tower": gate(slice(20, 40), "tower", reference)}, [0.5], ["slab"])
        self.assertEqual(decide_mondrian({"slab": slab, "tower": gate(slice(20, 40), "tower", ["r1"])},
                                         [0.5, 5.5], ["slab", "tower"]).reasons, ("accept", "accept"))

    def test_contract(self) -> None:
        spanning = list(range(40))
        spanning[20] = 0  # group 0 in both strata; each stratum alone would still calibrate
        with self.assertRaisesRegex(GateContractError, "group '0' lies in strata 'slab' and 'tower'"):
            calibrate_mondrian(self.scores, spanning, self.strata, "1/10", scorer=None)
        with self.assertRaisesRegex(InsufficientCalibrationError, "'tower'"):
            calibrate_mondrian(self.scores[:28], self.groups[:28], self.strata[:28], "1/10", scorer=None)
        for change in (dict(component_names=["x"]), dict(component_scales=[2.0]), dict(scorer={"kind": "other"})):
            other = named(calibrate(self.scores[20:], self.groups[20:], **change), "tower")
            with self.subTest(change=change), self.assertRaisesRegex(GateContractError, "must share component names"):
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

    def test_what_is_passed_in_cannot_change_the_gate_later(self):
        # GPT HX-01 (2026-12-23): a list given to dataclasses.replace stayed the gate's own, and setting
        # scales[0] = 10 afterwards made the calibrated threshold 8 accept the score 9.
        gate = calibrate_abstain_gate(range(9), range(9), "1/10", scorer=None)
        scales = [1.0]
        scaled = dataclasses.replace(gate, component_scales=scales)
        scales[0] = 10.0
        self.assertEqual(scaled.decide([8.0, 9.0]).reasons, ("accept", "novelty"))
        maxima, names, sizes = list(gate.calibration_maxima), ["x"], [1, 1]
        rebuilt = dataclasses.replace(gate, calibration_maxima=maxima, component_names=names, group_size_range=sizes)
        maxima[-1], names[0], sizes[1] = 1e9, "y", 99
        self.assertEqual((rebuilt.threshold, rebuilt.calibration_maxima, rebuilt.component_names,
                          rebuilt.group_size_range), (8.0, gate.calibration_maxima, ("x",), (1, 1)))
        # (1 + 0) / (9 + 1), one float step below alpha = 1/10 (rounded to decide like the gate); 0.2 if 1e9 counted
        self.assertAlmostEqual(rebuilt.p_values([8.5])[0], 0.1, places=12)
        self.assertEqual(rebuilt.decide([9.0]).reasons, ("novelty",))
        held, groups = {"held"}, set(self.g.calibration_groups)
        labelled = dataclasses.replace(self.g, reference_groups=held, calibration_groups=groups)
        held.add("0")
        groups.discard("0")
        with self.assertRaisesRegex(GroupLeakageError, "'0'"):
            labelled.check_test_groups(["0"])
        self.assertEqual(labelled.reference_groups, frozenset({"held"}))

        class Building(str, enum.Enum):
            A = "geb1"

        plain = dataclasses.replace(gate, component_scales=np.array([2.0]), threshold=np.float64(8.0),
                                    stratum=Building.A, alpha=Fraction(1, 10), rank=np.int64(9),
                                    component_names=(Building.A,))
        self.assertEqual([type(v) for v in (plain.threshold, plain.component_scales[0], plain.stratum,
                                            plain.component_names[0], plain.rank)], [float, float, str, str, int])
        self.assertIs(type(plain.component_scales), tuple)
        for change in ({"component_scales": ["2"]}, {"component_scales": [True]}, {"calibration_maxima": None},
                       {"component_scales": {"x": 1.0}}, {"threshold": "8"}, {"calibration_groups": ["0"]},
                       {"reference_groups": {0}}, {"group_size_range": [1.5, 2]}):
            with self.subTest(change=change), self.assertRaises(GateContractError):
                dataclasses.replace(self.g, **change)

    def test_reference_marker_mandatory(self):
        del self.r["reference_groups"], self.r["reference_digest"]
        with self.assertRaises(GateContractError):
            AbstainGate.from_dict(self.r)

    def test_external_split_prevents_null_downgrade(self):
        del self.r["reference_groups"]
        self.r["reference_digest"] = None
        forged = reseal(self.r)
        AbstainGate.from_dict(forged).check_test_groups(["held"])  # alone, the forged record looks complete
        with self.assertRaisesRegex(GateContractError, "reference groups differ"):
            AbstainGate.from_split_record(forged, expected_calibration=range(9), expected_reference=["held"])

    def test_external_scorer_checked(self):
        settings = {"kind": "density", "components": 3}
        record = calibrate(range(9), scorer=settings).to_dict(include_group_labels=True)
        split = dict(expected_calibration=range(9), expected_reference=None)
        AbstainGate.from_split_record(record, expected_scorer=settings, **split)
        for other in (None, {**settings, "components": 4}):
            with self.subTest(other=other), self.assertRaisesRegex(GateContractError, "scorer settings"):
                AbstainGate.from_split_record(record, expected_scorer=other, **split)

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
            AbstainGate.from_dict(reseal(self.r))

    def test_empty_reference_set(self):
        self.r.update(reference_groups=[], reference_digest=gate_module._labels_digest([]))
        with self.assertRaisesRegex(GateContractError, "empty reference"):
            AbstainGate.from_dict(reseal(self.r))

    def test_unlabelled_record_scores_but_cannot_check_leakage(self):
        bare = AbstainGate.from_dict(self.g.to_dict())
        with self.assertRaisesRegex(GateContractError, "names no stratum"):
            decide_mondrian({"id": bare}, [1], ["id"])
        self.assertEqual(decide_mondrian({"id": named(bare, "id")}, [1], ["id"]).reasons, ("accept",))
        with self.assertRaises(GateContractError):
            bare.check_test_groups(["fresh"])

    def test_invalid_record_scalars(self):
        for field, bad in (("rank", 9.0), ("n_groups", 9.0), ("threshold", "0x1p2000"),
                           ("component_names", [[]])):
            with self.subTest(field=field), self.assertRaisesRegex(
                    GateContractError, "must be an int|malformed|must be non-empty str"):
                AbstainGate.from_dict(reseal(dict(self.r, **{field: bad})))

    def test_group_metadata_preserves_unicode(self):
        g = calibrate([1, 2], ["a", "a\0"], "1/2")
        self.assertEqual(g.group_size_range, (1, 1))

    def test_empty_mondrian(self):
        with self.assertRaises(InsufficientCalibrationError):
            calibrate_mondrian([], [], [], "1/10")

    def test_mondrian_inconsistent_alpha(self):
        with self.assertRaises(GateContractError):
            decide_mondrian({"a": named(self.g, "a"), "b": named(self.g.at_alpha("1/5"), "b")}, [1], ["a"])

    def test_mondrian_duplicate_groups(self):
        with self.assertRaises(GroupLeakageError):
            decide_mondrian({"a": named(self.g, "a"), "b": named(self.g, "b")}, [1], ["a"])

    def test_risk_overflow(self):
        with np.errstate(over="raise", invalid="raise"):
            v = np.finfo(float).max
            for x in ([1, 1], [1, 2]):
                r = selective_report(self.g.decide(x), [v, v])["all"]
                self.assertEqual([r[k] for k in ("selective_risk", "full_risk", "aurc", "e_aurc")], [v, v, v, 0.0])
                self.assertEqual(risk_coverage_curve(x, [v, v])[-1][-1], v)
            self.assertEqual(risk_coverage_curve([1, 2], [1e-300, v])[-1][0], 1e-300)

    def test_rounding_does_not_decide(self):
        # p = 2/3 lies above 0.66666666666666666, both round to the same float.
        g = calibrate([1, 2], alpha="0.66666666666666666")
        self.assertEqual(2 / 3, float(g.alpha))
        for gate, reason in ((g, "accept"), (g.at_alpha("2/3"), "novelty")):
            d = gate.decide([2])
            self.assertEqual(d.reasons, (reason,))
            self.assertEqual(d.p_values[0] > gate.alpha, reason == "accept")
            self.assertEqual(d.p_values[0] > float(gate.alpha), reason == "accept")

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


class TestRecordBinding(unittest.TestCase):
    """A record accepts nothing that the calibrated gate would not have accepted (spec section 11)."""

    def setUp(self) -> None:
        rng = np.random.default_rng(71)
        self.reference, self.queries = rng.normal(size=(80, 5)), 10.0 * rng.normal(size=(200, 5))
        self.calibration = rng.normal(size=(40, 5))
        self.scorer = KnnScorer(self.reference, 7, normalize=False)
        self.gate = calibrate(self.scorer.score(self.calibration), scorer=self.scorer, reference_groups=["r"])
        self.record = json.loads(json.dumps(self.gate.to_dict(include_group_labels=True)))

    def test_digest_is_sha256_of_the_canonical_core(self) -> None:
        core = {k: v for k, v in self.record.items()
                if k not in ("record_digest", "calibration_groups", "reference_groups")}
        expected = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
        self.assertEqual(self.record["record_digest"], expected)
        self.assertEqual(self.gate.to_dict()["record_digest"], expected)  # leaving the labels out keeps it

    def test_every_changed_field_is_noticed(self) -> None:
        changes = {
            "alpha": "1/5", "alpha_float": 0.2, "n_groups": 41, "rank": 36, "threshold": (9.0).hex(),
            "threshold_float": 9.0, "calibration_maxima": self.record["calibration_maxima"][1:],
            "component_names": ["other"], "component_scales": [(1e6).hex()],
            "scorer": {**self.record["scorer"], "k": 8}, "stratum": "slab", "calibration_digest": "0" * 64,
            "reference_digest": None,
            "group_size_range": [1, 2],
        }
        self.assertEqual(set(changes), set(self.record) - {"schema", "record_digest", "calibration_groups",
                                                           "reference_groups"})
        for key, value in changes.items():
            with self.subTest(key=key), self.assertRaisesRegex(GateContractError, "record_digest does not match"):
                AbstainGate.from_dict({**self.record, key: value})
        for key in ("scorer", "component_scales"):
            with self.subTest(not_json=key), self.assertRaisesRegex(GateContractError, "not plain JSON"):
                AbstainGate.from_dict({**self.record, key: {1, 2}})
        self.assertEqual(AbstainGate.from_dict(self.record), self.gate)

    def test_a_resealed_forgery_passes_and_only_the_kept_digest_tells(self) -> None:
        # The stated limit: the digest detects accidents. Whoever edits the record can recompute it.
        forged = reseal({**self.record, "component_scales": [(1e6).hex()]})
        self.assertFalse(AbstainGate.from_dict(forged).decide([1e6], scorer=self.scorer).abstain[0])
        self.assertTrue(self.gate.decide([1e6], scorer=self.scorer).abstain[0])
        self.assertNotEqual(forged["record_digest"], self.record["record_digest"])

    def test_the_kept_digest_refuses_a_resealed_forgery(self) -> None:
        # The remedy of the stated limit (spec section 11): the digest kept apart from the record.
        kept = self.gate.to_dict()["record_digest"]
        self.assertEqual(AbstainGate.from_dict(self.record, expected_record_digest=kept), self.gate)
        split = dict(expected_calibration=sorted(self.gate.calibration_groups), expected_reference=["r"],
                     expected_scorer=self.scorer)
        self.assertEqual(AbstainGate.from_split_record(self.record, expected_record_digest=kept, **split), self.gate)
        forged = reseal({**self.record, "component_scales": [(1e6).hex()]})
        for read in (lambda: AbstainGate.from_dict(forged, expected_record_digest=kept),
                     lambda: AbstainGate.from_split_record(forged, expected_record_digest=kept, **split)):
            with self.assertRaisesRegex(GateContractError, "differs from the kept digest"):
                read()
        unsealed = {**self.record, "component_scales": [(1e6).hex()]}  # edited, digest not recomputed
        with self.assertRaisesRegex(GateContractError, "record_digest does not match"):
            AbstainGate.from_dict(unsealed, expected_record_digest=kept)
        for bad in (kept.upper(), kept[:-1], b"0" * 64, 0, "", " " + kept[1:]):
            with self.subTest(bad=bad), self.assertRaisesRegex(GateContractError, "expected_record_digest"):
                AbstainGate.from_dict(self.record, expected_record_digest=bad)

    def test_key_set_is_closed(self) -> None:
        for key in set(self.record) - {"schema", "calibration_groups", "reference_groups"}:
            with self.subTest(missing=key), self.assertRaisesRegex(GateContractError, "missing keys .*" + key):
                AbstainGate.from_dict({k: v for k, v in self.record.items() if k != key})
        with self.assertRaisesRegex(GateContractError, "unknown keys .*warn_alpha"):
            AbstainGate.from_dict(reseal({**self.record, "warn_alpha": 0.2}))

    def test_other_scorer_settings_are_refused(self) -> None:
        moved = self.reference.copy()
        moved[3, 2] = np.nextafter(moved[3, 2], np.inf)
        others = {
            "none": None, "k": KnnScorer(self.reference, 8, normalize=False), "normalize": KnnScorer(self.reference, 7),
            "one reference value": KnnScorer(moved, 7, normalize=False),
            "one reference row less": KnnScorer(self.reference[:-1], 7, normalize=False),
            "free mapping": {"kind": "knn"},
        }
        restored = AbstainGate.from_dict(self.record)
        for name, other in others.items():
            for gate in (self.gate, restored, self.gate.at_alpha("1/5")):
                with self.subTest(name=name), self.assertRaisesRegex(GateContractError, "scorer settings"):
                    gate.decide([0.0], scorer=other)
            with self.subTest(name=name), self.assertRaisesRegex(GateContractError, "scorer settings"):
                decide_mondrian({"s": named(restored, "s")}, [0.0], ["s"], scorer=other)
        with self.assertRaisesRegex(GateContractError, "scorer settings"):
            calibrate(range(9)).decide([0.0], scorer=self.scorer)  # an unbound gate cannot confirm a scorer

    def test_same_settings_decide_the_same_after_a_round_trip(self) -> None:
        again = KnnScorer(self.reference.tolist(), 7, normalize=False)
        restored = AbstainGate.from_dict(self.record)
        scores = again.score(np.r_[self.calibration, self.queries])
        for scorer in (again, again.settings, self.record["scorer"]):
            try:
                decision = restored.decide(scores, scorer=scorer)
            except GateContractError as exc:
                self.fail(f"the calibrated settings were refused: {exc}")
            self.assertEqual(decision.reasons, self.gate.decide(scores, scorer=self.scorer).reasons)
            self.assertEqual(decide_mondrian({"s": named(restored, "s")}, scores, ["s"] * 240, scorer=scorer).reasons,
                             decision.reasons)
        self.assertGreaterEqual(decision.reasons[:40].count("accept"), 36)
        self.assertGreaterEqual(decision.reasons[40:].count("novelty"), 190)

    def test_scorer_must_be_stated_and_plain(self) -> None:
        with self.assertRaises(TypeError):
            calibrate_abstain_gate(np.arange(20.0), list(range(20)), "1/10")
        for bad in ({}, "knn", 7, [["k", 1]], {"k": math.nan}, {"k": object()}, {"k": np.int64(3)}):
            with self.subTest(bad=bad), self.assertRaisesRegex(GateContractError, "scorer"):
                calibrate(range(9), scorer=bad)

    def test_knn_settings_name_every_parameter_of_a_score(self) -> None:
        rows = np.arange(12.0).reshape(4, 3)
        base = KnnScorer(rows, 2)
        self.assertEqual(base.settings, {
            "kind": "knn-mean-euclidean/v1", "k": 2, "normalize": True, "norm_eps": 1e-8, "reference_shape": [4, 3],
            "reference_sha256": hashlib.sha256(rows.astype("<f8").tobytes()).hexdigest()})
        for name, other in (("k", KnnScorer(rows, 3)), ("normalize", KnnScorer(rows, 2, normalize=False)),
                            ("shape", KnnScorer(rows.reshape(6, 2), 2)), ("order", KnnScorer(rows[::-1], 2))):
            with self.subTest(differs=name):
                self.assertNotEqual(other.settings, base.settings)
        signed = rows.copy()
        signed[0, 0] = -0.0
        for name, same in (("dtype", KnnScorer(rows.astype(np.float32), 2)), ("list", KnnScorer(rows.tolist(), 2)),
                           ("layout", KnnScorer(np.asfortranarray(rows), 2)), ("signed zero", KnnScorer(signed, 2))):
            with self.subTest(equal=name):
                self.assertEqual(same.settings, base.settings)
        self.assertEqual(KnnScorer(rows, 4).settings, KnnScorer(rows, 99).settings)  # k is capped at N
        with mock.patch.object(gate_module, "_KNN_NORM_EPS", 1e-6):
            self.assertNotEqual(base.settings, dict(base.settings, norm_eps=1e-8))

    def test_knn_scorer_scores_its_own_copy(self) -> None:
        source, query = self.reference.copy(), self.queries[:20]
        for normalize in (True, False):
            scorer = KnnScorer(source, 7, normalize=normalize)
            settings = scorer.settings
            source[:] = 0.0
            np.testing.assert_array_equal(scorer.score(query),
                                          knn_novelty_scores(self.reference, query, 7, normalize=normalize))
            self.assertEqual(scorer.settings, settings)
            source[:] = self.reference
        for bad in (dict(k=0), dict(k=True), dict(normalize=1), dict(reference=[[np.nan]]), dict(reference=[1.0])):
            with self.subTest(bad=bad), self.assertRaises(GateContractError):
                KnnScorer(**{"reference": source, **bad})


    def test_knn_scorer_prepares_the_reference_once(self) -> None:
        # score costs only the distances (spec section 10): the reference is not prepared again,
        # and the bits stay those of knn_novelty_scores, non-finite query rows included.
        query = self.queries[:30].copy()
        query[3, 1], query[7, 0] = np.nan, np.inf
        for normalize in (True, False):
            scorer = KnnScorer(self.reference, 7, normalize=normalize)
            with mock.patch.object(gate_module, "_reference_columns", side_effect=AssertionError("prepared again")):
                scores = scorer.score(query)
            np.testing.assert_array_equal(scores, knn_novelty_scores(self.reference, query, 7, normalize=normalize))
            self.assertEqual(np.isinf(scores).sum(), 2)
        for bad in (np.zeros((2, 6)), np.zeros((2, 4)), np.zeros(5), np.ma.array(np.zeros((1, 5)), mask=True)):
            with self.subTest(bad=bad.shape), self.assertRaises(GateContractError):
                scorer.score(bad)

class TestDecisionOrientation(unittest.TestCase):
    """Acceptance needs a true comparison, and the public fields tell the same decision (spec section 5)."""

    def setUp(self) -> None:
        self.gate = calibrate(np.arange(19.0), alpha="1/20")

    def test_p_value_decides_like_the_gate(self) -> None:
        # At equality 1/20 rounds up: the plain quotient 0.05 is above Fraction(1, 20). As a float,
        # 1/7 is read as 0.14285714285714285, below p = 1/7, but both round to the same float.
        alphas = [Fraction(j, 20) for j in range(1, 20)] + [
            1 / 7, 2 / 3, 0.1 + 0.2, Fraction(1, 7), "0.33333333333333333", "0.66666666666666667",
            "0.0526315789473684211"]
        equal = 0
        for n in (1, 2, 5, 6, 9, 13, 18, 19, 20, 27, 39):
            probes = np.r_[np.arange(n), np.arange(n) + 0.5, -1.0, 1e9]
            for alpha in alphas:
                if min_calibration_groups(alpha) > n:
                    continue
                gate = calibrate(np.arange(float(n)), alpha=alpha)
                decision = gate.decide(probes)
                for s, p, abstain in zip(probes, decision.p_values, decision.abstain):
                    exact = Fraction(1 + sum(m >= float(s) for m in range(n)), n + 1)
                    equal += float(exact) == float(gate.alpha)
                    self.assertEqual((exact > gate.alpha, p > gate.alpha, p > float(gate.alpha)),
                                     (not abstain,) * 3, (n, alpha, s))
                    self.assertLessEqual(abs(p - float(exact)), 2 * np.spacing(float(exact)))
        self.assertGreater(equal, 50)

    def test_warn_level_recipe_of_the_spec(self) -> None:
        scores = np.r_[np.arange(-1.0, 20.0, 0.5), np.nan, np.inf, -np.inf, 1.0]
        hard = np.zeros(scores.size, dtype=bool)
        hard[-1] = True
        gate, warn_gate = self.gate, self.gate.at_alpha("1/10")
        single = [g.decide(scores, hard_reject=hard) for g in (gate, warn_gate)]
        strata = ["a"] * scores.size
        mondrian = [decide_mondrian({"a": named(g, "a")}, scores, strata, hard_reject=hard) for g in (gate, warn_gate)]
        strata[0] = "unknown"
        unknown = [decide_mondrian({"a": named(g, "a")}, scores, strata, hard_reject=hard) for g in (gate, warn_gate)]
        for name, (base, strict) in {"single": single, "mondrian": mondrian, "unknown": unknown}.items():
            levels = np.where(~strict.abstain, "accept", np.where(~base.abstain, "warn", "abstain"))
            for i, s in enumerate(scores):
                exact = Fraction(1 + sum(m >= float(s) for m in range(19)), 20)
                allowed = math.isfinite(s) and not hard[i] and not (name == "unknown" and i == 0)
                expected = "accept" if allowed and exact > Fraction(1, 10) else (
                    "warn" if allowed and exact > Fraction(1, 20) else "abstain")
                with self.subTest(name=name, s=s):
                    self.assertEqual(levels[i], expected)
        self.assertEqual({*levels}, {"accept", "warn", "abstain"})

    def test_all_public_fields_tell_the_same_decision(self) -> None:
        scores = np.r_[np.arange(-1.0, 20.0, 0.5), np.nan, np.inf, -np.inf]
        strata = [("a", "b", "unknown")[i % 3] for i in range(scores.size)]
        hard = np.arange(scores.size) % 5 == 0
        gates = {"a": named(self.gate, "a"), "b": named(calibrate(np.arange(19.0) / 2, range(100, 119), "1/20"), "b")}
        for decision in (self.gate.decide(scores, hard_reject=hard),
                         decide_mondrian(gates, scores, strata, hard_reject=hard)):
            accepted = [reason == "accept" for reason in decision.reasons]
            self.assertTrue(any(accepted))
            np.testing.assert_array_equal(~decision.abstain, accepted)
            np.testing.assert_array_equal(decision.combined_scores <= decision.thresholds, accepted)
            np.testing.assert_array_equal([bool(p > self.gate.alpha) for p in decision.p_values], accepted)
            np.testing.assert_array_equal(decision.p_values > float(self.gate.alpha), accepted)
            self.assertEqual(decision.coverage, float(np.mean(accepted)))
            self.assertEqual(decision.reason_counts()["accept"], sum(accepted))
            for name in ("abstain", "combined_scores", "thresholds", "p_values"):  # no field edited out of step
                with self.subTest(field=name), self.assertRaises(ValueError):
                    getattr(decision, name)[0] = getattr(decision, name)[1]

    def test_nan_threshold_never_accepts(self) -> None:
        for name in ("single", "mondrian"):
            gate = named(calibrate(np.arange(19.0), alpha="1/20"), "a")
            object.__setattr__(gate, "threshold", math.nan)  # past every constructor check
            decision = gate.decide([0.0, 1e9], stratum="a") if name == "single" else (
                decide_mondrian({"a": gate}, [0.0, 1e9], ["a", "a"]))
            with self.subTest(name=name):
                self.assertTrue(decision.abstain.all())
                self.assertEqual(decision.reasons, ("novelty", "novelty"))
                self.assertFalse((decision.p_values > gate.alpha).any())

    def test_every_construction_is_checked(self) -> None:
        changes = [(dict(threshold=bad), "threshold") for bad in (math.nan, math.inf, 17.0)] + [
            (dict(rank=18), "rank"), (dict(rank=True), "rank"), (dict(alpha=0.05), "alpha must be a Fraction"),
            (dict(alpha=Fraction(1, 4)), "rank"), (dict(calibration_maxima=()), "calibration_maxima"),
            (dict(component_scales=(math.nan,)), "scales"), (dict(component_scales=(math.inf,)), "scales"),
            (dict(group_size_range=(2, 1)), "group_size_range"), (dict(calibration_digest="x"), "64 lower-case"),
            (dict(calibration_groups=None, reference_groups=frozenset("r")), "partial group labels"),
            (dict(calibration_groups=frozenset("ab")), "calibration_groups do not match")]
        for change, message in changes:
            with self.subTest(change=change), self.assertRaisesRegex(GateContractError, message):
                dataclasses.replace(self.gate, **change)
        self.assertEqual(dataclasses.replace(self.gate), self.gate)

    def test_infinite_maxima_are_refused_in_a_record(self) -> None:
        record = self.gate.to_dict(include_group_labels=True)
        inf = float("inf")
        record.update(calibration_maxima=record["calibration_maxima"][:-1] + [inf.hex()], threshold=inf.hex())
        with self.assertRaisesRegex(GateContractError, "not plain JSON"):
            reseal({**record, "threshold_float": inf})
        with self.assertRaisesRegex(GateContractError, "threshold_float"):
            AbstainGate.from_dict(reseal(record))
        high = calibrate(np.arange(39.0), alpha="1/10").to_dict()  # the rank stays below the infinite maximum
        high["calibration_maxima"][-1] = inf.hex()
        with self.assertRaisesRegex(GateContractError, "non-empty, finite and sorted"):
            AbstainGate.from_dict(reseal(high))
        with self.assertRaisesRegex(GateContractError, "non-empty, finite and sorted"):
            dataclasses.replace(self.gate, calibration_maxima=(*map(float, range(18)), inf), threshold=inf)

    def test_one_non_finite_component_is_enough(self) -> None:
        gate = calibrate(np.tile(np.arange(19.0)[:, None], (1, 2)), alpha="1/20", component_scales=[1.0, 1.0])
        rows = [[5.0, -math.inf], [-math.inf, 5.0], [5.0, math.nan], [math.inf, 5.0], [5.0, 5.0], [-5.0, 5.0]]
        for decision in (gate.decide(rows), decide_mondrian({"a": named(gate, "a")}, rows, ["a"] * 6)):
            self.assertEqual(decision.reasons, ("non_finite",) * 4 + ("accept",) * 2)

    def test_masked_entries_are_refused(self) -> None:
        masked = np.ma.array([0.0, 1.0], mask=[True, False])
        two = calibrate(np.ones((19, 2)), alpha="1/20", component_scales=[1.0, 1.0])
        calls = {
            "scores": lambda: self.gate.decide(masked), "constant": lambda: self.gate.decide([np.ma.masked, 1.0]),
            "list of masked rows": lambda: two.decide([masked, masked]),
            "nested constant": lambda: two.decide([[0.0, np.ma.masked]]),
            "mondrian": lambda: decide_mondrian({"a": named(self.gate, "a")}, masked, ["a", "a"]),
            "hard_reject": lambda: self.gate.decide([0.0, 1.0], hard_reject=np.ma.array([False, False], mask=[1, 0])),
            "hard_reject list": lambda: self.gate.decide([0.0, 1.0], hard_reject=[np.ma.masked, False]),
            "combined": lambda: self.gate.p_values(masked), "query": lambda: knn_novelty_scores(np.eye(2), [masked]),
            "reference": lambda: KnnScorer(np.ma.array(np.eye(2), mask=np.eye(2))),
            "scales": lambda: calibrate(range(19), alpha="1/20", component_scales=masked[:1]),
            "calibration": lambda: calibrate_abstain_gate(np.ma.array(np.arange(19.0), mask=[1] + [0] * 18), range(19),
                                                          "1/20", scorer=None),
            "losses": lambda: selective_report(self.gate.decide([0.0, 1.0]), masked),
        }
        for name, call in calls.items():
            with self.subTest(name=name), self.assertRaisesRegex(GateContractError, "masked entries"):
                call()

    def test_a_mask_behind_array_or_a_subclass_operator_does_not_decide(self) -> None:
        # Equalita N1 (2026-12-23): np.asarray dropped the mask of an array handed over by __array__, and
        # the 0.0 under it was accepted. Gemini HX138-F3: no ndarray subclass may compare for the gate.
        class Hands:
            def __init__(self, array):
                self.array = array

            def __array__(self, dtype=None, copy=None):
                return self.array

        hidden = np.ma.array([0.0, 1.0], mask=[True, False])
        two = calibrate(np.ones((19, 2)), alpha="1/20", component_scales=[1.0, 1.0])
        calls = {
            "scores": lambda: self.gate.decide(Hands(hidden)),
            "nested": lambda: self.gate.decide([Hands(np.ma.array(0.0, mask=True)), 1.0]),
            "rows": lambda: two.decide([Hands(hidden), [0.0, 1.0]]),
            "hard_reject": lambda: self.gate.decide(
                [0.0, 1.0], hard_reject=Hands(np.ma.array([False, False], mask=[True, False]))),
            "combined": lambda: self.gate.p_values(Hands(hidden)),
            "query": lambda: KnnScorer(np.eye(2)).score(Hands(np.ma.array(np.eye(2), mask=np.eye(2)))),
        }
        for name, call in calls.items():
            with self.subTest(name=name), self.assertRaisesRegex(GateContractError, "masked entries"):
                call()
        self.assertEqual(self.gate.decide(Hands(np.ma.array([0.0, 1e9]))).reasons, ("accept", "novelty"))

        class Broken:
            def __array__(self, dtype=None, copy=None):
                raise TypeError("no array here")

        with self.assertRaisesRegex(GateContractError, "scores is not an array"):
            self.gate.decide([Broken(), 1.0])

        class AlwaysWithin(np.ndarray):
            def __le__(self, other):
                return np.ones(np.shape(self), dtype=bool)

            def __gt__(self, other):
                return np.zeros(np.shape(self), dtype=bool)

        far = np.array([1e9, 1e9]).view(AlwaysWithin)
        self.assertEqual(self.gate.decide(far).reasons, ("novelty", "novelty"))
        self.assertFalse((self.gate.p_values(far) > float(self.gate.alpha)).any())

    def test_masked_arrays_without_a_masked_entry_pass(self) -> None:
        for scores in (np.ma.array([0.0, 1e9]), np.ma.array([0.0, 1e9], mask=[False, False]), (0.0, 1e9), [0, 10**9]):
            try:
                decision = self.gate.decide(scores, hard_reject=np.ma.array([False, False]))
            except GateContractError as exc:
                self.fail(f"complete input was refused: {exc}")
            self.assertEqual(decision.reasons, ("accept", "novelty"))


class TestOperatorMutantGaps(unittest.TestCase):
    """Gaps and two defects found by scripts/operator_mutants.py and its triage on 2026-12-23."""

    def test_a_huge_exponent_is_refused_at_once(self) -> None:
        # Defect: Fraction("1e999999999") builds a number of a billion digits before any check. Fraction is
        # replaced here, so that a regression fails instead of hanging.
        for alpha in ("1e30000000", "1E-30000000", " 1e30000000 "):
            with self.subTest(alpha=alpha), mock.patch.object(gate_module, "Fraction", side_effect=AssertionError), \
                    self.assertRaisesRegex(GateContractError, r"\(0, 1\)"):
                alpha_fraction(alpha)
        self.assertEqual(alpha_fraction("5e-2"), Fraction(1, 20))
        self.assertEqual(alpha_fraction(" 5E-2 "), Fraction(1, 20))
        with self.assertRaisesRegex(GateContractError, "is not a number"):
            alpha_fraction("one")

    def test_labels_outside_ascii_and_frozen_records(self) -> None:
        # Both digests are over ASCII JSON (spec section 11): any label must have one.
        groups = ["Gebäude 1", "Gebäude 2", "楼 3"]
        gate = calibrate_abstain_gate([1.0, 2.0, 3.0], groups, "0.5", scorer={"name": "Büro"},
                                      reference_groups=["Büro"])
        gate = dataclasses.replace(gate, stratum="Süd")
        self.assertEqual(gate.reference_groups, frozenset({"Büro"}))
        record = json.loads(json.dumps(gate.to_dict(include_group_labels=True), ensure_ascii=False))
        again = AbstainGate.from_dict(record, expected_record_digest=record["record_digest"])
        self.assertEqual(again.to_dict(include_group_labels=True), record)
        decision = gate.decide([1.0], scorer={"name": "Büro"}, stratum="Süd")
        for obj, name in ((gate, "threshold"), (decision, "abstain")):
            with self.subTest(type=type(obj).__name__), self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(obj, name, None)

    def test_an_int_beyond_binary64_is_a_contract_error(self) -> None:
        # Defect: float(10**400) raised a raw OverflowError.
        for epsilon in (10**400, -(10**400), Fraction(10**400, 3)):
            with self.subTest(sign=epsilon > 0), self.assertRaisesRegex(GateContractError, "epsilon must be finite"):
                conditional_miscoverage_probability(50, "1/20", epsilon)

    def test_an_int_too_long_to_print_is_a_contract_error(self) -> None:
        # Defect: the message itself raised ValueError ("Exceeds the limit (4300 digits)").
        huge = 10**5000
        for call, text in (
            (lambda: conditional_miscoverage_probability(50, "1/20", huge), "epsilon must be finite, got a int"),
            (lambda: conditional_miscoverage_probability(50, "1/20", Fraction(huge, 3)), "epsilon must be finite"),
            (lambda: conditional_miscoverage_probability(50, "1/20", Fraction(huge + 1, huge)), "0 <= epsilon"),
            (lambda: alpha_fraction(huge), r"\(0, 1\), got a int with too many digits"),
            (lambda: alpha_fraction(Fraction(huge + 1, huge)), r"\(0, 1\), got a Fraction"),
            (lambda: conformal_rank(-huge, "0.1"), "n must be >= 1, got a int"),
            (lambda: conformal_rank(3, Fraction(huge + 1, 20 * huge)), "alpha=a Fraction .* at least 19 calibration"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(GateContractError, text):
                call()

    def test_refusals_name_the_broken_rule(self) -> None:
        for call, text in (
            (lambda: alpha_fraction(0), r"\(0, 1\), got"),
            (lambda: alpha_fraction(1), r"\(0, 1\), got"),
            (lambda: conformal_rank(0, "0.1"), "n must be >= 1, got 0"),
            (lambda: conditional_miscoverage_probability(50, "1/20", math.nan), "epsilon must be finite"),
            (lambda: calibration_groups_for_conditional_validity("1/20", 0.02, 0.0), "delta must lie"),
            (lambda: calibration_groups_for_conditional_validity("1/20", 0.02, 0.5, n_max=18), "below the minimum 19"),
            (lambda: calibrate(np.empty((20, 0))), "no score columns"),
            (lambda: calibrate([0.0] * 19 + [math.inf]), "calibration scores must be finite"),
            (lambda: calibrate(np.zeros((20, 2))), "need component_scales"),
            (lambda: calibrate(np.full((20, 2), 1e308), component_scales=[1e-3, 1.0]), "overflows"),
            (lambda: calibrate(np.arange(20.0), component_scales=[0.0]), "scales must be finite and > 0"),
            (lambda: calibrate(np.arange(20.0), component_names=[""]), "names must be non-empty"),
            (lambda: knn_novelty_scores([[0.0], [1.0]]), "query is required"),
            (lambda: component_scales_from_reference(np.empty((0, 2))), "non-empty and finite"),
            (lambda: component_scales_from_reference([1.0, math.inf]), "non-empty and finite"),
            (lambda: dataclasses.replace(calibrate(np.arange(20.0)), reference_groups=["a"]), "must be a set of str"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(GateContractError, text):
                call()

    def test_planning_boundaries_are_inclusive(self) -> None:
        exact = conditional_miscoverage_probability(19, "1/20", 0.02)
        self.assertEqual(calibration_groups_for_conditional_validity("1/20", 0.02, exact, n_max=19), 19)
        with self.assertRaisesRegex(GateContractError, "does not reach"):
            calibration_groups_for_conditional_validity("1/20", 0.02, math.nextafter(exact, 0.0), n_max=19)

    def test_smallest_valid_references(self) -> None:
        np.testing.assert_array_equal(knn_novelty_scores([[0.0], [3.0]], normalize=False, leave_one_out=True), [3, 3])
        np.testing.assert_array_equal(knn_novelty_scores([[1.0]], [[3.0]], normalize=False), [2.0])
        np.testing.assert_array_equal(component_scales_from_reference([[0.25, 4.0]]), [0.25, 4.0])

    def test_default_k_is_ten(self) -> None:
        reference, query = np.arange(12.0)[:, None] ** 2, [[0.0]]
        expected = float(np.mean(np.arange(10.0) ** 2))
        self.assertEqual(knn_novelty_scores(reference, query, normalize=False)[0], expected)
        scorer = KnnScorer(reference, normalize=False)
        self.assertEqual((scorer.settings["k"], scorer.score(query)[0]), (10, expected))
        self.assertFalse(scorer._columns.flags.writeable)

    def test_scorer_settings_do_not_depend_on_key_order_or_alphabet(self) -> None:
        gate = calibrate(np.arange(20.0), scorer={"kind": "Abstand \u00e4", "k": 3})
        self.assertEqual(gate.decide([0.0], scorer={"k": 3, "kind": "Abstand \u00e4"}).reasons, ("accept",))
        self.assertTrue(gate.scorer.isascii())

    def test_p_value_equal_to_a_representable_alpha_is_kept(self) -> None:
        # n = 3, alpha = 1/4: a score above all maxima has p = 1/4 exactly, which is <= alpha as it stands.
        gate = calibrate([1.0, 2.0, 3.0], alpha="1/4")
        self.assertEqual(gate.p_values([4.0])[0], 0.25)
        self.assertGreater(gate.p_values([3.0])[0], 0.25)

    def test_risks_near_the_largest_float_are_scaled_exactly(self) -> None:
        # Multiplying by a power of two is exact, so every risk must scale with it, sums that overflow included.
        score, loss = np.array([0.0, 1.0, 1.0, 2.0, 3.0]), np.array([0.25, 1.0, 0.5, 0.0, 0.75])
        scale = 2.0**1023
        for small, large in zip(risk_coverage_curve(score, loss)[1:], risk_coverage_curve(score, loss * scale)[1:]):
            factor = scale if small[-1] == 0.5 else 1.0
            np.testing.assert_allclose(large, small * factor, rtol=1e-15)
        self.assertAlmostEqual(aurc(score, loss * scale) / scale, aurc(score, loss), places=15)
        decision = calibrate(np.arange(20.0)).decide(score)
        plain = selective_report(decision, loss)["all"]
        scaled = selective_report(decision, loss * scale)["all"]
        for key in ("selective_risk", "full_risk", "aurc", "e_aurc"):
            with self.subTest(key=key):
                self.assertAlmostEqual(scaled[key] / scale, plain[key], places=15)
        self.assertEqual((scaled["coverage"], plain["full_risk"]), (1.0, 0.5))

    def test_an_abstained_sample_may_have_any_loss(self) -> None:
        decision = calibrate(np.arange(20.0)).decide([0.0, 1e9])
        for bad in (math.nan, math.inf, -1.0):
            with self.subTest(loss=bad):
                report = selective_report(decision, [0.5, bad])["all"]
                self.assertEqual((report["selective_risk"], report["full_risk"], report["aurc"]), (0.5, None, None))


if __name__ == "__main__":
    unittest.main()
