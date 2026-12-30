"""
test_phase1_protocol_hex_v3.py
==============================
Contract tests for the Phase 1 evaluation-protocol instruments
(spec/PHASE1_PROTOCOL_v1.md): closed-form oracles (IQM, log-log
interpolation on a power law, break-even), metamorphic relations (pairing
under scaling, chunk independence, dominated points), the decision truth
table, the run manifest's fail-closed schema, and the cost-accuracy sweep of
the mechanistic baseline against the exact semidiscrete solution (second
order in dt). Synthetic numbers only; no model and no T1 fit.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import itertools
import json
import math
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import phase1_protocol_hex_v3 as pp
from heat_operator_task_hex_v3 import HeatOperatorTaskConfig, generate_dataset
from hex_fv_solver_hex_v3 import assemble_hex_operator, nested_node_index, torus_hex_lattice, triangle_hex_lattice

_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _fake_clock(step: float = 0.5):
    """A clock that advances by ``step`` per reading: every timed call lasts exactly ``step``."""
    return itertools.count(0.0, step).__next__


def _semigroup_matrix(lattice, t):
    diag, off = assemble_hex_operator(lattice, 1.0)
    dense = np.diag(np.array(diag, dtype=np.float64))
    for i in range(lattice.num_nodes):
        for s in range(6):
            j = lattice.neighbors[i, s]
            if j >= 0:
                dense[i, j] += off[i, s]
    mu, vec = np.linalg.eigh(dense)
    return (vec * np.exp(t * mu)) @ vec.T


# ------------------------------------------------------------------
# Section 1: timing protocol
# ------------------------------------------------------------------


class TestTimingProtocol(unittest.TestCase):
    def test_defaults_follow_the_preregistration(self):
        p = pp.TimingProtocol()
        self.assertEqual((p.warmup, p.repeats, p.bootstrap_resamples, p.seed, p.confidence),
                         (3, 10, 10_000, 0, 0.95))
        self.assertEqual(p.canonical(), {"warmup": 3, "repeats": 10, "bootstrap_resamples": 10_000,
                                         "seed": 0, "confidence": 0.95})

    def test_validation(self):
        for kwargs, exc in (({"warmup": -1}, ValueError), ({"repeats": 0}, ValueError),
                            ({"bootstrap_resamples": 0}, ValueError), ({"seed": -1}, ValueError),
                            ({"confidence": 1.0}, ValueError), ({"confidence": 0.0}, ValueError),
                            ({"confidence": float("nan")}, ValueError), ({"warmup": True}, TypeError),
                            ({"repeats": 2.0}, TypeError), ({"confidence": "0.95"}, TypeError)):
            with self.subTest(kwargs=kwargs), self.assertRaises(exc):
                pp.TimingProtocol(**kwargs)


class TestMeasureLatency(unittest.TestCase):
    def test_warmup_is_untimed_and_the_median_is_exact(self):
        calls = []
        protocol = pp.TimingProtocol(warmup=2, repeats=5, bootstrap_resamples=100)
        m = pp.measure_latency(lambda: calls.append(1), protocol, clock=_fake_clock(0.5))
        self.assertEqual(len(calls), 7)
        self.assertEqual(m.times_s, (0.5,) * 5)
        self.assertEqual((m.median_s, m.ci_low_s, m.ci_high_s), (0.5, 0.5, 0.5))
        self.assertIs(m.protocol, protocol)
        self.assertEqual(json.loads(json.dumps(m.to_dict()))["median_s"], 0.5)

    def test_variable_durations(self):
        # Durations 1, 3, 2, 10: the median (2.5) differs from the mean (4.0), so a
        # mean-based latency fails here (mutant M09 of the 2026-10-19 probe survived
        # a symmetric 1, 3, 2, 4 design).
        readings = iter([0.0, 1.0, 10.0, 13.0, 20.0, 22.0, 30.0, 40.0])
        protocol = pp.TimingProtocol(warmup=0, repeats=4, bootstrap_resamples=500, seed=3)
        m = pp.measure_latency(lambda: None, protocol, clock=lambda: next(readings))
        self.assertEqual(m.times_s, (1.0, 3.0, 2.0, 10.0))
        self.assertEqual(m.median_s, 2.5)
        self.assertLessEqual(1.0, m.ci_low_s)
        self.assertLessEqual(m.ci_low_s, m.median_s)
        self.assertLessEqual(m.median_s, m.ci_high_s)
        self.assertLessEqual(m.ci_high_s, 10.0)
        again = iter([0.0, 1.0, 10.0, 13.0, 20.0, 22.0, 30.0, 40.0])
        self.assertEqual(pp.measure_latency(lambda: None, protocol, clock=lambda: next(again)), m)

    def test_backwards_clock_and_bad_arguments_fail_closed(self):
        readings = iter([5.0, 4.0])
        with self.assertRaises(ValueError):
            pp.measure_latency(lambda: None, pp.TimingProtocol(warmup=0, repeats=1), clock=lambda: next(readings))
        calls = []
        with self.assertRaisesRegex(TypeError, "fn must be callable"):
            pp.measure_latency(42, pp.TimingProtocol())
        with self.assertRaisesRegex(TypeError, "protocol must be a TimingProtocol"):
            pp.measure_latency(lambda: calls.append(1), {"warmup": 3})
        with self.assertRaisesRegex(TypeError, "clock must be callable"):
            pp.measure_latency(lambda: calls.append(1), pp.TimingProtocol(), clock="perf_counter")
        self.assertEqual(calls, [])                               # refused before the first warm-up call

    def test_a_call_below_the_clock_resolution_is_recorded_as_zero(self):
        # A clock that stands still is monotone: the duration is 0.0 and stays visible in the record. Only a
        # reading that runs backwards is refused; the decision refuses a latency of 0 itself.
        m = pp.measure_latency(lambda: None, pp.TimingProtocol(warmup=0, repeats=3, bootstrap_resamples=20),
                               clock=lambda: 7.0)
        self.assertEqual((m.times_s, m.median_s, m.ci_low_s, m.ci_high_s), ((0.0,) * 3, 0.0, 0.0, 0.0))

    def test_every_record_of_the_protocol_is_immutable(self):
        # Settings and results travel into digests and the decision record: none may change after the fact.
        records = [c for c in vars(pp).values() if dataclasses.is_dataclass(c) and c.__module__ == pp.__name__]
        self.assertGreaterEqual(len(records), 16)
        for record in records:
            with self.subTest(record=record.__name__):
                self.assertIs(record.__dataclass_params__.frozen, True)
        protocol = pp.TimingProtocol()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            protocol.warmup = 1

    def test_the_interval_of_many_calls_does_not_depend_on_the_chunks(self):
        # 1500 calls x 2000 resamples exceed one chunk of 2e6 entries; the interval is the one computed at once.
        rows = np.random.default_rng(5).exponential(size=(1500, 1))
        protocol = pp.TimingProtocol(warmup=0, repeats=1, bootstrap_resamples=2000, seed=9)
        index = pp._rng(9).integers(0, 1500, size=(2000, 1500))
        medians = np.median(rows[index, 0], axis=1)
        self.assertEqual(pp._bootstrap_median_rows(rows, protocol), pp._percentile_interval(medians, 0.95))


# ------------------------------------------------------------------
# Section 4: IQM and the paired bootstrap
# ------------------------------------------------------------------


class TestInterquartileMean(unittest.TestCase):
    def test_closed_forms(self):
        self.assertEqual(pp.interquartile_mean([1, 2, 3, 4, 5]), 3.0)
        self.assertEqual(pp.interquartile_mean([1, 2, 3, 4, 100]), 3.0)       # middle three
        self.assertEqual(pp.interquartile_mean([100, 4, 3, 2, 1]), 3.0)       # order invariant
        self.assertEqual(pp.interquartile_mean([1, 2, 3, 4]), 2.5)            # int(0.25 * 4) = 1
        self.assertEqual(pp.interquartile_mean([7.0]), 7.0)
        self.assertEqual(pp.interquartile_mean([1, 2, 3, 4, 100], proportion=0.0), 22.0)
        self.assertEqual(pp.interquartile_mean(np.arange(8.0), proportion=0.3), 3.5)  # drops 2 each end

    def test_validation(self):
        for bad in ([], [[1.0, 2.0]], [1.0, float("nan")], [1.0, float("inf")], [True, False], "123"):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                pp.interquartile_mean(bad)
        for proportion in (0.5, -0.1, float("nan"), "0.25"):
            with self.subTest(proportion=proportion), self.assertRaises((TypeError, ValueError)):
                pp.interquartile_mean([1, 2, 3], proportion=proportion)


class TestPairedBootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        self.a = 0.1 + 0.02 * rng.standard_normal((5, 40)) ** 2

    def test_degenerate_design_has_zero_width(self):
        out = pp.paired_bootstrap_iqm(np.full((5, 30), 0.25), n_resamples=300)
        self.assertEqual(set(out), {""})
        self.assertEqual((out[""].point, out[""].low, out[""].high), (0.25, 0.25, 0.25))

    def test_point_estimate_is_the_iqm_of_the_seed_means(self):
        out = pp.paired_bootstrap_iqm({"id": self.a}, n_resamples=200)["id"]
        self.assertEqual(out.point, pp.interquartile_mean(self.a.mean(axis=1)))
        self.assertEqual((out.n_seeds, out.n_samples, out.n_resamples, out.seed), (5, 40, 200, 0))
        self.assertLessEqual(out.low, out.point)
        self.assertLessEqual(out.point, out.high)
        self.assertLess(out.low, out.high)

    def test_pairing_scales_exactly(self):
        # The same seed and sample-id index sets are applied to every matrix: a
        # matrix equal to twice another must yield exactly twice its bounds.
        ids = range(100000, 100040)
        out = pp.paired_bootstrap_iqm({"n16": self.a, "n32": 2.0 * self.a}, sample_ids={"n16": ids, "n32": ids},
                                      n_resamples=400, seed=5)
        self.assertEqual(out["n32"].low, 2.0 * out["n16"].low)
        self.assertEqual(out["n32"].high, 2.0 * out["n16"].high)
        self.assertEqual(out["n32"].point, 2.0 * out["n16"].point)

    def test_pairing_negative_control(self):
        # Without a shared index set the bounds of an unrelated matrix are not a multiple.
        other = 2.0 * self.a[:, ::-1]
        ids = list(range(40))
        out = pp.paired_bootstrap_iqm({"a": self.a, "b": other}, sample_ids={"a": ids, "b": ids},
                                      n_resamples=400, seed=5)
        self.assertNotEqual(out["b"].low, 2.0 * out["a"].low)

    def test_pairing_is_bound_to_equal_sample_ids(self):
        # GPT-6 R2 (2026-10-19): the triangle sets share ids 100000..100499, the torus
        # OOD set uses 200000..200499; equal array shape is no physical pairing.
        triangle, torus = range(100000, 100040), range(200000, 200040)
        pair = {"triangle": self.a, "torus": 2.0 * self.a}
        refusals = [
            ("no sample_ids were given", {}),                              # shape alone
            ("do not share their sample ids", {"sample_ids": {"triangle": triangle, "torus": torus}}),
            ("in a different column order", {"sample_ids": {"triangle": triangle, "torus": list(triangle)[::-1]}}),
            ("do not share their sample ids",                              # one id differs
             {"sample_ids": {"triangle": triangle, "torus": [*triangle[:-1], 100040]}}),
            ("need sample_ids as a mapping", {"sample_ids": list(triangle)}),   # one list asserted for both
        ]
        for message, kwargs in refusals:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(pp.PairingError, message):
                pp.paired_bootstrap_iqm(pair, n_resamples=50, **kwargs)
        self.assertTrue(issubclass(pp.PairingError, ValueError))
        # Positive control: the same ids in the same order pair, and the result is the
        # one of the unchecked computation (the check changes no number).
        ok = pp.paired_bootstrap_iqm(pair, sample_ids={"triangle": triangle, "torus": triangle}, n_resamples=50)
        alone = pp.paired_bootstrap_iqm(self.a, sample_ids=triangle, n_resamples=50)[""]
        self.assertEqual(ok["triangle"], alone)
        self.assertEqual(ok["torus"].high, 2.0 * alone.high)
        # Separate bootstraps stay possible for unpaired sets.
        self.assertEqual(pp.paired_bootstrap_iqm({"torus": self.a}, sample_ids={"torus": torus},
                                                 n_resamples=50)["torus"], alone)
        for message, ids in (("must name exactly the test sets", {"triangle": triangle}),   # a set without ids
                             (r"sample_ids\['torus'\] names 39 values for 40",
                              {"triangle": triangle, "torus": range(200000, 200039)}),
                             (r"sample_ids\['triangle'\] names 39 values for 40",        # equal, both too short
                              {"triangle": triangle[:39], "torus": triangle[:39]}),
                             ("must not repeat a value", {"triangle": [0] * 40, "torus": [0] * 40}),
                             ("must contain non-negative ints, got -1",
                              {"triangle": [-1, *range(39)], "torus": [-1, *range(39)]}),
                             ("must be a sequence of non-negative ints", {"triangle": "abc", "torus": "abc"})):
            with self.subTest(ids=ids), self.assertRaisesRegex((TypeError, ValueError), message):
                pp.paired_bootstrap_iqm(pair, n_resamples=50, sample_ids=ids)

    def test_an_error_table_is_refused_for_its_own_reason(self):
        nan = self.a.copy()
        nan[1, 2] = np.nan
        for message, errors in (("must name at least one test set", {}),
                                ("test-set names must be strings", {1: self.a}),
                                (r"errors\[''\] must be finite", nan),
                                (r"errors\['x'\] must be finite", {"x": nan}),
                                ("must be a real numeric array", self.a > 0.0),
                                ("must be a real numeric array", self.a * 1j),
                                ("must be a real numeric array", self.a.astype(str)),
                                (r"non-empty \[seeds, samples\] matrix, got \(5,\)", self.a[:, 0]),
                                (r"non-empty \[seeds, samples\] matrix, got \(0, 40\)", self.a[:0]),
                                (r"non-empty \[seeds, samples\] matrix, got \(5, 0\)", self.a[:, :0]),
                                ("must share the seed axis and the sample-id axis",
                                 {"x": self.a, "y": self.a[:4]})):
            with self.subTest(message=message), self.assertRaisesRegex((TypeError, ValueError), message):
                pp._error_table(errors)

    def test_chunking_does_not_change_the_result_and_seeds_do(self):
        one = pp.paired_bootstrap_iqm(self.a, n_resamples=300, seed=11)[""]
        for chunk_elements in (1, 7, 200, 401):
            two = pp.paired_bootstrap_iqm(self.a, n_resamples=300, seed=11, chunk_elements=chunk_elements)[""]
            self.assertEqual(one, two)
        three = pp.paired_bootstrap_iqm(self.a, n_resamples=300, seed=12)[""]
        self.assertTrue(three.low != one.low or three.high != one.high)

    def test_memory_layout_does_not_change_the_result(self):
        # numpy sums a row pairwise only over contiguous memory: at 3b041db a
        # Fortran-ordered copy of the same values moved the point estimate by an ulp.
        c_order = pp.paired_bootstrap_iqm(_raw_errors(), n_resamples=50)[""]
        for view in (np.asfortranarray(_raw_errors()), _raw_errors()[:, np.arange(500)]):
            with self.subTest(c_contiguous=view.flags["C_CONTIGUOUS"]):
                self.assertFalse(view.flags["C_CONTIGUOUS"])
                self.assertEqual(pp.paired_bootstrap_iqm(view, n_resamples=50)[""], c_order)

    def test_an_outlying_seed_widens_the_interval(self):
        base = pp.paired_bootstrap_iqm(self.a, n_resamples=500, seed=1)[""]
        spoiled = self.a.copy()
        spoiled[0] += 1.0
        wide = pp.paired_bootstrap_iqm(spoiled, n_resamples=500, seed=1)[""]
        self.assertGreater(wide.high - wide.low, base.high - base.low)
        self.assertGreater(wide.high, base.high)

    def test_default_interval_is_the_95_percent_binomial_oracle(self):
        # Closed-form oracle (Equalita mutants D4 alpha = 1 - c and D5 default 0.90
        # survived the module, 2026-10-20). One seed, 16 sample ids, eight zeros and
        # eight ones: a resampled mean is Binomial(16, 1/2) / 16. Its exact 2.5 % and
        # 97.5 % quantiles are 4/16 and 12/16; the 5 % and 95 % quantiles are 5/16
        # and 11/16. The exact CDF is at least 0.0115 away from every one of these
        # levels (about 7 standard errors of a 10 000-resample empirical CDF),
        # so the percentile interval lands on the atoms exactly.
        cdf = np.cumsum([math.comb(16, j) for j in range(17)]) / 2.0 ** 16
        for level, atom in ((0.025, 4), (0.975, 12), (0.05, 5), (0.95, 11)):
            self.assertEqual(int(np.argmax(cdf > level)), atom)
            self.assertGreater(min(cdf[atom] - level, level - cdf[atom - 1]), 0.0115)
        row = np.array([0.0, 1.0] * 8)
        for design in (row[None, :], np.tile(row, (5, 1))):   # 5 identical seeds: seed draws change nothing
            out = pp.paired_bootstrap_iqm(design)[""]          # every argument at its default
            with self.subTest(seeds=design.shape[0]):
                self.assertEqual((out.confidence, out.n_resamples, out.proportion), (0.95, 10_000, 0.25))
                self.assertEqual((out.low, out.point, out.high), (4 / 16, 0.5, 12 / 16))
        ninety = pp.paired_bootstrap_iqm(row[None, :], confidence=0.90)[""]
        self.assertEqual((ninety.low, ninety.high), (5 / 16, 11 / 16))

    def test_the_seed_axis_is_resampled(self):
        # Equalita mutant D10 (seed indices drawn but never applied) survived the module.
        # Every seed row is constant, so the sample-id draws change nothing and the whole
        # interval width comes from the seed draws. Exact law of the IQM of five draws
        # with replacement from {1, 2, 3, 4, 5} (5**5 equally likely tuples, IQM = mean of
        # the middle three): 5 % quantile 5/3, 95 % quantile 13/3, support [1, 5]. The
        # 95 % percentile interval must reach at least as far out as the 90 % quantiles.
        law = sorted(sum(sorted(t)[1:4]) / 3.0 for t in itertools.product(range(1, 6), repeat=5))
        q05, q95 = law[int(0.05 * len(law))], law[int(0.95 * len(law))]
        self.assertEqual((q05, q95), (5 / 3, 13 / 3))
        design = np.repeat(np.arange(1.0, 6.0)[:, None], 16, axis=1)
        out = pp.paired_bootstrap_iqm(design)[""]
        self.assertEqual(out.point, 3.0)
        self.assertGreater(out.high - out.low, 0.0)          # the seed axis contributes variance
        self.assertLessEqual(4 / 3 - 1e-12, out.low)
        self.assertLessEqual(out.low, q05 + 1e-12)
        self.assertLessEqual(q95 - 1e-12, out.high)
        self.assertLessEqual(out.high, 14 / 3 + 1e-12)
        # Negative control: identical seed rows leave only the sample axis.
        flat = pp.paired_bootstrap_iqm(np.full((5, 16), 3.0))[""]
        self.assertEqual(flat.high - flat.low, 0.0)

    def test_the_registered_test_sets_are_those_of_the_preregistration(self):
        # Preregistration section 2: ID and composite-OOD at N = 32, resolution-OOD at 16, 64 and 128.
        self.assertEqual(dict(pp.PREREGISTERED_TEST_SETS), {
            "id": ("triangle", (32,), range(100000, 100500)),
            "resolution_ood": ("triangle", (16, 64, 128), range(100000, 100500)),
            "composite_ood": ("torus", (32,), range(200000, 200500)),
        })
        text = (_ROOT / "spec" / "PREREGISTRATION_PHASE1_v1.md").read_text(encoding="utf-8")
        for stated in ("`100000..100499`", "`200000..200499`", "| triangle | 16, 64, 128 |", "| torus | 32 |"):
            self.assertIn(stated, text)

    def test_the_preregistered_constants_match_the_preregistration(self):
        self.assertEqual((pp.PREREGISTERED_CONFIDENCE, pp.PREREGISTERED_BOOTSTRAP_RESAMPLES,
                          pp.PREREGISTERED_IQM_PROPORTION), (0.95, 10_000, 0.25))
        text = (_ROOT / "spec" / "PREREGISTRATION_PHASE1_v1.md").read_text(encoding="utf-8")
        text = " ".join(text.split())
        self.assertIn("its 95 % interval uses a two-stage paired bootstrap with 10 000 resamples", text)
        self.assertIn("upper 95 % CI bound", text)
        self.assertIn("IQM of the five seed-level mean errors", text)

    def test_validation(self):
        good = np.ones((3, 4))
        matrix = r"must be a non-empty \[seeds, samples\] matrix"
        for bad, message in ((np.ones(4), matrix), (np.ones((0, 4)), matrix), (np.ones((3, 0)), matrix),
                             (np.ones((3, 4, 1)), matrix), (np.full((3, 4), np.nan), "must be finite"),
                             (np.full((3, 4), np.inf), "must be finite"), ({}, "must name at least one test set"),
                             ({"a": good, "b": np.ones((3, 5))}, "must share the seed axis and the sample-id axis"),
                             ({1: good}, "test-set names must be strings"),
                             (good.astype(bool), "must be a real numeric array"),
                             (good.astype(complex), "must be a real numeric array"),
                             (good.astype(str), "must be a real numeric array")):
            with self.subTest(bad=bad), self.assertRaisesRegex((TypeError, ValueError), message):
                pp.paired_bootstrap_iqm(bad, n_resamples=10)
        for kwargs, message in (({"n_resamples": 0}, "n_resamples must be >= 1"), ({"seed": -1}, "seed must be >= 0"),
                                ({"confidence": 1.0}, "confidence must lie in"), ({"proportion": 0.5}, "proportion"),
                                ({"chunk_elements": 0}, "chunk_elements must be >= 1"),
                                ({"n_resamples": 2.0}, "n_resamples must be an int")):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex((TypeError, ValueError), message):
                pp.paired_bootstrap_iqm(good, **{"n_resamples": 10, **kwargs})
        smallest = pp.paired_bootstrap_iqm(good[:1, :1], n_resamples=1, chunk_elements=1)[""]
        self.assertEqual((smallest.point, smallest.low, smallest.high), (1.0, 1.0, 1.0))


# ------------------------------------------------------------------
# Section 3: frontier and interpolation
# ------------------------------------------------------------------


class TestFrontierAndInterpolation(unittest.TestCase):
    def test_frontier_drops_dominated_points_and_resolves_ties(self):
        np.testing.assert_array_equal(pp.pareto_frontier([1, 2, 3, 4, 5], [4, 3, 3.5, 1, 1.5]), [0, 1, 3])
        np.testing.assert_array_equal(pp.pareto_frontier([2, 1, 1], [1, 3, 2]), [2, 0])   # equal time: lower error
        np.testing.assert_array_equal(pp.pareto_frontier([3, 1, 2], [1, 2, 1]), [1, 2])   # equal error: faster
        np.testing.assert_array_equal(pp.pareto_frontier([1.0], [1.0]), [0])

    def test_frontier_validation(self):
        for times, errors, name in (([1, 2], [1], "same length"), ([0, 1], [1, 2], "times"), ([], [], "times"),
                                    ([1, float("nan")], [1, 1], "times"), ([1, 2], [-1, 1], "errors"),
                                    ([1, 2], [float("inf"), 1], "errors")):
            with self.subTest(times=times, errors=errors), self.assertRaisesRegex((TypeError, ValueError), name):
                pp.pareto_frontier(times, errors)

    def test_power_law_is_reproduced_exactly_inside_the_range(self):
        c, p = 3.0, 1.7
        times = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
        errors = c * times ** (-p)
        for t in (1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 11.0, 16.0):
            self.assertAlmostEqual(pp.error_at_time(times, errors, t), c * t ** (-p), delta=1e-12)
        for e in (errors[0], errors[-1], 0.2, 1.0, 2.5):
            t = pp.time_at_error(times, errors, e)
            self.assertAlmostEqual(t, (c / e) ** (1.0 / p), delta=1e-12 * (c / e) ** (1.0 / p))
            self.assertAlmostEqual(pp.error_at_time(times, errors, t), e, delta=1e-12)

    def test_no_extrapolation(self):
        times, errors = [1, 2, 4], [4, 2, 1]
        self.assertIsNone(pp.error_at_time(times, errors, 0.5))
        self.assertIsNone(pp.error_at_time(times, errors, 4.0000001))
        self.assertIsNone(pp.time_at_error(times, errors, 0.5))        # below the floor
        self.assertIsNone(pp.time_at_error(times, errors, 4.5))        # above the coarsest point
        self.assertEqual(pp.error_at_time([2.0], [3.0], 2.0), 3.0)     # one point answers itself only
        self.assertIsNone(pp.error_at_time([2.0], [3.0], 2.5))
        self.assertEqual(pp.time_at_error([2.0], [3.0], 3.0), 2.0)
        self.assertIsNone(pp.time_at_error([2.0], [3.0], 2.0))

    def test_an_interpolated_value_stays_between_its_two_measured_neighbours(self):
        # Owner decision 2026-12-29 (10). exp(interp(log)) can land one ulp beyond a neighbour; the first
        # front is such a case for the time, found by the sweep below on the unclamped code.
        times = [0.0015429314455864117, 0.004167121653368383, 0.031486652234396124, 0.27487820965722937]
        errors = [0.09438129121514793, 0.02487902934740484, 0.002882500561028489, 0.0013665613237491246]
        self.assertEqual(pp.time_at_error(times, errors, math.nextafter(errors[1], 1.0)), times[1])
        rng = np.random.default_rng(0)
        for _ in range(1500):
            t = np.sort(np.exp(rng.uniform(-7.0, 0.0, 4)))
            e = np.sort(np.exp(rng.uniform(-7.0, -1.0, 4)))[::-1]
            for i in range(3):
                for x in (math.nextafter(t[i], 1.0), math.nextafter(t[i + 1], 0.0), math.sqrt(t[i] * t[i + 1])):
                    self.assertTrue(e[i + 1] <= pp.error_at_time(t, e, x) <= e[i], (t, e, x))
                for x in (math.nextafter(e[i], 0.0), math.nextafter(e[i + 1], 1.0), math.sqrt(e[i] * e[i + 1])):
                    self.assertTrue(t[i] <= pp.time_at_error(t, e, x) <= t[i + 1], (t, e, x))

    def test_rounding_gives_no_advantage_over_a_measured_point(self):
        # A baseline point exactly as fast as GINO and one ulp more accurate than its bound: no claim.
        times = [0.0015429314455864117, 0.004167121653368383, 0.031486652234396124, 0.27487820965722937]
        errors = [0.09438129121514793, 0.02487902934740484, 0.002882500561028489, 0.0013665613237491246]
        runtime, accuracy, verdict = pp._rules(math.nextafter(errors[1], 1.0), times[1], times, errors)
        self.assertEqual((runtime.evaluable, accuracy.evaluable), (True, True))
        self.assertEqual((runtime.claim, accuracy.claim, verdict), (False, False, "H0"))

    def test_dominated_points_do_not_influence_the_interpolation(self):
        times, errors = [1.0, 2.0, 4.0], [4.0, 2.0, 1.0]
        more_t, more_e = times + [3.0, 2.0], errors + [3.0, 2.5]     # both dominated
        for t in (1.5, 3.0, 3.9):
            self.assertEqual(pp.error_at_time(more_t, more_e, t), pp.error_at_time(times, errors, t))
        for e in (1.2, 2.0, 3.3):
            self.assertEqual(pp.time_at_error(more_t, more_e, e), pp.time_at_error(times, errors, e))
        # The interpolation is log-log linear, not linear: midpoint of (2, 2) and (4, 1).
        self.assertAlmostEqual(pp.error_at_time(times, errors, math.sqrt(8.0)), math.sqrt(2.0), delta=1e-12)
        self.assertNotAlmostEqual(pp.error_at_time(times, errors, 3.0), 1.5, delta=1e-3)
        with self.assertRaises(ValueError):
            pp.error_at_time(times, errors, 0.0)
        with self.assertRaises(TypeError):
            pp.time_at_error(times, errors, "1")


# ------------------------------------------------------------------
# Section 5: decision rules
# ------------------------------------------------------------------


def _summary(high: float) -> pp.BootstrapSummary:
    return pp.BootstrapSummary(point=0.9 * high, low=0.8 * high, high=high, n_seeds=5, n_samples=500,
                               n_resamples=10_000, seed=0, confidence=0.95, proportion=0.25)


class TestDecisionRules(unittest.TestCase):
    TIMES = [1.0, 2.0, 4.0, 8.0]
    ERRORS = [8.0, 4.0, 2.0, 1.0]          # e = 8 / t on the frontier

    def _decide(self, high, latency):
        return pp.decide_test_set(test_set="id", n=32, gino=_summary(high), gino_latency_s=latency,
                                  baseline_times_s=self.TIMES, baseline_errors=self.ERRORS)

    def test_zero_upper_bound_is_evaluated(self):
        # Codex #80 (426c97f): raw errors are >= 0 (section 5a); an exact predictor has high == 0.
        d = self._decide(high=0.0, latency=2.0)
        runtime, accuracy = d.rules
        self.assertTrue(runtime.evaluable and runtime.claim)
        self.assertFalse(accuracy.evaluable)
        self.assertIn("baseline floor", accuracy.reason)
        self.assertEqual(d.verdict, "advantage")
        with self.assertRaises(ValueError):  # negative bounds stay refused
            self._decide(high=-1e-12, latency=2.0)

    def test_advantage_under_both_rules(self):
        d = self._decide(high=1.5, latency=2.0)
        runtime, accuracy = d.rules
        self.assertEqual(d.verdict, "advantage")
        self.assertTrue(runtime.evaluable and runtime.claim)
        self.assertEqual(runtime.baseline_value, 4.0)
        self.assertTrue(accuracy.evaluable and accuracy.claim)
        self.assertAlmostEqual(accuracy.baseline_value, 8.0 / 1.5, delta=1e-12)
        self.assertEqual((d.test_set, d.n), ("id", 32))
        self.assertEqual(json.loads(json.dumps(d.to_dict()))["verdict"], "advantage")

    def test_h0_when_both_rules_are_evaluable_and_fail(self):
        d = self._decide(high=5.0, latency=2.0)
        runtime, accuracy = d.rules
        self.assertEqual(d.verdict, "H0")
        self.assertTrue(runtime.evaluable)
        self.assertFalse(runtime.claim)
        self.assertTrue(accuracy.evaluable)
        self.assertFalse(accuracy.claim)
        self.assertAlmostEqual(accuracy.baseline_value, 1.6, delta=1e-12)

    def test_no_claim_outside_the_measured_range(self):
        d = self._decide(high=0.5, latency=0.5)
        runtime, accuracy = d.rules
        self.assertEqual(d.verdict, "H0")
        self.assertFalse(runtime.evaluable)
        self.assertIn("outside the time range of the baseline's Pareto frontier", runtime.reason)
        self.assertFalse(accuracy.evaluable)
        self.assertIn("baseline floor", accuracy.reason)
        self.assertIsNone(runtime.baseline_value)
        self.assertIsNone(accuracy.baseline_value)

    def test_above_the_coarsest_error_is_no_claim(self):
        d = self._decide(high=9.0, latency=16.0)
        self.assertEqual(d.verdict, "H0")
        self.assertIn("above the coarsest", d.rules[1].reason)
        self.assertIn("no extrapolation", d.rules[0].reason)

    def test_reasons_name_the_frontier_range_not_the_measured_range(self):
        # E3 (Equalita 2026-10-20): with a dominated slow point the measured times span
        # [1, 4] s but the frontier only [1, 2] s. The rule uses the frontier (no claim at
        # 3 s, conservative); the reason must say so instead of calling [1, 2] "measured".
        d = pp.decide_test_set(test_set="id", n=32, gino=_summary(5.0), gino_latency_s=3.0,
                               baseline_times_s=[1.0, 2.0, 4.0], baseline_errors=[4.0, 2.0, 3.0])
        runtime, accuracy = d.rules
        self.assertFalse(runtime.evaluable)
        self.assertIn("Pareto frontier [1, 2] s (all measured points: [1, 4] s)", runtime.reason)
        self.assertNotIn("measured baseline range", runtime.reason)
        # Errors: frontier [2, 4], measured up to 5 through a dominated point.
        d = pp.decide_test_set(test_set="id", n=32, gino=_summary(4.5), gino_latency_s=1.5,
                               baseline_times_s=[1.0, 2.0, 4.0], baseline_errors=[4.0, 2.0, 5.0])
        self.assertFalse(d.rules[1].evaluable)
        self.assertIn("Pareto frontier 4 (all measured points up to 5)", d.rules[1].reason)
        self.assertEqual(d.verdict, "H0")

    def test_one_rule_evaluable_decides_alone(self):
        d = self._decide(high=3.0, latency=16.0)
        runtime, accuracy = d.rules
        self.assertFalse(runtime.evaluable)
        self.assertTrue(accuracy.evaluable)
        self.assertFalse(accuracy.claim)                   # 16 s is slower than 8/3 s
        self.assertEqual(d.verdict, "H0")
        faster = self._decide(high=3.0, latency=0.5)
        self.assertFalse(faster.rules[0].evaluable)
        self.assertTrue(faster.rules[1].claim)
        self.assertEqual(faster.verdict, "advantage")

    def test_strictness_at_the_boundary(self):
        # Equal is not "below": upper bound 4.0 at the point where the baseline has 4.0.
        self.assertFalse(self._decide(high=4.0, latency=2.0).rules[0].claim)
        # Equal is not "faster": latency 2.0 where the baseline needs 2.0 s for error 4.0.
        self.assertFalse(self._decide(high=4.0, latency=2.0).rules[1].claim)

    def test_the_ends_of_the_frontier_are_inside_the_measured_range(self):
        # Upper bound equal to the floor or to the coarsest error: the baseline reached that error,
        # so the rule is evaluable there and compares with the time of the end point itself.
        for high, baseline_time in ((1.0, 8.0), (8.0, 1.0)):
            for latency, claim in ((0.99 * baseline_time, True), (baseline_time, False)):
                with self.subTest(high=high, latency=latency):
                    rule = self._decide(high=high, latency=latency).rules[1]
                    self.assertEqual((rule.evaluable, rule.claim, rule.baseline_value), (True, claim, baseline_time))
        self.assertEqual([self._decide(high=h, latency=2.0).rules[1].evaluable for h in (0.999, 8.001)],
                         [False, False])

    def test_the_decision_is_bound_to_the_preregistered_statistic(self):
        # F-E1 (Equalita 2026-10-20): the same data at confidence 0.5 has a lower upper
        # bound, so an unbound rule turned H0 into "advantage". The frontier is placed
        # between the two upper bounds: e_base(4 s) = e lies above the 50 % bound and
        # below the 95 % bound.
        rng = np.random.default_rng(7)
        errors = 0.12 + 0.03 * rng.standard_normal((pp.PREREGISTERED_SEEDS, pp.PREREGISTERED_TEST_SAMPLES)) ** 2
        prereg = pp.paired_bootstrap_iqm(errors)[""]
        loose = pp.paired_bootstrap_iqm(errors, confidence=0.5)[""]
        self.assertLess(loose.high, prereg.high)
        e = 0.5 * (loose.high + prereg.high)
        times, frontier = [1.0, 2.0, 4.0, 8.0], [4 * e, 2 * e, e, e / 2]

        def decide(summary):
            return pp.decide_test_set(test_set="id", n=32, gino=summary, gino_latency_s=4.0,
                                      baseline_times_s=times, baseline_errors=frontier)

        d = decide(prereg)
        self.assertEqual(d.verdict, "H0")
        self.assertTrue(d.rules[0].evaluable and d.rules[1].evaluable)
        self.assertLess(loose.high, d.rules[0].baseline_value)     # unbound, 0.5 would claim
        for summary in (loose, pp.paired_bootstrap_iqm(errors, n_resamples=1)[""],
                        pp.paired_bootstrap_iqm(errors, proportion=0.0, confidence=0.8)[""],
                        pp.paired_bootstrap_iqm(errors, n_resamples=9_999)[""]):
            with self.subTest(confidence=summary.confidence, n_resamples=summary.n_resamples,
                              proportion=summary.proportion), self.assertRaises(pp.DecisionInputError):
                decide(summary)
        # The verdict carries the statistic it rests on.
        as_dict = json.loads(json.dumps(d.to_dict()))
        self.assertIn("gino", as_dict)
        record = as_dict["gino"]
        self.assertEqual((record["confidence"], record["n_resamples"], record["proportion"]),
                         (0.95, 10_000, 0.25))
        self.assertEqual(record["high"], prereg.high)
        self.assertIs(d.gino, prereg)

    def test_malformed_summaries_fail_closed(self):
        good = _summary(1.5)
        cases = [
            {"low": 0.9, "point": 0.5, "high": 0.1},                 # inverted (Equalita probe)
            {"low": 1.4, "point": 1.6, "high": 1.5},                 # point above high
            {"low": 1.5, "point": 1.2, "high": 1.5},                 # point below low
            {"low": float("nan")}, {"point": float("inf")}, {"low": "1"},
            {"confidence": 0.9}, {"confidence": float("nan")}, {"confidence": True},
            {"n_resamples": 10_000.0}, {"n_resamples": True}, {"proportion": 0.2},
            {"n_seeds": 0}, {"n_samples": 0}, {"n_seeds": 5.0}, {"n_seeds": True},
            # Equalita R2-P2-1: subsets with honest labels are another statistic.
            {"n_seeds": 3}, {"n_seeds": 6}, {"n_samples": 20}, {"n_samples": 499},
            # Equalita R2 P3: NEP 50 makes np.float32(0.95) == 0.95 although it is 0.949999988.
            {"confidence": np.float32(0.95)}, {"confidence": np.float16(0.9502)},
            {"confidence": 0.95 + 1e-12}, {"n_resamples": 10_001},
            {"low": -0.1},                                           # rel_l2 is non-negative
        ]
        for change in cases:
            fields = {**good.to_dict(), **change}
            with self.subTest(change=change), self.assertRaises(pp.DecisionInputError):
                pp.decide_test_set(test_set="id", n=32, gino=pp.BootstrapSummary(**fields), gino_latency_s=2.0,
                                   baseline_times_s=self.TIMES, baseline_errors=self.ERRORS)
        self.assertTrue(issubclass(pp.DecisionInputError, ValueError))
        # numpy scalars of the preregistered values are the same statistic.
        numpy_typed = pp.BootstrapSummary(**{**good.to_dict(), "confidence": np.float64(0.95),
                                             "n_resamples": np.int64(10_000), "proportion": np.float64(0.25)})
        self.assertEqual(pp.decide_test_set(test_set="id", n=32, gino=numpy_typed, gino_latency_s=2.0,
                                            baseline_times_s=self.TIMES, baseline_errors=self.ERRORS).verdict,
                         "advantage")

    def test_the_rule_reads_the_validated_bound_once(self):
        # Equalita R2 P3 (TOCTOU): a summary whose ``high`` changes between reads must
        # not pass validation with one value and drive the rule with another.
        class Shifty(pp.BootstrapSummary):
            reads = 0

            def __getattribute__(self, name):
                if name == "high":
                    type(self).reads += 1
                    return 1.5 if type(self).reads == 1 else 0.01
                return super().__getattribute__(name)

        shifty = Shifty(**_summary(1.5).to_dict())
        d = pp.decide_test_set(test_set="id", n=32, gino=shifty, gino_latency_s=2.0,
                               baseline_times_s=self.TIMES, baseline_errors=self.ERRORS)
        self.assertEqual([r.gino_upper_rel_l2 for r in d.rules], [1.5, 1.5])
        honest = pp.decide_test_set(test_set="id", n=32, gino=_summary(1.5), gino_latency_s=2.0,
                                    baseline_times_s=self.TIMES, baseline_errors=self.ERRORS)
        self.assertEqual(d.verdict, honest.verdict)

    def test_validation(self):
        for kwargs in ({"test_set": ""}, {"n": 0}, {"gino": {"high": 1.0}}, {"gino_latency_s": 0.0},
                       {"gino_latency_s": float("nan")}, {"baseline_errors": [8, 4, 2]}):
            full = {"test_set": "id", "n": 32, "gino": _summary(1.5), "gino_latency_s": 2.0,
                    "baseline_times_s": self.TIMES, "baseline_errors": self.ERRORS, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises((TypeError, ValueError)):
                pp.decide_test_set(**full)
        smallest = pp.decide_test_set(**{**full, "n": 1, "baseline_errors": self.ERRORS})
        self.assertEqual(smallest.n, 1)                            # n >= 1 is the only bound of the diagnostic entry


# ------------------------------------------------------------------
# Section 5a: the decision-grade entry from raw errors (HEX-P1-01)
# ------------------------------------------------------------------


_IDS = list(range(100000, 100500))
# spec/PREREGISTRATION_PHASE1_v1.md section 4: the baseline runs with these steps.
_REGISTERED_STEPS = (1, 2, 4, 8, 16, 32, 64)


def _curve_points(times, errors, *, steps=_REGISTERED_STEPS, n=32, domain="triangle_dirichlet", sample_count=500,
                  timed_samples=50, config=None, protocol=None, rtol=1e-12, clock="time.perf_counter", n_solve=None,
                  prolongation=None, scheme="cn"):
    """Baseline points with explicit measurement coordinates, as ``baseline_cost_accuracy_curve`` writes them.

    The coordinates are the ones under test (Equalita R4-F1); the values are given. Hand-built
    points stand for a measured curve here; that a value belongs to its coordinates is not
    checkable from the point (claim boundary, see the test of the relabelled curve). The settings
    default to the preregistered ones and are written as the producer writes them (Equalita
    R5-F2: the former fixture had dt = 1/steps, i.e. T = 1, against the registered T = 0.01).
    """
    config = HeatOperatorTaskConfig(domain=domain if domain in ("triangle_dirichlet", "torus_periodic")
                                    else "triangle_dirichlet") if config is None else config
    protocol = pp.TimingProtocol() if protocol is None else protocol
    return tuple(pp.CostAccuracyPoint(
        n=n, steps=s, dt=float(config.t_final) / s, sample_count=sample_count, timed_samples=timed_samples,
        mean_rel_l2=float(e), median_rel_l2=float(e), mean_rel_h1=float(e), mean_rel_max=float(e),
        median_wall_time_s=float(t), wall_time_ci_s=(float(t), float(t)), cg_iterations_mean=1.0, domain=domain,
        kappa=float(config.kappa), t_final=float(config.t_final), task_config_sha256=config.digest(), rtol=rtol,
        warmup=protocol.warmup, repeats=protocol.repeats, timing_protocol_sha256=protocol.digest(), clock=clock,
        n_solve=n if n_solve is None else n_solve,
        prolongation=(("none" if (n_solve is None or n_solve == n) else "linear") if prolongation is None
                      else prolongation),
        scheme=scheme, mean_wall_time_s=float(t))
        for s, t, e in zip(steps, times, errors))


# The k = 2 block of _registered_curve: each point slower and less accurate than its k = 1 partner,
# so it is dominated and the Pareto front (hence every verdict) is the one of the given k = 1 values.
# The factors keep every time and error distinct from the k = 1 block (the repeat check).
_ECHO_TIME, _ECHO_ERROR = 1.37, 1.13


def _registered_curve(times, errors, *, n=32, k2_times=None, k2_errors=None, **coords):
    """The registered curve (ADR-003 E1 = A, ``_REGISTERED_REFINEMENTS = (1, 2)``): the steps grid at
    ``n_solve = n`` ("none"), then at ``n_solve = 2 n`` ("linear"). The k = 2 values default to a
    dominated echo of the k = 1 values; pass ``k2_times`` / ``k2_errors`` to let the block reach the front."""
    k2_times = [_ECHO_TIME * t for t in times] if k2_times is None else k2_times
    k2_errors = [_ECHO_ERROR * e for e in errors] if k2_errors is None else k2_errors
    return (_curve_points(times, errors, n=n, n_solve=n, **coords)
            + _curve_points(k2_times, k2_errors, n=n, n_solve=2 * n, **coords))


# Equalita R4 (probes/f1_real_grid.json, real_curve_n64_S50.json, 2026-10-21, torch 2.6.0+cpu,
# numpy 2.5.3): genuine baseline_cost_accuracy_curve output on the same 50 ID inputs (ids
# 100000..100049, dataset_seed 1, timed_samples 5). Errors are deterministic; times are one laptop
# run. Kept as committed values so the test needs no solver run; the coordinates are the measured ones.
_R4_N32_REGISTERED = (  # steps 1, 2, 4, 8, 16, 32, 64 on n = 32
    [0.0032430500141344965, 0.0062607500003650784, 0.009617199946660548, 0.008816150017082691,
     0.010499300085939467, 0.028430950012989342, 0.12459750002017245],
    [0.3596096322403904, 0.030100273908731393, 0.0046839673106014446, 0.0034570043610646513,
     0.004812187650726048, 0.005176910099385276, 0.005269112770350161])
_R4_N32_FOREIGN_STEPS = (1, 8, 16, 24, 32, 48, 64)
_R4_N32_FOREIGN = (  # steps 1, 8, 16, 24, 32, 48, 64 on n = 32
    [0.00421584997093305, 0.022238750010728836, 0.027673550066538155, 0.02444500004639849,
     0.023852800019085407, 0.05212105001555756, 0.11880609998479486],
    [0.3596096322403904, 0.0034570043610646513, 0.004812187650726048, 0.005081700399329767,
     0.005176910099385276, 0.005245172492616448, 0.005269112770350161])
_R4_N64_REGISTERED = (  # steps 1, 2, 4, 8, 16, 32, 64 on n = 64
    [0.00466270005563274, 0.008051299955695868, 0.01315584999974817, 0.07461384998168796,
     0.1163086500018835, 0.05254090001108125, 0.12720480002462864],
    [0.36909290998520305, 0.0338011868274127, 0.0076028534651852685, 0.00117874875644159,
     0.0008577921540806324, 0.001195746789200225, 0.0012868805465495873])


def _calls(repeats) -> np.ndarray:
    """GINO's timed calls in the registered layout: these ``repeats`` for each of the 50 timed test inputs."""
    return np.tile(np.asarray(repeats), (pp.PREREGISTERED_TIMED_SAMPLES, 1))


def _raw_errors(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.12 + 0.03 * rng.standard_normal((pp.PREREGISTERED_SEEDS, pp.PREREGISTERED_TEST_SAMPLES)) ** 2


class TestPreregisteredDecision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.errors = _raw_errors()
        honest = pp.paired_bootstrap_iqm(cls.errors, sample_ids=_IDS)[""]
        # Frontier e(t) = 4 e0 / t with e0 between the forged bound 0.001 and the
        # honest bound: at 4 s the baseline error e0 lies below the honest upper
        # bound (no equal-runtime claim) and the honest bound needs about 2 s (no
        # equal-accuracy claim at 4 s), so the honest verdict is H0, while a forged
        # bound of 0.001 claims at equal runtime.
        cls.e0 = 0.5 * (honest.high + 0.001)
        # One point per registered steps value 1, 2, 4, ..., 64 (preregistration section 4).
        cls.times = [float(s) for s in (1, 2, 4, 8, 16, 32, 64)]
        cls.curve = [4 * cls.e0 / t for t in cls.times]

    def kwargs(self, times=None, curve=None, **change):
        """Decision arguments; the baseline curve gets the decided ``n`` and domain unless given."""
        full = {"test_set": "id", "n": 32, "errors": self.errors, "sample_ids": _IDS,
                "seeds": list(pp.PREREGISTERED_TRAINING_SEEDS),
                "run_manifest": pp.build_run_manifest(_manifest_fields()),
                "gino_latency_times_s": _calls([4.0] * 10)}
        full.update(change)
        if "baseline_curve" not in change:
            domain = pp._LATTICE_DOMAIN[pp.PREREGISTERED_TEST_SETS.get(full["test_set"], ("triangle",))[0]]
            full["baseline_curve"] = _registered_curve(self.times if times is None else times,
                                                   self.curve if curve is None else curve,
                                                   n=full["n"], domain=domain)
        return full

    def test_an_all_zero_error_table_reaches_a_decision(self):
        # Codex #80 (426c97f): low == point == high == 0 used to abort with ValueError.
        zero = np.zeros_like(self.errors)
        d = pp.decide_preregistered(**self.kwargs(errors=zero))
        self.assertEqual(d.gino.high, 0.0)
        self.assertTrue(d.rules[0].evaluable and d.rules[0].claim)
        self.assertFalse(d.rules[1].evaluable)
        pp.verify_preregistered_decision(d.to_dict(), **self.kwargs(errors=zero))
        self.assertEqual(pp.decide_preregistered(**self.kwargs()).verdict, "H0")  # control

    def test_a_relabelled_summary_cannot_reach_a_preregistered_decision(self):
        # GPT-6 HEX-P1-01 (2026-10-21): dataclasses.replace(summary, low=0.001, point=0.001,
        # high=0.001) keeps every preregistered label and switches H0 to advantage.
        honest = pp.decide_preregistered(**self.kwargs())
        self.assertEqual(honest.verdict, "H0")
        self.assertTrue(honest.rules[0].evaluable and honest.rules[1].evaluable)
        forged = dataclasses.replace(honest.gino, low=0.001, point=0.001, high=0.001)
        # Positive control of the forger: on the diagnostic helper it does flip the verdict.
        diagnostic = pp.decide_test_set(test_set="id", n=32, gino=forged, gino_latency_s=4.0,
                                        baseline_times_s=self.times, baseline_errors=self.curve)
        self.assertEqual(diagnostic.verdict, "advantage")
        self.assertEqual(diagnostic.to_dict().get("grade"), "diagnostic")
        # (1) The decision-grade entry has no slot for a summary.
        self.assertNotIn("gino", inspect.signature(pp.decide_preregistered).parameters)
        with self.assertRaises(TypeError):
            pp.decide_preregistered(**self.kwargs(), gino=forged)
        # (2) Replacing the summary in the decision object is refused on serialisation.
        tampered = dataclasses.replace(honest, gino=forged, verdict="advantage", rules=diagnostic.rules)
        with self.assertRaises(pp.DecisionProvenanceError):
            tampered.to_dict()
        # (2') The self-digest is drift protection only: a forger who recomputes it gets a
        # serialisable object, which the recomputation from the raw data then refuses.
        resealed = dataclasses.replace(tampered, record_sha256=hashlib.sha256(
            json.dumps(tampered._body(), allow_nan=False, sort_keys=True, separators=(",", ":"))
            .encode("utf-8")).hexdigest())
        self.assertEqual(resealed.to_dict()["verdict"], "advantage")
        with self.assertRaisesRegex(pp.DecisionProvenanceError, "does not follow from the raw data"):
            pp.verify_preregistered_decision(resealed.to_dict(), **self.kwargs())
        # (3) Strongest forger: edits the serialised record and recomputes its self-digest.
        record = json.loads(json.dumps(honest.to_dict()))
        record["gino"].update(low=0.001, point=0.001, high=0.001)
        record["verdict"] = "advantage"
        record["rules"] = [r.to_dict() for r in diagnostic.rules]
        body = {k: v for k, v in record.items() if k != "record_sha256"}
        record["record_sha256"] = hashlib.sha256(
            json.dumps(body, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        with self.assertRaisesRegex(pp.DecisionProvenanceError, "does not follow from the raw data"):
            pp.verify_preregistered_decision(record, **self.kwargs())
        # (3') Without recomputing the digest the edit is drift.
        drifted = json.loads(json.dumps(honest.to_dict()))
        drifted["gino"]["high"] = 0.001
        with self.assertRaisesRegex(pp.DecisionProvenanceError, "record_sha256 does not match"):
            pp.verify_preregistered_decision(drifted, **self.kwargs())
        # Positive control: the honest record verifies after a JSON round trip.
        again = pp.verify_preregistered_decision(json.loads(json.dumps(honest.to_dict())), **self.kwargs())
        self.assertEqual(again.to_dict(), honest.to_dict())

    def test_the_summary_is_computed_from_the_raw_table(self):
        d = pp.decide_preregistered(**self.kwargs())
        self.assertEqual(d.gino, pp.paired_bootstrap_iqm(self.errors, sample_ids=_IDS)[""])
        self.assertEqual((d.gino.confidence, d.gino.n_resamples, d.gino.proportion, d.gino.n_seeds,
                          d.gino.n_samples), (0.95, 10_000, 0.25, 5, 500))
        self.assertEqual(d.gino_latency_s, 4.0)
        record = d.to_dict()
        self.assertEqual((record["grade"], record["domain"], record["schema"]),
                         ("draft", "triangle", "hexantk_phase1_decision_record_v1"))
        prov = record["provenance"]
        self.assertEqual(prov["run_manifest_sha256"], self.kwargs()["run_manifest"]["manifest_sha256"])
        self.assertEqual(prov["git_sha"], "a" * 40)
        self.assertEqual(prov["seeds"], [0, 1, 2, 3, 4])
        self.assertEqual(prov["sample_id_range"], [100000, 100499])
        self.assertTrue(prov["authenticity"].startswith("unattested"))
        canon = np.ascontiguousarray(self.errors.astype("<f8"))
        header = json.dumps({"dtype": "<f8", "order": "C", "shape": [5, 500]}, sort_keys=True,
                            separators=(",", ":")).encode("utf-8")
        self.assertEqual(prov["raw_errors_sha256"], hashlib.sha256(header + b"\n" + canon.tobytes()).hexdigest())
        json.dumps(record, allow_nan=False)

    def test_row_and_column_order_is_canonical_and_bound(self):
        base = pp.decide_preregistered(**self.kwargs()).to_dict()
        rng = np.random.default_rng(3)
        rows, cols = rng.permutation(5), rng.permutation(500)
        shuffled = self.kwargs(errors=self.errors[rows][:, cols], seeds=[int(s) for s in rows],
                               sample_ids=[_IDS[c] for c in cols])
        self.assertEqual(pp.decide_preregistered(**shuffled).to_dict(), base)
        # -0.0 and 0.0 are the same measurement and the same bytes.
        zero = self.errors.copy()
        zero[0, 0] = 0.0
        neg = zero.copy()
        neg[0, 0] = -0.0
        self.assertEqual(pp.decide_preregistered(**self.kwargs(errors=zero)).to_dict(),
                         pp.decide_preregistered(**self.kwargs(errors=neg)).to_dict())
        # Moving the columns without their ids is another table: the record no longer verifies.
        moved = self.kwargs(errors=self.errors[:, cols])
        with self.assertRaises(pp.DecisionProvenanceError):
            pp.verify_preregistered_decision(base, **moved)
        # One ulp in one cell, another latency call, another manifest: each breaks verification.
        bumped = self.errors.copy()
        bumped[2, 17] = np.nextafter(bumped[2, 17], 1.0)
        other_manifest = pp.build_run_manifest({**_manifest_fields(), "git_sha": "c" * 40})
        for change in ({"errors": bumped}, {"gino_latency_times_s": _calls([4.0] * 9 + [4.5])},
                       {"run_manifest": other_manifest}, {"curve": [*self.curve[:6], self.curve[6] * 0.99]}):
            with self.subTest(change=sorted(change)), self.assertRaises(pp.DecisionProvenanceError):
                pp.verify_preregistered_decision(base, **self.kwargs(**change))

    def test_the_resolution_axis_stays_paired(self):
        # The per-lattice summary equals the joint, id-paired bootstrap of the N axis.
        coarse = 1.5 * _raw_errors(8)
        joint = pp.paired_bootstrap_iqm({"n16": coarse, "n32": self.errors}, sample_ids={"n16": _IDS, "n32": _IDS})
        d16 = pp.decide_preregistered(**self.kwargs(test_set="resolution_ood", n=16, errors=coarse))
        self.assertEqual(d16.gino, joint["n16"])
        self.assertEqual(pp.decide_preregistered(**self.kwargs()).gino, joint["n32"])

    def test_registered_sets_seeds_ids_and_lattices_only(self):
        torus_ids = list(range(200000, 200500))
        self.assertEqual(pp.decide_preregistered(**self.kwargs(test_set="composite_ood", sample_ids=torus_ids))
                         .to_dict()["domain"], "torus")
        refused = [
            {"test_set": "torus"}, {"test_set": ""}, {"n": 64}, {"test_set": "resolution_ood", "n": 32},
            {"test_set": "composite_ood"},                                     # triangle ids on the torus set
            {"sample_ids": torus_ids},                                         # torus ids on the ID set
            {"sample_ids": [*_IDS[:-1], 100500]}, {"seeds": [0, 1, 2, 3, 5]},
            {"errors": self.errors[:, :499], "sample_ids": _IDS[:499]}, {"errors": self.errors[:3]},
            {"errors": np.vstack([self.errors, self.errors[:1]])},
            {"errors": np.where(np.arange(500) == 3, -1e-3, self.errors)},
        ]
        for change in refused:
            with self.subTest(change=sorted(change)), self.assertRaises(pp.DecisionInputError):
                pp.decide_preregistered(**self.kwargs(**change))
        manifest = pp.build_run_manifest(_manifest_fields())
        edited = {**manifest, "git_sha": "c" * 40}                             # edited after digesting
        for change in ({"run_manifest": edited}, {"run_manifest": {**manifest, "schema": "x"}},
                       {"run_manifest": pp.build_run_manifest({**_manifest_fields(), "seeds": [0, 1, 2, 3]})},
                       {"run_manifest": _manifest_fields()}, {"run_manifest": [1]}):
            with self.subTest(manifest=change), self.assertRaises(pp.DecisionProvenanceError):
                pp.decide_preregistered(**self.kwargs(**change))
        for change in ({"errors": {"id": self.errors}}, {"errors": np.full((5, 500), np.nan)},
                       {"sample_ids": [100000] * 500}, {"sample_ids": "x"}, {"seeds": [0, 0, 1, 2, 3]},
                       # the registered shape, so the shape rule cannot mask the check under test
                       {"gino_latency_times_s": []}, {"gino_latency_times_s": _calls([4.0] * 9 + [0.0])},
                       {"gino_latency_times_s": _calls([4.0] * 9 + [float("nan")])},
                       {"gino_latency_times_s": [[[1.0]]]},
                       {"gino_latency_times_s": _calls([True] * 10)}, {"curve": [8, 4, 2]}, {"n": 0}):
            with self.subTest(bad=sorted(change)), self.assertRaises((TypeError, ValueError)):
                pp.decide_preregistered(**self.kwargs(**change))
        for bad in (None, {}, {"record_sha256": 1}, {"record_sha256": "x", "v": float("nan")}):
            with self.subTest(record=bad), self.assertRaises(pp.DecisionProvenanceError):
                pp.verify_preregistered_decision(bad, **self.kwargs())

    def test_each_refusal_names_its_own_reason(self):
        # A refusal that only had to be "some TypeError or ValueError" could be the accident of a later line
        # (operator mutants 2026-12-25): the check itself could be dropped. The message names the check.
        incomplete = pp.build_run_manifest(_manifest_fields())
        del incomplete["git_sha"]
        ids_as_keys = dict.fromkeys(_IDS)                          # iterates like the registered ids
        registered = r"errors must have the registered shape \(5, 500\)"
        for message, error, change in (
            ("test_set must be one of the registered test sets", pp.DecisionInputError, {"test_set": "ood"}),
            (r"'id' is registered on N in \[32\], got N = 33", pp.DecisionInputError, {"n": 33}),
            (r"'id' is registered on N in \[32\], got N = 1$", pp.DecisionInputError, {"n": 1}),
            ("n must be >= 1", ValueError, {"n": 0}),
            ("errors must be the single", TypeError, {"errors": {"id": self.errors}}),
            (registered, pp.DecisionInputError, {"errors": self.errors[:, :499], "sample_ids": _IDS[:499]}),
            (registered, pp.DecisionInputError, {"errors": self.errors[:3]}),
            (registered, pp.DecisionInputError, {"errors": np.vstack([self.errors, self.errors[:1]])}),
            ("errors must be >= 0", pp.DecisionInputError, {"errors": -self.errors}),
            ("seeds must be the registered training seeds", pp.DecisionInputError, {"seeds": [0, 1, 2, 3, 5]}),
            ("seeds must be the registered training seeds", pp.DecisionInputError, {"seeds": [0, 1, 2, 3]}),
            ("sample_ids names 499 values for 500", ValueError, {"sample_ids": _IDS[:499]}),
            (r"sample_ids must be the registered ids 100000\.\.100499 of test set 'id'", pp.DecisionInputError,
             {"sample_ids": [i + 1 for i in _IDS]}),
            (r"run_manifest seeds \[0, 1, 2, 3\] differ", pp.DecisionProvenanceError,
             {"run_manifest": pp.build_run_manifest({**_manifest_fields(), "seeds": [0, 1, 2, 3]})}),
            ("sample_ids must be a sequence of non-negative ints", TypeError, {"sample_ids": "x"}),
            ("sample_ids must be a sequence of non-negative ints", TypeError, {"sample_ids": ids_as_keys}),
            ("sample_ids must be a sequence of non-negative ints", TypeError, {"sample_ids": iter(_IDS)}),
            ("seeds must be a sequence of non-negative ints", TypeError, {"seeds": b"\x00\x01\x02\x03\x04"}),
            ("seeds must contain non-negative ints, got -1", TypeError, {"seeds": [-1, 0, 1, 2, 3]}),
            ("seeds must contain non-negative ints, got True", TypeError, {"seeds": [0, True, 2, 3, 4]}),
            ("seeds must not repeat a value", ValueError, {"seeds": [0, 0, 1, 2, 3]}),
            ("run_manifest is not a valid run manifest", pp.DecisionProvenanceError, {"run_manifest": incomplete}),
            ("run_manifest must be the mapping", pp.DecisionProvenanceError, {"run_manifest": [1]}),
            (r"shape \(50, 10\).*got shape \(0,\)", pp.DecisionInputError, {"gino_latency_times_s": []}),
            (r"shape \(50, 10\).*got shape \(1, 50, 10\)", pp.DecisionInputError,
             {"gino_latency_times_s": np.full((1, 50, 10), 4.0)}),
            (r"shape \(50, 10\).*got shape \(\)", pp.DecisionInputError, {"gino_latency_times_s": 4.0}),
            ("must be a real numeric array of timed calls", TypeError, {"gino_latency_times_s": _calls([True] * 10)}),
            ("must be a real numeric array of timed calls", TypeError,
             {"gino_latency_times_s": _calls([4.0 + 0j] * 10)}),
            ("must be a real numeric array of timed calls", TypeError, {"gino_latency_times_s": _calls(["4.0"] * 10)}),
            ("must be finite and > 0", ValueError, {"gino_latency_times_s": _calls([4.0] * 9 + [0.0])}),
            ("must be finite and > 0", ValueError, {"gino_latency_times_s": _calls([4.0] * 9 + [float("inf")])}),
        ):
            with self.subTest(message=message, change=list(change)), self.assertRaisesRegex(error, message):
                pp.decide_preregistered(**self.kwargs(**change))
        with self.assertRaisesRegex(pp.DecisionInputError, "test_set must be one of the registered test sets"):
            pp.decide_preregistered(**{**self.kwargs(), "test_set": ["id"]})

    def test_a_record_is_refused_for_its_own_reason(self):
        given = self.kwargs()
        record = pp.decide_preregistered(**given).to_dict()
        self.assertEqual(pp.verify_preregistered_decision(json.loads(json.dumps(record)), **given).to_dict(), record)

        def resealed(**change):
            body = {**{k: v for k, v in record.items() if k != "record_sha256"}, **change}
            return {**body, "record_sha256": hashlib.sha256(pp._canonical_json(body)).hexdigest()}

        for message, bad in (("must be a mapping with a record_sha256", None),
                             ("must be a mapping with a record_sha256", [("record_sha256", record["record_sha256"])]),
                             ("must be a mapping with a record_sha256", {**record, "record_sha256": 7}),
                             ("must be a mapping with a record_sha256", {"n": 32}),
                             ("is not canonical JSON", {**record, "gino_latency_s": float("nan")}),
                             ("is not canonical JSON", {**record, "gino_latency_s": object()}),
                             ("does not match the record body", {**record, "n": 33}),
                             (r"differing fields: \['n', 'record_sha256', 'verdict'\]",
                              resealed(n=33, verdict="other")),
                             (r"differing fields: \['note', 'record_sha256'\]", resealed(note="x"))):
            with self.subTest(message=message), self.assertRaisesRegex(pp.DecisionProvenanceError, message):
                pp.verify_preregistered_decision(bad, **given)

    def test_the_provenance_is_the_data_it_names(self):
        # Every field of the record against a value formed here from the inputs, given in another order.
        def digest(array):
            header = json.dumps({"dtype": "<f8", "order": "C", "shape": list(array.shape)}, sort_keys=True,
                                separators=(",", ":")).encode()
            return hashlib.sha256(header + b"\n" + array.astype("<f8").tobytes()).hexdigest()

        order = np.random.default_rng(3).permutation(500)
        calls = [[4.0] * 10, [3.0] * 5 + [5.0] * 5] * 25
        given = self.kwargs(errors=self.errors[::-1][:, order], sample_ids=[_IDS[i] for i in order],
                            seeds=[4, 3, 2, 1, 0], gino_latency_times_s=calls)
        decision = pp.decide_preregistered(**given)
        manifest, curve = given["run_manifest"], given["baseline_curve"]
        points = [{k: v for k, v in point.to_dict().items() if k != "mean_wall_time_s"} for point in curve]
        self.assertEqual(decision.provenance, {
            "raw_errors_sha256": digest(self.errors),
            "raw_errors_layout": "rel_l2 [seed, sample], rows by ascending seed, columns by ascending sample_id",
            "seeds": [0, 1, 2, 3, 4], "sample_id_range": [100000, 100499],
            "sample_ids_sha256": hashlib.sha256(json.dumps(_IDS, separators=(",", ":")).encode()).hexdigest(),
            "gino_latency_times_sha256": digest(np.array(calls)), "gino_latency_times_shape": [50, 10],
            "baseline_points": points, "baseline_times_s": [p.median_wall_time_s for p in curve],
            "baseline_errors": [p.mean_rel_l2 for p in curve], "baseline_steps": list(_REGISTERED_STEPS) * 2,
            "baseline_n": [32], "baseline_n_solve": [32] * 7 + [64] * 7,
            "baseline_prolongation": ["none"] * 7 + ["linear"] * 7, "baseline_scheme": ["cn"] * 14,
            "run_manifest_sha256": manifest["manifest_sha256"], "authenticity": pp._AUTHENTICITY,
            "preregistration_status": "DRAFT",
            **{key: manifest[key] for key in ("git_sha", "preregistration", "datasets", "backend", "hardware")}})
        body = decision.to_dict()
        self.assertEqual((body["schema"], body["protocol"], body["grade"], body["test_set"], body["domain"],
                          body["n"], body["gino_latency_s"]),
                         ("hexantk_phase1_decision_record_v1", pp.PROTOCOL_ID, "draft", "id", "triangle",
                          32, 4.0))

    def test_the_grade_follows_the_status_line_of_the_preregistration(self):
        # 2026-12-30: the digest check alone passes a DRAFT, and the record said "preregistered".
        self.assertEqual(pp.preregistration_status(), "DRAFT")
        given = self.kwargs()
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "PREREGISTRATION_PHASE1_v1.md"
            text = pp._PREREGISTRATION_FILE.read_text(encoding="utf-8")
            path.write_text(text.replace("DRAFT — NOT binding.", "APPROVED 2027-01-15", 1), encoding="utf-8")
            fields = {k: v for k, v in given["run_manifest"].items()
                      if k not in ("schema", "protocol", "manifest_sha256")}
            fields["preregistration"] = {"version": path.name, "sha256": pp.file_sha256(path)}
            with patch.object(pp, "_PREREGISTRATION_FILE", path):
                record = pp.decide_preregistered(**{**given, "run_manifest": pp.build_run_manifest(fields)}).to_dict()
        self.assertEqual((record["grade"], record["provenance"]["preregistration_status"]),
                         ("preregistered", "APPROVED 2027-01-15"))

    def test_an_unreadable_status_is_not_an_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "p.md"
            with self.assertRaises(pp.DecisionProvenanceError):
                pp.preregistration_status(path)

            def refused(text):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaises(pp.DecisionProvenanceError):
                    pp.preregistration_status(path)

            good = "# x\n\n**Status:** APPROVED 2027-01-15\n\nText.\n"
            for text, status in ((good, "APPROVED 2027-01-15"), (good.replace("\n", "\r\n"), "APPROVED 2027-01-15"),
                                 (good.replace("2027-01-15", "2028-02-29"), "APPROVED 2028-02-29"),
                                 (good.replace("APPROVED 2027-01-15", "DRAFT — NOT binding."), "DRAFT")):
                path.write_bytes(text.encode("utf-8"))
                self.assertEqual(pp.preregistration_status(path), status)
            # The line itself, in its place: another wording, no date of the calendar, a remark after the date.
            for line in ("", "Status: APPROVED 2027-01-15", " **Status:** APPROVED 2027-01-15",
                         "x\u2028**Status:** APPROVED 2027-01-15"):
                refused(good.replace("**Status:** APPROVED 2027-01-15", line))
            arabic = "\u0662\u0660\u0662\u0667-\u0660\u0661-\u0661\u0665"
            for rest in ("APPROVED", "APPROVED soon", "NOT APPROVED 2027-01-15", "approved 2027-01-15", "DRAFTED",
                         "DRAFT-APPROVED 2027-01-15", "APPROVED 2027-01-155", "APPROVED 2026-99-99",
                         "APPROVED 2027-02-29", "APPROVED 0000-01-01", "APPROVED 2027-W03-5", f"APPROVED {arabic}",
                         "APPROVED 2026-12-30 pending owner", "APPROVED 2027-01-15 — NOT binding.",
                         "APPROVED 2027-01-15\u2028pending", "APPROVED 2027-01-15\x85",
                         "APPROVED 2027-01-15\npending owner", "APPROVED 2027-01-15\rpending owner",
                         "APPROVED 2027-01-15\n\n**Status:** DRAFT",
                         "APPROVED 2027-01-15\n\n<!-- **Status:** DRAFT -->"):
                refused(good.replace("APPROVED 2027-01-15", rest))
            # The good line in another place: a code block, a comment, below the text, no title.
            line = "**Status:** APPROVED 2027-01-15"
            for text in ("", line, f"# x\n{line}\n", f"```\n\n{line}\n\n```\n", f"<!--\n\n{line}\n\n-->\n",
                         f"# x\n```\n{line}\n```\n", f"# x\n<!--\n{line}\n\n-->\n", f"# x\n\nDRAFT.\n\n{line}\n",
                         f"# x\n\n```\n{line}\n```\n", f"# x\n\n<!--\n{line}\n-->\n", f"# x\u2028\u2028{line}\n"):
                refused(text)

    def test_only_the_plain_string_of_an_approval_is_one(self):
        class Yes(str):
            def __eq__(self, other):
                return True

            __hash__ = str.__hash__

        self.assertTrue(pp.is_approved("APPROVED 2027-01-15"))
        for status in ("DRAFT", "APPROVED ", "APPROVED 2026-99-99", "APPROVED 2027-01-15\n", "APPROVED 2027-01-15 x",
                       Yes("APPROVED 2027-01-15"), None, True):
            with self.subTest(status=status):
                self.assertFalse(pp.is_approved(status))

    def test_the_canonical_form_refuses_non_finite_numbers(self):
        # NaN and Infinity are no JSON: a record with them would digest and not parse elsewhere.
        for bad in (float("nan"), float("inf")):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                pp._canonical_json({"v": bad})
        self.assertEqual(pp._canonical_json({"b": 1, "a": [2.5]}), b'{"a":[2.5],"b":1}')

    def test_only_the_registered_latency_layout_is_accepted(self):
        # HEXA-TIM-01 (2026-10-21): a single timed call reached a decision-grade verdict although the
        # preregistration measures 10 repeats. Owner decision 2026-12-29: GINO's latency is timed on the same
        # first 50 test inputs as the baseline's; one input, or all 500, was accepted before.
        self.assertEqual((pp.PREREGISTERED_TIMED_SAMPLES, pp.TimingProtocol().repeats), (50, 10))
        honest = pp.decide_preregistered(**self.kwargs())
        self.assertEqual((honest.verdict, honest.gino_latency_s), ("H0", 4.0))
        self.assertEqual(honest.provenance["gino_latency_times_shape"], [50, 10])
        for shape in ((1,), (10,), (500,), (1, 10), (49, 10), (51, 10), (500, 10), (50, 9), (50, 11),
                      (10, 50), (0, 10)):
            bad = self.kwargs(gino_latency_times_s=np.full(shape, 4.0))
            with self.subTest(shape=shape):
                with self.assertRaises(pp.DecisionInputError) as caught:
                    pp.decide_preregistered(**bad)
                self.assertIs(type(caught.exception), pp.DecisionInputError)
                self.assertIn("shape (50, 10)", str(caught.exception))
                self.assertIn(f"got shape {shape}", str(caught.exception))
                with self.assertRaises(pp.DecisionInputError):
                    pp.verify_preregistered_decision(honest.to_dict(), **bad)

    def test_a_cheaper_subset_of_inputs_gives_no_verdict(self):
        # What the rule is for: 50 inputs at 4 s with ten cheap ones among them. Submitting only the cheap ones
        # turned H0 into a claim.
        calls = np.vstack([np.full((10, 10), 0.5), np.full((40, 10), 4.0)])
        self.assertEqual(pp.decide_preregistered(**self.kwargs(gino_latency_times_s=calls)).verdict, "H0")
        with self.assertRaises(pp.DecisionInputError):
            pp.decide_preregistered(**self.kwargs(gino_latency_times_s=calls[:10]))
        self.assertEqual(pp.decide_preregistered(**self.kwargs(gino_latency_times_s=_calls([0.5] * 10))).verdict,
                         "advantage")

    def test_a_self_consistent_fabrication_is_out_of_reach(self):
        # Claim boundary: a forger who fabricates the raw table gets a record that is
        # consistent with the fabricated bytes. Only the raw digest differs from the honest
        # one; authenticity needs a signature or a pipeline attestation (not implemented).
        fabricated = 0.001 * (1.0 + 0.01 * np.random.default_rng(9).random((5, 500)))
        fake = pp.decide_preregistered(**self.kwargs(errors=fabricated))
        self.assertEqual(fake.verdict, "advantage")
        self.assertEqual(pp.verify_preregistered_decision(fake.to_dict(), **self.kwargs(errors=fabricated)).verdict,
                         "advantage")
        honest = pp.decide_preregistered(**self.kwargs())
        self.assertNotEqual(fake.provenance["raw_errors_sha256"], honest.provenance["raw_errors_sha256"])
        self.assertTrue(fake.provenance["authenticity"].startswith("unattested"))
        with self.assertRaises(pp.DecisionProvenanceError):
            pp.verify_preregistered_decision(fake.to_dict(), **self.kwargs())

    def _convex_case(self):
        """Equalita R3 F1 setting: a convex 7-point curve and GINO errors whose honest upper bound is 0.0475."""
        steps = np.array(_REGISTERED_STEPS, dtype=np.float64)
        times, curve = list(0.01 * steps), list(0.2 / steps + 0.003)
        raw = 1.0 + 0.3 * np.random.default_rng(7).random((5, 500))
        errors = 0.0475 * raw / pp.paired_bootstrap_iqm(raw, sample_ids=_IDS)[""].high
        latency = _calls([0.05] * 10)
        return times, curve, errors, latency

    def test_a_baseline_curve_off_the_registered_steps_grid_is_refused(self):
        # Equalita R3 F1 (2026-10-21): the GENUINE baseline points for steps {1, 64}, {1, 32} or
        # {2, 64} alone reached grade "preregistered" and verdict "advantage": the chord between
        # two points of a convex curve lies above it. Preregistration section 4 runs the baseline
        # with steps 1, 2, 4, 8, 16, 32, 64; any other number of points is another curve.
        times, curve, errors, latency = self._convex_case()
        summary = pp.paired_bootstrap_iqm(errors, sample_ids=_IDS)[""]
        # Positive control of the forger (diagnostic helper, no grid binding): the subset flips H0.
        self.assertEqual(pp.decide_test_set(test_set="id", n=32, gino=summary, gino_latency_s=0.05,
                                            baseline_times_s=times, baseline_errors=curve).verdict, "H0")
        self.assertEqual(pp.decide_test_set(test_set="id", n=32, gino=summary, gino_latency_s=0.05,
                                            baseline_times_s=[times[0], times[6]],
                                            baseline_errors=[curve[0], curve[6]]).verdict, "advantage")
        subsets = ([0, 6], [0, 5], [1, 6], [0, 3, 6], [0], [0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6])
        honest = pp.decide_preregistered(**self.kwargs(errors=errors, gino_latency_times_s=latency,
                                                       times=times, curve=curve))
        self.assertEqual(honest.verdict, "H0")
        for keep in subsets:
            # The subset's points with their own (genuine) steps coordinates.
            points = _curve_points([times[i] for i in keep], [curve[i] for i in keep],
                                   steps=[_REGISTERED_STEPS[i] for i in keep])
            change = {"errors": errors, "gino_latency_times_s": latency, "baseline_curve": points}
            with self.subTest(steps=[_REGISTERED_STEPS[i] for i in keep]):
                with self.assertRaisesRegex(pp.DecisionInputError, "are not the registered steps"):
                    pp.decide_preregistered(**self.kwargs(**change))
                with self.assertRaisesRegex(pp.DecisionInputError, "are not the registered steps"):
                    pp.verify_preregistered_decision(honest.to_dict(), **self.kwargs(**change))
        # The same class one level up: the genuine subset padded to seven points by repetition
        # passes a count check and keeps the chord (measured on the first fix, ef4e797: advantage).
        # Equalita R4-F6: each half of the check is pinned on its own (only times repeated, only
        # errors repeated), since the first three pads repeat both.
        only_times = [times[0]] + [times[6]] * 6
        only_errors = [curve[0]] + [curve[6]] * 6
        pads = [([times[i] for i in pad], [curve[i] for i in pad], str(pad))
                for pad in ([0, 6, 6, 6, 6, 6, 6], [0, 0, 0, 6, 6, 6, 6], [1, 1, 1, 6, 6, 6, 6])]
        pads += [(only_times, curve, "times only"), (times, only_errors, "errors only")]
        for pad_times, pad_errors, label in pads:
            change = {"errors": errors, "gino_latency_times_s": latency, "times": pad_times, "curve": pad_errors}
            with self.subTest(padded=label):
                with self.assertRaisesRegex(pp.DecisionInputError, "must not repeat a time or an error"):
                    pp.decide_preregistered(**self.kwargs(**change))
        # An eighth point (steps 128) is not registered either.
        with self.assertRaisesRegex(pp.DecisionInputError, "are not the registered steps"):
            pp.decide_preregistered(**self.kwargs(baseline_curve=_curve_points(
                [*self.times, 128.0], [*self.curve, self.curve[-1] / 2], steps=(*_REGISTERED_STEPS, 128))))

    def _r4_case(self):
        """Equalita R4-F1 setting, genuine n = 32 curve: GINO latency t(steps 4), upper bound 1.25 e(steps 4)."""
        times, curve = _R4_N32_REGISTERED
        self.assertEqual(len(times), len(curve))
        raw = 1.0 + 0.3 * np.random.default_rng(7).random((5, 500))
        high = 1.25 * curve[2]
        errors = high * raw / pp.paired_bootstrap_iqm(raw, sample_ids=_IDS)[""].high
        return errors, _calls([times[2]] * 10)

    def test_a_genuine_curve_from_another_grid_or_lattice_is_refused(self):
        # Equalita R4-F1 (2026-10-21, 646254d): R3 bound only the number of points. The GENUINE
        # n = 32 curve measured on steps (1, 8, 16, 24, 32, 48, 64), and the genuine n = 64 curve
        # submitted for n = 32, both reached "advantage" (registered: H0), and the record named
        # steps [1..64] and n 32. Each point now carries its coordinates and they are checked.
        errors, latency = self._r4_case()
        summary = pp.paired_bootstrap_iqm(errors, sample_ids=_IDS)[""]
        registered = _registered_curve(*_R4_N32_REGISTERED)
        foreign_grid = _curve_points(*_R4_N32_FOREIGN, steps=_R4_N32_FOREIGN_STEPS)
        foreign_lattice = _registered_curve(*_R4_N64_REGISTERED, n=64)
        # Positive control of the attack (diagnostic helper, values only): both foreign curves flip H0.
        for points, verdict in ((registered, "H0"), (foreign_grid, "advantage"), (foreign_lattice, "advantage")):
            with self.subTest(diagnostic=points[0].n, steps=[p.steps for p in points]):
                self.assertEqual(pp.decide_test_set(
                    test_set="id", n=32, gino=summary, gino_latency_s=latency[0, 0],
                    baseline_times_s=[p.median_wall_time_s for p in points],
                    baseline_errors=[p.mean_rel_l2 for p in points]).verdict, verdict)
        # Positive control of the guard: the registered genuine curve is accepted with H0.
        honest = pp.decide_preregistered(**self.kwargs(errors=errors, gino_latency_times_s=latency,
                                                       baseline_curve=registered))
        self.assertEqual(honest.verdict, "H0")
        prov = honest.to_dict()["provenance"]
        self.assertEqual(prov["baseline_steps"], list(_REGISTERED_STEPS) * 2)   # k = 1, then k = 2
        self.assertEqual(prov["baseline_n"], [32])
        for points, reason in ((foreign_grid, r"steps \[1, 8, 16, 24, 32, 48, 64\] are not the registered steps"),
                               (foreign_lattice, "measured on lattice n = 64, the decision is for n = 32")):
            change = {"errors": errors, "gino_latency_times_s": latency, "baseline_curve": points}
            with self.subTest(refused=reason):
                with self.assertRaisesRegex(pp.DecisionInputError, reason):
                    pp.decide_preregistered(**self.kwargs(**change))
                with self.assertRaisesRegex(pp.DecisionInputError, reason):
                    pp.verify_preregistered_decision(honest.to_dict(), **self.kwargs(**change))
        # The same values in another order (Equalita R4 E7: 31 permutations were accepted and
        # recorded with wrong steps) carry their steps in another order and are refused.
        reversed_points = tuple(reversed(registered))
        with self.assertRaisesRegex(pp.DecisionInputError, "are not the registered steps"):
            pp.decide_preregistered(**self.kwargs(errors=errors, gino_latency_times_s=latency,
                                                  baseline_curve=reversed_points))

    def test_point_coordinates_and_settings_are_checked_against_the_preregistration(self):
        # Renamed after Equalita R5-F2 (formerly "every_measurement_coordinate..._is_checked", which
        # overclaimed: dt was not compared with the preregistration). Checked: steps, n, domain,
        # kappa, t_final, dt, task configuration digest, rtol, warm-ups, repeats, timing protocol
        # digest, sample count, timed samples. Not checked (claim boundary, spec section 5a): which
        # 500 inputs, the machine and thread policy.
        # Domain, sample count and timed samples are coordinates too: an n = 32 torus curve has the
        # registered n and steps but other inputs; a 50-input curve is not "the same test inputs".
        cases = (
            ({"domain": "torus_periodic"}, "measured on domain 'torus_periodic'"),
            ({"domain": "triangle"}, "measured on domain 'triangle'"),      # registry name, not the lattice's
            ({"sample_count": 50}, "sample_count 50"),
            ({"sample_count": 501}, "sample_count 501"),
            ({"timed_samples": 49}, "timed_samples 49"),
            ({"timed_samples": 500}, "timed_samples 500"),
            ({"n": 16}, "lattice n = 16"),
            # Equalita R5-F1: the settings, each alone (the fixture writes them as the producer does).
            ({"config": HeatOperatorTaskConfig(kappa=2.0)}, r"solved with kappa = 2\.0;.*:51-55 \[D1\]"),
            ({"config": HeatOperatorTaskConfig(t_final=0.02)}, r"solved with t_final = 0\.02;"),
            ({"config": HeatOperatorTaskConfig(lambda_cutoff=500.0)}, "task configuration digest"),
            ({"config": HeatOperatorTaskConfig(spectral_decay=2.0)}, "task configuration digest"),
            ({"rtol": 1e-6}, r"rtol = 1e-06; the baseline's tolerance is 1e-12"),
            ({"protocol": pp.TimingProtocol(warmup=0)}, r"warmup = 0; .* \(preregistration :145\)"),
            ({"protocol": pp.TimingProtocol(repeats=1)}, r"repeats = 1; .* \(preregistration :145\)"),
            ({"protocol": pp.TimingProtocol(bootstrap_resamples=200)}, "timing protocol digest"),
            ({"protocol": pp.TimingProtocol(seed=1)}, "timing protocol digest"),
            ({"clock": "custom:count.__next__"}, r"timed with clock 'custom:count\.__next__'"),
        )
        for coords, reason in cases:
            with self.subTest(coords=coords):
                points = _registered_curve(self.times, self.curve, **coords)
                with self.assertRaisesRegex(pp.DecisionInputError, reason):
                    pp.decide_preregistered(**self.kwargs(baseline_curve=points))
        # One deviating point among seven is enough.
        for field, value, reason in (("n", 64, "lattice n = 64"),
                                     ("domain", "torus_periodic", "domain 'torus_periodic'"),
                                     ("sample_count", 499, "sample_count 499"),
                                     ("kappa", 2.0, "kappa = 2.0"),
                                     # dt inconsistent with t_final / steps (R5 matrix: dt = 0.01 at every
                                     # steps, and the former fixture's dt = 1 / steps)
                                     ("dt", 0.01, r"dt = 0\.01, not t_final / steps = 0\.000625"),
                                     ("dt", 1.0 / 16, r"dt = 0\.0625, not t_final / steps"),
                                     ("warmup", 2, "warmup = 2")):
            with self.subTest(single=field):
                points = list(_registered_curve(self.times, self.curve))
                points[4] = dataclasses.replace(points[4], **{field: value})
                with self.assertRaisesRegex(pp.DecisionInputError, reason):
                    pp.decide_preregistered(**self.kwargs(baseline_curve=tuple(points)))
        # The torus set accepts a torus curve (domain from the test set, not a constant).
        torus = pp.decide_preregistered(**self.kwargs(test_set="composite_ood", sample_ids=list(range(200000, 200500))))
        self.assertEqual({p["domain"] for p in torus.provenance["baseline_points"]}, {"torus_periodic"})
        # Types and values of the coordinates fail closed, not by coercion.
        for field, value in (("steps", 1.0), ("steps", True), ("n", 32.0), ("sample_count", "500"),
                             ("mean_rel_l2", float("nan")), ("median_wall_time_s", 0.0),
                             ("median_rel_l2", float("inf")), ("wall_time_ci_s", (1.0,)), ("dt", -1.0),
                             ("kappa", "1.0"), ("t_final", True), ("rtol", float("nan")), ("warmup", 3.0),
                             ("repeats", True), ("task_config_sha256", None), ("timing_protocol_sha256", b"x")):
            with self.subTest(field=field, value=value):
                points = list(_registered_curve(self.times, self.curve))
                points[0] = dataclasses.replace(points[0], **{field: value})
                with self.assertRaises(pp.DecisionInputError):
                    pp.decide_preregistered(**self.kwargs(baseline_curve=tuple(points)))

    def test_record_only_fields_are_plausible(self):
        # Equalita R5-F4: fields that do not enter the verdict still stand in the decision-grade
        # record; an inverted interval, a negative error or a negative iteration count was accepted.
        for field, value, reason in (("wall_time_ci_s", (9.0, 1.0), r"\(9\.0, 1\.0\) is not ordered low <= high"),
                                     ("wall_time_ci_s", (-1.0, 1.0), r"wall_time_ci_s must be .* >= 0"),
                                     ("median_rel_l2", -1.0, r"median_rel_l2 must be .* >= 0"),
                                     ("mean_rel_h1", -1e-9, r"mean_rel_h1 must be .* >= 0"),
                                     ("mean_rel_max", -1.0, r"mean_rel_max must be .* >= 0"),
                                     ("cg_iterations_mean", -5.0, r"cg_iterations_mean must be .* >= 0"),
                                     ("wall_time_ci_s", "12", r"wall_time_ci_s must be a \(low, high\) pair"),
                                     ("wall_time_ci_s", {1.0, 2.0}, r"wall_time_ci_s must be a \(low, high\) pair"),
                                     ("wall_time_ci_s", (1.0,), r"wall_time_ci_s must be a \(low, high\) pair"),
                                     ("wall_time_ci_s", (1.0, float("inf")), r"wall_time_ci_s must be a finite real"),
                                     *((name, 0.0, name + r" must be a finite real number > 0, got 0\.0") for name in
                                       ("dt", "kappa", "t_final", "rtol", "mean_rel_l2", "median_wall_time_s")),
                                     ("rtol", float("nan"), r"rtol must be a finite real number > 0, got nan"),
                                     ("rtol", "1e-12", r"rtol must be a finite real number, got '1e-12'"),
                                     ("steps", 8.0, r"steps must be an int, got 8\.0"),
                                     ("warmup", True, r"warmup must be an int, got True"),
                                     ("clock", None, r"clock must be a str, got None")):
            with self.subTest(field=field, value=value):
                points = list(_registered_curve(self.times, self.curve))
                points[3] = dataclasses.replace(points[3], **{field: value})
                with self.assertRaisesRegex(pp.DecisionInputError, reason):
                    pp.decide_preregistered(**self.kwargs(baseline_curve=tuple(points)))
        # Positive control at the bounds: zero errors and iterations, a degenerate and a wide
        # interval (a median outside the interval is not refused: the percentile bootstrap does
        # not guarantee containment, and a genuine curve must pass).
        for field, value in (("median_rel_l2", 0.0), ("mean_rel_h1", 0.0), ("mean_rel_max", 0.0),
                             ("cg_iterations_mean", 0.0), ("wall_time_ci_s", (0.0, 0.0)),
                             ("wall_time_ci_s", (1.0, 1e9)), ("wall_time_ci_s", [2.0, 3.0])):
            with self.subTest(accepted=field, value=value):
                points = list(_registered_curve(self.times, self.curve))
                points[3] = dataclasses.replace(points[3], **{field: value})
                record = pp.decide_preregistered(**self.kwargs(baseline_curve=tuple(points))).to_dict()
                expected = list(value) if field == "wall_time_ci_s" else value
                self.assertEqual(record["provenance"]["baseline_points"][3][field], expected)

    def test_only_the_registered_number_of_timed_samples_is_accepted(self):
        # Owner decision 2026-12-29 (5): the wall times are those of the first 50 inputs. Before, any
        # number from 1 to 500 passed, so a caller chose which inputs set the median.
        self.assertEqual(pp.PREREGISTERED_TIMED_SAMPLES, 50)
        for timed, accepted in ((0, False), (1, False), (49, False), (50, True), (51, False), (500, False)):
            points = list(_registered_curve(self.times, self.curve))
            points[3] = dataclasses.replace(points[3], timed_samples=timed)
            with self.subTest(timed=timed):
                if accepted:
                    record = pp.decide_preregistered(**self.kwargs(baseline_curve=tuple(points)))
                    self.assertEqual(record.provenance["baseline_points"][3]["timed_samples"], timed)
                else:
                    with self.assertRaisesRegex(pp.DecisionInputError, rf"timed_samples {timed}; .* first 50 "):
                        pp.decide_preregistered(**self.kwargs(baseline_curve=tuple(points)))

    def test_a_point_field_that_nobody_checks_is_noticed(self):
        from unittest import mock
        point = _registered_curve(self.times, self.curve)[0]
        with mock.patch.object(pp, "_POINT_NOT_IN_RECORD", ()):
            with self.assertRaisesRegex(AssertionError, "does not cover every CostAccuracyPoint field"):
                pp._point_copy(point)

    def test_each_field_is_read_once_into_the_record(self):
        # Equalita R5-F3: the checks read a coordinate through _point_int and the record read it
        # again with int(); a numbers.Integral whose int() gives 32 first and 64 afterwards was
        # checked as 32 and recorded as n = [64]. Now one plain copy serves checks and record.
        import numbers

        class FlipInt(numbers.Integral):
            def __init__(self, first, then):
                self.values = [first, then]

            def __int__(self):
                return self.values.pop(0) if len(self.values) > 1 else self.values[0]

            __index__ = __int__

            def __eq__(self, other):
                return int(self.values[0]) == other

            def __hash__(self):
                return 0

        for name in ("__abs__", "__add__", "__and__", "__ceil__", "__floor__", "__floordiv__", "__invert__",
                     "__le__", "__lshift__", "__lt__", "__mod__", "__mul__", "__neg__", "__or__", "__pos__",
                     "__pow__", "__radd__", "__rand__", "__rfloordiv__", "__rlshift__", "__rmod__", "__rmul__",
                     "__ror__", "__round__", "__rpow__", "__rrshift__", "__rshift__", "__rtruediv__", "__rxor__",
                     "__truediv__", "__trunc__", "__xor__"):
            setattr(FlipInt, name, lambda self, *a: NotImplemented)
        FlipInt.__abstractmethods__ = frozenset()

        class SameStr(str):
            def __eq__(self, other):
                return True

            def __ne__(self, other):
                return False

            __hash__ = str.__hash__

        honest = pp.decide_preregistered(**self.kwargs()).to_dict()
        for field, make in (("n", lambda: FlipInt(32, 64)), ("steps", None), ("sample_count", lambda: FlipInt(500, 50)),
                            ("repeats", lambda: FlipInt(10, 1))):
            with self.subTest(field=field):
                points = list(_registered_curve(self.times, self.curve))
                if field == "steps":
                    points = [dataclasses.replace(p, steps=FlipInt(p.steps, 3)) for p in points]
                else:
                    points = [dataclasses.replace(p, **{field: make()}) for p in points]
                self.assertEqual(pp.decide_preregistered(**self.kwargs(baseline_curve=tuple(points))).to_dict(),
                                 honest)
        # A str subclass that equals everything is checked and recorded by its characters.
        points = [dataclasses.replace(p, domain=SameStr("torus_periodic"))
                  for p in _registered_curve(self.times, self.curve)]
        with self.assertRaisesRegex(pp.DecisionInputError, "measured on domain 'torus_periodic'"):
            pp.decide_preregistered(**self.kwargs(baseline_curve=tuple(points)))
        points = [dataclasses.replace(p, domain=SameStr("triangle_dirichlet"))
                  for p in _registered_curve(self.times, self.curve)]
        record = pp.decide_preregistered(**self.kwargs(baseline_curve=tuple(points))).to_dict()
        self.assertEqual(record, honest)
        self.assertIs(type(pp._point_copy(points[0])["domain"]), str)

    def test_genuine_curve_output_passes_steps_lattice_and_domain(self):
        # Fehler 2. Art against the producer itself, not against hand-built points: the coordinates
        # baseline_cost_accuracy_curve writes (lattice spelling of the domain included) must pass
        # the steps, n and domain checks; with 2 instead of 500 inputs the first refusal is the
        # sample count, which the checks reach only after steps, n, domain and the settings
        # (R5-F1) of that point, so the producer's settings with the registered protocol pass.
        protocol = pp.TimingProtocol()
        for test_set, domain, ids in (("id", "triangle_dirichlet", [100000, 100001]),
                                      ("composite_ood", "torus_periodic", [200000, 200001])):
            with self.subTest(test_set=test_set):
                config = HeatOperatorTaskConfig(domain=domain)
                data = generate_dataset(config, n=32, sample_ids=ids, dataset_seed=1)
                points = pp.baseline_cost_accuracy_curve(config, data["u0"], data["uT"], data["lattice"],
                                                         protocol=protocol, timed_samples=1,
                                                         refinements=pp._REGISTERED_REFINEMENTS)
                self.assertEqual([(p.n, p.domain, p.steps, p.n_solve, p.prolongation) for p in points],
                                 [(32, domain, s, 32 * k, "none" if k == 1 else "linear")
                                  for k in (1, 2) for s in _REGISTERED_STEPS])
                change = {"test_set": test_set, "sample_ids": list(range(ids[0], ids[0] + 500)),
                          "baseline_curve": points}
                with self.assertRaisesRegex(pp.DecisionInputError, r"steps=1 has sample_count 2;"):
                    pp.decide_preregistered(**self.kwargs(**change))

    def test_genuine_curve_with_other_settings_is_refused(self):
        # Equalita R5-F1 (probes/r5_real.out @d6cfdec): the genuine producer run with solver kappa = 2
        # or T = 0.02 against the registered truth reached "advantage" (e_base 0.4797 at S = 500),
        # its record indistinguishable from a registered run for kappa. The producer now writes the
        # settings into every point and the gate refuses them before the sample count (here one
        # input, so a point that passes every setting is refused at sample_count 1).
        registered = HeatOperatorTaskConfig()
        data = generate_dataset(registered, n=32, sample_ids=[100000], dataset_seed=1)
        cases = (
            (HeatOperatorTaskConfig(kappa=2.0), {}, r"steps=1 was solved with kappa = 2\.0;"),
            (HeatOperatorTaskConfig(t_final=0.02), {}, r"steps=1 was solved with t_final = 0\.02;"),
            (HeatOperatorTaskConfig(lambda_cutoff=500.0), {}, r"steps=1 carries task configuration digest"),
            (registered, {"rtol": 1e-6}, r"steps=1 was solved with rtol = 1e-06;"),
            (registered, {"protocol": pp.TimingProtocol(warmup=0, repeats=1)}, r"steps=1 was timed with warmup = 0;"),
            (registered, {"protocol": pp.TimingProtocol(bootstrap_resamples=200)},
             r"steps=1 carries timing protocol digest"),
            # Self-check of the fix (same class): the clock is a producer parameter that sets the
            # times; a slow fake clock makes the baseline look slow.
            (registered, {"clock": _fake_clock(10.0)}, r"steps=1 was timed with clock 'custom:"),
            (registered, {}, r"steps=1 has sample_count 1;"),                       # positive control
        )
        # The registered k = 2 block (genuine, registered settings) measured once: every refusal here is at
        # steps=1 of the k = 1 block, the gate reads the points in order (the solve on 2N per case would
        # cost ~100 s; test_genuine_curve_output_passes_steps_lattice_and_domain runs both blocks per case).
        k2_block = pp.baseline_cost_accuracy_curve(registered, data["u0"], data["uT"], data["lattice"],
                                                   timed_samples=1, refinements=(2,))
        self.assertEqual({(p.n_solve, p.prolongation) for p in k2_block}, {(64, "linear")})
        for config, extra, reason in cases:
            with self.subTest(config=config.canonical(), extra=sorted(extra)):
                points = pp.baseline_cost_accuracy_curve(config, data["u0"], data["uT"], data["lattice"],
                                                         timed_samples=1, **extra)
                self.assertEqual({p.clock for p in points},
                                 {"time.perf_counter" if "clock" not in extra else pp._clock_name(extra["clock"])})
                self.assertEqual({(p.kappa, p.t_final, p.task_config_sha256, p.rtol) for p in points},
                                 {(config.kappa, config.t_final, config.digest(), extra.get("rtol", 1e-12))})
                protocol = extra.get("protocol", pp.TimingProtocol())
                self.assertEqual({(p.warmup, p.repeats, p.timing_protocol_sha256) for p in points},
                                 {(protocol.warmup, protocol.repeats, protocol.digest())})
                self.assertEqual([p.dt for p in points], [config.t_final / s for s in _REGISTERED_STEPS])
                with self.assertRaisesRegex(pp.DecisionInputError, reason):
                    pp.decide_preregistered(**self.kwargs(baseline_curve=points + k2_block))

    def test_the_former_float_list_form_is_refused(self):
        # API change 2026-10-21 (Equalita R4-F1): two bare float lists carry no coordinates.
        params = inspect.signature(pp.decide_preregistered).parameters
        self.assertIn("baseline_curve", params)
        self.assertNotIn("baseline_times_s", params)
        self.assertNotIn("baseline_errors", params)
        full = self.kwargs()
        old = {k: v for k, v in full.items() if k != "baseline_curve"}
        with self.assertRaisesRegex(TypeError, "baseline_times_s"):
            pp.decide_preregistered(**old, baseline_times_s=self.times, baseline_errors=self.curve)
        points = full["baseline_curve"]
        subclass = type("PointLike", (pp.CostAccuracyPoint,), {})
        for bad in (self.times, (self.times, self.curve), np.array([self.times, self.curve]),
                    [p.to_dict() for p in points], {"times": self.times}, "points",
                    tuple(subclass(**dataclasses.asdict(p)) for p in points),
                    iter(points), dict.fromkeys(points), None):          # iterate like the curve, are no sequence
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaisesRegex(TypeError, "tuple of CostAccuracyPoint"):
                    pp.decide_preregistered(**{**old, "baseline_curve": bad})
        # A list of points is accepted like the tuple.
        self.assertEqual(pp.decide_preregistered(**{**old, "baseline_curve": list(points)}).to_dict(),
                         pp.decide_preregistered(**full).to_dict())

    def test_the_checked_points_are_the_recorded_points(self):
        # Self-check of the R4-F1 fix (same class one level up): checks and record read the curve
        # in several passes. A sequence that yields the registered points on the first passes and
        # the genuine n = 64 points afterwards had the n = 32 points checked and the n = 64 points
        # decided and recorded. One snapshot serves every check and the record.
        import collections.abc

        errors, latency = self._r4_case()
        registered = _registered_curve(*_R4_N32_REGISTERED)
        foreign = _registered_curve(*_R4_N64_REGISTERED, n=64)

        class Switching(collections.abc.Sequence):
            def __init__(self, switch_after):
                self.passes, self.switch_after = 0, switch_after

            def __len__(self):
                return len(registered)

            def __getitem__(self, i):
                return (registered if self.passes <= self.switch_after else foreign)[i]

            def __iter__(self):
                self.passes += 1
                return iter(registered if self.passes <= self.switch_after else foreign)

        honest = pp.decide_preregistered(**self.kwargs(errors=errors, gino_latency_times_s=latency,
                                                       baseline_curve=registered)).to_dict()
        self.assertEqual(honest["verdict"], "H0")
        for switch_after in (1, 2, 3):
            with self.subTest(switch_after=switch_after):
                d = pp.decide_preregistered(**self.kwargs(errors=errors, gino_latency_times_s=latency,
                                                          baseline_curve=Switching(switch_after))).to_dict()
                self.assertEqual(d, honest)
                self.assertEqual(d["provenance"]["baseline_n"], [32])

    def test_a_relabelled_curve_is_out_of_reach(self):
        # Claim boundary (as for the raw table): a caller who builds points by hand can put the
        # registered coordinates on values measured elsewhere. The point cannot show where it was
        # measured; only a recomputation of the errors or an attestation of the timing run can.
        errors, latency = self._r4_case()
        relabelled = _registered_curve(*_R4_N32_FOREIGN)            # foreign-grid values, registered steps
        d = pp.decide_preregistered(**self.kwargs(errors=errors, gino_latency_times_s=latency,
                                                  baseline_curve=relabelled))
        self.assertEqual(d.verdict, "advantage")
        self.assertTrue(d.provenance["authenticity"].startswith("unattested"))

    def test_the_registered_steps_grid_is_accepted_and_recorded(self):
        # Positive control for F1: the full 7-point curve keeps its verdict, and the record is
        # written from the points: every point with its coordinates, so a reviewer can rerun them
        # (spec/PHASE1_PROTOCOL_v1.md section 5a, claim boundary).
        self.assertEqual(tuple(pp._DEFAULT_STEPS_GRID), _REGISTERED_STEPS)
        times, curve, errors, latency = self._convex_case()
        legit = pp.decide_preregistered(**self.kwargs(errors=errors, gino_latency_times_s=latency,
                                                      times=times, curve=curve))
        self.assertEqual(legit.verdict, "H0")
        for test_set, n in (("id", 32), ("resolution_ood", 16)):
            with self.subTest(test_set=test_set, n=n):
                change = self.kwargs(test_set=test_set, n=n)
                prov = pp.decide_preregistered(**change).to_dict()["provenance"]
                self.assertEqual(prov.get("baseline_steps"), list(_REGISTERED_STEPS) * 2)
                self.assertEqual(prov.get("baseline_n"), [n])
                # the record holds every point field except those the decision neither reads nor records
                # (mean_wall_time_s since 2026-12-05): its format is the one before that field
                expected = [{**{k: v for k, v in p.to_dict().items() if k not in pp._POINT_NOT_IN_RECORD},
                             "wall_time_ci_s": list(p.wall_time_ci_s)}
                            for p in change["baseline_curve"]]
                self.assertEqual(prov.get("baseline_points"), expected)
                self.assertTrue(all("mean_wall_time_s" not in q for q in prov["baseline_points"]))

    def test_the_run_manifest_content_is_bound_to_the_preregistration(self):
        # Equalita R3 F2 (2026-10-21): form and self-digest were checked, the content not; a
        # manifest with test ids in the training split, a zero preregistration digest, CUDA and
        # float16-amp hardware or neuraloperator 9.9 reached a decision-grade "advantage".
        def manifest(**change):
            return pp.build_run_manifest({**_manifest_fields(), **change})

        hardware = _manifest_fields()["hardware"]
        backend = _manifest_fields()["backend"]
        forged = (
            ("split_ids", {"split_ids": {"train": list(_IDS), "val": [3]}}),         # train = test ids
            ("split_ids", {"split_ids": {"train": [0, 1, 100000], "val": [3]}}),
            ("split_ids", {"split_ids": {"train": [0, 1, 2], "val": [200000]}}),
            ("split_ids", {"split_ids": {"train": [0, 1, 2000], "val": [3]}}),       # outside the pool
            ("datasets", {"datasets": {"train_pool": "c" * 64, "resolution_ood": "d" * 64}}),
            # Equalita R4-F6: every F2 message cites "(preregistration :NN)", so the rule name
            # "preregistration" matched any refusal; the digest rule's own words are pinned.
            ("is not the file_sha256", {"preregistration": {"version": "PREREGISTRATION_PHASE1_v1 DRAFT",
                                                            "sha256": "0" * 64}}),
            ("cuda", {"hardware": {**hardware, "cuda": "12.4"}}),
            ("cuda", {"hardware": {**hardware, "cuda": True}}),
            # cuda None is refused earlier, by build_run_manifest (test_required_hardware_values_carry_substance).
            ("dtype", {"hardware": {**hardware, "dtype": "float16-amp"}}),
            # Equalita R4-F3: float32 with AMP or autocast was accepted (preregistration :103,
            # :122, :228); AMP must be recorded, as False.
            ("hardware amp = 'bfloat16'", {"hardware": {**hardware, "amp": "bfloat16"}}),
            ("hardware amp = True", {"hardware": {**hardware, "amp": True}}),
            ("hardware amp = None", {"hardware": {**hardware, "amp": None}}),
            ("hardware amp = 0", {"hardware": {**hardware, "amp": 0}}),
            ("hardware amp = '<missing>'", {"hardware": {k: v for k, v in hardware.items() if k != "amp"}}),
            ("hardware autocast = True", {"hardware": {**hardware, "autocast": True}}),
            ("hardware autocast = 'bf16'", {"hardware": {**hardware, "autocast": "bf16"}}),
            ("neuraloperator", {"backend": {**backend, "neuraloperator": "9.9"}}),
            # R4-F6: the nearest version, which a prefix rule "2." or "2.0" would let through.
            ("neuraloperator = '2.0.1'", {"backend": {**backend, "neuraloperator": "2.0.1"}}),
            ("neuraloperator", {"backend": {k: v for k, v in backend.items() if k != "neuraloperator"}}),
        )
        for rule, change in forged:
            with self.subTest(rule=rule, change=change):
                with self.assertRaisesRegex(pp.DecisionProvenanceError, rule):
                    pp.decide_preregistered(**self.kwargs(run_manifest=manifest(**change)))
        # The dataset digest of the decided set itself must be named.
        torus_ids = list(range(200000, 200500))
        no_torus = manifest(datasets={"train_pool": "c" * 64, "id": "d" * 64})
        with self.assertRaisesRegex(pp.DecisionProvenanceError, "datasets"):
            pp.decide_preregistered(**self.kwargs(test_set="composite_ood", sample_ids=torus_ids,
                                                  run_manifest=no_torus))
        # An unreadable preregistration file fails closed.
        original = getattr(pp, "_PREREGISTRATION_FILE", None)
        try:
            pp._PREREGISTRATION_FILE = _ROOT / "spec" / "does-not-exist.md"
            try:
                pp.decide_preregistered(**self.kwargs())
            except pp.DecisionProvenanceError as exc:
                self.assertIn("preregistration file cannot be read", str(exc))
            except OSError as exc:                                             # refusal type = test verdict
                self.fail(f"an unreadable preregistration file escaped as {type(exc).__name__}, "
                          "not as DecisionProvenanceError")
            else:
                self.fail("an unreadable preregistration file was accepted")
        finally:
            pp._PREREGISTRATION_FILE = original
        # Positive control: the registered manifest (pool ids, the set's digest, the file's digest,
        # CPU without CUDA, float32, neuraloperator 2.0.0) is accepted with the same verdict.
        self.assertEqual(pp.decide_preregistered(**self.kwargs()).verdict, "H0")
        self.assertIs(_manifest_fields()["hardware"]["amp"], False)
        self.assertEqual(pp.decide_preregistered(**self.kwargs(
            run_manifest=manifest(hardware={**hardware, "autocast": False}))).verdict, "H0")
        self.assertEqual(pp.decide_preregistered(**self.kwargs(
            run_manifest=manifest(split_ids={"train": list(range(1800)), "val": list(range(1800, 2000))}))).verdict,
            "H0")

    def test_the_latency_is_the_median_of_the_timed_calls(self):
        # Equalita R3 F8: every latency test used ten equal calls, so median -> mean survived.
        # Spec section 5a: "The latency is their median". One slow call moves the mean, not the median.
        honest = pp.decide_preregistered(**self.kwargs()).to_dict()
        for calls in (_calls([4.0] * 9 + [40.0]), _calls([1.0] * 4 + [4.0] * 6),
                      np.vstack([_calls([4.0] * 10)[:26], np.full((24, 10), 40.0)])):
            with self.subTest(mean=float(np.mean(calls))):
                d = pp.decide_preregistered(**self.kwargs(gino_latency_times_s=calls)).to_dict()
                self.assertEqual(d["gino_latency_s"], 4.0)
                self.assertNotEqual(float(np.mean(calls)), 4.0)               # the mutant would differ
                self.assertEqual(d["rules"], honest["rules"])

    def test_the_baseline_curve_values_are_bound_in_the_record(self):
        # Equalita R3 F9: removing baseline_times_s from the record survived every test. Spec
        # section 5a: the baseline curve values are bound in the record. A changed time far from
        # GINO's latency leaves both rules unchanged, so only the record can notice it.
        base = pp.decide_preregistered(**self.kwargs()).to_dict()
        self.assertEqual(base["provenance"].get("baseline_times_s"),
                         self.times + [_ECHO_TIME * t for t in self.times])            # k = 1, then k = 2
        self.assertEqual(base["provenance"].get("baseline_errors"),
                         self.curve + [_ECHO_ERROR * e for e in self.curve])
        moved = self.kwargs(times=[*self.times[:6], 65.0])
        self.assertEqual(pp.decide_preregistered(**moved).to_dict()["rules"], base["rules"])
        with self.assertRaisesRegex(pp.DecisionProvenanceError, "provenance"):
            pp.verify_preregistered_decision(base, **moved)


# ------------------------------------------------------------------
# Section 6: break-even
# ------------------------------------------------------------------


class TestBreakEven(unittest.TestCase):
    def test_closed_form(self):
        self.assertEqual(pp.break_even_queries(100.0, 50.0, 1.0, 2.0), 150)
        self.assertEqual(pp.break_even_queries(10.0, 0.0, 1.0, 4.0), 4)       # ceil(10 / 3)
        self.assertEqual(pp.break_even_queries(0.0, 0.0, 1.0, 2.0), 0)
        self.assertIsNone(pp.break_even_queries(10.0, 0.0, 2.0, 2.0))         # not faster
        self.assertIsNone(pp.break_even_queries(10.0, 0.0, 3.0, 2.0))

    def test_validation(self):
        for name, args in (("training_time_s", (-1.0, 0.0, 1.0, 2.0)),
                           ("data_generation_time_s", (1.0, float("nan"), 1.0, 2.0)),
                           ("gino_latency_s", (1.0, 1.0, 0.0, 2.0)),
                           ("baseline_latency_s", (1.0, 1.0, 1.0, float("inf"))),
                           ("training_time_s", (True, 1.0, 1.0, 2.0)), ("training_time_s", ("1", 1.0, 1.0, 2.0))):
            with self.subTest(args=args), self.assertRaisesRegex((TypeError, ValueError), "^" + name):
                pp.break_even_queries(*args)


# ------------------------------------------------------------------
# Section 7: run manifest
# ------------------------------------------------------------------


def _manifest_fields():
    return {
        "git_sha": "a" * 40,
        # The registered file's digest and one dataset digest per registered set: the
        # decision-grade entry checks both (Equalita R3 F2).
        "preregistration": {"version": "PREREGISTRATION_PHASE1_v1 DRAFT",
                            "sha256": pp.file_sha256(_ROOT / "spec" / "PREREGISTRATION_PHASE1_v1.md")},
        "datasets": {"train_pool": "c" * 64, "id": "d" * 64, "resolution_ood": "d" * 64,
                     "composite_ood": "9" * 64},
        "split_ids": {"train": [0, 1, 2], "val": [3]},
        "backend": {"python": "3.12.10", "torch": "2.6.0", "numpy": "2.5.3", "neuraloperator": "2.0.0"},
        "config_digest": "e" * 64,
        "seeds": [0, 1, 2, 3, 4],
        "hardware": {"machine": "test-box", "threads": 4, "dtype": "float32", "cuda": False, "amp": False},
        "reference_spec_ids": ["hex-heat-tri", "hex-heat-torus"],
        "metric_spec_sha256": "f" * 64,
        "result_digests": {},
    }


class TestRunManifest(unittest.TestCase):
    def test_digest_binds_the_canonical_body(self):
        manifest = pp.build_run_manifest(_manifest_fields())
        self.assertEqual((manifest["schema"], manifest["protocol"]),
                         ("hexantk_phase1_run_manifest_v1", pp.PROTOCOL_ID))
        body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        payload = json.dumps(body, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.assertEqual(manifest["manifest_sha256"], hashlib.sha256(payload).hexdigest())
        reordered = dict(reversed(list(_manifest_fields().items())))
        self.assertEqual(pp.build_run_manifest(reordered)["manifest_sha256"], manifest["manifest_sha256"])
        fields = _manifest_fields()
        fields["extra"] = {"note": "x", "amp": False, "value": np.float64(1.5), "count": np.int64(3)}
        with_extra = pp.build_run_manifest(fields)
        self.assertEqual(with_extra["extra"], {"note": "x", "amp": False, "value": 1.5, "count": 3})
        self.assertNotEqual(with_extra["manifest_sha256"], manifest["manifest_sha256"])
        json.dumps(with_extra, allow_nan=False)

    def test_result_digest_values_are_digests(self):
        # Codex #80 (426c97f): values bypassed _hex; any string was bound into the manifest.
        for bad in ({"result.json": "not-a-digest\n"}, {"r": "a" * 63}, {"r": "A" * 64}, {"r": "a" * 64 + "\n"}):
            fields = _manifest_fields()
            fields["result_digests"] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(pp.RunManifestError, "must be a lowercase hex digest"):
                pp.build_run_manifest(fields)
        for good in ({}, {"result.json": "a" * 64, "metrics.json": "0" * 64}):
            fields = _manifest_fields()
            fields["result_digests"] = good
            self.assertEqual(pp.build_run_manifest(fields)["result_digests"], good)

    def test_required_hardware_values_carry_substance(self):
        # Codex #80 (1aefb18): keys present but "" / null / wrong type passed before.
        base = _manifest_fields()["hardware"]
        for change in ({"machine": ""}, {"machine": "  "}, {"machine": None}, {"threads": None},
                       {"threads": 0}, {"threads": True}, {"threads": np.True_}, {"threads": 2.0}, {"dtype": ""},
                       {"cuda": None}, {"cuda": 0}, {"cuda": ""}, {"cuda": " "}):
            fields = _manifest_fields()
            fields["hardware"] = {**base, **change}
            with self.subTest(change=change), \
                    self.assertRaisesRegex(pp.RunManifestError, rf"^hardware\['{next(iter(change))}'\] must be"):
                pp.build_run_manifest(fields)
        for change in ({"threads": 1}, {"cuda": True}):               # controls at the bounds
            self.assertLessEqual(change.items(), pp.build_run_manifest(
                {**_manifest_fields(), "hardware": {**base, **change}})["hardware"].items())
        fields = _manifest_fields()
        fields["hardware"] = {**base, "threads": np.int64(8), "cuda": "12.4"}
        built = pp.build_run_manifest(fields)["hardware"]  # control: numpy int, version string
        self.assertEqual((built["threads"], built["cuda"]), (8, "12.4"))

    def test_every_required_key_is_required(self):
        for key in pp._REQUIRED_MANIFEST_KEYS:
            fields = _manifest_fields()
            del fields[key]
            with self.subTest(missing=key), \
                    self.assertRaisesRegex(pp.RunManifestError, rf"missing manifest keys: \['{key}'\]"):
                pp.build_run_manifest(fields)

    def test_fail_closed_on_malformed_fields(self):
        digest = "must be a lowercase hex digest of the expected length"
        prereg = _manifest_fields()["preregistration"]
        hardware = _manifest_fields()["hardware"]
        cases = [
            ("git_sha", "A" * 40, "git_sha " + digest), ("git_sha", "a" * 39, "git_sha " + digest),
            ("config_digest", "e" * 63, "config_digest " + digest),
            ("metric_spec_sha256", 12, "metric_spec_sha256 " + digest),
            ("datasets", {}, "datasets must not be empty"), ("datasets", ["x"], "datasets must be a mapping, got list"),
            ("datasets", {"x": "c" * 63}, r"datasets\['x'\] " + digest),
            ("datasets", {" ": "c" * 64}, "datasets key must be a non-empty string"),
            ("preregistration", {"version": "v1"}, "exactly 'version' and 'sha256'"),
            ("preregistration", ["version", "sha256"], "exactly 'version' and 'sha256'"),
            ("preregistration", {**prereg, "more": 1}, "exactly 'version' and 'sha256'"),
            ("preregistration", {**prereg, "version": ""}, r"preregistration\['version'\] must be a non-empty string"),
            ("preregistration", {**prereg, "sha256": "b" * 63}, r"preregistration\['sha256'\] " + digest),
            ("split_ids", {"train": [0, 1], "val": [1]}, "must be disjoint"),
            ("split_ids", {"train": [0, 0], "val": [1]}, r"split_ids\['train'\] must not repeat a value"),
            ("split_ids", {"train": [0], "val": [1, 1]}, r"split_ids\['val'\] must not repeat a value"),
            ("split_ids", {"train": [0], "val": []}, r"split_ids\['val'\] must be a non-empty list"),
            ("split_ids", {"train": "01", "val": [1]}, r"split_ids\['train'\] must be a non-empty list"),
            ("split_ids", {"train": {0, 2}, "val": [1]}, r"split_ids\['train'\] must be a non-empty list"),
            ("split_ids", {"train": [0], "val": [True]}, "must contain non-negative ints, got True"),
            ("split_ids", {"train": [0], "val": [1], "test": [2]}, "exactly 'train' and 'val'"),
            ("split_ids", ["train", "val"], "exactly 'train' and 'val'"),
            ("backend", {"torch": ""}, r"backend\['torch'\] must be a non-empty string"),
            ("backend", {}, "backend must not be empty"),
            ("seeds", [0, 0], "seeds must not repeat a value"), ("seeds", [-1], "non-negative ints, got -1"),
            ("seeds", [], "seeds must be a non-empty list"), ("seeds", [0.5], r"non-negative ints, got 0\.5"),
            ("hardware", {"machine": "m", "threads": 1, "dtype": "float32"}, "hardware must contain"),
            ("hardware", ["machine", "threads", "dtype", "cuda"], "hardware must contain"),
            ("hardware", {**hardware, "threads": float("nan")}, r"hardware\['threads'\] must be an int >= 1"),
            ("hardware", {**hardware, "memory": float("nan")}, r"hardware\['memory'\] must be finite"),
            ("reference_spec_ids", [], "reference_spec_ids must be a non-empty list"),
            ("reference_spec_ids", "hex-heat-tri", "reference_spec_ids must be a non-empty list"),
            ("reference_spec_ids", {"hex-heat-tri"}, "reference_spec_ids must be a non-empty list"),
            ("reference_spec_ids", [""], "reference_spec_ids item must be a non-empty string"),
            ("result_digests", {"a": 1}, r"result_digests\['a'\] must be a non-empty string"),
            ("result_digests", [], "result_digests must be a mapping, got list"),
            ("extra", [1, 2], "extra must be a mapping"),
            ("extra", {"x": object()}, r"extra\['x'\] holds a non-JSON value of type object"),
            ("extra", {"x": [1.0, float("inf")]}, r"extra\['x'\]\[1\] must be finite"),
            ("extra", {"x": {1: 2}}, r"extra\['x'\] key must be a non-empty string"),
            ("unknown", 1, r"unknown manifest keys: \['unknown'\]"),
        ]
        for key, value, message in cases:
            fields = {**_manifest_fields(), key: value}
            with self.subTest(key=key, value=value), self.assertRaisesRegex(pp.RunManifestError, message):
                pp.build_run_manifest(fields)
        with self.assertRaisesRegex(pp.RunManifestError, "fields must be a mapping"):
            pp.build_run_manifest([("git_sha", "a" * 40)])

    def test_the_manifest_holds_what_was_given(self):
        given = _manifest_fields()
        extra = {"none": None, "flag": True, "list": [1, "a", (2.5, False)], "map": {"k": np.int64(2)}}
        manifest = pp.build_run_manifest({**given, "extra": extra, "worktree_dirty": True})
        body = {k: v for k, v in manifest.items() if k not in ("schema", "protocol", "manifest_sha256")}
        self.assertEqual(body, {**given, "worktree_dirty": True, "extra": {
            "none": None, "flag": True, "list": [1, "a", [2.5, False]], "map": {"k": 2}}})
        self.assertIs(type(body["extra"]["map"]["k"]), int)
        body["split_ids"]["train"].append(9)                       # a copy: the caller's list stays as it is
        self.assertEqual(given["split_ids"]["train"], [0, 1, 2])

    def test_file_sha256_is_lf_normalised(self):
        with tempfile.TemporaryDirectory() as tmp:
            lf, crlf = pathlib.Path(tmp, "lf.md"), pathlib.Path(tmp, "crlf.md")
            lf.write_bytes(b"# a\nb\n")
            crlf.write_bytes(b"# a\r\nb\r\n")
            self.assertEqual(pp.file_sha256(lf), hashlib.sha256(b"# a\nb\n").hexdigest())
            self.assertEqual(pp.file_sha256(crlf), pp.file_sha256(lf))
        prereg = pp.file_sha256(_ROOT / "spec" / "PREREGISTRATION_PHASE1_v1.md")
        self.assertRegex(prereg, r"^[0-9a-f]{64}$")

    def test_source_revision(self):
        source = pp.source_revision()
        self.assertRegex(source["git_sha"], r"^[0-9a-f]{40}$")
        self.assertIsInstance(source["worktree_dirty"], bool)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(pp.RunManifestError, "git did not answer in"):
                pp.source_revision(pathlib.Path(tmp))
            with self.assertRaisesRegex(pp.RunManifestError, "git did not answer in"):
                pp.source_revision(pathlib.Path(tmp, "missing"))

    def test_source_revision_sees_a_dirty_tree_and_a_wrong_answer(self):
        import subprocess
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            def git(*args):
                return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c",
                                       "commit.gpgsign=false", *args], cwd=tmp, check=True, capture_output=True,
                                      text=True, stdin=subprocess.DEVNULL).stdout.strip()
            git("init", "-q")
            # No commit yet: git fails and prints the word HEAD. The failure is the answer, not the word, and
            # only the first of the two calls fails here ("status" answers in a repository without a commit).
            with self.assertRaisesRegex(pp.RunManifestError, "git did not answer in .* returned non-zero"):
                pp.source_revision(pathlib.Path(tmp))
            git("commit", "-q", "--allow-empty", "-m", "one")
            head = git("rev-parse", "HEAD")
            self.assertEqual(pp.source_revision(pathlib.Path(tmp)), {"git_sha": head, "worktree_dirty": False})
            pathlib.Path(tmp, "new.txt").write_text("x", encoding="utf-8")
            self.assertEqual(pp.source_revision(pathlib.Path(tmp)), {"git_sha": head, "worktree_dirty": True})
            # HEAD is readable, the index is not: the state is unknown, not clean.
            pathlib.Path(tmp, ".git", "index").write_bytes(b"no index")
            self.assertEqual(git("rev-parse", "HEAD"), head)
            with self.assertRaisesRegex(pp.RunManifestError, "git did not answer in"):
                pp.source_revision(pathlib.Path(tmp))
        answer = subprocess.CompletedProcess([], 0, stdout="HEAD\n", stderr="")
        with mock.patch.object(pp.subprocess, "run", return_value=answer):
            with self.assertRaisesRegex(pp.RunManifestError, "git HEAD is not a 40-hex sha: 'HEAD'"):
                pp.source_revision()


# ------------------------------------------------------------------
# Section 2: cost-accuracy curve of the mechanistic baseline
# ------------------------------------------------------------------


class TestCostAccuracyCurve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = HeatOperatorTaskConfig()
        cls.lattice = triangle_hex_lattice(12)
        data = generate_dataset(cls.config, n=12, sample_ids=[0, 1, 2], dataset_seed=1)
        cls.u0 = data["u0"]
        cls.truth = data["uT"]
        cls.semidiscrete = cls.u0 @ _semigroup_matrix(cls.lattice, cls.config.t_final).T
        cls.protocol = pp.TimingProtocol(warmup=1, repeats=3, bootstrap_resamples=200)

    def test_second_order_in_dt_against_the_semidiscrete_solution(self):
        points = pp.baseline_cost_accuracy_curve(self.config, self.u0, self.semidiscrete, self.lattice,
                                                 steps_grid=(2, 4, 8), protocol=self.protocol,
                                                 clock=_fake_clock())
        errors = [p.mean_rel_l2 for p in points]
        for coarse, fine in zip(errors, errors[1:]):
            self.assertGreater(coarse / fine, 3.5)
            self.assertLess(coarse / fine, 4.5)
        iterations = [p.cg_iterations_mean for p in points]
        self.assertEqual(iterations, sorted(iterations))
        self.assertLess(iterations[0], iterations[-1])
        for p, steps in zip(points, (2, 4, 8)):
            self.assertEqual((p.n, p.steps, p.sample_count, p.timed_samples), (12, steps, 3, 3))
            self.assertAlmostEqual(p.dt, self.config.t_final / steps)
            self.assertEqual((p.median_wall_time_s, p.wall_time_ci_s), (0.5, (0.5, 0.5)))
            self.assertGreater(p.mean_rel_h1, 0.0)
            self.assertGreater(p.mean_rel_max, 0.0)
            self.assertGreater(p.median_rel_l2, 0.0)
            json.dumps(p.to_dict(), allow_nan=False)

    def test_timed_samples_bounds_the_clock_calls(self):
        readings = []

        def clock():
            # Cubic readings: the k-th timed call lasts (2k)^3 - (2k-1)^3, so the
            # per-point durations are skewed and the median differs from the mean.
            readings.append(len(readings))
            return float(len(readings)) ** 3

        points = pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth, self.lattice,
                                                 steps_grid=(1, 2), protocol=self.protocol,
                                                 timed_samples=1, clock=clock)
        self.assertEqual(len(readings), 2 * 1 * self.protocol.repeats * 2)   # steps x samples x repeats x 2
        self.assertEqual([p.timed_samples for p in points], [1, 1])
        # steps=1: durations 7, 37, 91 (median 37, mean 45); steps=2: 169, 271, 397 (median 271, mean 279)
        self.assertEqual([p.median_wall_time_s for p in points], [37.0, 271.0])
        self.assertEqual([p.wall_time_ci_s for p in points], [(37.0, 37.0), (271.0, 271.0)])

    def test_the_mean_wall_time_is_the_mean_of_the_raw_durations(self):
        # ADR-003 E1d decision A (2026-12-05), follow-up: mean times beside the medians. Same cubic clock
        # as above, durations computed by hand: steps=1 -> 8-1, 64-27, 216-125 = 7, 37, 91, mean 135/3 = 45;
        # steps=2 -> 512-343, 1000-729, 1728-1331 = 169, 271, 397, mean 837/3 = 279. Skewed, so the mean
        # differs from the median (37, 271): a mean computed as the median fails here.
        readings = []

        def clock():
            readings.append(len(readings))
            return float(len(readings)) ** 3

        points = pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth, self.lattice,
                                                 steps_grid=(1, 2), protocol=self.protocol,
                                                 timed_samples=1, clock=clock)
        self.assertEqual([p.mean_wall_time_s for p in points], [45.0, 279.0])
        self.assertEqual([p.median_wall_time_s for p in points], [37.0, 271.0])
        for p in points:
            self.assertEqual(p.to_dict()["mean_wall_time_s"], p.mean_wall_time_s)

    def test_the_mean_wall_time_spans_every_timed_sample(self):
        # Two timed samples x three repeats = six durations per point; the mean runs over all six, as the
        # median does. Cubic clock from 0 (reading j is j^3): the six durations are 1-0, 27-8, 125-64,
        # 343-216, 729-512, 1331-1000 = 1, 19, 61, 127, 217, 331; mean 756/6 = 126, median (61+127)/2 = 94,
        # mean of sample 0 alone (1+19+61)/3 = 27.
        readings = []

        def clock():
            j = len(readings)
            readings.append(j)
            return float(j) ** 3

        points = pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth, self.lattice,
                                                 steps_grid=(1,), protocol=self.protocol, timed_samples=2,
                                                 clock=clock)
        self.assertEqual(len(readings), 2 * self.protocol.repeats * 2)
        self.assertEqual(points[0].mean_wall_time_s, 126.0)
        self.assertEqual(points[0].median_wall_time_s, 94.0)

    def test_the_mean_wall_time_is_not_in_the_decision_record(self):
        # The decision neither reads nor records it: the record keeps its format byte for byte.
        times, errors = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0), (0.5, 0.3, 0.2, 0.12, 0.08, 0.05, 0.04)
        curve = _curve_points(times, errors)
        other = tuple(dataclasses.replace(p, mean_wall_time_s=p.median_wall_time_s * 3.0) for p in curve)
        copies = [pp._point_copy(p) for p in curve]
        self.assertEqual(copies, [pp._point_copy(p) for p in other])
        self.assertTrue(all("mean_wall_time_s" not in c for c in copies))
        self.assertEqual(pp._POINT_NOT_IN_RECORD, ("mean_wall_time_s",))

    def test_continuous_truth_floors_and_the_frontier_keeps_the_best_point(self):
        points = pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth, self.lattice,
                                                 steps_grid=(1, 2, 4, 8), protocol=self.protocol,
                                                 clock=_fake_clock())
        errors = np.array([p.mean_rel_l2 for p in points])
        # Spatial error of N = 12 dominates: the curve is not monotone in steps.
        self.assertFalse(np.all(np.diff(errors) <= 0))
        times = np.array([p.median_wall_time_s for p in points])      # all 0.5 under the fake clock
        np.testing.assert_array_equal(pp.pareto_frontier(times, errors), [int(np.argmin(errors))])
        # With distinct times the dominated points fall away and the frontier is short.
        frontier = pp.pareto_frontier(np.array([1.0, 2.0, 3.0, 4.0]), errors)
        self.assertLess(len(frontier), len(points))
        self.assertEqual(frontier[0], 0)

    def test_validation(self):
        kwargs = dict(steps_grid=(1,), protocol=self.protocol, clock=_fake_clock())
        # A torus with the node count of the triangle: only the domain tells them apart.
        torus = torus_hex_lattice(8)
        for lattice in (torus, None, dataclasses.astuple(self.lattice)):
            nodes = np.ones((3, torus.num_nodes))
            with self.subTest(lattice=type(lattice)), \
                    self.assertRaisesRegex(ValueError, "lattice must be a triangle_dirichlet HexLattice"):
                pp.baseline_cost_accuracy_curve(self.config, nodes, nodes, lattice, **kwargs)
        with self.assertRaisesRegex(TypeError, "config must be a HeatOperatorTaskConfig"):
            pp.baseline_cost_accuracy_curve({"domain": "triangle_dirichlet"}, self.u0, self.truth,
                                            self.lattice, **kwargs)
        with self.assertRaisesRegex(ValueError, "u0 and truth must have the same shape"):
            pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth[:2], self.lattice, **kwargs)
        with self.assertRaisesRegex(ValueError, "steps_grid must not repeat a value"):
            pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth, self.lattice,
                                            **{**kwargs, "steps_grid": (1, 1)})
        with self.assertRaisesRegex(ValueError, ">= 1"):
            pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth, self.lattice,
                                            **{**kwargs, "steps_grid": (0,)})
        with self.assertRaisesRegex(TypeError, "steps_grid must be a non-empty"):
            pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth, self.lattice,
                                            **{**kwargs, "steps_grid": 4})
        for grid in ((), "12", b"12", {1, 2}, None):
            with self.subTest(steps_grid=grid), self.assertRaisesRegex(TypeError, "steps_grid must be a non-empty"):
                pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth, self.lattice,
                                                **{**kwargs, "steps_grid": grid})
        with self.assertRaisesRegex(ValueError, "timed_samples=4 exceeds the 3 samples"):
            pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth, self.lattice,
                                            timed_samples=4, **kwargs)
        with self.assertRaisesRegex(ValueError, "^rtol must be"):
            pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth, self.lattice,
                                            rtol=0.0, **kwargs)
        for bad_value in (np.nan, np.inf):
            bad = self.u0.copy()
            bad[0, 0] = bad_value
            with self.subTest(bad_value=bad_value):
                with self.assertRaisesRegex(ValueError, "^u0 must be finite$"):
                    pp.baseline_cost_accuracy_curve(self.config, bad, self.truth, self.lattice, **kwargs)
                with self.assertRaisesRegex(ValueError, "^truth must be finite$"):    # not the metric's message
                    pp.baseline_cost_accuracy_curve(self.config, self.u0, bad, self.lattice, **kwargs)
        for bad in (self.u0.astype(complex), self.u0 > 0, self.u0.astype(str), self.u0.astype(object)):
            with self.subTest(dtype=bad.dtype), self.assertRaisesRegex(TypeError, "u0 must be a real numeric array"):
                pp.baseline_cost_accuracy_curve(self.config, bad, self.truth, self.lattice, **kwargs)
        for bad in (self.u0[:, :-1], self.u0[:0], self.u0[None], self.u0[0, :-1]):
            with self.subTest(shape=bad.shape), self.assertRaisesRegex(ValueError, r"u0 must have shape \[S, "):
                pp.baseline_cost_accuracy_curve(self.config, bad, self.truth, self.lattice, **kwargs)
        single = pp.baseline_cost_accuracy_curve(self.config, self.u0[0], self.truth[0], self.lattice, **kwargs)
        self.assertEqual(single[0].sample_count, 1)                # one field without the sample axis is one sample
        with self.assertRaises(TypeError):
            pp.baseline_cost_accuracy_curve(self.config, self.u0, self.truth, self.lattice,
                                            **{**kwargs, "protocol": None})


class TestRefinedBaselineCurve(unittest.TestCase):
    """Section 2a (D-T1-2): the solve runs on k N, the error is taken on the N nodes after injection."""

    @classmethod
    def setUpClass(cls):
        cls.config = HeatOperatorTaskConfig()
        cls.n = 8
        cls.lattice = triangle_hex_lattice(cls.n)
        cls.data = generate_dataset(cls.config, n=cls.n, sample_ids=[0, 1, 2], dataset_seed=1)
        cls.protocol = pp.TimingProtocol(warmup=1, repeats=3, bootstrap_resamples=200)
        cls.points = pp.baseline_cost_accuracy_curve(
            cls.config, cls.data["u0"], cls.data["uT"], cls.lattice, steps_grid=(16, 64),
            protocol=cls.protocol, clock=_fake_clock(), refinements=(1, 2, 4), prolongation="exact",
            coefficients=cls.data["coefficients"])

    def test_points_are_refinement_major_and_carry_n_solve(self):
        self.assertEqual([(p.n, p.n_solve, p.steps) for p in self.points],
                         [(8, 8, 16), (8, 8, 64), (8, 16, 16), (8, 16, 64), (8, 32, 16), (8, 32, 64)])
        self.assertEqual([p.prolongation for p in self.points], ["none", "none", "exact", "exact", "exact", "exact"])
        for p in self.points:
            self.assertEqual((p.sample_count, p.timed_samples, p.domain, p.scheme), (3, 3, "triangle_dirichlet", "cn"))
            self.assertEqual(p.to_dict()["n_solve"], p.n_solve)
            json.dumps(p.to_dict(), allow_nan=False)

    def test_spatial_refinement_lowers_the_floor_at_second_order(self):
        # At steps = 64 the spatial error dominates (dt = 1.6e-4): halving h divides it by about 4.
        floor = {p.n_solve: p.mean_rel_l2 for p in self.points if p.steps == 64}
        self.assertGreater(floor[8] / floor[16], 3.0)
        self.assertLess(floor[8] / floor[16], 5.0)
        self.assertGreater(floor[16] / floor[32], 3.0)
        self.assertLess(floor[16] / floor[32], 5.0)
        # The finer solve costs more CG iterations per sample.
        iterations = [p.cg_iterations_mean for p in self.points if p.steps == 64]
        self.assertEqual(iterations, sorted(iterations))

    def test_k1_is_the_unrefined_curve_bitwise(self):
        plain = pp.baseline_cost_accuracy_curve(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                                steps_grid=(16, 64), protocol=self.protocol, clock=_fake_clock())
        self.assertEqual([p.to_dict() for p in plain], [p.to_dict() for p in self.points[:2]])
        self.assertEqual([(p.n_solve, p.prolongation, p.scheme) for p in plain], [(8, "none", "cn")] * 2)
        # The k = 1 block does not depend on the prolongation mode either (it uses u0 as given).
        linear = pp.baseline_cost_accuracy_curve(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                                 steps_grid=(16, 64), protocol=self.protocol, clock=_fake_clock(),
                                                 refinements=(1, 2), prolongation="linear")
        self.assertEqual([p.to_dict() for p in linear[:2]], [p.to_dict() for p in plain])

    def test_the_refined_prediction_is_the_injected_fine_solution(self):
        # Oracle by construction: the fine solve of the exact fine initial condition, injected.
        from heat_operator_task_hex_v3 import evaluate_predictions, evaluate_sample, mechanistic_baseline
        fine = triangle_hex_lattice(16)
        index = nested_node_index(self.lattice, fine)
        preds = []
        for a in self.data["coefficients"]:
            out, _ = mechanistic_baseline(self.config, evaluate_sample(self.config, a, fine)[0], fine, steps=64)
            preds.append(out[index])
        expected = float(np.mean(evaluate_predictions(np.stack(preds), self.data["uT"], self.lattice)["rel_l2"]))
        point = next(p for p in self.points if (p.n_solve, p.steps) == (16, 64))
        self.assertEqual(point.mean_rel_l2, expected)

    def test_torus_refinement(self):
        config = HeatOperatorTaskConfig(domain="torus_periodic")
        data = generate_dataset(config, n=8, sample_ids=[0, 1], dataset_seed=1)
        points = pp.baseline_cost_accuracy_curve(config, data["u0"], data["uT"], torus_hex_lattice(8),
                                                 steps_grid=(64,), protocol=self.protocol, clock=_fake_clock(),
                                                 refinements=(1, 2), prolongation="exact",
                                                 coefficients=data["coefficients"])
        self.assertEqual([p.n_solve for p in points], [8, 16])
        self.assertGreater(points[0].mean_rel_l2 / points[1].mean_rel_l2, 3.0)

    def test_the_clock_reads_only_the_timed_calls(self):
        from unittest import mock

        readings = []
        prolongations = [0]         # prolongation calls before the first reading, after the first, ...
        original = pp.prolongate_linear

        def clock():
            readings.append(None)
            prolongations.append(0)
            return float(len(readings))

        def prolongate(*args):
            prolongations[-1] += 1
            return original(*args)

        for mode in ("exact", "linear"):
            readings.clear()
            prolongations[:] = [0]
            with mock.patch.object(pp, "prolongate_linear", prolongate):
                pp.baseline_cost_accuracy_curve(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                                steps_grid=(1,), protocol=self.protocol, timed_samples=2, clock=clock,
                                                refinements=(1, 2), prolongation=mode,
                                                coefficients=self.data["coefficients"])
            # refinements x steps x timed samples x repeats x 2 readings; the exact fine inputs are built
            # untimed, the linear prolongation runs inside the timed call (no extra readings either way).
            calls = 2 * self.protocol.repeats       # timed calls per refinement block
            with self.subTest(mode=mode):
                self.assertEqual(len(readings), 2 * 1 * calls * 2)
            # Between a start and its stop reading (preregistration :135 "inside the timed call"): the k = 1
            # block prolongates nothing, every k = 2 call prolongates once, the oracle field never. Counting
            # readings alone missed a prolongation moved in front of the clock (mutant M11, 2026-12-02).
            with self.subTest(mode=mode, inside="timed call"):
                self.assertEqual(prolongations[1::2], [0] * calls + [1 if mode == "linear" else 0] * calls)

    def test_coefficients_must_reproduce_u0(self):
        kwargs = dict(steps_grid=(1,), protocol=self.protocol, clock=_fake_clock(), refinements=(1, 2),
                      prolongation="exact")
        swapped = self.data["coefficients"][[1, 0, 2]]           # negative control: another sample's modes
        with self.assertRaisesRegex(ValueError, "does not reproduce u0"):
            pp.baseline_cost_accuracy_curve(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                            coefficients=swapped, **kwargs)
        nudged = self.data["coefficients"].copy()
        nudged[2, 0] *= 1.0 + 1e-9                               # a near-identical but different input
        with self.assertRaisesRegex(ValueError, "row 2 does not reproduce u0"):
            pp.baseline_cost_accuracy_curve(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                            coefficients=nudged, **kwargs)

    def test_non_finite_refined_input_is_refused_by_the_identity_check(self):
        # Issue #130: finite coefficients of alternating sign 1e308 overflow the mode sum to inf - inf = NaN.
        # "deviation > band" was False for that NaN, so the identity check passed the field and only the
        # solver's "u0 must be finite" stopped it, naming an input that is finite. The negated form names the row.
        kwargs = dict(steps_grid=(1,), protocol=self.protocol, clock=_fake_clock(), refinements=(1, 2),
                      prolongation="exact")
        overflowing = self.data["coefficients"].copy()
        overflowing[1] = np.where(np.arange(overflowing.shape[1]) % 2 == 0, 1e308, -1e308)
        with np.errstate(over="ignore", invalid="ignore"), \
                self.assertRaisesRegex(ValueError, "row 1 does not reproduce u0"):
            pp.baseline_cost_accuracy_curve(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                            coefficients=overflowing, **kwargs)
        u0 = np.ones(4)
        inject = np.arange(4)
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(fine_value=bad), self.assertRaisesRegex(ValueError, "row 0 does not reproduce u0"):
                pp._check_exact_input(np.array([bad, 1.0, 1.0, 1.0]), u0, inject, row=0)
        pp._check_exact_input(u0.copy(), u0, inject, row=0)       # positive control: the identical field passes
        # The band is 64 ulps of the largest entry, inclusive, at every scale of the input.
        for size in (2.0 ** -20, 1.0, 2.0 ** 20):
            band = 64.0 * 2.0 ** -52 * size
            fields = np.full(4, size)
            for factor, passes in ((1.0, True), (1.5, False)):
                shifted = fields.copy()
                shifted[2] -= factor * band
                with self.subTest(size=size, factor=factor):
                    if passes:
                        pp._check_exact_input(shifted, fields, inject, row=0)
                    else:
                        with self.assertRaisesRegex(ValueError, "row 0 does not reproduce u0"):
                            pp._check_exact_input(shifted, fields, inject, row=0)

    def test_validation(self):
        base = (self.config, self.data["u0"], self.data["uT"], self.lattice)
        kwargs = dict(steps_grid=(1,), protocol=self.protocol, clock=_fake_clock())
        coeffs = self.data["coefficients"]
        for refinements, error in (((3,), ValueError), ((1, 1), ValueError), ((0,), ValueError), ((), TypeError),
                                   ("12", TypeError), (2, TypeError), ((True,), TypeError), ((1.0,), TypeError)):
            with self.subTest(refinements=refinements), self.assertRaises(error):
                pp.baseline_cost_accuracy_curve(*base, refinements=refinements, coefficients=coeffs, **kwargs)
        exact = dict(kwargs, prolongation="exact")
        with self.assertRaisesRegex(ValueError, "needs the mode coefficients"):
            pp.baseline_cost_accuracy_curve(*base, refinements=(1, 2), **exact)
        with self.assertRaisesRegex(ValueError, "one row per input"):
            pp.baseline_cost_accuracy_curve(*base, refinements=(2,), coefficients=coeffs[:2], **exact)
        with self.assertRaises(TypeError):
            pp.baseline_cost_accuracy_curve(*base, refinements=(2,), coefficients=coeffs.astype(complex), **exact)
        with self.assertRaises(ValueError):                       # wrong K: evaluate_sample refuses
            pp.baseline_cost_accuracy_curve(*base, refinements=(2,), coefficients=coeffs[:, :5], **exact)
        for bad in ("spectral", "", None, 1):
            with self.subTest(prolongation=bad), self.assertRaises(ValueError):
                pp.baseline_cost_accuracy_curve(*base, refinements=(1, 2), prolongation=bad, **kwargs)
        with self.assertRaises(TypeError):
            pp.baseline_cost_accuracy_curve(*base, refinements=(1, 2), richardson=1, **kwargs)
        # Without a k > 1 the coefficients are not needed and not read; "linear" never reads them.
        self.assertEqual(len(pp.baseline_cost_accuracy_curve(*base, refinements=(1,), coefficients="ignored",
                                                             **exact)), 1)
        self.assertEqual(len(pp.baseline_cost_accuracy_curve(*base, refinements=(1, 2), coefficients="ignored",
                                                             **kwargs)), 2)

    def test_an_invalid_refinement_fails_before_anything_is_solved_or_timed(self):
        # Fail fast: (1, 3) must not solve and time the k = 1 block before nested_node_index refuses k = 3.
        readings = []

        def clock():
            readings.append(None)
            return float(len(readings))

        with self.assertRaisesRegex(ValueError, "refinement 3 is not a power of two"):
            pp.baseline_cost_accuracy_curve(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                            steps_grid=(1,), protocol=self.protocol, clock=clock,
                                            refinements=(1, 3), coefficients=self.data["coefficients"])
        self.assertEqual(readings, [])

    def test_proposed_refinements_are_powers_of_two_and_k4_is_not_registered(self):
        self.assertEqual(pp.PROPOSED_REFINEMENTS, (1, 2, 4))
        self.assertEqual(pp._REGISTERED_REFINEMENTS, (1, 2))                 # ADR-003 E1 = A
        self.assertEqual((pp._REGISTERED_PROLONGATION, pp._REGISTERED_SCHEME), ("linear", "cn"))


class TestFairRefinementAndRichardson(unittest.TestCase):
    """Section 2a: the timed linear prolongation (what a practitioner has) against the exact oracle field,
    and Richardson extrapolation in h. Measured 2026-11-05 on N = 16: the fair refinement gains little
    (its O(h^2) interpolation error replaces the O(h^2) discretisation error), the oracle gains 4x per
    level and Richardson far more. The tests pin that mechanism, not the numbers."""

    @classmethod
    def setUpClass(cls):
        cls.protocol = pp.TimingProtocol(warmup=1, repeats=3, bootstrap_resamples=200)
        cls.config = HeatOperatorTaskConfig()
        cls.lattice = triangle_hex_lattice(16)
        cls.data = generate_dataset(cls.config, n=16, sample_ids=[0, 1, 2], dataset_seed=1)
        common = dict(steps_grid=(64,), protocol=cls.protocol, refinements=(1, 2, 4), richardson=True)
        cls.linear = pp.baseline_cost_accuracy_curve(cls.config, cls.data["u0"], cls.data["uT"], cls.lattice,
                                                     clock=_fake_clock(), prolongation="linear", **common)
        cls.exact = pp.baseline_cost_accuracy_curve(cls.config, cls.data["u0"], cls.data["uT"], cls.lattice,
                                                    clock=_fake_clock(), prolongation="exact",
                                                    coefficients=cls.data["coefficients"], **common)

    @staticmethod
    def _by(points, scheme, n_solve):
        return next(p for p in points if (p.scheme, p.n_solve) == (scheme, n_solve))

    def test_layout(self):
        for points, mode in ((self.linear, "linear"), (self.exact, "exact")):
            with self.subTest(mode=mode):
                self.assertEqual([(p.scheme, p.n_solve, p.prolongation) for p in points],
                                 [("cn", 16, "none"), ("cn", 32, mode), ("cn", 64, mode),
                                  ("cn_richardson_h", 32, mode), ("cn_richardson_h", 64, mode)])
                for p in points:
                    json.dumps(p.to_dict(), allow_nan=False)

    def test_the_oracle_field_is_never_worse_than_the_fair_prolongation(self):
        for scheme, n_solve in (("cn", 32), ("cn", 64), ("cn_richardson_h", 32), ("cn_richardson_h", 64)):
            with self.subTest(scheme=scheme, n_solve=n_solve):
                self.assertLess(self._by(self.exact, scheme, n_solve).mean_rel_l2,
                                self._by(self.linear, scheme, n_solve).mean_rel_l2)
        self.assertEqual(self._by(self.exact, "cn", 16).to_dict(), self._by(self.linear, "cn", 16).to_dict())

    def test_the_fair_refinement_does_not_converge_at_second_order(self):
        # Linear prolongation: the interpolation error of the initial condition is O(h_N^2) whatever
        # the solve lattice, so the error cannot fall by 4 per level; the oracle field's can.
        fair = [self._by(self.linear, "cn", n).mean_rel_l2 for n in (16, 32, 64)]
        oracle = [self._by(self.exact, "cn", n).mean_rel_l2 for n in (16, 32, 64)]
        self.assertLess(fair[1], fair[0])                      # one level still helps
        self.assertLess(fair[1] / fair[2], 2.0)                # the second does not (ratio 0.6 measured)
        self.assertGreater(oracle[0] / oracle[1], 3.0)
        self.assertGreater(oracle[1] / oracle[2], 3.0)

    def test_richardson_cancels_the_discretisation_error_of_the_oracle_only(self):
        # Oracle: the (32, 64) extrapolation beats plain CN on 64 by far; (16, 32) beats CN on 32.
        self.assertLess(self._by(self.exact, "cn_richardson_h", 64).mean_rel_l2,
                        0.1 * self._by(self.exact, "cn", 64).mean_rel_l2)
        self.assertLess(self._by(self.exact, "cn_richardson_h", 32).mean_rel_l2,
                        self._by(self.exact, "cn", 32).mean_rel_l2)
        # Fair: what remains is the interpolation error of the initial condition, no gain.
        self.assertGreater(self._by(self.linear, "cn_richardson_h", 64).mean_rel_l2,
                           self._by(self.linear, "cn", 32).mean_rel_l2)

    def test_richardson_point_is_the_combination_of_its_two_solves(self):
        from heat_operator_task_hex_v3 import evaluate_predictions, evaluate_sample, mechanistic_baseline
        mid, fine = triangle_hex_lattice(32), triangle_hex_lattice(64)
        inject_mid, inject_fine = nested_node_index(self.lattice, mid), nested_node_index(self.lattice, fine)
        combined = []
        for a in self.data["coefficients"]:
            u_mid, info_mid = mechanistic_baseline(self.config, evaluate_sample(self.config, a, mid)[0], mid, steps=64)
            u_fine, info_fine = mechanistic_baseline(self.config, evaluate_sample(self.config, a, fine)[0], fine,
                                                     steps=64)
            combined.append((4.0 * u_fine[inject_fine] - u_mid[inject_mid]) / 3.0)
        expected = float(np.mean(evaluate_predictions(np.stack(combined), self.data["uT"], self.lattice)["rel_l2"]))
        point = self._by(self.exact, "cn_richardson_h", 64)
        self.assertEqual(point.mean_rel_l2, expected)
        # Its CG count is the sum of the two plain solves' counts (the same solves).
        plain = self._by(self.exact, "cn", 32).cg_iterations_mean + self._by(self.exact, "cn", 64).cg_iterations_mean
        self.assertAlmostEqual(point.cg_iterations_mean, plain, delta=1e-9 * plain)   # mean of sums vs sum of means

    def test_linear_richardson_uses_the_same_interpolant_on_both_levels(self):
        # Linear of linear is linear: the fine start is the coarse start interpolated, so the pair solves the
        # same continuous initial condition; the point equals a manual pipeline built that way.
        from heat_operator_task_hex_v3 import evaluate_predictions, mechanistic_baseline
        from hex_fv_solver_hex_v3 import prolongate_linear
        mid, fine = triangle_hex_lattice(32), triangle_hex_lattice(64)
        inject_mid, inject_fine = nested_node_index(self.lattice, mid), nested_node_index(self.lattice, fine)
        combined = []
        for u0 in self.data["u0"]:
            start_mid = prolongate_linear(u0, self.lattice, mid)
            u_mid, _ = mechanistic_baseline(self.config, start_mid, mid, steps=64)
            u_fine, _ = mechanistic_baseline(self.config, prolongate_linear(u0, self.lattice, fine), fine, steps=64)
            combined.append((4.0 * u_fine[inject_fine] - u_mid[inject_mid]) / 3.0)
        expected = float(np.mean(evaluate_predictions(np.stack(combined), self.data["uT"], self.lattice)["rel_l2"]))
        self.assertEqual(self._by(self.linear, "cn_richardson_h", 64).mean_rel_l2, expected)

    def test_richardson_needs_both_levels_and_the_clock_counts_one_call(self):
        readings = []

        def clock():
            readings.append(None)
            return float(len(readings))

        points = pp.baseline_cost_accuracy_curve(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                                 steps_grid=(1,), protocol=self.protocol, timed_samples=1,
                                                 clock=clock, refinements=(1, 4), richardson=True)
        self.assertEqual([(p.scheme, p.n_solve) for p in points], [("cn", 16), ("cn", 64)])   # no (k, 2k) pair
        self.assertEqual(len(readings), 2 * 1 * self.protocol.repeats * 2)
        readings.clear()
        points = pp.baseline_cost_accuracy_curve(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                                 steps_grid=(1,), protocol=self.protocol, timed_samples=1,
                                                 clock=clock, refinements=(1, 2), richardson=True)
        self.assertEqual([(p.scheme, p.n_solve) for p in points], [("cn", 16), ("cn", 32), ("cn_richardson_h", 32)])
        self.assertEqual(len(readings), 3 * 1 * self.protocol.repeats * 2)   # the pair is one timed call


class TestRefinedCurveInTheDecision(unittest.TestCase):
    """ADR-003 E1 = A (owner 2026-11-08, E1108-01): the registered curve solves for k in (1, 2), the
    k = 2 block from the timed linear prolongation of u0; k = 4, the oracle field and Richardson are not
    registered. Which refinements form the curve is registered, never chosen per run (forking paths)."""

    def setUp(self):
        self.errors = _raw_errors()
        self.times = [float(s) for s in _REGISTERED_STEPS]
        self.curve = [0.4 / t for t in self.times]

    def kwargs(self, curve, latency=4.0):
        return {"test_set": "id", "n": 32, "errors": self.errors, "sample_ids": _IDS,
                "seeds": list(pp.PREREGISTERED_TRAINING_SEEDS),
                "run_manifest": pp.build_run_manifest(_manifest_fields()),
                "gino_latency_times_s": _calls([latency] * 10), "baseline_curve": curve}

    def test_the_registered_refinements_are_one_and_two(self):
        # The owner's E1 = A, word for word "k in (1,2)"; k = 4 was measured (pilot) and not registered.
        self.assertEqual(pp._REGISTERED_REFINEMENTS, (1, 2))
        self.assertEqual((pp._REGISTERED_PROLONGATION, pp._REGISTERED_SCHEME), ("linear", "cn"))
        self.assertEqual(pp.PROPOSED_REFINEMENTS, (1, 2, 4))
        self.assertNotIn(4, pp._REGISTERED_REFINEMENTS)

    def test_the_former_evaluation_lattice_curve_alone_is_refused(self):
        # The seven k = 1 points that were the registered curve until E1 are now a subset of it.
        with self.assertRaisesRegex(pp.DecisionInputError, "are not the registered steps"):
            pp.decide_preregistered(**self.kwargs(_curve_points(self.times, self.curve, n=32)))

    def test_each_block_solves_on_its_registered_lattice_in_order(self):
        unrefined = _curve_points(self.times, self.curve, n=32) + _curve_points(
            [_ECHO_TIME * t for t in self.times], [_ECHO_ERROR * e for e in self.curve], n=32)
        with self.assertRaisesRegex(pp.DecisionInputError,
                                    r"steps=1 was solved on lattice n_solve = 32; the registered curve solves on "
                                    r"n_solve = 64 \(refinements \[1, 2\]"):
            pp.decide_preregistered(**self.kwargs(unrefined))
        registered = _registered_curve(self.times, self.curve, n=32)
        swapped = registered[7:] + registered[:7]
        with self.assertRaisesRegex(pp.DecisionInputError,
                                    "steps=1 was solved on lattice n_solve = 64; the registered curve solves on "
                                    "n_solve = 32"):
            pp.decide_preregistered(**self.kwargs(swapped))
        k4 = registered[:7] + tuple(dataclasses.replace(p, n_solve=128) for p in registered[7:])
        with self.assertRaisesRegex(pp.DecisionInputError, "steps=1 was solved on lattice n_solve = 128"):
            pp.decide_preregistered(**self.kwargs(k4))
        mixed = list(registered)
        mixed[3] = dataclasses.replace(mixed[3], n_solve=128)
        with self.assertRaisesRegex(pp.DecisionInputError, "steps=8 was solved on lattice n_solve = 128"):
            pp.decide_preregistered(**self.kwargs(mixed))

    def test_the_proposed_three_block_curve_is_another_grid(self):
        curve = []
        for block, k in enumerate(pp.PROPOSED_REFINEMENTS):
            times = [t * (1.0 + 0.1 * block) for t in self.times]          # distinct times and errors
            curve.extend(_curve_points(times, [0.4 / t for t in times], n=32, n_solve=32 * k))
        self.assertEqual(len(curve), 21)
        with self.assertRaisesRegex(pp.DecisionInputError, "are not the registered steps"):
            pp.decide_preregistered(**self.kwargs(curve))

    def test_scheme_and_prolongation_are_bound(self):
        registered = _registered_curve(self.times, self.curve, n=32)
        forged = [dataclasses.replace(p, scheme="cn_richardson_h") for p in registered]
        with self.assertRaisesRegex(pp.DecisionInputError, "carries scheme 'cn_richardson_h'; the registered baseline"):
            pp.decide_preregistered(**self.kwargs(forged))
        # Richardson in the refined block alone (the pilot's cn_richardson_h points sit at n_solve = 2N).
        richardson = registered[:7] + tuple(dataclasses.replace(p, scheme="cn_richardson_h") for p in registered[7:])
        with self.assertRaisesRegex(pp.DecisionInputError, "steps=1 carries scheme 'cn_richardson_h'"):
            pp.decide_preregistered(**self.kwargs(richardson))
        for label in ("linear", "exact"):
            mislabelled = [dataclasses.replace(p, prolongation=label) for p in registered]
            with self.subTest(k=1, label=label), self.assertRaisesRegex(
                    pp.DecisionInputError,
                    f"carries prolongation '{label}'; a registered point on n_solve = 32 carries 'none'"):
                pp.decide_preregistered(**self.kwargs(mislabelled))
        for label in ("exact", "none"):
            # The oracle field is information the model never sees; "none" on k = 2 is not the fair start.
            mislabelled = registered[:7] + tuple(dataclasses.replace(p, prolongation=label) for p in registered[7:])
            with self.subTest(k=2, label=label), self.assertRaisesRegex(
                    pp.DecisionInputError,
                    f"steps=1 carries prolongation '{label}'; a registered point on n_solve = 64 carries 'linear'"):
                pp.decide_preregistered(**self.kwargs(mislabelled))
        for field in ("scheme", "prolongation"):
            bad = [dataclasses.replace(p, **{field: 7}) for p in registered]
            with self.subTest(field=field), self.assertRaisesRegex(pp.DecisionInputError, f"{field} must be a str"):
                pp.decide_preregistered(**self.kwargs(bad))

    def test_n_solve_is_read_as_a_plain_int(self):
        for value in (32.0, True, "32", None):
            curve = [dataclasses.replace(p, n_solve=value) for p in _registered_curve(self.times, self.curve, n=32)]
            with self.subTest(value=value), self.assertRaisesRegex(pp.DecisionInputError, "n_solve must be an int"):
                pp.decide_preregistered(**self.kwargs(curve))

    def test_the_record_names_the_solve_lattices(self):
        d = pp.decide_preregistered(**self.kwargs(_registered_curve(self.times, self.curve, n=32)))
        provenance = d.provenance
        self.assertEqual(provenance["baseline_n_solve"], [32] * 7 + [64] * 7)
        self.assertEqual(provenance["baseline_prolongation"], ["none"] * 7 + ["linear"] * 7)
        self.assertEqual(provenance["baseline_scheme"], ["cn"] * 14)
        self.assertEqual([(p["n_solve"], p["prolongation"], p["scheme"]) for p in provenance["baseline_points"]],
                         [(32, "none", "cn")] * 7 + [(64, "linear", "cn")] * 7)
        record = d.to_dict()
        again = pp.verify_preregistered_decision(record, **self.kwargs(_registered_curve(self.times, self.curve, n=32)))
        self.assertEqual(again.record_sha256, record["record_sha256"])

    def test_a_dominated_k2_block_leaves_the_k1_decision_unchanged(self):
        # Negative control: with the k = 2 block behind the k = 1 front, every rule reads exactly what the
        # k = 1 curve alone gave under the former registration (1,): E1 adds points, it changes no rule.
        curve = _registered_curve(self.times, self.curve, n=32)
        for latency in (4.0, 100.0, 0.5):
            with self.subTest(latency=latency):
                now = pp.decide_preregistered(**self.kwargs(curve, latency))
                from unittest import mock
                with mock.patch.object(pp, "_REGISTERED_REFINEMENTS", (1,)):
                    before = pp.decide_preregistered(**self.kwargs(curve[:7], latency))
                self.assertEqual(now.verdict, before.verdict)
                # The reason also names the range of all measured points (E3, 2026-10-20), which the
                # dominated block widens; everything the rule decides and the frontier range are equal.
                for a, b in zip(now.rules, before.rules):
                    self.assertEqual({**a.to_dict(), "reason": None}, {**b.to_dict(), "reason": None})
                    self.assertEqual(a.reason.split(" (all measured points")[0],
                                     b.reason.split(" (all measured points")[0])

    def test_a_k2_block_on_the_front_extends_the_decidable_range(self):
        # Positive control (ADR-003 E1: "Entscheidbarkeit, nicht der Boden"): GINO at 100 s lies beyond the
        # k = 1 front (1..64 s), so registered k = 1 alone gave no equal-runtime statement; the k = 2 block
        # (2.1..134.4 s, below the k = 1 floor at its slow end) makes it evaluable.
        k2_times = [2.1 * t for t in self.times]
        k2_errors = [0.9 * 0.4 / t for t in k2_times]
        curve = _registered_curve(self.times, self.curve, n=32, k2_times=k2_times, k2_errors=k2_errors)
        now = pp.decide_preregistered(**self.kwargs(curve, 100.0))
        from unittest import mock
        with mock.patch.object(pp, "_REGISTERED_REFINEMENTS", (1,)):
            before = pp.decide_preregistered(**self.kwargs(curve[:7], 100.0))
        self.assertFalse(before.rules[0].evaluable)
        self.assertTrue(now.rules[0].evaluable)
        self.assertLess(now.rules[0].baseline_value, min(self.curve))   # e_base(100 s) from the k = 2 block


class TestRegisteredBaselineCurve(unittest.TestCase):
    """Follow-up of ADR-003 E1 (#116): one producer whose output is the registered curve by construction.
    The general producer keeps refinements=(1,) as default, and that default curve is refused since E1."""

    def test_every_registered_setting_is_pinned_and_none_is_a_parameter(self):
        import inspect
        from unittest import mock
        self.assertEqual(list(inspect.signature(pp.registered_baseline_curve).parameters),
                         ["config", "u0", "truth", "lattice", "timed_samples"])
        with mock.patch.object(pp, "baseline_cost_accuracy_curve", return_value=("sentinel",)) as producer:
            out = pp.registered_baseline_curve("config", "u0", "truth", "lattice", timed_samples=3)
        self.assertEqual(out, ("sentinel",))
        producer.assert_called_once_with(
            "config", "u0", "truth", "lattice", steps_grid=_REGISTERED_STEPS, protocol=pp.TimingProtocol(),
            timed_samples=3, rtol=1e-12, clock=pp.time.perf_counter, refinements=(1, 2), prolongation="linear",
            richardson=False)
        with mock.patch.object(pp, "baseline_cost_accuracy_curve", return_value=("sentinel",)) as producer:
            pp.registered_baseline_curve("config", "u0", "truth", "lattice")
        self.assertEqual(producer.call_args.kwargs["timed_samples"], 50)   # the registered number, not all

    def test_the_output_passes_every_coordinate_check_and_the_default_producer_does_not(self):
        # N = 16 is a registered lattice (test set resolution_ood); with one input the first refusal a
        # registered curve can meet is the sample count, which the gate reads after steps, n, n_solve,
        # domain, the task settings, the tolerance, the timing protocol and the clock of that point.
        config = HeatOperatorTaskConfig()
        data = generate_dataset(config, n=16, sample_ids=[100000], dataset_seed=1)
        points = pp.registered_baseline_curve(config, data["u0"], data["uT"], data["lattice"], timed_samples=1)
        self.assertEqual([(p.n, p.steps, p.n_solve, p.prolongation, p.scheme, p.clock) for p in points],
                         [(16, s, 16 * k, "none" if k == 1 else "linear", "cn", "time.perf_counter")
                          for k in (1, 2) for s in _REGISTERED_STEPS])
        kwargs = {"test_set": "resolution_ood", "n": 16, "errors": _raw_errors(), "sample_ids": _IDS,
                  "seeds": list(pp.PREREGISTERED_TRAINING_SEEDS),
                  "run_manifest": pp.build_run_manifest(_manifest_fields()), "gino_latency_times_s": _calls([4.0] * 10)}
        with self.assertRaisesRegex(pp.DecisionInputError, r"steps=1 has sample_count 1;"):
            pp.decide_preregistered(baseline_curve=points, **kwargs)
        default = pp.baseline_cost_accuracy_curve(config, data["u0"], data["uT"], data["lattice"], timed_samples=1)
        with self.assertRaisesRegex(pp.DecisionInputError, "are not the registered steps"):
            pp.decide_preregistered(baseline_curve=default, **kwargs)


def _front_reading(name, ks, upper, latency, times, errors):
    runtime, accuracy, verdict = pp._rules(upper, latency, times, errors)
    return pp.FrontReading(name, ks, verdict, (runtime, accuracy))


class TestRefinementSensitivity(unittest.TestCase):
    """ADR-003 E1d (review of #116, F3): a refined point above a chord of the k = 1 points raises the
    interpolated baseline. The report reads the decision block by block; it changes no rule."""

    @classmethod
    def setUpClass(cls):
        cls.errors = _raw_errors()
        cls.upper = pp.paired_bootstrap_iqm(cls.errors, sample_ids=_IDS)[""].high   # about 0.153
        cls.times = [float(s) for s in _REGISTERED_STEPS]
        cls.curve = [0.4 / t for t in cls.times]
        cls.manifest = pp.build_run_manifest(_manifest_fields())

    def kwargs(self, curve, latency=3.92):
        return {"test_set": "id", "n": 32, "errors": self.errors, "sample_ids": _IDS,
                "seeds": list(pp.PREREGISTERED_TRAINING_SEEDS), "run_manifest": self.manifest,
                "gino_latency_times_s": _calls([latency] * 10), "baseline_curve": curve}

    def planted(self, point=None, k2_times=None, k2_errors=None):
        """The registered curve; ``point`` replaces the steps=2 point of an otherwise dominated k = 2 block."""
        k2_times = [_ECHO_TIME * t for t in self.times] if k2_times is None else list(k2_times)
        k2_errors = [_ECHO_ERROR * e for e in self.curve] if k2_errors is None else list(k2_errors)
        if point is not None:
            k2_times[1], k2_errors[1] = point
        return _registered_curve(self.times, self.curve, n=32, k2_times=k2_times, k2_errors=k2_errors)

    def test_the_bound_of_the_fixture_sits_between_the_two_baseline_values(self):
        # Premise of the F3 cases: e_k1(3.92 s) = 0.4 / 3.92 = 0.102 < upper < 0.156 (the planted point).
        self.assertLess(0.4 / 3.92, self.upper)
        self.assertLess(self.upper, 0.156)

    def test_a_dominated_block_changes_nothing(self):
        curve = self.planted()
        report = pp.refinement_sensitivity(**self.kwargs(curve))
        decision = pp.decide_preregistered(**self.kwargs(curve))
        self.assertEqual((report.registered_verdict, report.decision_record_sha256, report.test_set, report.n),
                         ("H0", decision.record_sha256, "id", 32))
        self.assertEqual([(f.name, f.refinements) for f in report.fronts],
                         [("k=1", (1,)), ("k=2", (2,)), ("all", (1, 2))])
        # The dominated block alone is the weaker baseline (0.158 at 3.92 s, above the bound): on its own
        # it grants what the front of all blocks refuses. A block's own verdict is context, no criterion.
        self.assertEqual([f.verdict for f in report.fronts], ["H0", "advantage", "H0"])
        self.assertEqual([(g.name, g.fronts, g.verdict) for g in report.guarded],
                         [("reference_or_all", ("k=1", "all"), "H0"), ("every_front", ("k=1", "k=2", "all"), "H0")])
        self.assertTrue(report.guards_agree)
        lift = report.chord_lift
        # The front of all blocks IS the k = 1 front: measured points answer exactly, the ratios are 1.0.
        self.assertEqual((lift.reference, lift.error_ratio_max, lift.time_ratio_max, lift.lifted),
                         ("k=1", 1.0, 1.0, False))
        self.assertEqual((lift.error_ratio_at_gino_latency, lift.time_ratio_at_gino_bound), (1.0, 1.0))
        # Among equal ratios the first place is named: the fastest point and the smallest error.
        self.assertEqual((lift.error_ratio_at_time_s, lift.time_ratio_at_rel_l2), (self.times[0], self.curve[-1]))
        for g in report.guarded:          # a tie names the reference front
            self.assertEqual([r.basis for r in g.rules], ["k=1", "k=1"])
            self.assertEqual([r.extended_domain for r in g.rules], [False, False])

    def test_the_report_is_a_diagnostic_json_record_bound_to_the_decision(self):
        curve = self.planted((3.92, 0.156))
        record = pp.refinement_sensitivity(**self.kwargs(curve)).to_dict()
        json.dumps(record, allow_nan=False)
        self.assertEqual((record["schema"], record["grade"], record["adr"], record["protocol"]),
                         ("hexantk_phase1_refinement_sensitivity_v1", "diagnostic", "ADR-003 E1d", pp.PROTOCOL_ID))
        self.assertEqual(record["decision_record_sha256"],
                         pp.decide_preregistered(**self.kwargs(curve)).to_dict()["record_sha256"])
        self.assertEqual(record["fronts"][2]["rules"],
                         pp.decide_preregistered(**self.kwargs(curve)).to_dict()["rules"])
        report = pp.refinement_sensitivity(**self.kwargs(curve))
        self.assertEqual(record["chord_lifts"], [dataclasses.asdict(lift) for lift in report.chord_lifts])
        self.assertEqual((record["registered_verdict"], record["guards_agree"], record["interpolation_robust"],
                          record["test_set"], record["n"]),
                         (report.registered_verdict, report.guards_agree, report.interpolation_robust, "id", 32))
        self.assertEqual(record["fronts"], [{"name": f.name, "refinements": list(f.refinements), "verdict": f.verdict,
                                             "rules": [dataclasses.asdict(r) for r in f.rules]} for f in report.fronts])
        for name in ("guarded", "context"):
            self.assertEqual(record[name], [
                {"name": g.name, "fronts": list(g.fronts), "verdict": g.verdict,
                 "rules": [{**dataclasses.asdict(r), "values": dict(r.values)} for r in g.rules]}
                for g in getattr(report, name)])
        self.assertEqual(sorted(record["guarded"][0]["rules"][0]["values"]), ["all", "k=1"])
        self.assertEqual(sorted(record["guarded"][1]["rules"][0]["values"]), ["all", "k=1", "k=2"])

    def test_a_refined_point_above_the_chord_flips_the_registered_verdict_and_is_reported(self):
        # F3 as reproduced in results/2026-12-02_e1-chord-lift.log: (3.92 s, 0.156) is not dominated
        # (the k = 1 point at 2 s has 0.2) and lies above the k = 1 chord (0.102 at 3.92 s).
        report = pp.refinement_sensitivity(**self.kwargs(self.planted((3.92, 0.156))))
        self.assertEqual(report.registered_verdict, "advantage")
        self.assertEqual({f.name: f.verdict for f in report.fronts},
                         {"k=1": "H0", "k=2": "advantage", "all": "advantage"})
        self.assertEqual([g.verdict for g in report.guarded], ["H0", "H0"])
        self.assertFalse(report.guards_agree)
        runtime, accuracy = report.guarded[0].rules
        self.assertEqual((runtime.rule, runtime.evaluable, runtime.claim, runtime.basis, runtime.extended_domain),
                         ("equal_runtime", True, False, "k=1", False))
        self.assertAlmostEqual(runtime.baseline_value, 0.4 / 3.92, places=12)
        self.assertEqual(dict(runtime.values)["all"], 0.156)
        self.assertEqual((accuracy.rule, accuracy.claim, accuracy.basis), ("equal_accuracy", False, "k=1"))
        self.assertAlmostEqual(accuracy.baseline_value, 0.4 / self.upper, places=9)
        lift = report.chord_lift
        self.assertTrue(lift.lifted)
        self.assertAlmostEqual(lift.error_ratio_at_gino_latency, 0.156 / (0.4 / 3.92), places=12)
        # The largest lift sits at the planted knot itself.
        self.assertEqual((lift.error_ratio_max, lift.error_ratio_at_time_s), (lift.error_ratio_at_gino_latency, 3.92))
        self.assertGreater(lift.time_ratio_max, 1.5)
        self.assertEqual(lift.time_ratio_at_rel_l2, 0.156)
        self.assertGreater(lift.time_ratio_at_gino_bound, 1.0)

    def test_the_same_point_dominated_or_below_the_chord_leaves_every_reading_at_h0(self):
        for name, point, lifted in (("dominated", (3.92, 0.21), False), ("below the chord", (3.92, 0.101), False)):
            with self.subTest(name):
                report = pp.refinement_sensitivity(**self.kwargs(self.planted(point)))
                self.assertEqual(report.registered_verdict, "H0")
                self.assertTrue(report.guards_agree)
                self.assertEqual(report.chord_lift.lifted, lifted)
        below = pp.refinement_sensitivity(**self.kwargs(self.planted((3.92, 0.101))))
        # A point under the chord strengthens the baseline: the ratio at GINO is below 1 and the guard
        # takes its value from the front of all blocks.
        self.assertLess(below.chord_lift.error_ratio_at_gino_latency, 1.0)
        self.assertEqual(below.chord_lift.error_ratio_max, 1.0)
        self.assertEqual([r.basis for r in below.guarded[0].rules], ["all", "all"])

    def test_the_guard_keeps_what_e1_is_for(self):
        # ADR-003 E1 ("Entscheidbarkeit"): at 100 s the k = 1 front (1..64 s) has no equal-runtime value;
        # the k = 2 block makes the rule evaluable, and the guarded reading keeps that, marked as such.
        k2_times = [2.1 * t for t in self.times]
        curve = self.planted(k2_times=k2_times, k2_errors=[0.9 * 0.4 / t for t in k2_times])
        report = pp.refinement_sensitivity(**self.kwargs(curve, latency=100.0))
        self.assertFalse(report.fronts[0].rules[0].evaluable)
        for guarded in report.guarded:
            runtime = guarded.rules[0]
            self.assertEqual((runtime.evaluable, runtime.extended_domain, dict(runtime.values)["k=1"]),
                             (True, True, None))
            self.assertEqual(runtime.baseline_value, report.fronts[2].rules[0].baseline_value)
            self.assertEqual(guarded.verdict, report.registered_verdict)
        self.assertIsNone(report.chord_lift.error_ratio_at_gino_latency)

    def test_the_mirror_case_needs_the_guard_over_every_front(self):
        # A k = 1 point above a chord of the k = 2 block: k = 2 at (3 s, 0.187) and (6 s, 0.0935) reaches
        # 0.140 at 4 s on its own chord; the k = 1 point (4 s, 0.17) is not dominated and lifts the front of
        # all blocks to 0.17. The guard "k = 1 front or front of all blocks" (E1d option B as worded) reads
        # 0.17 on both and keeps the claim; only the guard over every front sees the k = 2 front.
        k1_errors = [0.68 / t for t in self.times]
        k2_times = [1.5 * t for t in self.times]
        k2_errors = [0.561 / t for t in k2_times]
        curve = _registered_curve(self.times, k1_errors, n=32, k2_times=k2_times, k2_errors=k2_errors)
        report = pp.refinement_sensitivity(**self.kwargs(curve, latency=4.0))
        self.assertEqual({f.name: f.verdict for f in report.fronts},
                         {"k=1": "advantage", "k=2": "H0", "all": "advantage"})
        self.assertEqual({g.name: g.verdict for g in report.guarded},
                         {"reference_or_all": "advantage", "every_front": "H0"})
        self.assertFalse(report.guards_agree)
        runtime = report.guarded[1].rules[0]
        self.assertEqual((runtime.basis, runtime.claim), ("k=2", False))
        self.assertAlmostEqual(runtime.baseline_value, 0.561 / 4.0, places=12)
        self.assertAlmostEqual(dict(runtime.values)["all"], 0.17, places=12)
        # The lift over the k = 1 front does not show it (the front of all blocks is nowhere above it);
        # the lift over the k = 2 front does: one lift per block, none singled out.
        self.assertFalse(report.chord_lift.lifted)
        self.assertEqual([(lift.reference, lift.lifted) for lift in report.chord_lifts],
                         [("k=1", False), ("k=2", True)])
        self.assertAlmostEqual(report.chord_lifts[1].error_ratio_at_gino_latency, 0.17 / (0.561 / 4.0), places=12)
        # Inside each block the chord is realizable: the block envelope reads the k = 2 chord and refuses.
        self.assertEqual([c.verdict for c in report.context], ["H0", "advantage"])
        self.assertFalse(report.interpolation_robust)

    def test_the_reading_core_is_the_report_without_the_decision(self):
        # The pilot oracle (scripts/oracles/e1d_refinement_sensitivity_pilot.py) reads pilot points over a
        # grid of hypothetical outcomes with _sensitivity_readings: it must be exactly what the report holds
        # for the decision's checked points, outcome and lattice, in every case the class pins.
        mirror = _registered_curve(self.times, [0.68 / t for t in self.times], n=32,
                                   k2_times=[1.5 * t for t in self.times],
                                   k2_errors=[0.561 / (1.5 * t) for t in self.times])
        cases = (("dominated", self.planted(), 3.92), ("F3", self.planted((3.92, 0.156)), 3.92),
                 ("below the chord", self.planted((3.92, 0.101)), 3.92), ("mirror", mirror, 4.0))
        for name, curve, latency in cases:
            with self.subTest(name):
                decision = pp.decide_preregistered(**self.kwargs(curve, latency=latency))
                report = pp.refinement_sensitivity(**self.kwargs(curve, latency=latency))
                union, fronts, guarded, context, lifts = pp._sensitivity_readings(
                    decision.provenance["baseline_points"], decision.n, decision.rules[0].gino_upper_rel_l2,
                    decision.gino_latency_s)
                self.assertEqual((union.verdict, fronts[-1]), (report.registered_verdict, union))
                self.assertEqual((fronts, guarded, context, lifts),
                                 (report.fronts, report.guarded, report.context, report.chord_lifts))

    def test_the_decisions_checks_apply_first(self):
        with self.assertRaisesRegex(pp.DecisionInputError, "are not the registered steps"):
            pp.refinement_sensitivity(**self.kwargs(_curve_points(self.times, self.curve, n=32)))

    def test_a_front_of_all_blocks_that_differs_from_the_record_is_refused(self):
        from unittest import mock
        real, calls = pp._rules, []

        def other_on_the_union(upper, latency, times, errors):
            calls.append(len(times))
            return real(upper, latency * (2.0 if len(times) == 14 and len(calls) > 1 else 1.0), times, errors)

        # The tripwire fires before any guarded or context reading or lift is computed (as before the
        # reading core was split out): a later reading that raised on the inconsistent state would hide it.
        with mock.patch.object(pp, "_rules", side_effect=other_on_the_union), \
                mock.patch.object(pp, "_guarded_reading", side_effect=AssertionError("read after the tripwire")):
            with self.assertRaisesRegex(pp.DecisionProvenanceError, "does not reproduce the decision record"):
                pp.refinement_sensitivity(**self.kwargs(self.planted()))
        self.assertEqual(calls, [14, 7, 7, 14])     # the decision, k = 1, k = 2, all blocks

    def test_an_all_zero_error_table_is_reported(self):
        report = pp.refinement_sensitivity(**{**self.kwargs(self.planted()), "errors": np.zeros_like(self.errors)})
        # Upper bound 0: equal runtime claims (0 < e_base), equal accuracy hits the floor on every front.
        self.assertEqual((report.registered_verdict, report.guards_agree), ("advantage", True))
        self.assertIsNone(report.chord_lift.time_ratio_at_gino_bound)     # a zero bound has no time on a front
        self.assertEqual([r.evaluable for r in report.guarded[1].rules], [True, False])
        self.assertEqual((report.guarded[1].rules[1].basis, report.guarded[1].rules[1].baseline_value), (None, None))

    def test_a_guard_refuses_where_the_registered_rule_is_not_evaluable(self):
        # Independent review 2026-12-03, finding 1: the first guard skipped a front on which a rule is not
        # evaluable. The front of all blocks is not evaluable exactly where the baseline is strong, so the
        # guard claimed from a dominated block what the registered rule refuses.
        # (a) equal runtime: k = 2 reaches 0.01 at 5 s and ends the front of all blocks there; at 40 s
        #     only the dominated k = 1 block (20 / t = 0.5) is evaluable and grants the claim on its own.
        curve = _registered_curve(self.times, [20.0 / t for t in self.times], n=32,
                                  k2_times=[0.5, 0.8, 1.2, 2.5, 3.0, 4.5, 5.0],
                                  k2_errors=[9.0, 5.5, 3.0, 1.1, 0.3, 0.05, 0.01])
        report = pp.refinement_sensitivity(**self.kwargs(curve, latency=40.0))
        self.assertEqual({f.name: f.verdict for f in report.fronts}, {"k=1": "advantage", "k=2": "H0", "all": "H0"})
        self.assertFalse(report.fronts[2].rules[0].evaluable)
        self.assertEqual([g.verdict for g in report.guarded], ["H0", "H0"])
        for guarded in report.guarded:
            runtime = guarded.rules[0]
            self.assertEqual((runtime.evaluable, runtime.claim, runtime.baseline_value, runtime.basis,
                              runtime.extended_domain), (False, False, None, None, False))
            self.assertAlmostEqual(dict(runtime.values)["k=1"], 0.5, places=12)   # visible, not used
        # "extended domain" is a statement about the guards; no context reading makes it, evaluable or not.
        context = [r for c in report.context for r in c.rules]
        self.assertEqual({r.evaluable for r in context}, {True, False})
        self.assertEqual({r.extended_domain for r in context}, {False})
        self.assertTrue(report.guards_agree)
        # (b) equal accuracy: the fastest k = 1 point (1 s, 0.1) is already below the bound 0.153, so the
        #     registered rule has no equal-accuracy value; a dominated k = 2 block reaches the bound after
        #     about 2000 s and would grant "faster than the baseline" to a GINO that takes 50 s.
        curve = _registered_curve(self.times, [0.1 / t for t in self.times], n=32,
                                  k2_times=[101.0 * t for t in self.times], k2_errors=[3.1 / t for t in self.times])
        report = pp.refinement_sensitivity(**self.kwargs(curve, latency=50.0))
        self.assertEqual({f.name: f.verdict for f in report.fronts}, {"k=1": "H0", "k=2": "advantage", "all": "H0"})
        self.assertEqual([g.verdict for g in report.guarded], ["H0", "H0"])
        accuracy = report.guarded[1].rules[1]
        self.assertEqual((accuracy.evaluable, accuracy.claim, accuracy.extended_domain), (False, False, False))
        self.assertGreater(dict(accuracy.values)["k=2"], 2000.0)
        self.assertTrue(report.guards_agree and report.interpolation_robust)

    def _sampled_readings(self, seed, count):
        """Deterministic curves (two blocks of 7 points scattered around 1/t) at random GINO operating points."""
        rng = np.random.default_rng(seed)
        for _ in range(count):
            blocks = []
            for scale in (1.0, rng.uniform(0.8, 3.0)):
                times = scale * np.asarray(self.times) * rng.uniform(0.7, 1.4, size=7)
                blocks.append((times, rng.uniform(0.2, 0.6) / times * rng.uniform(0.6, 1.6, size=7)))
            latency = float(rng.uniform(0.6, 150.0))
            upper = float(0.4 / latency * rng.uniform(0.5, 2.0))     # near the fronts: the readings can differ
            both = (np.concatenate([b[0] for b in blocks]), np.concatenate([b[1] for b in blocks]))
            fronts = (_front_reading("k=1", (1,), upper, latency, *blocks[0]),
                      _front_reading("k=2", (2,), upper, latency, *blocks[1]),
                      _front_reading("all", (1, 2), upper, latency, *both))
            guarded = (pp._guarded_reading("reference_or_all", (fronts[0], fronts[2]), "k=1", fronts[2]),
                       pp._guarded_reading("every_front", fronts, "k=1", fronts[2]))
            envelope = [pp._block_envelope_values(t, e, upper, latency) for t, e in blocks]
            attained = pp._attained_values(list(both[0]), list(both[1]), upper, latency)
            context = (
                pp._context_reading("block_envelope", [(("k=1", envelope[0][i]), ("k=2", envelope[1][i]))
                                                       for i in range(2)], fronts[2]),
                pp._context_reading("attained_points", [(("points", attained[i]),) for i in range(2)], fronts[2]))
            yield upper, latency, blocks, both, fronts, guarded, context

    def test_a_guarded_reading_is_never_weaker_than_the_registered_decision(self):
        # The property the guards are for, stated on the outcome and not on the formula: a guard removes
        # claims of the registered rule and never adds one. Counted separately per direction (the first
        # version of this test counted "disagree" as one number and passed 14 guard-weaker cases).
        seen = {"kept": 0, "removed": 0, "block_claims_where_registered_refuses": 0, "extended": 0}
        for upper, latency, _, _, fronts, guarded, _ in self._sampled_readings(43103, 400):
            registered = fronts[2]
            for reading in guarded:
                members = [f for f in fronts if f.name in reading.fronts]
                for i, rule in enumerate(reading.rules):
                    base = registered.rules[i]
                    self.assertEqual(rule.evaluable, base.evaluable)
                    self.assertFalse(rule.claim and not base.claim)                      # never added
                    lone = any(f.rules[i].claim for f in members) and not base.evaluable
                    seen["block_claims_where_registered_refuses"] += lone
                    if not base.evaluable:
                        self.assertEqual((rule.claim, rule.baseline_value, rule.basis, rule.extended_domain),
                                         (False, None, None, False))
                        continue
                    self.assertLessEqual(rule.baseline_value, base.baseline_value)       # never weaker
                    self.assertEqual(rule.baseline_value,
                                     min(f.rules[i].baseline_value for f in members if f.rules[i].evaluable))
                    # The comparison of the rule itself, on the guarded value.
                    self.assertEqual(rule.claim, upper < rule.baseline_value if i == 0
                                     else latency < rule.baseline_value)
                    self.assertEqual(rule.extended_domain, not members[0].rules[i].evaluable)
                    seen["extended"] += rule.extended_domain
                    if base.claim:
                        seen["kept" if rule.claim else "removed"] += 1
                self.assertEqual(reading.verdict, "advantage" if any(r.claim for r in reading.rules) else "H0")
                self.assertFalse(reading.verdict == "advantage" and registered.verdict == "H0")
        # Every branch occurs (counts fixed by the seed; a zero would make the test vacuous).
        for key, count in seen.items():
            self.assertGreater(count, 10, key)

    def test_the_readings_are_ordered_from_strictest_to_most_lenient(self):
        # Per rule, where the registered rule is evaluable:
        #   every_front <= block_envelope <= attained_points   and   every_front <= registered <= attained_points.
        # block_envelope (chords inside one block only) lies on either side of the registered value.
        seen = {"envelope_above_registered": 0, "envelope_below_registered": 0, "attained_adds_a_claim": 0,
                "envelope_adds_a_claim": 0, "envelope_removes_a_claim": 0}
        for upper, latency, blocks, both, fronts, guarded, context in self._sampled_readings(51217, 400):
            registered, strict = fronts[2], guarded[1]
            envelope, attained = context
            self.assertEqual((envelope.fronts, attained.fronts), (("k=1", "k=2"), ("points",)))
            for i in range(2):
                base = registered.rules[i]
                for reading in context:
                    self.assertEqual(reading.rules[i].evaluable, base.evaluable)
                if not base.evaluable:
                    self.assertEqual([(c.rules[i].claim, c.rules[i].baseline_value) for c in context],
                                     [(False, None), (False, None)])
                    continue
                low, mid, high = (r.rules[i].baseline_value for r in (strict, envelope, attained))
                self.assertLessEqual(low, mid * (1.0 + 1e-12))
                self.assertLessEqual(mid, high * (1.0 + 1e-12))
                self.assertLessEqual(low, base.baseline_value)
                self.assertLessEqual(base.baseline_value, high * (1.0 + 1e-12))
                # Claims follow the values: the same comparison on each reading's own value.
                gino = upper if i == 0 else latency
                for reading in context:
                    self.assertEqual(reading.rules[i].claim, gino < reading.rules[i].baseline_value)
                # attained_points by its definition: the best measured point that is no slower / no worse.
                times, errors = both
                expected = (min(e for t, e in zip(times, errors) if t <= latency) if i == 0
                            else min(t for t, e in zip(times, errors) if e <= upper))
                self.assertEqual(high, expected)
                seen["envelope_above_registered"] += mid > base.baseline_value * (1.0 + 1e-9)
                seen["envelope_below_registered"] += mid < base.baseline_value * (1.0 - 1e-9)
                seen["attained_adds_a_claim"] += attained.rules[i].claim and not base.claim
                seen["envelope_adds_a_claim"] += envelope.rules[i].claim and not base.claim
                seen["envelope_removes_a_claim"] += base.claim and not envelope.rules[i].claim
                self.assertFalse(base.claim and not attained.rules[i].claim)
                self.assertFalse(strict.rules[i].claim and not envelope.rules[i].claim)
        for key, count in seen.items():
            self.assertGreater(count, 5, key)

    def test_the_block_envelope_holds_a_blocks_floor_and_never_interpolates_across_blocks(self):
        # k = 1 saturates at (4 s, 0.1); k = 2 is dominated until (16 s, 0.02). The front of all blocks joins
        # the two by a chord: at 8 s it reads sqrt(0.1 * 0.02) = 0.0447, a value no measured point and no
        # step count of either block reaches. Inside one block the best a run of 8 s has is the k = 1 floor.
        k1_t, k1_e = [1.0, 2.0, 4.0, 8.0], [0.4, 0.2, 0.1, 0.1]
        k2_t, k2_e = [2.0, 4.0, 8.0, 16.0], [0.9, 0.5, 0.3, 0.02]
        self.assertAlmostEqual(pp.error_at_time(k1_t + k2_t, k1_e + k2_e, 8.0), math.sqrt(0.1 * 0.02), places=12)
        self.assertEqual(pp._block_envelope_values(k1_t, k1_e, 0.05, 8.0), (0.1, None))    # floor held; 0.05 unreached
        self.assertEqual(pp._block_envelope_values(k2_t, k2_e, 0.05, 8.0)[0], 0.3)        # its own measured point
        self.assertEqual(pp._attained_values(k1_t + k2_t, k1_e + k2_e, 0.05, 8.0), (0.1, 16.0))
        # Before a block's fastest point it has no run; above its coarsest error its fastest point suffices.
        self.assertEqual(pp._block_envelope_values(k2_t, k2_e, 0.95, 1.5), (None, 2.0))
        # Inside a block the chord is read as before.
        e_mid, t_mid = pp._block_envelope_values(k1_t, k1_e, 0.15, 3.0)
        self.assertAlmostEqual(e_mid, pp.error_at_time(k1_t, k1_e, 3.0), places=15)
        self.assertAlmostEqual(t_mid, pp.time_at_error(k1_t, k1_e, 0.15), places=15)

    def test_a_chord_between_two_blocks_is_reported_as_stricter_than_any_run(self):
        # End to end: k = 1 follows 0.4 / t up to 4 s and then saturates at 0.1; k = 2 is dominated up to
        # 5 s and reaches 0.02 at 17 s. The front of all blocks joins (4 s, 0.1) and (17 s, 0.02) by a chord
        # between two lattices; a GINO at 12 s is compared with 0.029 there.
        k1_errors = [0.4, 0.2, 0.1, 0.1001, 0.1002, 0.1003, 0.1004]     # saturated: dominated after 4 s
        k2_times = [2.1, 3.0, 5.0, 17.0, 33.0, 65.0, 128.0]
        k2_errors = [0.9, 0.5, 0.3, 0.02, 0.01, 0.005, 0.0025]
        curve = _registered_curve(self.times, k1_errors, n=32, k2_times=k2_times, k2_errors=k2_errors)
        latency = 12.0
        report = pp.refinement_sensitivity(**self.kwargs(curve, latency=latency))
        registered = report.fronts[2].rules[0]
        chord = 0.1 * (0.02 / 0.1) ** (math.log(latency / 4.0) / math.log(17.0 / 4.0))
        self.assertAlmostEqual(registered.baseline_value, chord, places=12)                # about 0.029
        self.assertLess(chord, self.upper)
        self.assertEqual(report.registered_verdict, "H0")
        envelope, attained = report.context
        self.assertEqual((envelope.name, attained.name), ("block_envelope", "attained_points"))
        # Read without a chord between two lattices: k = 1 holds its floor 0.1, k = 2 reads its own chord
        # from (5 s, 0.3) to (17 s, 0.02), 0.043 at 12 s (a step count between two measured ones); no
        # measured point within 12 s is below 0.1. The registered value 0.029 is 1.5 times stricter than
        # the block envelope and 3.4 times stricter than the measured points. The bound 0.153 is above all.
        in_block = 0.3 * (0.02 / 0.3) ** (math.log(latency / 5.0) / math.log(17.0 / 5.0))
        self.assertAlmostEqual(envelope.rules[0].baseline_value, in_block, places=12)
        self.assertEqual(envelope.rules[0].basis, "k=2")
        self.assertEqual(dict(envelope.rules[0].values)["k=1"], 0.1)
        self.assertEqual((attained.rules[0].baseline_value, attained.rules[0].basis), (0.1, "points"))
        self.assertGreater(in_block / registered.baseline_value, 1.4)
        self.assertGreater(0.1 / registered.baseline_value, 3.3)
        self.assertEqual([c.verdict for c in report.context], ["H0", "H0"])
        self.assertTrue(report.guards_agree and report.interpolation_robust)
        # The same curve with a GINO between the chord and the block envelope (errors scaled to a bound of
        # 0.038): registered H0 against a value that exists only on the chord; both context readings claim.
        scaled = {**self.kwargs(curve, latency=latency), "errors": self.errors / 4.0}
        report = pp.refinement_sensitivity(**scaled)
        upper = report.fronts[2].rules[0].gino_upper_rel_l2
        self.assertTrue(chord < upper < in_block)
        self.assertEqual(report.registered_verdict, "H0")
        self.assertEqual([g.verdict for g in report.guarded], ["H0", "H0"])
        self.assertEqual([c.verdict for c in report.context], ["advantage", "advantage"])
        self.assertEqual((report.guards_agree, report.interpolation_robust), (True, False))
        self.assertEqual([lift.lifted for lift in report.chord_lifts], [False, False])

    def test_exact_ties_keep_the_strict_inequality_of_the_rule(self):
        # Review round 2, F2: the samplers draw continuous operating points and never hit a measured
        # point. A GINO exactly as fast (or exactly as accurate) as a measured point has no advantage:
        # the point counts for the baseline ("no slower", "no worse"), and equality is no claim.
        times, errors = [1.0, 2.0, 4.0], [0.4, 0.2, 0.1]
        self.assertEqual(pp._attained_values(times, errors, 0.2, 2.0), (0.2, 2.0))
        # At a block's fastest point and at its floor the block has a value: the measured one.
        self.assertEqual(pp._block_envelope_values(times, errors, 0.1, 1.0), (0.4, 4.0))
        self.assertEqual(pp._block_envelope_values(times, errors, 0.4, 4.0), (0.1, 1.0))
        registered = _front_reading("all", (1, 2), 0.2, 2.0, times, errors)
        self.assertEqual([(r.evaluable, r.claim, r.baseline_value) for r in registered.rules],
                         [(True, False, 0.2), (True, False, 2.0)])
        tie = pp._context_reading("attained_points", [(("points", 0.2),), (("points", 2.0),)], registered)
        self.assertEqual([(r.evaluable, r.claim, r.baseline_value) for r in tie.rules],
                         [(True, False, 0.2), (True, False, 2.0)])
        self.assertEqual(tie.verdict, "H0")
        # One ulp inside, the same reading claims.
        inside = _front_reading("all", (1, 2), math.nextafter(0.2, 0.0), math.nextafter(2.0, 0.0), times, errors)
        won = pp._context_reading("attained_points", [(("points", 0.2),), (("points", 2.0),)], inside)
        self.assertEqual(([r.claim for r in won.rules], won.verdict), ([True, True], "advantage"))

    def test_extreme_ratios_stay_strict_json(self):
        # Independent review 2026-12-03, finding 3: a ratio that overflows was written as inf.
        lift = pp.chord_lift([1.0, 2.0], [1e300, 1e-320], [1.0, 2.0, 1.5], [1e300, 1e-320, 9e299],
                             gino_latency_s=1.5)
        self.assertEqual(lift.error_ratio_max, sys.float_info.max)
        json.dumps(lift.to_dict(), allow_nan=False)
        self.assertEqual(pp._ratio(1e308, 1e-308), sys.float_info.max)
        self.assertEqual(pp._ratio(3.0, 2.0), 1.5)

    def test_the_chord_lift_is_the_exact_maximum(self):
        # Both fronts are piecewise linear in log-log, so the maximum of their ratio sits at a knot.
        # Checked against 4000 log-spaced abscissae per axis on 60 deterministic curves.
        rng = np.random.default_rng(116)
        lifted = 0
        for _ in range(60):
            t1 = np.asarray(self.times) * rng.uniform(0.7, 1.4, size=7)
            e1 = 0.4 / t1 * rng.uniform(0.6, 1.6, size=7)
            t2 = 1.3 * np.asarray(self.times) * rng.uniform(0.7, 1.4, size=7)
            e2 = 0.4 / t2 * rng.uniform(0.6, 1.6, size=7)
            ta, ea = np.concatenate([t1, t2]), np.concatenate([e1, e2])
            lift = pp.chord_lift(t1, e1, ta, ea)
            _, rt, re_ = pp._frontier_arrays(t1, e1)
            _, at, ae = pp._frontier_arrays(ta, ea)
            for low, high, read, best in (
                    (max(rt[0], at[0]), min(rt[-1], at[-1]), pp.error_at_time, lift.error_ratio_max),
                    (max(re_[-1], ae[-1]), min(re_[0], ae[0]), pp.time_at_error, lift.time_ratio_max)):
                if low > high:
                    self.assertIsNone(best)
                    continue
                grid = np.exp(np.linspace(math.log(low), math.log(high), 4000))[1:-1]
                sampled = max(read(ta, ea, x) / read(t1, e1, x) for x in grid)
                self.assertLessEqual(sampled, best * (1.0 + 1e-12))
                self.assertGreater(sampled, best * (1.0 - 5e-3))     # the grid comes close to the knot value
                # In THIS sample the reference points are part of "all", so the fronts share a knot or an
                # end and the maximum is at least 1; chord_lift itself promises no such bound.
                self.assertGreaterEqual(best, 1.0 - 1e-12)
            lifted += lift.lifted
            self.assertEqual(lift.lifted, max(lift.error_ratio_max or 0.0, lift.time_ratio_max or 0.0) > 1.0 + 1e-12)
        self.assertGreater(lifted, 5)
        self.assertLess(lifted, 60)

    def test_the_lift_of_two_fronts_that_only_overlap(self):
        # Neither front holds the points of the other, so the largest ratio often sits at an end of the common
        # range. The oracle forms the range itself and reads the ratio at its ends, every knot and 200 places.
        rng = np.random.default_rng(1225)
        at_an_end = set()
        for _ in range(40):
            fronts = [(np.cumsum(rng.uniform(0.5, 2.0, 5)), np.cumsum(rng.uniform(0.02, 0.2, 5))[::-1])
                      for _ in range(2)]
            (rt, re_), (at, ae) = fronts
            lift = pp.chord_lift(rt, re_, at, ae)
            for axis, (ref, other, read, best, place) in enumerate((
                    (rt, at, pp.error_at_time, lift.error_ratio_max, lift.error_ratio_at_time_s),
                    (re_[::-1], ae[::-1], pp.time_at_error, lift.time_ratio_max, lift.time_ratio_at_rel_l2))):
                low, high = max(ref[0], other[0]), min(ref[-1], other[-1])
                self.assertLess(low, high)
                places = [low, high, *(x for x in (*ref, *other) if low < x < high), *np.linspace(low, high, 200)[1:-1]]
                ratios = {float(x): read(at, ae, x) / read(rt, re_, x) for x in places}
                self.assertAlmostEqual(best, max(ratios.values()), delta=1e-12 * best)
                self.assertAlmostEqual(ratios[place], best, delta=1e-12 * best)
                at_an_end |= {(axis, end, bound is ref) for end, value in (("low", low), ("high", high))
                              for bound in (ref, other) if place == value and value in bound}
        self.assertEqual(len(at_an_end), 8)                # each of the four ends of each axis decided at least once

    def test_fronts_that_share_one_place_report_its_ratio(self):
        lift = pp.chord_lift([1.0, 2.0], [0.4, 0.2], [2.0, 4.0], [0.3, 0.1])           # both have a value at 2 s
        self.assertEqual((lift.error_ratio_max, lift.error_ratio_at_time_s), (0.3 / 0.2, 2.0))
        lift = pp.chord_lift([1.0, 2.0], [0.4, 0.2], [3.0, 4.0], [0.2, 0.1])           # and here at the error 0.2
        self.assertEqual((lift.error_ratio_max, lift.time_ratio_max, lift.time_ratio_at_rel_l2), (None, 3.0 / 2.0, 0.2))

    def test_fronts_without_a_common_range_report_no_ratio(self):
        # The second block is faster AND more accurate than every reference point: the front of all blocks
        # ends before the reference front begins.
        lift = pp.chord_lift([10.0, 20.0], [0.2, 0.1], [10.0, 20.0, 1.0, 2.0], [0.2, 0.1, 0.05, 0.01],
                             gino_latency_s=15.0, gino_upper_rel_l2=0.15)
        self.assertEqual((lift.error_ratio_max, lift.error_ratio_at_time_s, lift.time_ratio_max,
                          lift.time_ratio_at_rel_l2, lift.error_ratio_at_gino_latency, lift.time_ratio_at_gino_bound,
                          lift.lifted), (None, None, None, None, None, None, False))

    def test_a_point_on_the_chord_up_to_rounding_is_no_lift(self):
        # exp(interp(log)) of a point on the chord differs from it by a few ulps (1e-15); the flag has a
        # rounding floor of 1e-12, the ratio itself is reported as computed.
        t = 3.0
        on_chord = 0.4 / t
        lift = pp.chord_lift(self.times, self.curve, self.times + [t], self.curve + [on_chord * (1.0 + 1e-13)])
        self.assertGreater(lift.error_ratio_max, 1.0)          # above 1 as computed, below the floor
        self.assertLess(lift.error_ratio_max, 1.0 + 1e-12)
        self.assertFalse(lift.lifted)
        for excess in (1.5e-12, 1e-9):
            above = pp.chord_lift(self.times, self.curve, self.times + [t], self.curve + [on_chord * (1.0 + excess)])
            self.assertTrue(above.lifted, excess)


class TestExactLinearMap(unittest.TestCase):
    """Section 2b (D-T1-1): the T1 truth operator as factors. An oracle from the basis, fitted to no data."""

    def test_the_exact_map_reproduces_the_truth(self):
        for domain, factory, n, modes in (("triangle_dirichlet", triangle_hex_lattice, 16, 15),
                                          ("torus_periodic", torus_hex_lattice, 16, 40)):
            config = HeatOperatorTaskConfig(domain=domain)
            lattice = factory(n)
            left, right = pp.exact_linear_map(config, lattice)
            self.assertEqual((left.shape, right.shape), ((lattice.num_nodes, modes), (modes, lattice.num_nodes)))
            data = generate_dataset(config, n=n, sample_ids=[0, 1, 2, 3], dataset_seed=1)
            pred = (left @ (right @ data["u0"].T)).T
            rel = np.linalg.norm(pred - data["uT"], axis=1) / np.linalg.norm(data["uT"], axis=1)
            with self.subTest(domain=domain):
                self.assertLess(float(np.max(rel)), 1e-13)

    def test_the_semigroup_property_holds_on_the_span(self):
        # Metamorphic: E(T1) E(T2) = E(T1 + T2) on the mode span.
        lattice = triangle_hex_lattice(16)
        l1, r1 = pp.exact_linear_map(HeatOperatorTaskConfig(t_final=0.004), lattice)
        l2, r2 = pp.exact_linear_map(HeatOperatorTaskConfig(t_final=0.006), lattice)
        l3, r3 = pp.exact_linear_map(HeatOperatorTaskConfig(t_final=0.010), lattice)
        np.testing.assert_allclose(l1 @ (r1 @ l2 @ r2), l3 @ r3, atol=1e-13)

    def test_aliased_modes_are_refused(self):
        with self.assertRaisesRegex(ValueError, "the 15 task modes have numerical rank 6 on the n=5 "):
            pp.exact_linear_map(HeatOperatorTaskConfig(), triangle_hex_lattice(5))        # 6 nodes, 15 modes
        # 36 nodes, 40 modes: singular values fall from 4.2 to 3e-15, the threshold (5e-14) lies between
        with self.assertRaisesRegex(ValueError, "the 40 task modes have numerical rank 33 on the n=6 "):
            pp.exact_linear_map(HeatOperatorTaskConfig(domain="torus_periodic"), torus_hex_lattice(6))
        with self.assertRaises(ValueError):
            pp.exact_linear_map(HeatOperatorTaskConfig(), torus_hex_lattice(16))
        with self.assertRaises(TypeError):
            pp.exact_linear_map({"domain": "triangle_dirichlet"}, triangle_hex_lattice(16))


class TestLinearComparatorPoint(unittest.TestCase):
    """Section 2b (D-T1-1). The exact map runs on T1 inputs (no fit); POD-ridge only on synthetic data."""

    @classmethod
    def setUpClass(cls):
        cls.protocol = pp.TimingProtocol(warmup=1, repeats=3, bootstrap_resamples=200)
        cls.config = HeatOperatorTaskConfig()
        cls.lattice = triangle_hex_lattice(16)
        cls.data = generate_dataset(cls.config, n=16, sample_ids=[0, 1, 2], dataset_seed=1)
        # Synthetic linear data for the fitted comparator (as test_linear_baseline_hex_v3: t = 0.005, private RNG).
        from linear_baseline_hex_v3 import PODRidgeBaseline
        cls.synthetic = HeatOperatorTaskConfig(t_final=0.005)
        semigroup = _semigroup_matrix(cls.lattice, 0.005)
        mu, vec = np.linalg.eigh(semigroup)
        basis = vec[:, -15:]                                     # 15 smooth discrete modes
        rng = np.random.default_rng(321)
        cls.train_u0 = rng.standard_normal((40, 15)) @ basis.T
        cls.test_u0 = rng.standard_normal((6, 15)) @ basis.T
        cls.test_truth = cls.test_u0 @ semigroup.T
        weights = np.full(cls.lattice.num_nodes, cls.lattice.cell_area)
        cls.model = PODRidgeBaseline(weights).fit(cls.train_u0, cls.train_u0 @ semigroup.T, range(40))

    def test_exact_map_point(self):
        point = pp.linear_comparator_point(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                           protocol=self.protocol, clock=_fake_clock())
        self.assertEqual((point.kind, point.role, point.n, point.rank, point.num_train, point.train_ids_sha256),
                         ("exact_linear_map", "oracle_upper_bound", 16, 15, 0, None))
        self.assertLess(point.mean_rel_l2, 1e-13)
        self.assertEqual((point.median_wall_time_s, point.wall_time_ci_s), (0.5, (0.5, 0.5)))
        self.assertEqual((point.warmup, point.repeats, point.clock), (1, 3, "custom:count.__next__"))
        self.assertEqual(point.task_config_sha256, self.config.digest())
        again = pp.linear_comparator_point(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                           protocol=self.protocol, clock=_fake_clock())
        self.assertEqual(again.to_dict(), point.to_dict())       # deterministic, operator digest included
        json.dumps(point.to_dict(), allow_nan=False)

    def test_pod_ridge_point_on_synthetic_data(self):
        ids = list(range(1000, 1006))
        point = pp.linear_comparator_point(self.synthetic, self.test_u0, self.test_truth, self.lattice,
                                           comparator=self.model, sample_ids=ids, protocol=self.protocol,
                                           clock=_fake_clock())
        self.assertEqual((point.kind, point.role, point.num_train, point.rank),
                         ("pod_ridge", "learned_from_train_split", 40, self.model.info["rank_in"]))
        self.assertEqual(point.train_ids_sha256,
                         hashlib.sha256(json.dumps(list(range(40)), separators=(",", ":")).encode()).hexdigest())
        self.assertLess(point.mean_rel_l2, 1e-8)
        written = json.loads(json.dumps(point.to_dict(), allow_nan=False))
        self.assertEqual(written, {**dataclasses.asdict(point), "wall_time_ci_s": list(point.wall_time_ci_s)})
        self.assertNotEqual(point.operator_sha256, pp.linear_comparator_point(
            self.synthetic, self.test_u0, self.test_truth, self.lattice, protocol=self.protocol,
            clock=_fake_clock()).operator_sha256)

    def test_the_leakage_guard_runs_before_timing(self):
        from linear_baseline_hex_v3 import LeakageError
        readings = []

        def clock():
            readings.append(None)
            return float(len(readings))

        with self.assertRaises(LeakageError):
            pp.linear_comparator_point(self.synthetic, self.train_u0[:3], self.train_u0[:3], self.lattice,
                                       comparator=self.model, sample_ids=[0, 1, 2], protocol=self.protocol,
                                       clock=clock)
        with self.assertRaises(LeakageError):                     # a training row under a fresh id
            pp.linear_comparator_point(self.synthetic, self.train_u0[:3], self.train_u0[:3], self.lattice,
                                       comparator=self.model, sample_ids=[7000, 7001, 7002],
                                       protocol=self.protocol, clock=clock)
        self.assertEqual(readings, [])
        with self.assertRaisesRegex(ValueError, "sample_ids are needed"):
            pp.linear_comparator_point(self.synthetic, self.test_u0, self.test_truth, self.lattice,
                                       comparator=self.model, protocol=self.protocol, clock=clock)

    def test_predictions_come_from_the_timed_call(self):
        readings = []

        def clock():
            readings.append(None)
            return float(len(readings))

        point = pp.linear_comparator_point(self.config, self.data["u0"], self.data["uT"], self.lattice,
                                           protocol=self.protocol, timed_samples=2, clock=clock)
        self.assertEqual(len(readings), 2 * self.protocol.repeats * 2)
        self.assertEqual(point.timed_samples, 2)

    def test_validation(self):
        args = (self.config, self.data["u0"], self.data["uT"], self.lattice)
        kwargs = dict(protocol=self.protocol, clock=_fake_clock())
        for comparator in ("exact", np.eye(self.lattice.num_nodes), None):
            with self.subTest(comparator=type(comparator)), self.assertRaisesRegex(TypeError, "comparator must be "):
                pp.linear_comparator_point(*args, comparator=comparator, **kwargs)
        with self.assertRaisesRegex(ValueError, "timed_samples=4 exceeds the 3 samples"):
            pp.linear_comparator_point(*args, timed_samples=4, **kwargs)
        self.assertEqual(pp.linear_comparator_point(*args, timed_samples=3, **kwargs).timed_samples, 3)
        self.assertEqual(pp.linear_comparator_point(*args, timed_samples=1, **kwargs).timed_samples, 1)
        with self.assertRaisesRegex(ValueError, "timed_samples must be >= 1"):
            pp.linear_comparator_point(*args, timed_samples=0, **kwargs)
        with self.assertRaisesRegex(ValueError, "u0 and truth must have the same shape"):
            pp.linear_comparator_point(self.config, self.data["u0"], self.data["uT"][:2], self.lattice, **kwargs)
        for lattice in (torus_hex_lattice(16), None):
            with self.subTest(lattice=type(lattice)), \
                    self.assertRaisesRegex(ValueError, "lattice must be a triangle_dirichlet HexLattice"):
                pp.linear_comparator_point(self.config, self.data["u0"], self.data["uT"], lattice, **kwargs)
        with self.assertRaisesRegex(TypeError, "config must be a HeatOperatorTaskConfig"):
            pp.linear_comparator_point({"domain": "triangle_dirichlet"}, *args[1:], **kwargs)
        from linear_baseline_hex_v3 import PODRidgeBaseline
        small = PODRidgeBaseline(np.ones(3)).fit(np.eye(3), np.eye(3), [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "maps 3 nodes"):
            pp.linear_comparator_point(*args, comparator=small, sample_ids=[5, 6, 7], **kwargs)
        with self.assertRaisesRegex(TypeError, "protocol must be a TimingProtocol"):
            pp.linear_comparator_point(*args, protocol=None, clock=_fake_clock())



class TestComparatorSplitProbe(unittest.TestCase):
    """Section 2c (HNTK-98-01): end-to-end split probe of the fitted comparator, synthetic data only.

    Every relation has a negative control: a deliberately broken path (guard bypassed, ids in the
    fit, targets in the prediction, cross-sample coupling) must turn exactly its relation red.
    """

    @classmethod
    def setUpClass(cls):
        cls.config = HeatOperatorTaskConfig(t_final=0.005)
        cls.lattice = triangle_hex_lattice(16)
        cls.semigroup = _semigroup_matrix(cls.lattice, 0.005)
        _, vec = np.linalg.eigh(cls.semigroup)
        basis = vec[:, -15:]
        rng = np.random.default_rng(321)
        cls.train_u0 = rng.standard_normal((40, 15)) @ basis.T
        cls.train_ut = cls.train_u0 @ cls.semigroup.T
        cls.test_u0 = rng.standard_normal((6, 15)) @ basis.T
        cls.test_truth = cls.test_u0 @ cls.semigroup.T
        cls.train_ids = list(range(40))
        cls.test_ids = list(range(1000, 1006))

    def probe(self, **kwargs):
        return pp.comparator_split_probe(self.config, self.lattice, self.train_u0, self.train_ut, self.train_ids,
                                         self.test_u0, self.test_truth, self.test_ids, **kwargs)

    def test_clean_split_passes_every_relation(self):
        result = self.probe(reference=self.semigroup, recovery_tolerance=1e-8)
        self.assertTrue(result.passed, result.failed())
        self.assertEqual([r.name for r in result.relations], [
            "split_disjoint", "id_leak_refused", "row_leak_refused", "ids_do_not_enter_the_fit", "refit_bitwise",
            "training_order", "targets_do_not_enter_the_prediction", "samples_are_independent", "point_is_bound",
            "recovers_reference"])
        # Each leak is refused for its own reason: the training input comes under an id that was not trained on.
        details = {r.name: r.detail for r in result.relations}
        self.assertIn("scored sample ids were trained on", details["id_leak_refused"])
        self.assertIn("repeat a training input under another id", details["row_leak_refused"])
        self.assertEqual([details[n] for n in ("ids_do_not_enter_the_fit", "refit_bitwise")],
                         ["operator bytes equal"] * 2)
        self.assertIn("every prediction bitwise equal", details["samples_are_independent"])
        self.assertEqual((result.num_train, result.num_test), (40, 6))
        self.assertLess(result.order_max_rel, 1e-12)
        self.assertLess(result.recovery_max_rel, 1e-8)
        self.assertEqual(result.train_ids_sha256,
                         hashlib.sha256(json.dumps(list(range(40)), separators=(",", ":")).encode()).hexdigest())
        json.dumps(result.to_dict(), allow_nan=False)
        self.assertEqual(self.probe(reference=self.semigroup, recovery_tolerance=1e-8).to_dict()["operator_sha256"],
                         result.operator_sha256)
        # Reference as factors (L, R): the same recovery relation.
        left, right = np.linalg.qr(self.semigroup)
        self.assertTrue(self.probe(reference=(left, right), recovery_tolerance=1e-8).passed)

    def test_the_probe_reports_the_operator_the_point_times(self):
        result = self.probe()
        point = pp.linear_comparator_point(
            self.config, self.test_u0, self.test_truth, self.lattice,
            comparator=pp.PODRidgeBaseline(np.full(self.lattice.num_nodes, self.lattice.cell_area)).fit(
                self.train_u0, self.train_ut, self.train_ids),
            sample_ids=self.test_ids, protocol=pp.TimingProtocol(warmup=0, repeats=1, bootstrap_resamples=1),
            clock=_fake_clock())
        self.assertEqual(point.operator_sha256, result.operator_sha256)
        # The predictions the probe reads are those of the timed call, handed out read-only.
        again, predictions = pp._linear_comparator_run(
            self.config, self.test_u0, self.test_truth, self.lattice, comparator="exact_linear_map",
            sample_ids=None, protocol=pp.TimingProtocol(warmup=0, repeats=1, bootstrap_resamples=1),
            timed_samples=None, clock=_fake_clock())
        self.assertFalse(predictions.flags.writeable)
        self.assertEqual(predictions.shape, self.test_u0.shape)
        self.assertEqual(again.role, "oracle_upper_bound")
        self.assertNotIn("recovers_reference", [r.name for r in result.relations])
        self.assertIsNone(result.recovery_max_rel)

    def test_shared_id_or_row_is_refused_before_any_fit(self):
        from unittest import mock
        from linear_baseline_hex_v3 import LeakageError
        with mock.patch.object(pp.PODRidgeBaseline, "fit", side_effect=AssertionError("fitted")) as fit:
            with self.assertRaisesRegex(LeakageError, "sample ids are in both splits"):
                pp.comparator_split_probe(self.config, self.lattice, self.train_u0, self.train_ut, self.train_ids,
                                          self.test_u0, self.test_truth, [5] + self.test_ids[1:])
            leaked = self.test_u0.copy()
            leaked[2] = self.train_u0[7]
            with self.assertRaisesRegex(LeakageError, "input rows are in both splits"):
                pp.comparator_split_probe(self.config, self.lattice, self.train_u0, self.train_ut, self.train_ids,
                                          leaked, self.test_truth, self.test_ids)
            signed = self.train_u0.copy()                       # -0.0 and 0.0 are the same content
            signed[3, 0] = 0.0
            leaked = self.test_u0.copy()
            leaked[0] = signed[3]
            leaked[0, 0] = -0.0
            with self.assertRaisesRegex(LeakageError, "input rows are in both splits"):
                pp.comparator_split_probe(self.config, self.lattice, signed, self.train_ut, self.train_ids,
                                          leaked, self.test_truth, self.test_ids)
            fit.assert_not_called()

    def test_bypassed_guard_turns_the_leak_relations_red(self):
        from unittest import mock
        with mock.patch.object(pp.PODRidgeBaseline, "predict", lambda self, u0, ids: self._apply(np.atleast_2d(u0))):
            result = self.probe()
        self.assertFalse(result.passed)
        self.assertEqual(set(result.failed()), {"id_leak_refused", "row_leak_refused"})

    def test_ids_in_the_fit_turn_the_relabel_relation_red(self):
        from unittest import mock
        original = pp.PODRidgeBaseline.fit

        def fit(self, u0, u_t, sample_ids):                     # a fit that reads its ids
            return original(self, u0, np.asarray(u_t) * (1.0 + 1e-9 * min(sample_ids)), sample_ids)

        with mock.patch.object(pp.PODRidgeBaseline, "fit", fit):
            result = self.probe()
        self.assertEqual(result.failed(), ("ids_do_not_enter_the_fit",))

    def test_targets_in_the_prediction_turn_their_relation_red(self):
        from unittest import mock
        original = pp._linear_comparator_run

        def leaky(config, u0, truth, lattice, **kwargs):        # predictions nudged towards the targets
            point, pred = original(config, u0, truth, lattice, **kwargs)
            return point, pred + 1e-12 * np.asarray(truth)

        with mock.patch.object(pp, "_linear_comparator_run", leaky):
            result = self.probe()
        self.assertEqual(result.failed(), ("targets_do_not_enter_the_prediction",))

    def test_cross_sample_coupling_turns_the_independence_relation_red(self):
        from unittest import mock
        original = pp._linear_comparator_run

        # Two couplings, each seen by one half of the relation only: a column minimum over the
        # batch is invariant under reversal (only the overwrite sees it); a row-position term is
        # invariant under the overwrite (only the reversal sees it).
        couplings = {
            "batch_minimum": lambda u0: np.sort(np.asarray(u0), axis=0)[:1],
            "row_position": lambda u0: np.arange(np.asarray(u0).shape[0], dtype=np.float64)[:, None],
        }
        for name, term in couplings.items():
            def coupled(config, u0, truth, lattice, term=term, **kwargs):
                point, pred = original(config, u0, truth, lattice, **kwargs)
                return point, pred + 1e-12 * term(u0)

            with self.subTest(coupling=name), mock.patch.object(pp, "_linear_comparator_run", coupled):
                result = self.probe()
                self.assertEqual(result.failed(), ("samples_are_independent",))
                self.assertIn("a prediction depends on another test input", str(result.relations))

    def test_replacement_inputs_never_reproduce_a_training_row(self):
        """Codex P2 on #114 @0d3b432 (its example): 2 x + 0.5 turned test [1.0] into train [2.5]."""
        lattice = triangle_hex_lattice(3)
        self.assertEqual(lattice.num_nodes, 1)
        result = pp.comparator_split_probe(self.config, lattice, np.array([[2.5]]), np.array([[2.5]]), [0],
                                           np.array([[1.0], [2.0]]), np.array([[1.0], [2.0]]), [10, 11])
        self.assertIn("samples_are_independent", [r.name for r in result.relations])
        self.assertNotIn("samples_are_independent", result.failed())

    def test_target_independent_predictions_are_no_separation_failure(self):
        """Codex P2 on #114 (its example): test inputs in the fitted map's null space predict 0."""
        lattice = triangle_hex_lattice(4)
        self.assertEqual(lattice.num_nodes, 3)
        e = np.eye(3)
        result = pp.comparator_split_probe(self.config, lattice, e[:1], e[:1], [0],
                                           np.stack([e[1], 2 * e[1]]), np.stack([e[1], 2 * e[1]]), [10, 11])
        self.assertNotIn("targets_do_not_enter_the_prediction", result.failed())

    def test_a_path_that_ignores_the_given_targets_turns_the_target_relation_red(self):
        from unittest import mock
        original = pp._linear_comparator_run
        first_truth = {}

        def stale(config, u0, truth, lattice, **kwargs):
            # Scores every call against the first targets of its shape (a cached, stale truth).
            cached = first_truth.setdefault(np.shape(truth), np.array(truth, copy=True))
            return original(config, u0, cached, lattice, **kwargs)

        with mock.patch.object(pp, "_linear_comparator_run", stale):
            self.assertIn("targets_do_not_enter_the_prediction", self.probe().failed())

    def test_substituted_targets_stay_inside_the_metrics_domain(self):
        """Codex P2 on #114 (7e83ba2, its example): "+ 1.0" turned a target row of -1 into a zero target,
        which the metrics refuse, so the probe of a valid split raised ValueError."""
        result = pp.comparator_split_probe(self.config, triangle_hex_lattice(3), [[2.5]], [[2.5]], [0],
                                           [[-1.0], [-2.0]], [[-1.0], [-2.0]], [10, 11])
        self.assertTrue(result.passed, result.failed())

    def test_antisymmetric_targets_still_get_other_targets(self):
        """Where negation would give the targets back (y_j = -y_(n-1-j)), the rows are only reversed: the
        swap stays visible to the metric, so a path that ignores the given targets is still caught."""
        from unittest import mock
        args = (self.config, triangle_hex_lattice(3), [[2.5]], [[2.5]], [0], [[1.0], [-1.0]], [[1.0], [-1.0]],
                [10, 11])
        self.assertTrue(pp.comparator_split_probe(*args).passed)
        original = pp._linear_comparator_run
        first_truth = {}

        def stale(config, u0, truth, lattice, **kwargs):
            cached = first_truth.setdefault(np.shape(truth), np.array(truth, copy=True))
            return original(config, u0, cached, lattice, **kwargs)

        with mock.patch.object(pp, "_linear_comparator_run", stale):
            self.assertIn("targets_do_not_enter_the_prediction", pp.comparator_split_probe(*args).failed())

    def test_the_row_leak_is_shown_under_an_id_that_is_new(self):
        # Training ids above the test ids: an id next to the largest one would itself be a trained one.
        result = pp.comparator_split_probe(self.config, self.lattice, self.train_u0, self.train_ut,
                                           list(range(100, 140)), self.test_u0, self.test_truth, list(range(6)))
        self.assertTrue(result.passed, result.failed())
        self.assertIn("repeat a training input under another id",
                      {r.name: r.detail for r in result.relations}["row_leak_refused"])

    def test_the_replacement_inputs_are_the_documented_ones(self):
        x = np.array([[1.0], [2.0]])
        for keep, trained, expected in ((0, [[7.0]], [[1.0], [2.5]]), (1, [[7.0]], [[4.5], [2.0]]),
                                        (0, [[2.5]], [[1.0], [3.5]]), (0, [[2.5], [3.5]], [[1.0], [4.5]]),
                                        (0, [[1.0]], [[1.0], [2.5]])):            # the kept row may be a training row
            with self.subTest(keep=keep, trained=trained):
                rows = set(pp._row_hashes(np.array(trained)))
                np.testing.assert_array_equal(pp._replacement_inputs(x, keep, rows), expected)

    def test_the_replacement_inputs_near_the_limit_are_halved_and_shifted_by_the_step_count(self):
        # 2 x overflows, so x / 2 is taken. Shift 2^(e - 3 - L), e = 1023, L = bit length of 2 * rows * train + 1.
        for units, trained, bits in (([1.0, 1.25, 1.5], 1, 3), ([1.0, 1.25], 2, 4)):        # 7 and 9 steps
            x = np.ldexp(np.array(units)[:, None], 1023)
            rows = set(pp._row_hashes(np.arange(7.0, 7.0 + trained)[:, None]))
            expected = np.ldexp(np.array(units)[::-1, None], 1022) + math.ldexp(1.0, 1020 - bits)
            expected[0] = x[0]
            with self.subTest(rows=len(units), trained=trained):
                np.testing.assert_array_equal(pp._replacement_inputs(x, 0, rows), expected)

    def test_the_substitutes_come_in_the_documented_order(self):
        lattice = triangle_hex_lattice(3)
        for given, expected in (([[1.0], [2.0], [4.0]], [[-4.0], [-2.0], [-1.0]]),     # reversed and negated
                                ([[1.0], [2.0], [-2.0], [-1.0]], [[-1.0], [-2.0], [2.0], [1.0]])):   # only reversed
            y = np.array(given)
            with self.subTest(given=given):
                np.testing.assert_array_equal(pp._substitute_targets(y, np.zeros_like(y), lattice), expected)
        # Rows of very different size: the ratio of a reversed pair is no binary64 number, that of p + y is.
        y = np.array([[1e200], [1e-200]])
        np.testing.assert_array_equal(pp._substitute_targets(y, y, lattice), -y)
        # Predictions 1.5 * 2^1024 times the targets: y / 2 makes the ratio larger, only 2 y brings it back in range.
        y = np.full((2, 1), 2.0 ** -1000)
        np.testing.assert_array_equal(pp._substitute_targets(y, np.full((2, 1), 1.5 * 2.0 ** 24), lattice), 2.0 * y)

    def test_the_norm_of_the_order_relation_at_its_ends(self):
        for matrix, norm in ((np.zeros((2, 2)), 0.0), (np.empty((0, 3)), 0.0), (np.array([[3.0, 4.0]]), 5.0),
                             (np.ldexp([[3.0, 4.0]], 700), math.ldexp(5.0, 700)), (np.array([[1.0]]), 1.0),
                             (np.array([[np.inf]]), np.inf)):
            with self.subTest(matrix=matrix):
                self.assertEqual(pp._frobenius_norm(matrix), norm)
        self.assertTrue(math.isnan(pp._frobenius_norm(np.array([[np.nan, 1.0]]))))

    def _probe_or_fail(self, *args):
        """The probe of a valid split reports its relations; a raise is a test failure, not an error."""
        try:
            return pp.comparator_split_probe(*args)
        except Exception as exc:  # noqa: BLE001 -- any raise of the probe on a valid split is the failure
            self.fail(f"the probe of a valid split raised {type(exc).__name__}: {exc}")

    def test_substituted_targets_stay_in_the_range_of_the_metrics(self):
        """Review 2026-11-30 on #114: the metrics can refuse -y[::-1] where they accept y, and the probe raised."""
        import heat_operator_task_hex_v3 as ht
        lattice = triangle_hex_lattice(3)
        targets = np.array([[1e200], [1e-200]])
        ht.evaluate_predictions(targets, targets, lattice)               # precondition: base metrics defined
        with self.assertRaisesRegex(ValueError, "not representable"):    # precondition: the old swap leaves
            ht.evaluate_predictions(targets, -targets[::-1], lattice)    # the domain
        result = self._probe_or_fail(self.config, lattice, [[2.5]], [[2.5]], [0], targets, targets, [10, 11])
        self.assertNotIn("targets_do_not_enter_the_prediction", result.failed())

    def test_the_former_h1_overflow_is_an_ordinary_swap(self):
        """The example of that review: the H1 energy of p + y overflowed. The seminorm is scaled since 2026-12-29."""
        targets = np.array([[1.2e153], [0.9 * 1.2e153]])
        lattice = triangle_hex_lattice(3)
        np.testing.assert_array_equal(pp._substitute_targets(targets, targets, lattice), -targets[::-1])
        result = self._probe_or_fail(self.config, lattice, [[2.5]], [[2.5]], [0], targets, targets, [10, 11])
        self.assertTrue(result.passed, result.failed())

    def test_replacement_inputs_stay_finite(self):
        """Review 2026-11-30 on #114: 2 x + 0.5 of a finite input above 2^1023 is inf, and the scored path
        refused the probe's own replacement input (ValueError: u0 must be finite)."""
        lattice = triangle_hex_lattice(3)
        result = self._probe_or_fail(self.config, lattice, [[1e300]], [[1.0]], [0], [[1e308], [5e307]],
                                     [[1.0], [2.0]], [10, 11])
        self.assertNotIn("samples_are_independent", result.failed())
        train_rows = set(pp._row_hashes(np.array([[1e300]])))
        others = pp._replacement_inputs(np.array([[1e308], [5e307]]), 0, train_rows)
        self.assertTrue(np.all(np.isfinite(others)))
        self.assertEqual(others[0, 0], 1e308)

    def test_replacement_shifts_move_every_row_and_always_find_a_free_one(self):
        """Codex P2 on #114 at 7dbaa5f (its example): a halved test row equal to a training row near 1e307
        stayed equal under every unit shift (rounded away) and the 64 attempts raised RuntimeError."""
        lattice = triangle_hex_lattice(3)
        result = self._probe_or_fail(self.config, lattice, [[5e307]], [[1.0]], [0], [[1e308], [8e307]],
                                     [[1.0], [2.0]], [10, 11])
        self.assertNotIn("samples_are_independent", result.failed())
        others = pp._replacement_inputs(np.array([[1e308], [8e307]]), 0, set(pp._row_hashes(np.array([[5e307]]))))
        self.assertTrue(np.all(np.isfinite(others)) and others[1, 0] != 5e307)
        # Counting, not a fixed number of attempts: 100 training rows block the first 100 shifts of the
        # overwritten row (2 * 2 + 0.5 + k); a free shift is still found and the probe reports.
        blocked = np.array([[4.5 + k] for k in range(100)])
        others = pp._replacement_inputs(np.array([[1.0], [2.0]]), 1, set(pp._row_hashes(blocked)))
        self.assertEqual(others[0, 0], 104.5)
        result = self._probe_or_fail(self.config, lattice, blocked, blocked, list(range(100)), [[1.0], [2.0]],
                                     [[1.0], [2.0]], [1000, 1001])
        self.assertNotIn("samples_are_independent", result.failed())

    def test_a_replaced_test_set_outside_the_metrics_domain_is_reported(self):
        """A replaced row can be too large for its target (0.5 against 1e-310): the relation is reported as
        not evaluable (not holding), the probe does not raise."""
        lattice = triangle_hex_lattice(3)
        rows = [[1.0], [1e-310]]
        result = self._probe_or_fail(self.config, lattice, [[2.5]], [[2.5]], [0], rows, rows, [10, 11])
        self.assertIn("samples_are_independent", result.failed())
        detail = {r.name: r.detail for r in result.relations}["samples_are_independent"]
        self.assertIn("not evaluable", detail)

    def test_targets_relation_reports_instead_of_raising(self):
        """No in-domain substitute, or a scored path that refuses accepted substitutes: reported as failing."""
        from unittest import mock
        with mock.patch.object(pp, "_substitute_targets", return_value=None):
            result = self._probe_or_fail(*self._codex_args())
        self.assertIn("targets_do_not_enter_the_prediction", result.failed())
        self.assertIn("not evaluable", {r.name: r.detail for r in result.relations}[
            "targets_do_not_enter_the_prediction"])
        original = pp._linear_comparator_run

        def refusing(config, u0, truth, lattice, **kwargs):
            # Only full test sets with other targets (the leak checks score one row and must still run).
            given = np.asarray(self._codex_args()[6], dtype=np.float64)
            if np.shape(truth) == given.shape and not np.array_equal(truth, given):
                raise ValueError("refused (injected)")
            return original(config, u0, truth, lattice, **kwargs)

        with mock.patch.object(pp, "_linear_comparator_run", refusing):
            result = self._probe_or_fail(*self._codex_args())
        self.assertIn("targets_do_not_enter_the_prediction", result.failed())
        self.assertIn("refused (injected)", {r.name: r.detail for r in result.relations}[
            "targets_do_not_enter_the_prediction"])

    def _codex_args(self):
        return (self.config, triangle_hex_lattice(3), [[2.5]], [[2.5]], [0], [[-1.0], [-2.0]],
                [[-1.0], [-2.0]], [10, 11])

    def test_substitute_targets_prefer_the_exact_swap(self):
        """Negative control: ordinary targets get -y[::-1], as before the review (results unchanged)."""
        lattice = triangle_hex_lattice(3)
        y = np.array([[-1.0], [-2.0]])
        np.testing.assert_array_equal(pp._substitute_targets(y, y, lattice), -y[::-1])
        y = np.array([[1.0], [-1.0]])
        np.testing.assert_array_equal(pp._substitute_targets(y, y, lattice), y[::-1])

    def test_training_order_does_not_depend_on_the_operators_units(self):
        """Codex P2 on #114 at 7dbaa5f (its example): a nonzero operator near 1e-200 squared to zero in
        the unscaled norms, the quotient was 0/0 = NaN and training_order failed for a representable map."""
        result = pp.comparator_split_probe(self.config, triangle_hex_lattice(3), [[1e200]], [[1.0]], [0],
                                           [[1.0], [2.0]], [[1.0], [2.0]], [10, 11])
        self.assertTrue(result.passed, result.failed())
        self.assertLessEqual(result.order_max_rel, 1e-15)
        rng = np.random.default_rng(11)
        a = (rng.standard_normal((30, 3)), rng.standard_normal((3, 30)))
        b = (a[0] + 1e-3 * rng.standard_normal((30, 3)), a[1])
        plain = pp._factored_relative_distance(a, b)
        self.assertTrue(math.isfinite(plain) and plain > 0.0)
        # Power-of-two units are exact: the distance is bitwise the same, tiny or huge (squares under-
        # or overflow there unscaled), and with the scale split unevenly between the two factors.
        for left, right in ((-500, -500), (500, 500), (-900, 0), (0, 900), (-1000, 1000)):
            with self.subTest(left=left, right=right):
                scaled = tuple((np.ldexp(lf, left), np.ldexp(rf, right)) for lf, rf in (a, b))
                self.assertEqual(pp._factored_relative_distance(*scaled), plain)
        zero = (np.zeros((30, 3)), np.zeros((3, 30)))
        self.assertFalse(pp._factored_relative_distance(a, zero) <= 1.0)   # zero B still fails closed

    def test_training_order_keeps_the_cross_terms_of_unbalanced_factors(self):
        """Independent review 2026-11-30 of d902897: scaling each QR factor by its own largest entry
        flushed the small cross terms to zero and returned 0.0 (passing any tolerance) for operators
        that differ; only the norms of the products may be scaled."""
        e1, e2 = np.array([[1.0], [0.0]]), np.array([[0.0], [1.0]])
        a = (np.ldexp(e1, 1000), np.ldexp(e1.T, -1000))
        b = (np.ldexp(e2, -100), np.ldexp(e2.T, 100))
        self.assertEqual(pp._factored_relative_distance(a, b), math.sqrt(2.0))
        # Bitwise the plain quotient of the 7dbaa5f evaluation wherever its squares neither under- nor
        # overflow (random factors of ordinary size, ranks 1-4, unequal ranks).
        rng = np.random.default_rng(3)
        for ra, rb in ((1, 1), (2, 3), (4, 2)):
            fa = (rng.standard_normal((25, ra)), rng.standard_normal((ra, 25)))
            fb = (rng.standard_normal((25, rb)), rng.standard_normal((rb, 25)))
            s1 = np.linalg.qr(np.hstack([fa[0], -fb[0]]), mode="r")
            s2 = np.linalg.qr(np.vstack([fa[1], fb[1]]).T, mode="r")
            t1, t2 = np.linalg.qr(fb[0], mode="r"), np.linalg.qr(fb[1].T, mode="r")
            plain = float(np.linalg.norm(s1 @ s2.T) / np.linalg.norm(t1 @ t2.T))
            with self.subTest(ranks=(ra, rb)):
                self.assertEqual(pp._factored_relative_distance(fa, fb), plain)

    def test_replacement_shift_unit_keeps_every_step_finite_and_distinct(self):
        """Independent review 2026-11-30 of 675c366: with u = 2^(e - 20) the halved branch overflowed
        from step 2^20 on, those steps gave no candidate and crafted training rows exhausted the
        counting bound. u = max(1, 2^(e - 2 - L)) keeps every step finite and every step distinct."""
        big = np.finfo(np.float64).max
        for steps in (1, 5, 2 ** 20 + 1, 2 ** 30, 2 ** 48 - 1):
            for top in (1.0, 3.0e5, 1.0e200, big / 2.0):
                with self.subTest(steps=steps, top=top):
                    unit = float(pp._replacement_shift_unit(np.array([top]), steps)[0])
                    last = top + (steps - 0.5) * unit                     # the halved branch's largest value
                    self.assertTrue(math.isfinite(last))
                    self.assertGreaterEqual(unit, 2.0 * np.spacing(max(last, 1.0)))
                    self.assertGreater(top + (steps - 0.5) * unit, top + (steps - 1.5) * unit)
        self.assertEqual(float(pp._replacement_shift_unit(np.array([2.0]), 801)[0]), 1.0)  # ordinary rows
        # The documented value: e = 101 for 2^100 and L = 3 for 5 steps give 2^(101 - 2 - 3).
        self.assertEqual(pp._replacement_shift_unit(np.array([1.0, 2.0 ** 100]), 5).tolist(), [1.0, 2.0 ** 96])
        with self.assertRaises(ValueError):
            pp._replacement_shift_unit(np.array([1.0]), 2 ** 48)

    def test_training_order_is_measured_without_the_dense_operator(self):
        """Codex P2 on #114: two dense (M, M) operators were 6 GiB on torus_hex_lattice(128)."""
        from unittest import mock
        dense = self.probe().order_max_rel
        with mock.patch.object(pp.PODRidgeBaseline, "matrix", side_effect=AssertionError("dense operator built")):
            factored = self.probe()
        self.assertTrue(factored.passed, factored.failed())
        self.assertLess(abs(factored.order_max_rel - dense), 1e-15)
        rng = np.random.default_rng(5)
        left, right = rng.standard_normal((40, 4)), rng.standard_normal((4, 40))
        moved = left * (1 + 1e-6 * rng.standard_normal(left.shape))
        exact = np.linalg.norm(moved @ right - left @ right) / np.linalg.norm(left @ right)
        self.assertLess(abs(pp._factored_relative_distance((moved, right), (left, right)) - exact), 1e-15)
        self.assertFalse(pp._factored_relative_distance((left, right), (0 * left, right)) <= 1e-12)

    def test_the_default_order_tolerance_is_the_documented_one(self):
        # spec/PHASE1_PROTOCOL_v1.md section 2c: three orders above the measured 1e-13.
        default = inspect.signature(pp.comparator_split_probe).parameters["order_tolerance"].default
        self.assertEqual(default, 1e-10)

    def test_the_point_is_bound_by_each_of_its_fields(self):
        from unittest import mock
        original = pp._linear_comparator_run
        for field, value in (("operator_sha256", "0" * 64), ("num_train", 41), ("train_ids_sha256", "0" * 64),
                             ("kind", "exact_linear_map"), ("role", "oracle_upper_bound")):
            def other(*args, field=field, value=value, **kwargs):
                point, predictions = original(*args, **kwargs)
                return dataclasses.replace(point, **{field: value}), predictions

            with self.subTest(field=field), mock.patch.object(pp, "_linear_comparator_run", other):
                self.assertEqual(self.probe().failed(), ("point_is_bound",))

    def test_a_relation_that_fails_says_so(self):
        from unittest import mock
        original = pp._factor_digest
        fits = itertools.count()
        with mock.patch.object(pp, "_factor_digest", lambda model: f"{next(fits)}{original(model)}"[:64]):
            result = self.probe()
        details = {r.name: r.detail for r in result.relations if not r.holds}
        self.assertEqual([details[n] for n in ("ids_do_not_enter_the_fit", "refit_bitwise")],
                         ["operator bytes differ"] * 2)

    def test_recovery_is_relative_and_a_tolerance_includes_its_bound(self):
        double = self.probe(reference=2.0 * self.semigroup, recovery_tolerance=0.6)
        self.assertTrue(double.passed)
        self.assertAlmostEqual(double.recovery_max_rel, 0.5, delta=1e-8)          # |p - 2 p| / |2 p|
        at_bound = self.probe(reference=2.0 * self.semigroup, recovery_tolerance=double.recovery_max_rel,
                              order_tolerance=max(double.order_max_rel, 1e-300))
        self.assertTrue(at_bound.passed, at_bound.failed())

    def test_order_and_recovery_tolerances_are_enforced(self):
        tight = self.probe(order_tolerance=1e-300)
        self.assertEqual(tight.failed(), () if tight.order_max_rel == 0.0 else ("training_order",))
        wrong = self.probe(reference=np.eye(self.lattice.num_nodes), recovery_tolerance=1e-8)
        self.assertEqual(wrong.failed(), ("recovers_reference",))
        self.assertGreater(wrong.recovery_max_rel, 1e-3)

    def test_validation(self):
        with self.assertRaisesRegex(TypeError, "config must be a HeatOperatorTaskConfig"):
            pp.comparator_split_probe({}, self.lattice, self.train_u0, self.train_ut, self.train_ids,
                                      self.test_u0, self.test_truth, self.test_ids)
        for lattice in (torus_hex_lattice(16), None):
            with self.subTest(lattice=type(lattice)), \
                    self.assertRaisesRegex(ValueError, "lattice must be a triangle_dirichlet HexLattice"):
                pp.comparator_split_probe(self.config, lattice, self.train_u0, self.train_ut,
                                          self.train_ids, self.test_u0, self.test_truth, self.test_ids)
        with self.assertRaisesRegex(ValueError, "targets of each split must have the same shape"):
            pp.comparator_split_probe(self.config, self.lattice, self.train_u0, self.train_ut[:5], self.train_ids,
                                      self.test_u0, self.test_truth, self.test_ids)
        with self.assertRaisesRegex(ValueError, "targets of each split must have the same shape"):
            pp.comparator_split_probe(self.config, self.lattice, self.train_u0, self.train_ut, self.train_ids,
                                      self.test_u0, self.test_truth[:-1], self.test_ids)
        with self.assertRaisesRegex(ValueError, "at least 2 test samples"):
            pp.comparator_split_probe(self.config, self.lattice, self.train_u0, self.train_ut, self.train_ids,
                                      self.test_u0[:1], self.test_truth[:1], self.test_ids[:1])
        with self.assertRaisesRegex(ValueError, "come together"):
            self.probe(reference=self.semigroup)
        with self.assertRaisesRegex(ValueError, "come together"):
            self.probe(recovery_tolerance=1e-8)
        with self.assertRaisesRegex(ValueError, "order_tolerance must be > 0"):
            self.probe(order_tolerance=0.0)
        with self.assertRaisesRegex(ValueError, "recovery_tolerance must be > 0"):
            self.probe(reference=self.semigroup, recovery_tolerance=0.0)
        with self.assertRaisesRegex(ValueError, "pair"):
            self.probe(reference=(self.semigroup,), recovery_tolerance=1e-8)
        with self.assertRaisesRegex(ValueError, "must be"):
            self.probe(reference=np.eye(3), recovery_tolerance=1e-8)
        zero = np.zeros((self.lattice.num_nodes, self.lattice.num_nodes))
        with self.assertRaisesRegex(ValueError, "zero"):
            self.probe(reference=zero, recovery_tolerance=1e-8)
        for bad in (np.full_like(zero, np.nan), (np.ones((3, 2)), np.ones((2, self.lattice.num_nodes)))):
            with self.subTest(reference=type(bad)), \
                    self.assertRaisesRegex(ValueError, "reference predictions must be finite and match the test set"):
                self.probe(reference=bad, recovery_tolerance=1e-8)

# ------------------------------------------------------------------
# Section 11: D4 float-order stability of a radius graph (HEX-P2-02)
# ------------------------------------------------------------------


_U32 = pp.FLOAT32_UNIT_ROUNDOFF
# Geometry of the radius-tie survey: latent grid [0, 1] x [0, sqrt(3)/2] (corner
# norm sqrt(7/4)), nodes inside the same box (max node norm 1.2934 on the torus).
_SURVEY_NORM = math.sqrt(1.75)
# Coordinates as computed in float32: nodes rounded from float64 (<= u |x|), the
# latent axes by torch.linspace (measured <= 0.98 u per component, budgeted 3 u).
_SURVEY_INPUT_ERROR = 4.0 * _U32 * _SURVEY_NORM


def _emulated_cdist32(x64: np.ndarray, y64: np.ndarray) -> np.ndarray:
    """float32 matmul-path distances under every order of the four-term sum: (orders, pairs)."""
    f = np.float32
    x, y = x64.astype(f), y64.astype(f)
    nx = (x[:, 0] * x[:, 0] + x[:, 1] * x[:, 1]).astype(f)
    ny = (y[:, 0] * y[:, 0] + y[:, 1] * y[:, 1]).astype(f)
    terms = [(f(-2.0) * x[:, 0]) * y[:, 0], (f(-2.0) * x[:, 1]) * y[:, 1], nx * f(1.0), f(1.0) * ny]
    sums = []
    for order in itertools.permutations(range(4)):
        acc = terms[order[0]]
        for k in order[1:]:
            acc = (acc + terms[k]).astype(f)                      # sequential, every order
        sums.append(acc)
        sums.append(((terms[order[0]] + terms[order[1]]).astype(f)
                     + (terms[order[2]] + terms[order[3]]).astype(f)).astype(f))   # pairwise
    return np.sqrt(np.maximum(np.stack(sums), f(1e-30))).astype(f)


class TestRadiusFloatStability(unittest.TestCase):
    def test_the_unit_roundoffs_are_those_of_ieee(self):
        self.assertEqual((pp.FLOAT32_UNIT_ROUNDOFF, pp.FLOAT64_UNIT_ROUNDOFF),
                         (float(np.finfo(np.float32).eps) / 2, float(np.finfo(np.float64).eps) / 2))
        self.assertEqual(pp.cdist_rounding_margin(0.05, max_point_norm=1.0),
                         pp.cdist_rounding_margin(0.05, max_point_norm=1.0, unit_roundoff=_U32, input_abs_error=0.0))

    def test_closed_forms(self):
        r = 0.046875
        self.assertLessEqual(pp.cdist_rounding_margin(r, max_point_norm=1.0, unit_roundoff=0.0), 1e-15)
        self.assertAlmostEqual(pp.cdist_rounding_margin(r, max_point_norm=1.0, unit_roundoff=0.0,
                                                        input_abs_error=1e-6), 1e-6 / r, delta=1e-15)
        small = pp.cdist_rounding_margin(r, max_point_norm=0.5)
        large = pp.cdist_rounding_margin(r, max_point_norm=1.5)
        self.assertLess(small, large)                         # the matmul path loses (2R / r)^2
        self.assertLess(pp.cdist_rounding_margin(r, max_point_norm=1.5, unit_roundoff=pp.FLOAT64_UNIT_ROUNDOFF),
                        1e-11)
        # Leading order: m ~ eps / (2 r^2) with eps = gamma_6 (2R)^2.
        eps = 6 * _U32 * (2 * 1.5) ** 2
        self.assertAlmostEqual(large / (eps / (2 * r * r)), 1.0, delta=0.01)

    def test_the_bound_holds_for_every_emulated_summation_order(self):
        # Independent oracle: emulate the float32 matmul path under all 24 sequential and
        # 24 pairwise orders; no pair with a margin above the bound may flip, and the
        # emulation must see flips below it (positive control: it is not blind).
        rng = np.random.default_rng(2026)
        r = 0.046875
        x = rng.uniform([0.0, 0.0], [1.0 - 2.1 * r, math.sqrt(3) / 2 - 2.1 * r], size=(40_000, 2)) + 1.05 * r
        theta = rng.uniform(0.0, 2 * math.pi, size=40_000)
        t = rng.uniform(-6e-4, 6e-4, size=40_000)
        y = x + (r * (1.0 + t))[:, None] * np.stack([np.cos(theta), np.sin(theta)], axis=1)
        d = np.sqrt(np.sum((x - y) ** 2, axis=1))
        margin = np.abs(d - r) / r
        bound = pp.cdist_rounding_margin(r, max_point_norm=_SURVEY_NORM, input_abs_error=2 * _U32 * _SURVEY_NORM)
        d32 = _emulated_cdist32(x, y).astype(np.float64)
        flips = (d32 <= np.float32(r)) != (d <= r)[None, :]
        self.assertTrue(flips.any())                                       # positive control
        self.assertFalse(flips[:, margin > bound].any())
        near = np.abs(d - r) <= 0.1 * r
        self.assertLess(float(np.max(np.abs(d32[:, near] - d[near]))) / r, bound)
        # Negative control: a bound that ignores the matmul cancellation (direct-difference
        # accuracy, a few u) is violated by the emulation.
        naive = 4 * _U32
        self.assertTrue(flips[:, margin > naive].any())

    def test_the_bound_covers_the_committed_float32_survey(self):
        # Second oracle: torch 2.6.0 float32 vs float64 graphs measured by the survey (Windows,
        # source 69740d1). The measured near-radius error never exceeds the bound, and no
        # flipping candidate has a margin above it.
        survey = json.loads((_ROOT / "results" / "2026-10-20_gino_radius_tie_survey_float32-graphs.json")
                            .read_text(encoding="utf-8"))["survey"]
        tie_free = [c for c in survey["candidates"] if c["tie_free_on_all"]]
        self.assertEqual(len(tie_free), 12)
        above = []
        for c in survey["candidates"]:
            bound = pp.cdist_rounding_margin(c["radius"], max_point_norm=_SURVEY_NORM,
                                             input_abs_error=_SURVEY_INPUT_ERROR)
            with self.subTest(latent=c["latent_resolution"], factor=c["radius_factor"]):
                self.assertLess(c["float32_error_near_radius"], bound)
                if c["float32_flips_total"] > 0:
                    self.assertLessEqual(c["min_relative_margin"], bound)
            if c["tie_free_on_all"] and c["min_relative_margin"] > bound:
                above.append((c["latent_resolution"], c["radius_factor"]))
        # Finding for the owner (spec/GINO_ADAPTER_PHASE1_v2.md, amendment 2026-10-21): no
        # tie-free candidate clears the order-independent bound; the largest ratio is (16, 1.5).
        self.assertEqual(above, [])
        ratios = {(c["latent_resolution"], c["radius_factor"]):
                  c["min_relative_margin"] / pp.cdist_rounding_margin(
                      c["radius"], max_point_norm=_SURVEY_NORM, input_abs_error=_SURVEY_INPUT_ERROR)
                  for c in tie_free}
        self.assertEqual(max(ratios, key=ratios.get), (16, 1.5))

    def test_stability_verdicts(self):
        self.assertEqual(pp.radius_graph_stability(2e-4, budget_relative=1e-4).status, "stable")
        equal = pp.radius_graph_stability(1e-4, budget_relative=1e-4)
        self.assertEqual(equal.status, "refused")                              # equality is not stable
        frozen = pp.radius_graph_stability(5e-5, budget_relative=1e-4, frozen_order_flips=0)
        self.assertEqual(frozen.status, "frozen_order_required")
        self.assertIn("pin", frozen.reason)
        self.assertEqual(pp.radius_graph_stability(5e-5, budget_relative=1e-4, frozen_order_flips=3).status,
                         "refused")
        # Equalita R3 F4: flips measured on the frozen order contradict a budget the margin
        # clears; that was "stable" (fail-open). A measurement against the budget is refused.
        contradicted = pp.radius_graph_stability(2e-4, budget_relative=1e-4, frozen_order_flips=3)
        self.assertEqual(contradicted.status, "refused")
        self.assertIn("contradict", contradicted.reason)
        # Equalita R4-F6: the boundary itself, a single measured flip, is a contradiction too
        # (a mutant "flips >= 2" kept every test above green).
        single = pp.radius_graph_stability(2e-4, budget_relative=1e-4, frozen_order_flips=1)
        self.assertEqual(single.status, "refused")
        self.assertIn("1 measured flips", single.reason)
        self.assertEqual(pp.radius_graph_stability(2e-4, budget_relative=1e-4, frozen_order_flips=0).status,
                         "stable")
        verdict = pp.radius_graph_stability(3e-4, budget_relative=1e-4)
        self.assertEqual(verdict.to_dict()["margin_over_budget"], 3e-4 / 1e-4)
        json.dumps(verdict.to_dict(), allow_nan=False)
        for name, args, kwargs in (("min_relative_margin", (float("nan"),), {"budget_relative": 1e-4}),
                                   ("budget_relative", (2e-4,), {"budget_relative": float("nan")}),
                                   ("min_relative_margin", (float("inf"),), {"budget_relative": 1e-4}),
                                   ("budget_relative", (2e-4,), {"budget_relative": 0.0}),
                                   ("min_relative_margin", (-1e-5,), {"budget_relative": 1e-4}),
                                   ("min_relative_margin", ("1",), {"budget_relative": 1e-4}),
                                   *(("frozen_order_flips", (2e-4,), {"budget_relative": 1e-4, "frozen_order_flips": f})
                                     for f in (-1, True, 0.0))):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaisesRegex((TypeError, ValueError), "^" + name):
                pp.radius_graph_stability(*args, **kwargs)
        for message, kwargs in (("^radius", {"radius": 0.0}), ("^radius", {"radius": float("nan")}),
                                ("^max_point_norm", {"max_point_norm": -1.0}),
                                ("^unit_roundoff", {"unit_roundoff": float("nan")}),
                                ("^input_abs_error", {"input_abs_error": -1e-9}),
                                ("gamma_6 is undefined", {"unit_roundoff": 0.2}),
                                ("gamma_6 is undefined", {"unit_roundoff": 1.0 / 6.0}),     # 6 u is exactly 1
                                ("can turn any edge into a non-edge", {"radius": 1e-4}),   # rounding swamps r^2
                                ("no margin below 1 guarantees", {"input_abs_error": 0.05}),
                                (r"no margin below 1 guarantees an exact decision \(got 1\.0\)",
                                 {"radius": 1.0, "unit_roundoff": 0.0, "input_abs_error": 1.0})):
            full = {"radius": 0.05, "max_point_norm": 1.0, **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex((TypeError, ValueError), message):
                pp.cdist_rounding_margin(full.pop("radius"), **full)

    def test_the_margin_is_the_larger_of_the_two_documented_boundaries(self):
        # Exact oracle: the two inequalities of the docstring, solved in 60-digit decimal arithmetic.
        import decimal
        with decimal.localcontext() as ctx:
            ctx.prec = 60
            for r, big_r, u, e_in in ((0.046875, 1.0, 2.0 ** -24, 0.0), (0.046875, 1.5, 2.0 ** -24, 1e-6),
                                      (0.5, 2.0, 2.0 ** -11, 0.01), (0.25, 0.25, 2.0 ** -53, 0.0),
                                      (0.5, 1e-4, 2.0 ** -11, 0.01)):       # here the outer boundary is the larger one
                rd, bd, ud, ed = (decimal.Decimal(v) for v in (r, big_r, u, e_in))
                eps = 6 * ud / (1 - 6 * ud) * (2 * bd) ** 2
                above = (ed + ((rd * (1 + ud) / (1 - ud)) ** 2 + eps).sqrt()) / rd - 1
                below = 1 - (((rd * (1 - ud) / (1 + ud)) ** 2 - eps).sqrt() - ed) / rd
                margin = pp.cdist_rounding_margin(r, max_point_norm=big_r, unit_roundoff=u, input_abs_error=e_in)
                with self.subTest(r=r, u=u):
                    self.assertEqual(above > below, big_r == 1e-4)
                    self.assertAlmostEqual(margin, float(max(above, below)), delta=4 * 2.0 ** -52)

    def test_the_verdict_says_what_was_measured(self):
        for margin, flips, status, detail in ((5e-5, None, "refused", "(no frozen order given)"),
                                              (5e-5, 2, "refused", "(2 flips on the frozen order)"),
                                              (1e-4, 3, "refused", "does not exceed the float budget"),
                                              (2e-4, None, "stable", "no flip within the budget"),
                                              (0.0, 0, "frozen_order_required", "which the run manifest must pin")):
            verdict = pp.radius_graph_stability(margin, budget_relative=1e-4, frozen_order_flips=flips)
            with self.subTest(margin=margin, flips=flips):
                self.assertEqual(verdict.to_dict(), {
                    "status": status, "min_relative_margin": margin, "budget_relative": 1e-4,
                    "margin_over_budget": margin / 1e-4, "reason": verdict.reason})
                self.assertIn(detail, verdict.reason)


class TestDigestStringsAreWholeStrings(unittest.TestCase):
    """HNT-R86-03 (issue #82, independently reproduced by cross-family GPT-6 R86/R87):
    `$` also matches before a final newline, so `"a" * 40 + "\\n"` passed as a git sha
    and a digest with a trailing newline entered the manifest."""

    def test_trailing_newline_is_refused_in_every_digest_field(self):
        for key, value in (("git_sha", "a" * 40 + "\n"), ("config_digest", "e" * 64 + "\n"),
                           ("metric_spec_sha256", "f" * 64 + "\n"),
                           ("datasets", {**_manifest_fields()["datasets"], "id": "d" * 64 + "\n"}),
                           ("preregistration", {**_manifest_fields()["preregistration"],
                                                "sha256": _manifest_fields()["preregistration"]["sha256"] + "\n"})):
            fields = _manifest_fields()
            fields[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(pp.RunManifestError, "must be a lowercase hex digest"):
                pp.build_run_manifest(fields)
        # source_revision() checks git's answer with the same pattern.
        self.assertIsNone(pp._HEX40.match("a" * 40 + "\n"))

    def test_valid_digests_still_pass(self):
        # Positive control: the same fields without the newline build a manifest.
        manifest = pp.build_run_manifest(_manifest_fields())
        self.assertEqual(manifest["git_sha"], "a" * 40)
        self.assertIsNotNone(pp._HEX64.match("0123456789abcdef" * 4))


def _v1_break_even(training, data, gino, baseline):
    """Independent oracle: the float evaluation of PHASE1_PROTOCOL_v1 section 6."""
    return int(math.ceil((training + data) / (baseline - gino)))


def _exact_break_even(training, data, gino, baseline):
    """Independent oracle: ceil of the exact quotient of the given binary64 values (decimal, 1500 digits)."""
    import decimal
    with decimal.localcontext() as ctx:
        ctx.prec = 1500
        q = (decimal.Decimal(training) + decimal.Decimal(data)) / (decimal.Decimal(baseline) - decimal.Decimal(gino))
        return int(q.to_integral_value(rounding=decimal.ROUND_CEILING))


class TestBreakEvenRange(unittest.TestCase):
    """HNT-R86-04 (issue #82, constructive oracle by cross-family GPT-6 R86/R87): finite
    inputs overflowed the float evaluation (sum or quotient -> inf), and ceil(inf) raised a
    raw OverflowError. Where the float evaluation is finite its result is unchanged."""

    def test_finite_inputs_whose_float_evaluation_overflows(self):
        for args in ((1e308, 1e308, 1.0, 2.0),          # training + data overflows
                     (1e300, 0.0, 5e-324, 1e-323),      # quotient overflows (subnormal saving)
                     (1.7e308, 0.0, 0.25, 0.5)):        # quotient just above the float range
            with self.subTest(args=args):
                q = pp.break_even_queries(*args)
                self.assertIsInstance(q, int)
                self.assertEqual(q, _exact_break_even(*args))

    def test_result_unchanged_where_the_float_evaluation_is_finite(self):
        rng = np.random.default_rng(80)
        for _ in range(2000):
            training, data = (float(v) for v in rng.uniform(0.0, 1e4, 2))
            gino = float(rng.uniform(1e-6, 1.0))
            baseline = gino + float(rng.uniform(1e-9, 1.0))
            if baseline <= gino:
                continue
            args = (training, data, gino, baseline)
            self.assertEqual(pp.break_even_queries(*args), _v1_break_even(*args), args)
        self.assertEqual(pp.break_even_queries(555.4, 71.0, 0.4, 1.0), 1044)  # float semantics kept


class TestIssue82Residuals(unittest.TestCase):
    """Issue #82 residual findings (Equalita round f1b54bc), fixed 2026-10-30."""

    # F-E5: section 8 "no function returns inf" was false for finite inputs near the limit.
    def test_iqm_of_huge_finite_values_is_finite(self):
        # finite and correct to rounding (a mean of three equal values is not exact even
        # in the normal range: np.mean([0.1] * 3) == 0.10000000000000002)
        for values, want in (([1e308] * 3, 1e308), ([1.7e308] * 5, 1.7e308),
                             ([1.7e308, 1.6e308, 1.5e308, 0.0, 1.0], 1.5e308 / 3 + 1.6e308 / 3)):
            got = pp.interquartile_mean(values)
            self.assertTrue(math.isfinite(got), values)
            self.assertTrue(math.isclose(got, want, rel_tol=8 * 2.0 ** -52), (values, got))

    def test_ordinary_values_are_unchanged_bit_for_bit(self):
        values = [0.1, 0.7, 0.3, 0.9, 0.5]
        self.assertEqual(pp.interquartile_mean(values), float(np.mean(np.sort(values)[1:4])))

    def test_median_latency_of_huge_durations_is_finite(self):
        clock = itertools.cycle([0.0, 1.5e308]).__next__
        protocol = pp.TimingProtocol(warmup=0, repeats=2, bootstrap_resamples=50)
        measured = pp.measure_latency(lambda: None, protocol, clock=clock)
        self.assertEqual(measured.median_s, 1.5e308)
        self.assertEqual((measured.ci_low_s, measured.ci_high_s), (1.5e308, 1.5e308))

    def test_bootstrap_of_huge_errors_is_finite(self):
        errors = np.full((5, 4), 1.7e308)
        summary = pp.paired_bootstrap_iqm(errors, sample_ids=[0, 1, 2, 3], n_resamples=20)[""]
        for value in (summary.point, summary.low, summary.high):
            self.assertTrue(math.isclose(value, 1.7e308, rel_tol=8 * 2.0 ** -52), value)

    def test_only_the_overflowing_rows_are_recomputed(self):
        # Codex on #93: one overflowing seed row must not rescale (and underflow) the others
        errors = np.array([[1e308] * 3] + [[5e-324] * 3] * 4)
        summary = pp.paired_bootstrap_iqm(errors, sample_ids=[0, 1, 2], n_resamples=20)[""]
        self.assertEqual(summary.point, 5e-324)
        rows = pp._finite_stat(np.mean, errors, axis=1)
        self.assertEqual(rows[1:].tolist(), [5e-324] * 4)
        self.assertTrue(math.isclose(rows[0], 1e308, rel_tol=8 * 2.0 ** -52))

    def test_the_rescue_holds_for_many_values_and_short_axes(self):
        # The scale follows the number of values that are summed: 4096 per row here, 1 along the other axis.
        largest = np.finfo(np.float64).max
        values = np.full((2, 4096), largest)
        self.assertEqual(pp._finite_stat(np.mean, values, axis=1).tolist(), [largest] * 2)
        self.assertEqual(float(pp._finite_stat(np.mean, values)), largest)
        self.assertEqual(float(pp._finite_stat(np.mean, np.full(1, largest))), largest)

    def test_quantile_of_opposite_huge_values_is_finite(self):
        low, high = pp._percentile_interval(np.array([-1.7e308, 1.7e308]), 0.95)
        self.assertTrue(math.isfinite(low) and math.isfinite(high))
        self.assertLess(low, high)

    # F-E3: a dirty tree is recorded, not hidden -- it had no manifest slot.
    def test_source_revision_fits_into_the_manifest(self):
        manifest = pp.build_run_manifest({**_manifest_fields(), **pp.source_revision()})
        self.assertIsInstance(manifest["worktree_dirty"], bool)

    def test_worktree_dirty_is_recorded_and_digested(self):
        clean = pp.build_run_manifest({**_manifest_fields(), "worktree_dirty": False})
        dirty = pp.build_run_manifest({**_manifest_fields(), "worktree_dirty": True})
        self.assertIs(dirty["worktree_dirty"], True)
        self.assertNotEqual(clean["manifest_sha256"], dirty["manifest_sha256"])
        self.assertNotIn("worktree_dirty", pp.build_run_manifest(_manifest_fields()))
        for bad in ("yes", 1, None):
            with self.assertRaisesRegex(pp.RunManifestError, "worktree_dirty must be a bool"):
                pp.build_run_manifest({**_manifest_fields(), "worktree_dirty": bad})

    # P3: break-even's baseline latency is the time_at_error of the equal-accuracy rule.
    def test_break_even_is_bound_to_the_equal_accuracy_rule(self):
        times, errors = [1.0, 2.0, 4.0], [0.4, 0.2, 0.1]
        self.assertEqual(pp.break_even_at_equal_accuracy(10.0, 0.0, 0.2, 1.0, times, errors),
                         pp.break_even_queries(10.0, 0.0, 1.0, 2.0))
        self.assertEqual(pp.break_even_at_equal_accuracy(10.0, 0.0, 0.2, 1.0, times, errors), 10)
        self.assertIsNone(pp.break_even_at_equal_accuracy(10.0, 0.0, 0.05, 1.0, times, errors))  # below floor
        self.assertIsNone(pp.break_even_at_equal_accuracy(10.0, 0.0, 0.5, 1.0, times, errors))  # above coarsest
        self.assertIsNone(pp.break_even_at_equal_accuracy(10.0, 0.0, 0.2, 3.0, times, errors))  # GINO slower
        # Both ends belong to the rule, and so does everything between a front point and the end next to it.
        for upper, gino, t_base in ((0.1, 1.0, 4.0), (0.4, 0.5, 1.0), (0.15, 1.0, None), (0.3, 0.5, None)):
            with self.subTest(upper=upper):
                t_base = pp.time_at_error(times, errors, upper) if t_base is None else t_base
                self.assertEqual(pp.break_even_at_equal_accuracy(10.0, 0.0, upper, gino, times, errors),
                                 pp.break_even_queries(10.0, 0.0, gino, t_base))
        # Codex on #93: an all-zero error table gives upper 0, below the floor -> None, not an error
        self.assertIsNone(pp.break_even_at_equal_accuracy(10.0, 0.0, 0.0, 1.0, times, errors))
        for bad in (-0.1, float("nan")):
            with self.assertRaisesRegex(ValueError, "^gino_upper_rel_l2 must be"):
                pp.break_even_at_equal_accuracy(10.0, 0.0, bad, 1.0, times, errors)

    # P3: documentation claims.
    def test_docs_name_the_real_dependencies_and_bootstrap(self):
        self.assertNotIn("numpy only", pp.__doc__)
        spec = (_ROOT / "spec" / "PHASE1_PROTOCOL_v1.md").read_text(encoding="utf-8")
        self.assertIn("pigeonhole bootstrap", spec)
        self.assertIn("10.1214/07-AOAS122", spec)



class TestSeedTUpper(unittest.TestCase):
    """Section 4b: a second opinion on the registered bound."""

    def test_it_is_the_t_interval_of_the_log_seed_means(self):
        means = np.array([1.0, 1.1, 0.9, 1.2, 0.8])
        logs = np.log(means)
        expected = math.exp(logs.mean() + 2.7764451051977987 * logs.std(ddof=1) / math.sqrt(5))
        self.assertAlmostEqual(pp.seed_t_upper(np.repeat(means[:, None], 40, axis=1)), expected, places=12)

    def test_unequal_samples_widen_it_and_agreeing_seeds_leave_only_them(self):
        row = np.array([0.5, 1.5] * 20)
        se = row.std(ddof=1) / math.sqrt(40)
        self.assertAlmostEqual(pp.seed_t_upper(np.tile(row, (5, 1))), math.exp(2.7764451051977987 * se), places=12)

    def test_the_quantile_holds_for_five_seeds_only_and_a_zero_seed_has_no_logarithm(self):
        for table in (np.ones((4, 10)), np.ones((5, 1)), np.zeros((5, 10))):
            with self.assertRaises(ValueError):
                pp.seed_t_upper(table)


class TestOodLoss(unittest.TestCase):
    """spec/PHASE1_PROTOCOL_v1.md section 4a."""

    def setUp(self):
        rng = np.random.default_rng(3)
        self.ref, self.new = rng.uniform(0.1, 0.2, (5, 12)), rng.uniform(0.1, 0.4, (5, 12))
        self.ids = list(range(100, 112))

    def test_a_constant_shift_has_no_uncertainty_when_paired(self):
        out = pp.ood_loss(self.ref, self.ref + 0.25, reference_ids=self.ids, shifted_ids=self.ids, n_resamples=200)
        self.assertTrue(out["paired_by_sample_id"])
        for key in ("loss", "low", "high"):
            self.assertAlmostEqual(out[key], 0.25, places=13)
        alone = pp.ood_loss(self.ref, self.ref + 0.25, reference_ids=self.ids, shifted_ids=range(500, 512),
                            n_resamples=200)
        self.assertFalse(alone["paired_by_sample_id"])
        self.assertGreater(alone["high"] - alone["low"], 1e-3)

    def test_the_interval_is_the_one_of_a_plain_loop(self):
        for shifted_ids in (self.ids, list(range(500, 512))):
            with self.subTest(paired=shifted_ids == self.ids):
                out = pp.ood_loss(self.ref, self.new, reference_ids=self.ids, shifted_ids=shifted_ids,
                                  n_resamples=50, seed=4)
                rng = pp._rng(4)
                rows, cols = rng.integers(0, 5, (50, 5)), rng.integers(0, 12, (50, 12))
                other = cols if shifted_ids == self.ids else rng.integers(0, 12, (50, 12))
                stats = [pp.interquartile_mean([self.new[s][c2].mean() for s in r])
                         - pp.interquartile_mean([self.ref[s][c1].mean() for s in r])
                         for r, c1, c2 in zip(rows, cols, other)]
                np.testing.assert_allclose([out["low"], out["high"]], np.percentile(stats, [2.5, 97.5]), rtol=1e-12)

    def test_the_points_are_the_ones_of_the_decision_statistic_and_a_gain_keeps_its_sign(self):
        out = pp.ood_loss(self.new, self.ref, reference_ids=self.ids, shifted_ids=self.ids, n_resamples=10)
        both = pp.paired_bootstrap_iqm({"a": self.new, "b": self.ref}, sample_ids={"a": self.ids, "b": self.ids},
                                       n_resamples=10)
        self.assertEqual((out["reference_iqm"], out["shifted_iqm"]), (both["a"].point, both["b"].point))
        self.assertLess(out["loss"], 0.0)

    def test_half_paired_ids_and_other_seeds_are_refused(self):
        for ids in (self.ids[::-1], list(range(105, 117))):
            with self.subTest(ids=ids), self.assertRaises(pp.PairingError):
                pp.ood_loss(self.ref, self.new, reference_ids=self.ids, shifted_ids=ids)
        with self.assertRaisesRegex(ValueError, "seeds"):
            pp.ood_loss(self.ref, self.new[:4], reference_ids=self.ids, shifted_ids=self.ids)


if __name__ == "__main__":
    unittest.main()
