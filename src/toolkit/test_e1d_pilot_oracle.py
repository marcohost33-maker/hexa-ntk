"""
test_e1d_pilot_oracle.py
========================
The pilot oracle of ADR-003 E1d (scripts/oracles/e1d_refinement_sensitivity_pilot.py) writes the
evidence the owner reads for E1d = A / B1 / B2 / B3 / C. Its own arithmetic (chord share, envelope and
attainment ratios, the mixture chord, the directions of the map, the block envelope with its own domain,
the timing-noise study, the distance from a lift, the cross-check against pilot r2, the re-reading of a
committed report) is pinned here against closed forms and against the committed
measurement, so that a change of the reading code that alters the evidence turns a test red.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_REPO = Path(__file__).resolve().parents[2]
_ORACLES = _REPO / "scripts" / "oracles"
if str(_ORACLES) not in sys.path:
    sys.path.insert(0, str(_ORACLES))

import numpy as np  # noqa: E402

import e1d_refinement_sensitivity_pilot as oracle  # noqa: E402

_COMMITTED = _REPO / "results" / "2026-12-04_e1d-refinement-sensitivity-pilot.json"
_STEPS = [1, 2, 4, 8, 16, 32, 64]
_T1 = [0.25 * 2 ** i for i in range(7)]          # 0.25 .. 16 s


def _rows(k1, k2, n=8):
    """Fourteen rows as the oracle stores them: the k = 1 block ("none") and the k = 2 block ("linear")."""
    return ([{"n_solve": n, "prolongation": "none", "steps": s, "median_wall_time_s": t, "mean_rel_l2": e}
             for s, (t, e) in zip(_STEPS, k1)]
            + [{"n_solve": 2 * n, "prolongation": "linear", "steps": s, "median_wall_time_s": t, "mean_rel_l2": e}
               for s, (t, e) in zip(_STEPS, k2)])


def _dominated():
    """k = 1 on the line 0.4 / t; every k = 2 point has the same error at twice the time."""
    return _rows([(t, 0.4 / t) for t in _T1], [(2 * t, 0.4 / t) for t in _T1])


def _f3():
    """ADR-003 F3: the k = 2 point (3.92 s, 0.156) is not dominated and lies above the k = 1 chord."""
    k2 = [(2 * t, 0.4 / t) for t in _T1]
    k2[3] = (3.92, 0.156)
    return _rows([(t, 0.4 / t) for t in _T1], k2)


def _f3_far():
    """The F3 point at twice its time, (7.84 s, 0.156): dominated by the k = 1 point (4 s, 0.1) as measured."""
    k2 = [(2 * t, 0.4 / t) for t in _T1]
    k2[3] = (7.84, 0.156)
    return _rows([(t, 0.4 / t) for t in _T1], k2)


def _mirror_far():
    """_f3_far with the blocks swapped: the far point belongs to k = 1 and lifts over the k = 2 front."""
    k1 = [(2 * t, 0.4 / t) for t in _T1]
    k1[3] = (7.84, 0.156)
    return _rows(k1, [(t, 0.4 / t) for t in _T1])


def _alternating():
    """Both blocks on the curve 0.4 / t at interleaved times: all 14 points on the front, blocks alternate."""
    return _rows([(t, 0.4 / t) for t in _T1], [(1.4 * t, 0.4 / (1.4 * t)) for t in _T1])


def _mixture_area(t0, e0, t1, e1):
    """Log-log area between the straight line and the power law through two points, by a quadrature of its own."""
    x = np.linspace(math.log(t0), math.log(t1), 200001)
    line = e0 + (e1 - e0) * (np.exp(x) - t0) / (t1 - t0)
    gap = np.log(line) - (math.log(e0) + (x - x[0]) * math.log(e1 / e0) / math.log(t1 / t0))
    return float(((gap[:-1] + gap[1:]) / 2.0 * np.diff(x)).sum()) / math.log(10.0) ** 2


def _scaled(rows, time_factor, error_factor):
    return [{**p, "median_wall_time_s": p["median_wall_time_s"] * time_factor,
             "mean_rel_l2": p["mean_rel_l2"] * error_factor} for p in rows]


# Where a chord lift is exactly 1 the maximum is a tie between knots, and which knot is named can move with
# the last bit of exp/log (seen between numpy 2.5.3 and 2.5.5 in CI): the place of a tie is no evidence.
_TIE_PLACES = frozenset({"error_ratio_at_time_s", "time_ratio_at_rel_l2"})


def _differs(read, stored, path="", rtol=1e-9):
    """First place where a stored reading does not come back, or None; the reading of today may hold more.

    Discrete fields (blocks, flags, counts, verdicts, None) must be equal; a float must agree to ``rtol``,
    because the last bit of a ratio depends on the numpy build. Stored inputs (times, errors) pass either way.
    """
    if isinstance(stored, dict):
        if not isinstance(read, dict):
            return path or "/"
        for key, value in stored.items():
            if key in _TIE_PLACES:
                continue
            if key not in read:
                return f"{path}/{key} (missing)"
            found = _differs(read[key], value, f"{path}/{key}", rtol)
            if found is not None:
                return found
        return None
    if isinstance(stored, list):
        if not isinstance(read, list) or len(read) != len(stored):
            return f"{path} (length)"
        for i, (a, b) in enumerate(zip(read, stored)):
            found = _differs(a, b, f"{path}[{i}]", rtol)
            if found is not None:
                return found
        return None
    if isinstance(stored, float) and not isinstance(stored, bool) and isinstance(read, float):
        return None if math.isclose(read, stored, rel_tol=rtol, abs_tol=0.0) else f"{path}: {read!r} != {stored!r}"
    return None if read == stored and type(read) is type(stored) else f"{path}: {read!r} != {stored!r}"


def _cross_block():
    """k = 1 saturates at (4 s, 0.1); k = 2 is dominated up to 5 s and reaches 0.05 at 9 s."""
    return _rows([(t, max(0.4 / t, 0.1)) for t in _T1],
                 list(zip([1.5, 2.0, 3.0, 5.0, 9.0, 17.0, 33.0], [1.0, 0.9, 0.8, 0.7, 0.05, 0.02, 0.015])))


class TestFront(unittest.TestCase):
    def test_a_dominated_block_leaves_the_front_alone(self):
        front = oracle._front(_dominated(), 8)
        self.assertEqual(front["front_blocks"], [1] * 7)
        self.assertEqual(front["chords_between_blocks"], [])
        self.assertEqual([front["chord_lifts"][k]["lifted"] for k in ("k=1", "k=2")], [False, False])
        self.assertEqual(front["chord_lifts"]["k=1"]["error_ratio_max"], 1.0)

    def test_the_f3_point_is_on_the_front_and_lifts_it(self):
        front = oracle._front(_f3(), 8)
        self.assertEqual(front["front_blocks"], [1, 1, 1, 1, 2, 1, 1, 1])
        self.assertEqual([(c["from"]["k"], c["to"]["k"]) for c in front["chords_between_blocks"]], [(1, 2), (2, 1)])
        lift = front["chord_lifts"]["k=1"]
        self.assertTrue(lift["lifted"])
        self.assertAlmostEqual(lift["error_ratio_max"], 0.156 / (0.4 / 3.92), places=12)
        self.assertEqual(lift["error_ratio_at_time_s"], 3.92)
        self.assertFalse(front["chord_lifts"]["k=2"]["lifted"])

    def test_the_chord_between_two_blocks_against_its_closed_form(self):
        front = oracle._front(_cross_block(), 8)
        self.assertEqual(front["front_blocks"], [1, 1, 1, 1, 1, 2, 2, 2])
        self.assertEqual(front["front_time_range_s"], [0.25, 33.0])
        (chord,) = front["chords_between_blocks"]
        self.assertEqual((chord["from"], chord["to"]), ({"k": 1, "time_s": 4.0, "rel_l2": 0.1},
                                                       {"k": 2, "time_s": 9.0, "rel_l2": 0.05}))
        self.assertAlmostEqual(chord["share_of_front_log_time_range"], math.log(9 / 4) / math.log(33 / 0.25), places=12)
        # Measured points only: 0.1 holds until 9 s, the chord falls to 0.05 there; the supremum 2 is not attained.
        self.assertTrue(1.99 < chord["attained_over_registered_max"] < 2.0)
        # Block envelope: the k = 1 floor 0.1 until the k = 2 chord (5 s, 0.7) -- (9 s, 0.05) falls below it.
        crossing = 5.0 * math.exp(math.log(0.1 / 0.7) / (math.log(0.05 / 0.7) / math.log(9 / 5)))
        closed = 0.1 / (0.1 * math.exp(math.log(0.5) / math.log(9 / 4) * math.log(crossing / 4.0)))
        self.assertTrue(4.0 < crossing < 9.0 and 1.7 < closed < 1.8)
        self.assertLessEqual(chord["block_envelope_over_registered_max"], closed + 1e-12)   # sampled, never above
        self.assertAlmostEqual(chord["block_envelope_over_registered_max"], closed, delta=2e-3)
        self.assertAlmostEqual(chord["block_envelope_over_registered_at_s"], crossing, delta=5e-3)
        self.assertEqual([front["chord_lifts"][k]["lifted"] for k in ("k=1", "k=2")], [False, False])
        self.assertEqual(chord["attained_over_registered_sup"], 2.0)       # e0 / e1, exact
        # Grid-free: the outcomes a context reading turns, as log-log area in square decades.
        d2 = math.log(10.0) ** 2
        # Block envelope: the triangle (4, 0.1), (crossing, 0.1), (9, 0.05).
        self.assertAlmostEqual(chord["block_envelope_band_area_decades2"],
                               math.log(crossing / 4.0) * math.log(2.0) / 2.0 / d2, delta=2e-5)
        # Measured points: one triangle ln(t1 / t0) ln(e0 / e1) / 2 per chord of the front.
        inside = (4 * math.log(2.0) ** 2 + math.log(17 / 9) * math.log(0.05 / 0.02)
                  + math.log(33 / 17) * math.log(0.02 / 0.015)) / 2.0 / d2
        between = math.log(9 / 4) * math.log(2.0) / 2.0 / d2
        area = front["attained_band_area_decades2"]
        self.assertAlmostEqual(area["inside_one_block"], inside, places=12)
        self.assertAlmostEqual(area["between_blocks"], between, places=12)
        self.assertAlmostEqual(area["total"], inside + between, places=12)

    def test_the_mixture_chord_against_its_closed_form(self):
        # The chord (4 s, 0.1) -- (9 s, 0.05): registered is the power law through both points, the mixture
        # of the two configurations over the samples the straight line e = a + b t through them.
        (chord,) = oracle._front(_cross_block(), 8)["chords_between_blocks"]
        slope = math.log(0.5) / math.log(9 / 4)              # exponent of the registered chord
        b = (0.05 - 0.1) / (9.0 - 4.0)
        a = 0.1 - b * 4.0
        peak = slope * a / (b * (1.0 - slope))               # d/dt ln(mixture / registered) = 0
        closed = (a + b * peak) / (0.1 * (peak / 4.0) ** slope)
        self.assertTrue(6.4 < peak < 6.5 and 1.135 < closed < 1.136)   # a mixture is at most 13.6 % above
        self.assertLessEqual(chord["mixture_over_registered_max"], closed + 1e-12)       # sampled, never above
        self.assertAlmostEqual(chord["mixture_over_registered_max"], closed, delta=1e-7)
        self.assertAlmostEqual(chord["mixture_over_registered_at_s"], peak, delta=5e-3)
        # Area between the two chords in square decades, against a quadrature the oracle does not share.
        x = np.linspace(math.log(4.0), math.log(9.0), 400001)
        gap = np.log(a + b * np.exp(x)) - (math.log(0.1) + slope * (x - x[0]))
        area = float(((gap[:-1] + gap[1:]) / 2.0 * np.diff(x)).sum()) / math.log(10.0) ** 2
        self.assertAlmostEqual(chord["mixture_band_area_decades2"], area, delta=1e-8)
        # The mixture line lies between the registered chord and the measured step: part of the triangle.
        triangle = math.log(9 / 4) * math.log(2.0) / 2.0 / math.log(10.0) ** 2
        self.assertTrue(0.0 < chord["mixture_band_area_decades2"] < triangle)
        # The registered value the gap is measured from is the protocol's own reading of the front.
        rows = _cross_block()
        times, errors = [p["median_wall_time_s"] for p in rows], [p["mean_rel_l2"] for p in rows]
        abscissae, log_gap = oracle._mixture_over_registered(4.0, 0.1, 9.0, 0.05)
        for i in (0, 700, 1998):
            t = float(abscissae[i])
            self.assertAlmostEqual(math.exp(log_gap[i]) * oracle.pp.error_at_time(times, errors, t), a + b * t,
                                   places=12)

    @staticmethod
    def _above_mixture(k1_chord):
        """Area of max(0, ln(envelope / mixture)) on (4 s, 0.1) -- (9 s, 0.05), by a quadrature of its own.

        The envelope is the smaller of the two in-block values: ``k1_chord`` and the k = 2 chords
        (3 s, 0.8) -- (5 s, 0.7) -- (9 s, 0.05) of ``_cross_block``.
        """
        def power(t0, e0, t1, e1, x):
            return e0 * (x / t0) ** (math.log(e1 / e0) / math.log(t1 / t0))
        x = np.exp(np.linspace(math.log(4.0), math.log(9.0), 400001))
        k2 = np.where(x >= 5.0, power(5.0, 0.7, 9.0, 0.05, x), power(3.0, 0.8, 5.0, 0.7, x))
        gap = np.maximum(np.log(np.minimum(k1_chord(power, x), k2) / (0.14 - 0.01 * x)), 0.0)
        return float(((gap[:-1] + gap[1:]) / 2.0 * np.diff(np.log(x))).sum()) / math.log(10.0) ** 2

    def test_the_envelope_band_above_the_mixture_line(self):
        # _cross_block: the k = 1 floor 0.1 is held behind 4 s, the mixture line falls from 0.1, and the k = 2
        # chord meets it only at 9 s. The envelope lies above the line on the whole chord, so the part above
        # it is the envelope band less the mixture band.
        (chord,) = oracle._front(_cross_block(), 8)["chords_between_blocks"]
        above = chord["block_envelope_above_mixture_area_decades2"]
        self.assertAlmostEqual(above, chord["block_envelope_band_area_decades2"] - chord["mixture_band_area_decades2"],
                               places=14)
        self.assertAlmostEqual(above, self._above_mixture(lambda power, x: np.full_like(x, 0.1)), delta=1e-7)
        self.assertGreater(above, 0.02)
        # A k = 1 point just behind the k = 2 front point, (9.5 s, 0.051), is dominated and leaves the front
        # alone, but the k = 1 chord to it runs below the mixture line: there a mixture does not beat the
        # envelope, and only the part above the line counts (the difference of the two bands is negative).
        rows = _cross_block()
        for p in rows:
            if p["n_solve"] == 8 and p["median_wall_time_s"] == 8.0:
                p["median_wall_time_s"], p["mean_rel_l2"] = 9.5, 0.051
        (dipped,) = oracle._front(rows, 8)["chords_between_blocks"]
        self.assertEqual((dipped["from"]["time_s"], dipped["to"]["time_s"]), (4.0, 9.0))
        self.assertEqual(dipped["mixture_band_area_decades2"], chord["mixture_band_area_decades2"])
        self.assertLess(dipped["block_envelope_band_area_decades2"], dipped["mixture_band_area_decades2"])
        above = dipped["block_envelope_above_mixture_area_decades2"]
        self.assertAlmostEqual(above, self._above_mixture(lambda power, x: power(4.0, 0.1, 9.5, 0.051, x)),
                               delta=1e-7)
        self.assertTrue(1e-4 < above < dipped["block_envelope_band_area_decades2"])

    def test_the_mixture_area_is_split_by_chord_type_and_free_of_units(self):
        front = oracle._front(_cross_block(), 8)
        mixture, attained = front["mixture_band_area_decades2"], front["attained_band_area_decades2"]
        (chord,) = front["chords_between_blocks"]
        self.assertAlmostEqual(mixture["between_blocks"], chord["mixture_band_area_decades2"], places=15)
        self.assertAlmostEqual(mixture["total"], mixture["between_blocks"] + mixture["inside_one_block"], places=15)
        for kind in ("between_blocks", "inside_one_block", "total"):
            self.assertTrue(0.0 < mixture[kind] < attained[kind], kind)
        # Four k = 1 chords are the same chord (time x 2, error / 2), then two k = 2 chords: six parts inside
        # one block, each by a quadrature the oracle does not share.
        inside = (4 * _mixture_area(1.0, 0.4, 2.0, 0.2) + _mixture_area(9.0, 0.05, 17.0, 0.02)
                  + _mixture_area(17.0, 0.02, 33.0, 0.015))
        self.assertAlmostEqual(mixture["inside_one_block"], inside, delta=1e-7)
        self.assertAlmostEqual(mixture["between_blocks"], _mixture_area(4.0, 0.1, 9.0, 0.05), delta=1e-7)
        # Seconds or milliseconds, another error scale: ratios only, the areas stay.
        scaled = oracle._front(_scaled(_cross_block(), 1e-3, 0.1), 8)
        for kind in ("between_blocks", "inside_one_block"):
            self.assertAlmostEqual(scaled["mixture_band_area_decades2"][kind], mixture[kind], places=10)
        self.assertAlmostEqual(scaled["chords_between_blocks"][0]["block_envelope_above_mixture_area_decades2"],
                               chord["block_envelope_above_mixture_area_decades2"], places=10)

    def test_a_front_that_changes_block_at_every_point(self):
        front = oracle._front(_alternating(), 8)
        self.assertEqual(front["front_blocks"], [1, 2] * 7)
        chords = front["chords_between_blocks"]
        self.assertEqual(len(chords), 13)
        mixture = front["mixture_band_area_decades2"]
        self.assertEqual(mixture["inside_one_block"], 0.0)
        self.assertAlmostEqual(mixture["between_blocks"], sum(c["mixture_band_area_decades2"] for c in chords),
                               places=14)
        # time x 1.4 and x 2 / 1.4 in turn on the curve 0.4 / t: seven chords of the one kind, six of the other
        self.assertAlmostEqual(mixture["between_blocks"], 7 * _mixture_area(1.0, 0.4, 1.4, 0.4 / 1.4)
                               + 6 * _mixture_area(1.4, 0.4 / 1.4, 2.0, 0.2), delta=1e-7)

    def test_the_part_above_the_line_shrinks_when_mean_times_exceed_the_medians(self):
        # Mean time = f x median for both points: the mixture line moves right by f. On _cross_block the
        # envelope is the k = 1 floor 0.1 up to 7.71 s and the k = 2 chord (5 s, 0.7) -- (9 s, 0.05) behind it.
        (chord,) = oracle._front(_cross_block(), 8)["chords_between_blocks"]
        shifted = chord["block_envelope_above_mixture_if_mean_over_median"]
        self.assertEqual(list(shifted), ["1.05", "1.1", "1.25"])
        self.assertEqual(oracle.MIXTURE_MEAN_OVER_MEDIAN, (1.05, 1.1, 1.25))
        x = np.exp(np.linspace(math.log(4.0), math.log(9.0), 400001))
        envelope = np.minimum(0.1, 0.7 * (x / 5.0) ** (math.log(0.05 / 0.7) / math.log(9.0 / 5.0)))
        previous = chord["block_envelope_above_mixture_area_decades2"]
        for f in (1.05, 1.1, 1.25):
            line = 0.1 - 0.01 * (np.maximum(x / f, 4.0) - 4.0)
            gap = np.where(x / f >= 4.0, np.maximum(np.log(envelope / line), 0.0), 0.0)
            area = float(((gap[:-1] + gap[1:]) / 2.0 * np.diff(np.log(x))).sum()) / math.log(10.0) ** 2
            self.assertAlmostEqual(shifted[str(f)], area, delta=2e-6)
            self.assertTrue(0.0 < shifted[str(f)] < previous, f)
            previous = shifted[str(f)]

    @staticmethod
    def _with_means(rows, ratio):
        """The rows with a mean time per point: ``ratio(point)`` times its median."""
        return [{**p, "mean_wall_time_s": p["median_wall_time_s"] * ratio(p)} for p in rows]

    @staticmethod
    def _band_on_cross_block(reach, start, below=False):
        """Items 10 and 11 on _cross_block by a quadrature of their own: the part of the band between the
        registered chord (4 s, 0.1) -- (9 s, 0.05) and the envelope that lies above ``reach(x)``, from ``start``
        on; with ``below`` the log-log area where ``reach`` lies below the registered chord instead."""
        x = np.exp(np.linspace(math.log(4.0), math.log(9.0), 400001))
        envelope = np.minimum(0.1, 0.7 * (x / 5.0) ** (math.log(0.05 / 0.7) / math.log(9.0 / 5.0)))
        registered = 0.1 * (x / 4.0) ** (math.log(0.5) / math.log(2.25))
        r = reach(x)
        gap = np.log(registered / r) if below else np.log(envelope / np.maximum(r, registered))
        gap = np.where(x >= start, np.maximum(gap, 0.0), 0.0)
        return float(((gap[:-1] + gap[1:]) / 2.0 * np.diff(np.log(x))).sum()) / math.log(10.0) ** 2

    @classmethod
    def _above_line_at_means(cls, m0, m1, below=False):
        """Item 10: the best mixture of (m0, 0.1) and (m1, 0.05) with mean time at most x -- the line between
        them, 0.05 behind m1, nothing before m0; for m1 <= m0 the point (m1, 0.05) alone, from m1 on."""
        if m1 > m0:
            return cls._band_on_cross_block(lambda x: 0.1 - 0.05 * (np.clip(x, m0, m1) - m0) / (m1 - m0), m0, below)
        return cls._band_on_cross_block(lambda x: np.full_like(x, 0.05), m1, below)

    def test_the_line_at_the_measured_mean_times(self):
        # Item 10 (v5). Every mean f x its median is item 7's assumption at f: the same number, and at f = 1
        # the part above the line at the medians. Without means there is nothing to read.
        (plain,) = oracle._front(_cross_block(), 8)["chords_between_blocks"]
        self.assertIsNone(plain["block_envelope_above_mixture_at_measured_means"])
        for f in (1.0, *oracle.MIXTURE_MEAN_OVER_MEDIAN):
            (chord,) = oracle._front(self._with_means(_cross_block(), lambda p, f=f: f), 8)["chords_between_blocks"]
            measured = chord["block_envelope_above_mixture_at_measured_means"]
            with self.subTest(f=f):
                self.assertEqual(measured["line_degenerate"], False)
                self.assertEqual([round(r, 12) for r in measured["mean_over_median"]], [f, f])
                expected = (chord["block_envelope_above_mixture_area_decades2"] if f == 1.0
                            else chord["block_envelope_above_mixture_if_mean_over_median"][str(f)])
                # the same number up to the quadrature where the budget starts (f * 4 s): item 7 drops the
                # abscissae before it, items 10 and 11 insert the start as a node (an O(h^2) difference)
                self.assertAlmostEqual(measured["area_decades2"], expected, delta=1e-12 if f == 1.0 else 1e-7)
                self.assertAlmostEqual(measured["area_decades2"], self._above_line_at_means(4.0 * f, 9.0 * f),
                                       delta=2e-6)
                # a line with f >= 1 never lies below the registered chord (only rounding at the chord's ends)
                self.assertLess(measured["mixture_below_registered_area_decades2"], 1e-15)
        # Other items do not move with the means: they read medians.
        with_means = oracle._front(self._with_means(_cross_block(), lambda p: 1.3), 8)
        without = oracle._front(_cross_block(), 8)
        for key in ("front_blocks", "chord_lifts", "attained_band_area_decades2", "mixture_band_area_decades2"):
            self.assertEqual(with_means[key], without[key], key)

    def test_two_different_ratios_and_a_mean_below_the_median(self):
        # The k = 1 front point (4 s) costs 1.05 x its median on average, the k = 2 point (9 s) 1.1 x: the line
        # runs from (4.2, 0.1) to (9.9, 0.05), and left of 4.2 s no mixture of the two has so small a mean time.
        # A mean below the median (0.95 x) moves the line left: it ends at 8.55 s, and behind it the k = 2 point
        # alone (0.05) is the best within the budget. (1.25, 0.98) failed the first draft in CI: it cut the band
        # off at 8.82 s, a jump the 2000 sampled abscissae missed by 2.3e-6; the budget has no jump there.
        for r0, r1 in ((1.05, 1.1), (0.95, 0.95), (1.25, 0.98)):
            rows = self._with_means(_cross_block(), lambda p: r0 if p["n_solve"] == 8 else r1)
            (chord,) = oracle._front(rows, 8)["chords_between_blocks"]
            measured = chord["block_envelope_above_mixture_at_measured_means"]
            with self.subTest(r0=r0, r1=r1):
                self.assertTrue(math.isfinite(measured["area_decades2"]))
                # a float, not a numpy scalar: the start inside a cell printed as np.float64(...) in the log
                self.assertIs(type(measured["area_decades2"]), float)
                self.assertAlmostEqual(measured["area_decades2"], self._above_line_at_means(4.0 * r0, 9.0 * r1),
                                       delta=2e-6)
                self.assertGreater(measured["area_decades2"], 0.0)
                self.assertLessEqual(measured["area_decades2"], chord["block_envelope_band_area_decades2"] + 1e-12)
                # a mean below its median moves the line left, and there it can cross the registered chord
                below = measured["mixture_below_registered_area_decades2"]
                self.assertAlmostEqual(below, self._above_line_at_means(4.0 * r0, 9.0 * r1, below=True), delta=2e-6)
                if r0 >= 1.0 and r1 >= 1.0:
                    self.assertLess(below, 1e-15)
                else:
                    self.assertGreater(below, 1e-5)          # 5.3e-5 for (1.25, 0.98): 0.05 behind 8.82 s
        # No line through the points: the slower front point costs as much or less on average than the faster,
        # so it alone (0.05) is the best mixture from its mean time on -- here on the whole chord.
        areas = []
        for mean in (4.0, 3.0):
            rows = self._with_means(_cross_block(), lambda p: 1.0)
            for p in rows:
                if p["median_wall_time_s"] == 9.0:
                    p["mean_wall_time_s"] = mean
            (chord,) = oracle._front(rows, 8)["chords_between_blocks"]
            measured = chord["block_envelope_above_mixture_at_measured_means"]
            with self.subTest(mean=mean):
                self.assertEqual((measured["mean_over_median"], measured["line_degenerate"]),
                                 ([1.0, mean / 9.0], True))
                self.assertAlmostEqual(measured["area_decades2"], self._above_line_at_means(4.0, mean), delta=2e-6)
                areas.append(measured["area_decades2"])
        self.assertEqual(areas[0], areas[1])
        # 0.05 lies below the registered chord all along it: the whole band lies above the mixture, and the depth
        # below the chord is the log-log triangle ln(9 / 4) ln(0.1 / 0.05) / 2, apart (the first v5 draft added
        # it to the band and gave more than the band)
        self.assertAlmostEqual(areas[0], chord["block_envelope_band_area_decades2"], delta=1e-10)
        self.assertAlmostEqual(measured["mixture_below_registered_area_decades2"],
                               math.log(9.0 / 4.0) * math.log(2.0) / 2.0 / math.log(10.0) ** 2, delta=1e-12)

    def test_the_mixture_hull_of_all_points(self):
        # Item 11: indices of the lower convex hull from the fastest point to the most accurate one.
        hull = oracle._mixture_hull
        self.assertEqual(hull([1.0, 2.0, 4.0], [1.0, 0.5, 0.3]), [0, 1, 2])          # convex, all kept
        self.assertEqual(hull([1.0, 2.0, 3.0], [1.0, 0.8, 0.2]), [0, 2])             # above the chord: dropped
        self.assertEqual(hull([1.0, 2.0, 3.0], [0.9, 0.6, 0.3]), [0, 2])             # on the chord: no vertex
        self.assertEqual(hull([1.0, 2.0, 3.0], [1.0, 0.5, 0.6]), [0, 1])             # behind the most accurate
        self.assertEqual(hull([2.0, 1.0, 1.0], [0.5, 1.0, 2.0]), [1, 0])             # unsorted, a tie in time
        self.assertEqual(hull([3.0], [0.1]), [0])
        # On _cross_block with mean = median the hull is the median front, and every vertex says so.
        rows = self._with_means(_cross_block(), lambda p: 1.0)
        front = oracle._front(rows, 8)
        vertices = front["mixture_hull_at_measured_means"]
        self.assertEqual([(v["k"], v["mean_wall_time_s"], v["rel_l2"]) for v in vertices],
                         [(1, 0.25, 1.6), (1, 0.5, 0.8), (1, 1.0, 0.4), (1, 2.0, 0.2), (1, 4.0, 0.1), (2, 9.0, 0.05),
                          (2, 17.0, 0.02), (2, 33.0, 0.015)])
        self.assertTrue(all(v["on_median_front"] for v in vertices))
        self.assertEqual([v["steps"] for v in vertices], [1, 2, 4, 8, 16, 16, 32, 64])
        (chord,) = front["chords_between_blocks"]
        self.assertAlmostEqual(chord["block_envelope_above_mixture_hull_at_measured_means_area_decades2"],
                               chord["block_envelope_above_mixture_at_measured_means"]["area_decades2"], delta=1e-12)
        self.assertLess(chord["mixture_hull_below_registered_at_measured_means_area_decades2"], 1e-15)
        plain = oracle._front(_cross_block(), 8)
        self.assertIsNone(plain["mixture_hull_at_measured_means"])
        for key in ("block_envelope_above_mixture_hull_at_measured_means_area_decades2",
                    "mixture_hull_below_registered_at_measured_means_area_decades2"):
            self.assertIsNone(plain["chords_between_blocks"][0][key])

    @classmethod
    def _above_hull(cls, vertices, below=False):
        """Item 11: the hull through ``vertices``, flat behind the last one, nothing before the first."""
        return cls._band_on_cross_block(lambda x: np.interp(x, [v[0] for v in vertices], [v[1] for v in vertices]),
                                        vertices[0][0], below)

    def test_the_hull_reaches_below_the_neighbours_line(self):
        # The k = 2 point of 17 s (error 0.02) costs 8 s on average: by medians it is the front point after the
        # chord, by means it lies before the chord's end, and the hull (4, 0.1) -- (8, 0.02) -- (33, 0.015) runs
        # far below the line of the chord's two points (4, 0.1) -- (9, 0.05).
        rows = self._with_means(_cross_block(), lambda p: 1.0)
        for p in rows:
            if p["median_wall_time_s"] == 17.0:
                p["mean_wall_time_s"] = 8.0
        front = oracle._front(rows, 8)
        (chord,) = front["chords_between_blocks"]
        hull_area = chord["block_envelope_above_mixture_hull_at_measured_means_area_decades2"]
        neighbours = chord["block_envelope_above_mixture_at_measured_means"]["area_decades2"]
        self.assertAlmostEqual(neighbours, chord["block_envelope_above_mixture_area_decades2"], delta=1e-12)
        vertices = [(0.25, 1.6), (0.5, 0.8), (1.0, 0.4), (2.0, 0.2), (4.0, 0.1), (8.0, 0.02), (33.0, 0.015)]
        self.assertEqual([(v["mean_wall_time_s"], v["rel_l2"]) for v in front["mixture_hull_at_measured_means"]],
                         vertices)
        self.assertEqual([v["on_median_front"] for v in front["mixture_hull_at_measured_means"]], [True] * 7)
        self.assertAlmostEqual(hull_area, self._above_hull(vertices), delta=2e-6)
        # The hull falls below the registered chord just behind 4 s: all of the band but a sliver near 4 s lies
        # above it (99.98 %), against 70 % for the neighbours' line; the depth below the chord is apart. The
        # first v5 draft counted that depth into the band and gave 2.2 times the band here.
        band = chord["block_envelope_band_area_decades2"]
        self.assertTrue(0.999 * band < hull_area <= band + 1e-12, (hull_area, band))
        self.assertTrue(0.69 * band < neighbours < 0.71 * band, (neighbours, band))
        self.assertAlmostEqual(chord["mixture_hull_below_registered_at_measured_means_area_decades2"],
                               self._above_hull(vertices, below=True), delta=2e-6)
        self.assertGreater(chord["mixture_hull_below_registered_at_measured_means_area_decades2"], 1e-3)
        # A hull that starts behind the chord's start: only the accurate k = 2 points are cheap on average
        # (9, 17, 33 s cost 7, 17, 33 s), everything else 100 s. Left of 7 s no mixture has that mean time:
        # nothing is counted there, although the hull's first error (0.05) lies far below the envelope.
        rows = self._with_means(_cross_block(), lambda p: 1.0)
        for p in rows:
            p["mean_wall_time_s"] = {9.0: 7.0, 17.0: 17.0, 33.0: 33.0}.get(p["median_wall_time_s"], 100.0)
        front = oracle._front(rows, 8)
        (chord,) = front["chords_between_blocks"]
        hull = front["mixture_hull_at_measured_means"]
        self.assertEqual([(v["mean_wall_time_s"], v["on_median_front"]) for v in hull],
                         [(7.0, True), (17.0, True), (33.0, True)])
        self.assertTrue(chord["block_envelope_above_mixture_at_measured_means"]["line_degenerate"])   # 100 s, then 7 s
        # the pair alone: (7 s, 0.05) from 7 s on; the hull reaches lower, on the line towards (17 s, 0.02)
        self.assertAlmostEqual(chord["block_envelope_above_mixture_at_measured_means"]["area_decades2"],
                               self._above_hull([(7.0, 0.05)]), delta=2e-6)
        self.assertAlmostEqual(chord["block_envelope_above_mixture_hull_at_measured_means_area_decades2"],
                               self._above_hull([(7.0, 0.05), (17.0, 0.02), (33.0, 0.015)]), delta=2e-6)
        self.assertAlmostEqual(chord["block_envelope_above_mixture_at_measured_means"]
                               ["mixture_below_registered_area_decades2"],
                               self._above_hull([(7.0, 0.05)], below=True), delta=2e-6)
        self.assertAlmostEqual(chord["mixture_hull_below_registered_at_measured_means_area_decades2"],
                               self._above_hull([(7.0, 0.05), (17.0, 0.02), (33.0, 0.015)], below=True), delta=2e-6)
        # Never below the neighbours' part: the hull lies under every mixture of two points (seeded draws). Exact
        # also for the quadrature where the pair's line exists (mean1 > mean0): its integrand is 0 before mean0.
        # Where it does not, both are O(h^2) quadratures of a jump at different places; the tests above pin those.
        rng = np.random.default_rng(20261210)
        compared = 0
        for fixture, draws in ((_cross_block, 25), (_f3, 25), (_alternating, 4)):     # 13 chords each: few draws
            for _ in range(draws):
                ratios = rng.uniform(0.8, 1.5, size=14)
                rows = [{**p, "mean_wall_time_s": p["median_wall_time_s"] * r} for p, r in zip(fixture(), ratios)]
                for chord in oracle._front(rows, 8)["chords_between_blocks"]:
                    pair = chord["block_envelope_above_mixture_at_measured_means"]
                    hull_band = chord["block_envelope_above_mixture_hull_at_measured_means_area_decades2"]
                    if fixture is _cross_block:
                        # no part of the band is larger than the band (same abscissae). Only where the envelope
                        # never lies below the registered chord: on _f3 and _alternating it does on some chords,
                        # their band's signed area is negative there (none of the 44 measured chords, 2026-12-10)
                        self.assertLessEqual(hull_band, chord["block_envelope_band_area_decades2"] + 1e-12)
                    if not pair["line_degenerate"]:
                        compared += 1
                        self.assertGreaterEqual(hull_band, pair["area_decades2"] - 1e-12)
                        self.assertGreaterEqual(
                            chord["mixture_hull_below_registered_at_measured_means_area_decades2"],
                            pair["mixture_below_registered_area_decades2"] - 1e-12)
        self.assertGreater(compared, 60)

    def test_a_front_of_one_block_has_no_area_between_blocks(self):
        area = oracle._front(_dominated(), 8)["attained_band_area_decades2"]
        self.assertEqual(area["between_blocks"], 0.0)
        self.assertAlmostEqual(area["total"], 6 * math.log(2.0) ** 2 / 2.0 / math.log(10.0) ** 2, places=12)

    def test_only_the_five_preregistered_pairs_are_registered(self):
        pairs = {(d, n): oracle._registered_pair(d, n) for d in ("triangle_dirichlet", "torus_periodic")
                 for n in (16, 32, 64, 128)}
        self.assertEqual(pairs, {("triangle_dirichlet", 16): "resolution_ood", ("triangle_dirichlet", 32): "id",
                                 ("triangle_dirichlet", 64): "resolution_ood",
                                 ("triangle_dirichlet", 128): "resolution_ood",
                                 ("torus_periodic", 16): None, ("torus_periodic", 32): "composite_ood",
                                 ("torus_periodic", 64): None, ("torus_periodic", 128): None})


class TestDecisionMap(unittest.TestCase):
    def one_cell(self, rows, latency, upper):
        with mock.patch.object(oracle, "MAP_LATENCIES", (latency,)), mock.patch.object(oracle, "MAP_UPPERS", (upper,)):
            return oracle._decision_map(rows, 8)

    def test_the_registered_grid(self):
        self.assertEqual((len(oracle.MAP_LATENCIES), len(oracle.MAP_UPPERS)), (51, 46))
        self.assertAlmostEqual(oracle.MAP_LATENCIES[0], 1e-4, places=18)
        self.assertAlmostEqual(oracle.MAP_LATENCIES[-1], 10.0, places=12)
        self.assertAlmostEqual(oracle.MAP_UPPERS[0], 1e-5, places=18)
        self.assertAlmostEqual(oracle.MAP_UPPERS[-1], 10.0 ** -0.5, places=12)

    def test_a_guard_that_strikes_the_f3_claim_is_counted_as_removing(self):
        cell = self.one_cell(_f3(), 3.92, 0.153)        # registered advantage on the lifted front, H0 on k = 1
        self.assertEqual(cell["counts"], {"cells": 1, "registered_advantage": 1, "registered_evaluable_any_rule": 1,
                                          "not_interpolation_robust": 1, "registered_lifted_at_gino_latency": 1,
                                          "not_robust_on_chord_between_blocks": 1, "not_robust_inside_one_block": 0})
        for guard in ("reference_or_all", "every_front"):
            self.assertEqual(cell["per_reading"][guard], {"removes_claim": 1, "adds_claim": 0})
        self.assertEqual(cell["first_disagreement"]["every_front"],
                         {"latency_s": 3.92, "upper_rel_l2": 0.153, "registered": "advantage", "reading": "H0"})

    def test_a_context_reading_that_turns_h0_is_counted_as_adding(self):
        # At 7.7 s the registered chord reads about 0.057, the block envelope and the measured points 0.1.
        cell = self.one_cell(_cross_block(), 7.7, 0.08)
        self.assertEqual(cell["counts"], {"cells": 1, "registered_advantage": 0, "registered_evaluable_any_rule": 1,
                                          "not_interpolation_robust": 1, "registered_lifted_at_gino_latency": 0,
                                          "not_robust_on_chord_between_blocks": 1, "not_robust_inside_one_block": 0})
        self.assertEqual(cell["per_reading"], {"reference_or_all": {"removes_claim": 0, "adds_claim": 0},
                                               "every_front": {"removes_claim": 0, "adds_claim": 0},
                                               "block_envelope": {"removes_claim": 0, "adds_claim": 1},
                                               "attained_points": {"removes_claim": 0, "adds_claim": 1}})

    def test_a_step_inside_one_block_is_counted_there(self):
        # One block on the front. At 3 s the chord (2 s, 0.2) -- (4 s, 0.1) reads 0.133, the measured points 0.2:
        # a bound of 0.17 is H0 on the registered front and on the block envelope, advantage on the points.
        cell = self.one_cell(_dominated(), 3.0, 0.17)
        self.assertEqual((cell["counts"]["not_interpolation_robust"], cell["counts"]["not_robust_inside_one_block"],
                          cell["counts"]["not_robust_on_chord_between_blocks"]), (1, 1, 0))
        self.assertEqual((cell["per_reading"]["block_envelope"]["adds_claim"],
                          cell["per_reading"]["attained_points"]["adds_claim"]), (0, 1))

    def test_the_envelope_with_its_own_domain_adds_the_two_extrapolations(self):
        # _cross_block in units that put the front inside the map: times 2.5 ms .. 0.33 s, errors 0.16 .. 0.0015.
        # Behind the slowest front point the floor 0.0015 is held: 15 latencies above 0.33 s x 22 bounds below
        # 0.0015. Above the coarsest error 0.16 the fastest point suffices: 14 latencies below 2.5 ms x 3 bounds
        # above 0.16. The registered rule evaluates neither (no extrapolation).
        self.assertEqual((sum(t > 0.33 for t in oracle.MAP_LATENCIES), sum(u < 0.0015 for u in oracle.MAP_UPPERS),
                          sum(t < 0.0025 for t in oracle.MAP_LATENCIES), sum(u > 0.16 for u in oracle.MAP_UPPERS)),
                         (15, 22, 14, 3))
        read = oracle._decision_map(_scaled(_cross_block(), 0.01, 0.1), 8)
        own = read["block_envelope_own_domain"]
        inside = read["per_reading"]["block_envelope"]["adds_claim"]
        self.assertGreater(inside, 0)
        self.assertEqual(own, {"removes_claim": 0, "adds_claim": inside + 330 + 42,
                               "adds_in_registered_domain": inside,
                               "adds_runtime_rule_behind_slowest_front_point": 330,
                               "adds_accuracy_rule_above_coarsest_front_error": 42})

    def test_one_cell_of_each_extrapolation(self):
        behind = self.one_cell(_cross_block(), 40.0, 0.01)        # slower than 33 s, below the floor 0.015
        self.assertEqual((behind["counts"]["registered_evaluable_any_rule"],
                          behind["block_envelope_own_domain"]["adds_runtime_rule_behind_slowest_front_point"],
                          behind["block_envelope_own_domain"]["adds_claim"]), (0, 1, 1))
        above = self.one_cell(_cross_block(), 0.2, 2.0)           # faster than 0.25 s, above the coarsest 1.6
        self.assertEqual((above["counts"]["registered_evaluable_any_rule"],
                          above["block_envelope_own_domain"]["adds_accuracy_rule_above_coarsest_front_error"],
                          above["block_envelope_own_domain"]["adds_claim"]), (0, 1, 1))
        for latency, upper in ((40.0, 0.02), (0.3, 2.0)):          # the same two corners without a claim
            quiet = self.one_cell(_cross_block(), latency, upper)["block_envelope_own_domain"]
            self.assertEqual(set(quiet.values()), {0}, (latency, upper))
        # Inside the registered domain the envelope's claim is the context reading's, counted once.
        inside = self.one_cell(_cross_block(), 7.7, 0.08)["block_envelope_own_domain"]
        self.assertEqual((inside["adds_claim"], inside["adds_in_registered_domain"]), (1, 1))
        # A registered claim the envelope does not grant: the F3 point lifts the front over the k = 1 block.
        struck = self.one_cell(_f3(), 3.92, 0.153)["block_envelope_own_domain"]
        self.assertEqual((struck["removes_claim"], struck["adds_claim"]), (1, 0))

    def test_a_claim_the_two_extrapolations_do_not_explain_fails_the_check(self):
        rows = _scaled(_cross_block(), 0.01, 0.1)
        measured = oracle._decision_map(rows, 8)

        def classified(**shift):
            changed = copy.deepcopy(measured)
            for key, by in shift.items():
                changed["block_envelope_own_domain"][key] += by
            with mock.patch.object(oracle, "_decision_map", return_value=changed), \
                    mock.patch.object(oracle, "_lift_margin", return_value={}), \
                    mock.patch.object(oracle, "PERTURBATION_DRAWS", 2):
                read = oracle._read_case("triangle_dirichlet", 8, rows, dataset_seed=1, sample_ids=[900100],
                                         dataset_sha256="0" * 64)
            return read["checks"]["own_domain_claims_are_classified"]
        self.assertIs(classified(), True)
        self.assertIs(classified(adds_claim=1), False)                       # a claim in neither extrapolation
        # a claim inside the registered domain that the context reading does not have
        self.assertIs(classified(adds_claim=1, adds_in_registered_domain=1), False)
        # the sum alone is not the check: one region more, the registered domain one less
        self.assertIs(classified(adds_in_registered_domain=-1, adds_runtime_rule_behind_slowest_front_point=1), False)

    def test_a_cell_every_reading_agrees_on_is_robust(self):
        cell = self.one_cell(_dominated(), 3.0, 0.5)     # the baseline reads 0.133 at 3 s on every reading
        self.assertEqual((cell["counts"]["not_interpolation_robust"], cell["counts"]["registered_advantage"]), (0, 0))
        self.assertEqual(set(cell["first_disagreement"].values()), {None})


class TestTimePerturbation(unittest.TestCase):
    def test_the_same_points_give_the_same_counts(self):
        first = oracle._time_perturbation(_dominated(), 8, "triangle_dirichlet", draws=40)
        self.assertEqual(first, oracle._time_perturbation(_dominated(), 8, "triangle_dirichlet", draws=40))
        self.assertEqual([r["factor"] for r in first["factors"]], [1.1, 1.25, 1.5, 2.0, 4.0])
        self.assertEqual((first["draws"], first["seed"]), (40, oracle.PERTURBATION_SEED))

    def test_a_lift_that_is_measured_stays_under_negligible_noise(self):
        study = oracle._time_perturbation(_f3(), 8, "triangle_dirichlet", factors=(1.000001,), draws=25)
        self.assertEqual(study["factors"], [{"factor": 1.000001, "draws_lifted_over": {"k=1": 25, "k=2": 0},
                                             "draws_lifted_over_any": 25, "draws_front_blocks_unchanged": 25}])
        self.assertEqual((study["largest_factor_without_lift"], study["smallest_factor_with_lift"]), (None, 1.000001))

    def test_a_dominated_block_needs_a_factor_above_root_two(self):
        # A k = 2 point (2 t, 0.4 / t) leaves the dominated region only below t: both times must move, the
        # k = 2 time down and the k = 1 time up, by a combined factor of 2, so no draw up to 1.25 can lift.
        study = oracle._time_perturbation(_dominated(), 8, "triangle_dirichlet", draws=300)
        by_factor = {r["factor"]: r["draws_lifted_over_any"] for r in study["factors"]}
        self.assertEqual((by_factor[1.1], by_factor[1.25]), (0, 0))
        self.assertGreater(by_factor[4.0], 0)             # the noise does reach the measurement: a positive control
        self.assertGreaterEqual(study["largest_factor_without_lift"], 1.25)
        unchanged = {r["factor"]: r["draws_front_blocks_unchanged"] for r in study["factors"]}
        self.assertEqual((unchanged[1.1], unchanged[1.25]), (300, 300))     # no k = 2 point can enter the front
        self.assertLess(unchanged[4.0], 300)
        self.assertLess(study["largest_factor_without_lift"], study["smallest_factor_with_lift"])

    def test_the_errors_and_the_stored_points_are_not_touched(self):
        rows = _dominated()
        before = copy.deepcopy(rows)
        oracle._time_perturbation(rows, 8, "torus_periodic", draws=5)
        self.assertEqual(rows, before)


class TestLiftMargin(unittest.TestCase):
    def test_the_first_factor_against_its_closed_form(self):
        # k = 2 cheaper by s moves the point to (7.84 / s, 0.156). The k = 1 point (4 s, 0.1) dominates it
        # until 7.84 / s < 4, that is s > 1.96; it lies above the k = 1 line 0.4 / t while s < 0.156 * 7.84 / 0.4
        # = 3.06. The lift therefore starts at the first ladder factor above 1.96: 1.005 ** 135.
        self.assertTrue(1.005 ** 134 < 1.96 < 1.005 ** 135)
        margin = oracle._lift_margin(_f3_far(), 8)
        self.assertEqual(margin["ladder"], {"step": 1.005, "limit": 40.0})
        self.assertFalse(margin["lifted_as_measured"])
        self.assertEqual(margin["k2_cheaper_first_factor_with_lift"], 1.005 ** 135)
        self.assertEqual(margin["k2_cheaper_per_point_equivalent"], math.sqrt(1.005 ** 135))
        # Dearer, the point only falls further behind the k = 1 front.
        self.assertIsNone(margin["k2_dearer_first_factor_with_lift"])

    def test_a_block_that_never_lifts_says_none(self):
        # Every k = 2 point has the error of a k = 1 point: cheaper it replaces that point, it never lies above.
        margin = oracle._lift_margin(_dominated(), 8)
        self.assertEqual((margin["lifted_as_measured"], margin["k2_cheaper_first_factor_with_lift"],
                          margin["k2_cheaper_per_point_equivalent"], margin["k2_dearer_first_factor_with_lift"]),
                         (False, None, None, None))
        self.assertEqual(margin["cost_ratio_k2_over_k1_at_equal_steps"], [2.0, 2.0])

    def test_a_dearer_block_can_lift_over_the_other_front(self):
        # The mirror case: the far point belongs to k = 1. A k = 2 block dearer by s moves its point (4 s, 0.1)
        # to 4 s, and the k = 1 point (7.84 s, 0.156) is free of it from s > 1.96 on: a lift over the k = 2 front.
        margin = oracle._lift_margin(_mirror_far(), 8)
        self.assertFalse(margin["lifted_as_measured"])
        self.assertEqual(margin["k2_dearer_first_factor_with_lift"], 1.005 ** 135)
        self.assertIsNone(margin["k2_cheaper_first_factor_with_lift"])
        self.assertIsNone(margin["k2_cheaper_per_point_equivalent"])

    def test_a_measured_lift_is_said_and_the_ladder_ends_at_its_limit(self):
        # A curve that is lifted as measured needs no factor: the ladder starts at the measured times.
        measured = oracle._lift_margin(_f3(), 8)
        self.assertEqual((measured["lifted_as_measured"], measured["k2_cheaper_first_factor_with_lift"],
                          measured["k2_cheaper_per_point_equivalent"], measured["k2_dearer_first_factor_with_lift"]),
                         (True, 1.0, 1.0, 1.0))
        # A limit that is an exact power of the step keeps its last rung (the quotient of the logarithms
        # is 134.99999999999997 here).
        self.assertEqual(oracle._lift_margin(_f3_far(), 8, limit=1.005 ** 135)["k2_cheaper_first_factor_with_lift"],
                         1.005 ** 135)
        # A ladder that ends one rung below 1.005 ** 135 does not reach the lift of the far point.
        self.assertIsNone(oracle._lift_margin(_f3_far(), 8, limit=1.955)["k2_cheaper_first_factor_with_lift"])
        self.assertEqual(oracle._lift_margin(_f3_far(), 8, limit=1.97)["k2_cheaper_first_factor_with_lift"],
                         1.005 ** 135)
        # The cost ratio pairs the two blocks at equal step count: 7.84 / 2 at 8 steps, 2 elsewhere.
        self.assertEqual(oracle._lift_margin(_f3_far(), 8)["cost_ratio_k2_over_k1_at_equal_steps"], [2.0, 3.92])

    def test_the_stored_points_are_not_touched(self):
        rows = _f3_far()
        before = copy.deepcopy(rows)
        oracle._lift_margin(rows, 8)
        self.assertEqual(rows, before)


class TestPilotR2CrossCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(_COMMITTED.read_text(encoding="utf-8"))

    def case(self, domain, n=32):
        return next(c for c in self.report["cases"] if c["domain"] == domain and c["n"] == n)

    def check(self, case, **changes):
        kwargs = {"dataset_seed": 1, "sample_ids": case["sample_ids"], "dataset_sha256": case["dataset_sha256"]}
        return oracle._r2_check(case["domain"], case["n"], changes.pop("points", case["points"]),
                                **{**kwargs, **changes})

    def test_the_committed_n32_errors_are_pilot_r2_bit_for_bit(self):
        for domain in ("triangle_dirichlet", "torus_periodic"):
            with self.subTest(domain):
                result = self.check(self.case(domain))
                self.assertEqual((result["applicable"], result["bitwise"], result["same_dataset_sha256"],
                                  result["within_rtol"], result["max_relative_deviation"]),
                                 (True, True, True, True, 0.0))

    def test_where_pilot_r2_does_not_apply_it_says_so(self):
        case = self.case("triangle_dirichlet")
        self.assertEqual(self.check(case, dataset_seed=2)["applicable"], False)
        self.assertEqual(self.check(case, sample_ids=[900200, 900249])["applicable"], False)
        self.assertEqual(self.check(self.case("triangle_dirichlet", n=16))["applicable"], False)

    def test_another_dataset_or_another_error_fails(self):
        case = self.case("torus_periodic")
        self.assertFalse(self.check(case, dataset_sha256="0" * 64)["within_rtol"])
        points = copy.deepcopy(case["points"])
        points[5]["mean_rel_l2"] *= 1.0 + 1e-9
        result = self.check(case, points=points)
        self.assertEqual((result["bitwise"], result["within_rtol"]), (False, False))

    def test_a_missing_reference_fails_instead_of_skipping(self):
        case = self.case("triangle_dirichlet")
        with mock.patch.object(oracle, "R2_REFERENCE", "results/no-such-pilot_{domain}.json"):
            result = self.check(case)
            self.assertEqual((result["applicable"], result["within_rtol"]), (True, False))
            with mock.patch.object(oracle, "PERTURBATION_DRAWS", 2), \
                    mock.patch.object(oracle, "MAP_LATENCIES", (1e-3,)), \
                    mock.patch.object(oracle, "MAP_UPPERS", (1e-2,)):
                read = oracle._read_case(case["domain"], 32, case["points"], dataset_seed=1,
                                         sample_ids=case["sample_ids"], dataset_sha256=case["dataset_sha256"])
        self.assertIs(read["checks"]["errors_equal_committed_pilot_r2"], False)


class TestReread(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(_COMMITTED.read_text(encoding="utf-8"))

    def test_the_committed_measurement_comes_back_from_its_points(self):
        # The evidence of ADR-003 E1d (2026-12-04) against the reading code of today: the smallest lattice
        # of each domain, the full map of 2346 cells.
        for index in (0, 4):
            stored = self.report["cases"][index]
            with self.subTest(stored["domain"]), mock.patch.object(oracle, "PERTURBATION_DRAWS", 2):
                read = oracle._reread_case(stored, self.report["dataset_seed"], means_required=False)
                self.assertEqual(stored["n"], 16)
                self.assertTrue(all(read["checks"].values()), read["checks"])
                # v1 stored fewer fields; everything it stored must come back (floats to 1e-9 relative).
                self.assertIsNone(_differs(read["front"], stored["front"]))
                self.assertIsNone(_differs(read["decision_map"], stored["decision_map"]))
                counts = read["decision_map"]["counts"]
                self.assertEqual(counts["not_robust_on_chord_between_blocks"] + counts["not_robust_inside_one_block"],
                                 counts["not_interpolation_robust"])
                self.assertEqual(read["checks"]["registered_curve"], True)
                # v1 stored medians only: no mean-time check, and the summary says so
                self.assertNotIn("mean_wall_time_stored", read["checks"])
                self.assertEqual(read["mean_wall_times"]["stored"], False)

    def test_the_comparison_of_stored_readings_sees_a_difference(self):
        stored = {"front_blocks": [1, 1, 2], "lifted": False, "ratio": 1.37, "at": None, "inner": {"count": 4},
                  "error_ratio_at_time_s": 0.5}
        self.assertIsNone(_differs({**stored, "more": 1, "ratio": 1.37 * (1 + 1e-12), "error_ratio_at_time_s": 9.0},
                                   stored))
        for change, place in (({"front_blocks": [1, 2, 2]}, "/front_blocks[1]"), ({"lifted": True}, "/lifted"),
                              ({"ratio": 1.37 * (1 + 1e-6)}, "/ratio"), ({"at": 0.0}, "/at"),
                              ({"inner": {"count": 5}}, "/inner/count"), ({"front_blocks": [1, 1]}, "/front_blocks"),
                              ({"lifted": 0}, "/lifted")):
            with self.subTest(change):
                self.assertTrue(_differs({**stored, **change}, stored).startswith(place))
        self.assertEqual(_differs({k: v for k, v in stored.items() if k != "ratio"}, stored), "/ratio (missing)")

    def test_a_stored_reading_that_differs_is_not_reproduced(self):
        stored = self.report["cases"][0]
        read = {"front": copy.deepcopy(stored["front"]), "decision_map": copy.deepcopy(stored["decision_map"])}
        self.assertTrue(oracle._reproduces(read, stored))
        for path in (("front", "front_blocks"), ("decision_map", "counts"), ("decision_map", "per_reading")):
            other = copy.deepcopy(read)
            target = other[path[0]][path[1]]
            if isinstance(target, list):
                target[0] = 2
            elif path[1] == "counts":
                target["not_interpolation_robust"] += 1
            else:
                target["attained_points"]["adds_claim"] += 1
            with self.subTest(path):
                self.assertFalse(oracle._reproduces(other, stored))
        lifted = copy.deepcopy(read)
        lifted["front"]["chord_lifts"]["k=1"]["lifted"] = True
        self.assertFalse(oracle._reproduces(lifted, stored))

    def test_the_closed_set_is_the_committed_measurements_without_means(self):
        # Item 9 (v5): the table names exactly the committed measurements of a medians-only schema, by the
        # sha256 of their LF bytes; every committed re-read of them is exempt through its verified chain, and
        # every committed measurement of a later schema needs its means.
        reports = {}
        for path in sorted((_REPO / "results").glob("*.json")):
            raw = path.read_bytes()
            try:
                body = json.loads(raw.decode("utf-8"))
            except ValueError:
                continue
            if isinstance(body, dict) and body.get("schema") in oracle._REREADABLE:
                reports[path.relative_to(_REPO).as_posix()] = (body, oracle._lf_sha256(raw))
        measured = {digest: name for name, (body, digest) in reports.items()
                    if body.get("reread_of") is None and body["schema"] in oracle._MEDIANS_ONLY}
        self.assertEqual(measured, oracle._MEDIANS_ONLY_MEASUREMENTS)
        self.assertGreaterEqual(len(reports), 9)                 # four runs of 2026-12-04, five re-reads of them
        for name, (body, digest) in reports.items():
            with self.subTest(name):
                legacy = body["schema"] in oracle._MEDIANS_ONLY or body.get("mean_wall_times_required") is False
                self.assertIs(oracle._means_required(body, digest), not legacy)

    def test_the_committed_v5_rereads_come_back_from_their_points(self):
        # The B3 re-assessment of 2026-12-10 (ADR-003 E1d, follow-up of decision A): oracle v5 read the four v4
        # measurements with mean times. Each re-read names its measurement through a verified chain, needs its
        # means, and its fronts -- items 2, 7, 10 and 11 included -- come back from the stored points.
        paths = sorted((_REPO / "results").glob("2026-12-10_e1d-pilot-v5_*.json"))
        self.assertEqual([p.name for p in paths], [f"2026-12-10_e1d-pilot-v5_{run}.json"
                                                   for run in ("run-a", "seed1-rep2", "seed2", "seed3")])
        curves = 0
        for path in paths:
            report = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(path.name):
                self.assertEqual((report["schema"], report["passed"], report["source"]["bound"]),
                                 (oracle.SCHEMA, True, True))
                origin = oracle._resolve_origin(report)
                self.assertIsNotNone(origin)
                self.assertEqual((origin[0]["schema"], origin[0]["reread_of"]),
                                 ("hexantk_e1d_refinement_sensitivity_pilot_v4", None))
                self.assertIs(oracle._means_required(report, oracle._lf_sha256(path.read_bytes())), True)
            for case in report["cases"]:
                with self.subTest(path.name, domain=case["domain"], n=case["n"]):
                    self.assertTrue(case["mean_wall_times"]["stored"])
                    self.assertIsNone(_differs(oracle._front(case["points"], case["n"]), case["front"]))
                    curves += 1
        self.assertEqual(curves, 26)

    def test_only_a_report_of_this_script_on_the_same_grid_is_reread(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_bytes(_COMMITTED.read_bytes())
            _, origin, digest = oracle._load_reread(path)
            self.assertEqual(origin["sha256"], hashlib.sha256(_COMMITTED.read_bytes()).hexdigest())
            self.assertEqual(oracle._MEDIANS_ONLY_MEASUREMENTS[digest], _COMMITTED.relative_to(_REPO).as_posix())
            self.assertEqual((origin["schema"], origin["source"]), (self.report["schema"], self.report["source"]))
            for change in ({"schema": "hexantk_t1_baseline_refinement_pilot_v2"}, {"chord_abscissae": 1000},
                           {"map_grid": {**self.report["map_grid"], "latencies_s": [1e-4, 10.0, 26]}}):
                path.write_text(json.dumps({**self.report, **change}), encoding="utf-8")
                with self.subTest(sorted(change)), self.assertRaises(SystemExit):
                    oracle._load_reread(path)


class TestRun(unittest.TestCase):
    """The measuring path on the smallest lattice: two samples, one timed, a map of four cells."""

    @staticmethod
    def args(**changes):
        base = {"output": None, "threads": None, "samples": 2, "timed_samples": 1, "eval_n": [8], "first_id": 900100,
                "domains": ["triangle_dirichlet"], "dataset_seed": 1, "reread": None}
        return argparse.Namespace(**{**base, **changes})

    def small(self):
        return (mock.patch.object(oracle, "MAP_LATENCIES", (1e-3, 1e-1)),
                mock.patch.object(oracle, "MAP_UPPERS", (1e-3, 1e-1)),
                mock.patch.object(oracle, "PERTURBATION_DRAWS", 3))

    def test_a_measurement_and_its_rereading(self):
        with contextlib.ExitStack() as stack:
            for patch in self.small():
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            report = oracle.build_report(self.args())
            (case,) = report["cases"]
            self.assertEqual((report["schema"], report["dataset_seed"], report["reread_of"], report["passed"]),
                             (oracle.SCHEMA, 1, None, True))
            self.assertEqual((case["n"], len(case["points"]), case["sample_ids"], case["sample_count"]),
                             (8, 14, [900100, 900101], 2))
            self.assertEqual(case["checks"], {"registered_curve": True, "no_guarded_reading_adds_a_claim": True,
                                              "own_domain_claims_are_classified": True,
                                              "mean_wall_time_stored": True})
            self.assertTrue(all("mean_wall_time_s" in p for p in case["points"]))
            self.assertEqual(case["pilot_r2_cross_check"]["applicable"], False)
            self.assertEqual(case["decision_map"]["counts"]["cells"], 4)
            self.assertEqual(case["registered_test_set"], None)            # N = 8 is no registered lattice
            low, high = case["points"][0]["wall_time_ci_s"]       # the timing uncertainty stays in the evidence
            self.assertLessEqual(low, high)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "report.json"
                text = json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n"
                # newline="\n" (Issue #123): the digest below is over these bytes; without it Windows
                # writes CRLF and the re-read digest differs from the text's
                path.write_text(text, encoding="utf-8", newline="\n")
                again = oracle.build_report(self.args(reread=path))
            self.assertEqual(again["reread_of"]["sha256"], hashlib.sha256(text.encode("utf-8")).hexdigest())
            (reread,) = again["cases"]
            self.assertEqual(reread["checks"], {**case["checks"], "reread_reproduces_stored_readings": True})
            for key in ("points", "front", "decision_map", "time_perturbation", "lift_margin", "dataset_sha256",
                        "curve_wall_time_s", "registered_test_set", "mean_wall_times"):
                self.assertEqual(reread[key], case[key], key)
            self.assertTrue(again["passed"])

    def test_the_written_report_has_the_same_bytes_on_every_platform(self):
        # Issue #123: Path.write_text without newline translates "\n" to the platform's line end, so a
        # report written on Windows (the D5 candidate machine) held CRLF and a re-read of it carried
        # another sha256 than the same report written on Linux. Windows' translation is forced here on
        # every platform: a write that leaves the line end to the platform turns red on Linux too.
        real = Path.write_text

        def windows_write_text(self_, data, encoding=None, errors=None, newline=None):
            return real(self_, data, encoding=encoding, errors=errors,
                        newline="\r\n" if newline is None else newline)

        with contextlib.ExitStack() as stack:
            for patch in self.small():
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(mock.patch.object(Path, "write_text", windows_write_text))
            path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "report.json"
            oracle.main(self.args(output=path))
            raw = path.read_bytes()
        self.assertNotIn(b"\r", raw)
        report = json.loads(raw.decode("utf-8"))
        self.assertEqual(raw, (json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))

    def test_a_measurement_stores_the_mean_of_the_raw_times(self):
        # Item 9 (ADR-003 E1d decision A, follow-up). Registered protocol: 3 untimed warm-up calls (no clock
        # reading), 10 timed calls per point, one timed sample. A cubic clock from 0 (reading j is j^3) makes
        # timed call g last (2g+1)^3 - (2g)^3 = 12 g^2 + 6 g + 1. Point 0 (k = 1, steps 1) holds g = 0..9:
        # 1, 19, 61, 127, 217, 331, 469, 631, 817, 1027 -> mean 3700/10 = 370, median (217+331)/2 = 274.
        # Point 1 (k = 1, steps 2) holds g = 10..19: sum 12*2185 + 6*145 + 10 = 27100 -> mean 2710,
        # median (12*14^2+6*14+1 + 12*15^2+6*15+1)/2 = (2437+2791)/2 = 2614.
        readings = []

        def clock():
            j = len(readings)
            readings.append(j)
            return float(j) ** 3

        with contextlib.ExitStack() as stack:
            for patch in self.small():
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            stack.enter_context(mock.patch.object(oracle.pp, "time", types.SimpleNamespace(perf_counter=clock)))
            report = oracle.build_report(self.args())
        (case,) = report["cases"]
        self.assertEqual(len(readings), 14 * 10 * 2)
        points = case["points"]
        self.assertEqual([p["mean_wall_time_s"] for p in points[:2]], [370.0, 2710.0])
        self.assertEqual([p["median_wall_time_s"] for p in points[:2]], [274.0, 2614.0])
        for i, p in enumerate(points):        # every point against the closed form of its ten durations
            durations = [12 * g * g + 6 * g + 1 for g in range(10 * i, 10 * i + 10)]
            self.assertEqual(p["mean_wall_time_s"], sum(durations) / 10)
        self.assertEqual(case["mean_wall_times"]["stored"], True)
        self.assertTrue(case["checks"]["mean_wall_time_stored"])
        self.assertTrue(report["passed"])

    def test_a_measurement_without_mean_times_fails_its_checks(self):
        # Negative control of item 9: a producer whose points lack the mean (the state before 2026-12-05)
        # must not give a passing v4 measurement.
        real = oracle.pp.registered_baseline_curve

        class WithoutMean:
            def __init__(self, point):
                self.point = point

            def to_dict(self):
                return {k: v for k, v in self.point.to_dict().items() if k != "mean_wall_time_s"}

        def producer(*args, **kwargs):
            return tuple(WithoutMean(p) for p in real(*args, **kwargs))

        with contextlib.ExitStack() as stack:
            for patch in self.small():
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            stack.enter_context(mock.patch.object(oracle.pp, "registered_baseline_curve", side_effect=producer))
            report = oracle.build_report(self.args())
        (case,) = report["cases"]
        self.assertEqual(case["checks"]["mean_wall_time_stored"], False)
        self.assertEqual(case["mean_wall_times"], {"stored": False, "mean_over_median_min": None,
                                                   "mean_over_median_max": None})
        self.assertFalse(report["passed"])

    def test_the_mean_over_median_summary(self):
        rows = _dominated()
        with_means = [{**p, "mean_wall_time_s": p["median_wall_time_s"] * (1.25 if p["n_solve"] == 16 else 1.5)}
                      for p in rows]
        summary = oracle._mean_wall_times(with_means)
        self.assertEqual(summary["stored"], True)
        self.assertAlmostEqual(summary["mean_over_median_min"], 1.25, places=12)
        self.assertAlmostEqual(summary["mean_over_median_max"], 1.5, places=12)
        absent = {"stored": False, "mean_over_median_min": None, "mean_over_median_max": None}
        self.assertEqual(oracle._mean_wall_times(rows), absent)                 # medians only (v1 to v3)
        self.assertEqual(oracle._mean_wall_times([]), absent)
        for bad in (float("nan"), float("inf"), 0.0, -1.0, 2, None):
            broken = copy.deepcopy(with_means)
            broken[5]["mean_wall_time_s"] = bad
            with self.subTest(bad=bad):
                self.assertEqual(oracle._mean_wall_times(broken), absent)
        partial = copy.deepcopy(with_means)
        del partial[13]["mean_wall_time_s"]
        self.assertEqual(oracle._mean_wall_times(partial), absent)

    def test_a_stored_v4_report_without_a_mean_fails_its_reread(self):
        rows = [{**p, "wall_time_ci_s": [p["median_wall_time_s"]] * 2,
                 "mean_wall_time_s": p["median_wall_time_s"]} for p in _dominated()]
        stored = {"domain": "triangle_dirichlet", "n": 8, "num_nodes": 0, "sample_ids": [900100, 900101],
                  "sample_count": 2, "timed_samples": 1, "dataset_sha256": "0" * 64, "curve_wall_time_s": 1.0,
                  "points": rows}
        with contextlib.ExitStack() as stack:
            for patch in self.small():
                stack.enter_context(patch)
            first = oracle._read_case("triangle_dirichlet", 8, rows, dataset_seed=1, sample_ids=[900100, 900101],
                                      dataset_sha256="0" * 64)
            stored.update(front=first["front"], decision_map=first["decision_map"])
            read = oracle._reread_case(stored, 1, means_required=True)
            self.assertEqual(read["checks"]["mean_wall_time_stored"], True)
            broken = copy.deepcopy(stored)
            del broken["points"][3]["mean_wall_time_s"]
            read = oracle._reread_case(broken, 1, means_required=True)
            self.assertEqual(read["checks"]["mean_wall_time_stored"], False)
            # every mean gone: the schema still asks for them, so the absence fails instead of passing
            gone = copy.deepcopy(stored)
            for p in gone["points"]:
                del p["mean_wall_time_s"]
            read = oracle._reread_case(gone, 1, means_required=True)
            self.assertEqual(read["checks"]["mean_wall_time_stored"], False)
            self.assertNotIn("mean_wall_time_stored", oracle._reread_case(gone, 1, means_required=False)["checks"])

    def test_the_label_no_longer_decides_whether_a_reread_needs_the_means(self):
        # Cross-family review 1e3fa243, part 3 (v5): through the command path, a measurement with every mean
        # stripped fails its re-read under its own label and relabelled v3 alike, and claiming that the means
        # are not required changes nothing. The schemas without means stay listed for the closed-set test.
        self.assertEqual(oracle._MEDIANS_ONLY, ("hexantk_e1d_refinement_sensitivity_pilot_v1",
                                                "hexantk_e1d_refinement_sensitivity_pilot_v2",
                                                "hexantk_e1d_refinement_sensitivity_pilot_v3"))
        self.assertNotIn(oracle.SCHEMA, oracle._MEDIANS_ONLY)
        with contextlib.ExitStack() as stack:
            for patch in self.small():
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            report = oracle.build_report(self.args())
            stripped = copy.deepcopy(report)
            for p in stripped["cases"][0]["points"]:
                del p["mean_wall_time_s"]
            results = {}
            with tempfile.TemporaryDirectory() as tmp:
                for label in (oracle.SCHEMA, "hexantk_e1d_refinement_sensitivity_pilot_v4",
                              "hexantk_e1d_refinement_sensitivity_pilot_v3"):
                    for claim in (True, False):
                        path = Path(tmp) / "report.json"
                        path.write_text(json.dumps({**stripped, "schema": label, "mean_wall_times_required": claim}),
                                        encoding="utf-8")
                        results[label, claim] = oracle.build_report(self.args(reread=path))
        self.assertTrue(report["passed"])
        for key, out in results.items():
            with self.subTest(key):
                self.assertIs(out["mean_wall_times_required"], True)
                self.assertEqual(out["cases"][0]["checks"]["mean_wall_time_stored"], False)
                self.assertFalse(out["passed"])

    def test_the_mean_requirement_follows_the_measurement(self):
        # _means_required(stored, digest): only the digest of a closed-set measurement, or a chain verified
        # down to one, says no. What the report says of itself is never read.
        v3, v5 = "hexantk_e1d_refinement_sensitivity_pilot_v3", oracle.SCHEMA
        known = next(iter(oracle._MEDIANS_ONLY_MEASUREMENTS))
        unknown = "0" * 64
        link = {"path": "results/does-not-exist.json", "sha256": known, "schema": v3}
        table = (
            ({"schema": v5}, known, False),                                            # the digest decides
            ({"schema": v3, "reread_of": None}, unknown, True),                        # a relabelled measurement
            ({"schema": v3, "reread_of": None, "mean_wall_times_required": False}, unknown, True),
            ({"schema": v5, "reread_of": None}, unknown, True),
            ({"schema": v5}, unknown, True),
            # GPT62's case: a self-claim with a non-empty reread_of that names no verifiable file
            ({"schema": v5, "reread_of": {"schema": v3}, "mean_wall_times_required": False}, unknown, True),
            ({"schema": v5, "reread_of": {"schema": v3, "path": None, "sha256": known}}, unknown, True),
            ({"schema": v5, "reread_of": link, "mean_wall_times_required": False}, unknown, True),
            ({"schema": v5, "reread_of": {**link, "path": "/etc/hostname"}}, unknown, True),
            ({"schema": v5, "reread_of": {**link, "path": "../../etc/hostname"}}, unknown, True),
            ({"schema": v5, "reread_of": "not a provenance"}, unknown, True),
        )
        for stored, digest, expected in table:
            with self.subTest(stored=stored, digest=digest[:4]):
                self.assertIs(oracle._means_required(stored, digest), expected)

    def test_a_legacy_reread_stays_rereadable_and_a_forged_one_does_not(self):
        # Codex P2 on #122 (v4) and cross-family review 1e3fa243, part 3 (v5). In a repository of its own (a
        # temporary directory as _REPO) a medians-only measurement is put in the closed set; its re-reads and
        # the re-reads of those pass without means, chained and with CRLF line ends. Every other way to say
        # "no means needed" fails: a claim, a link to another measurement, a link whose file changed, a link
        # out of the repository, a chain longer than the limit.
        v3 = "hexantk_e1d_refinement_sensitivity_pilot_v3"
        with contextlib.ExitStack() as stack:
            for patch in self.small():
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            outer = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
            repo = outer / "repo"
            repo.mkdir()
            stack.enter_context(mock.patch.object(oracle, "_REPO", repo))

            def save(body, name, newline="\n"):
                path = repo / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((json.dumps(body, indent=2) + "\n").replace("\n", newline).encode("utf-8"))
                return path

            def reread(path):
                return oracle.build_report(self.args(reread=path))

            def without_means(body):
                out = copy.deepcopy(body)
                for case in out["cases"]:
                    for p in case["points"]:
                        del p["mean_wall_time_s"]
                return out

            report = oracle.build_report(self.args())
            legacy = {**without_means(report), "schema": v3}
            del legacy["mean_wall_times_required"]
            origin = save(legacy, "v3.json", "\r\n")                   # a Windows checkout
            stack.enter_context(mock.patch.object(
                oracle, "_MEDIANS_ONLY_MEASUREMENTS", {oracle._lf_sha256(origin.read_bytes()): "v3.json"}))
            first = reread(origin)
            second = reread(save(first, "results/first.json"))
            third = reread(save(second, "second.json", "\r\n"))
            # the same link as a re-read on Windows writes it (backslashes) still resolves on any system
            windows = reread(save({**second, "reread_of": {**second["reread_of"], "path": "results\\first.json"}},
                                  "second-windows.json"))
            # the origin checked out again with LF: the link recorded the CRLF bytes and still holds
            origin.write_bytes(origin.read_bytes().replace(b"\r\n", b"\n"))
            fourth = reread(save(second, "second-lf.json"))
            stack.enter_context(mock.patch.object(oracle, "_CHAIN_LIMIT", 1))
            too_long = reread(save(second, "second-limit.json"))
        for name, out in (("first", first), ("second", second), ("third", third), ("fourth", fourth),
                          ("windows", windows)):
            with self.subTest(name):
                self.assertTrue(out["passed"])                       # the Codex case: pass must stay pass
                self.assertEqual(out["schema"], oracle.SCHEMA)
                self.assertIs(out["mean_wall_times_required"], False)
                self.assertNotIn("mean_wall_time_stored", out["cases"][0]["checks"])
        self.assertEqual(first["reread_of"]["path"], "v3.json")
        self.assertEqual(second["reread_of"]["path"], "results/first.json")      # POSIX form on every system
        self.assertIs(too_long["mean_wall_times_required"], True)
        self.assertFalse(too_long["passed"])

    def test_forged_exemptions_fail(self):
        v3 = "hexantk_e1d_refinement_sensitivity_pilot_v3"
        with contextlib.ExitStack() as stack:
            for patch in self.small():
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            outer = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
            repo = outer / "repo"
            repo.mkdir()
            stack.enter_context(mock.patch.object(oracle, "_REPO", repo))

            def save(body, name, where=repo):
                path = where / name
                path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
                return path

            def stripped(body):
                out = copy.deepcopy(body)
                for case in out["cases"]:
                    for p in case["points"]:
                        del p["mean_wall_time_s"]
                return out

            report = oracle.build_report(self.args())
            other = stripped(oracle.build_report(self.args(dataset_seed=2)))   # another measurement
            legacy = {**stripped(report), "schema": v3}
            origin = save(legacy, "v3.json")
            digest = oracle._lf_sha256(origin.read_bytes())
            stack.enter_context(mock.patch.object(oracle, "_MEDIANS_ONLY_MEASUREMENTS", {digest: "v3.json"}))
            genuine = oracle.build_report(self.args(reread=origin))
            link = genuine["reread_of"]
            outside = save(legacy, "v3.json", outer)
            forged = {
                # GPT62: another measurement names the real file and claims the exemption
                "another measurement": {**other, "reread_of": link, "mean_wall_times_required": False},
                "claim only": {**stripped(report), "mean_wall_times_required": False},
                "wrong digest": {**genuine, "reread_of": {**link, "sha256": "0" * 64}},
                "missing file": {**genuine, "reread_of": {**link, "path": "gone.json"}},
                "outside the repository": {**genuine, "reread_of": {**link, "path": "../v3.json"}},
                "absolute path": {**genuine, "reread_of": {**link, "path": str(outside)}},
            }
            # a symlink inside the repository to a byte-identical copy outside it, and one to nothing
            for name, target in (("symlink out of the repository", outside), ("dangling symlink", outer / "gone")):
                link_path = repo / f"{name.split()[0]}-{len(forged)}.json"
                try:
                    link_path.symlink_to(target)
                except OSError:                     # no symlink privilege (Windows): the case cannot arise there
                    continue
                forged[name] = {**genuine, "reread_of": {**link, "path": link_path.name}}
            outcomes = {name: oracle.build_report(self.args(reread=save(body, "forged.json")))
                        for name, body in forged.items()}
            # the linked file changed after the link was made
            save({**legacy, "dataset_seed": 1, "note": "edited"}, "v3.json")
            outcomes["origin edited"] = oracle.build_report(self.args(reread=save(genuine, "forged.json")))
        self.assertTrue(genuine["passed"])
        self.assertIs(genuine["mean_wall_times_required"], False)
        for name, out in outcomes.items():
            with self.subTest(name):
                self.assertIs(out["mean_wall_times_required"], True)
                self.assertEqual(out["cases"][0]["checks"]["mean_wall_time_stored"], False)
                self.assertFalse(out["passed"])

    def test_a_real_measurement_and_its_rereads_keep_the_mean_check(self):
        with contextlib.ExitStack() as stack:
            for patch in self.small():
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            report = oracle.build_report(self.args())
            path = tmp / "real.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            real = oracle.build_report(self.args(reread=path))
            stripped = copy.deepcopy(real)
            for p in stripped["cases"][0]["points"]:
                del p["mean_wall_time_s"]
            path.write_text(json.dumps(stripped), encoding="utf-8")
            real_stripped = oracle.build_report(self.args(reread=path))
        self.assertIs(report["mean_wall_times_required"], True)
        self.assertTrue(real["passed"])
        self.assertIs(real["mean_wall_times_required"], True)
        self.assertEqual(real["cases"][0]["checks"]["mean_wall_time_stored"], True)
        self.assertEqual(real_stripped["cases"][0]["checks"]["mean_wall_time_stored"], False)
        self.assertFalse(real_stripped["passed"])

    def test_another_seed_is_another_dataset(self):
        with contextlib.ExitStack() as stack:
            for patch in self.small():
                stack.enter_context(patch)
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            stack.enter_context(mock.patch.object(oracle.pp, "registered_baseline_curve",
                                                  side_effect=RuntimeError("stop")))
            seen = []
            real = oracle.generate_dataset

            def record(config, **kwargs):
                data = real(config, **kwargs)
                seen.append((kwargs["dataset_seed"], data["manifest"]["dataset_sha256"]))
                return data

            stack.enter_context(mock.patch.object(oracle, "generate_dataset", side_effect=record))
            for seed in (1, 2):
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    oracle.build_report(self.args(dataset_seed=seed))
        self.assertEqual([seed for seed, _ in seen], [1, 2])
        self.assertNotEqual(seen[0][1], seen[1][1])

    def test_refused_arguments(self):
        for changes in ({"first_id": 1990, "samples": 20}, {"first_id": 100499}, {"first_id": 200000},
                        {"timed_samples": 3}, {"samples": 0, "timed_samples": 0}, {"domains": ["square"]},
                        {"eval_n": [0]}):
            with self.subTest(changes), self.assertRaises(SystemExit):
                oracle.build_report(self.args(**changes))

    def test_an_empty_report_does_not_pass(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertFalse(oracle.build_report(self.args(domains=[]))["passed"])

    def test_exit_zero_needs_the_checks_and_a_bound_source(self):
        case = {"domain": "triangle_dirichlet", "n": 8, "checks": {"registered_curve": True},
                "front": {"front_blocks": [1], "chords_between_blocks": [], "chord_lifts": {},
                          "attained_band_area_decades2": {"total": 0.0}, "mixture_band_area_decades2": {"total": 0.0}},
                "decision_map": {"counts": {}, "per_reading": {}, "block_envelope_own_domain": {}},
                "time_perturbation": {"largest_factor_without_lift": 4.0, "smallest_factor_with_lift": None},
                "lift_margin": {"k2_cheaper_first_factor_with_lift": None,
                                "cost_ratio_k2_over_k1_at_equal_steps": None},
                "mean_wall_times": {"stored": False, "mean_over_median_min": None, "mean_over_median_max": None}}
        bound = {"git_sha": "a" * 40, "github_sha": None, "worktree_dirty": False, "bound": True}
        outcomes = {}
        for name, passed, source in (("ok", True, bound), ("check failed", False, bound),
                                     ("dirty", True, {**bound, "worktree_dirty": True, "bound": False})):
            report = {"cases": [case], "passed": passed, "source": source}
            with mock.patch.object(oracle, "build_report", return_value=report), \
                    contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                outcomes[name] = oracle.main(self.args())
        self.assertEqual(outcomes, {"ok": 0, "check failed": 1, "dirty": 1})


if __name__ == "__main__":
    unittest.main()
