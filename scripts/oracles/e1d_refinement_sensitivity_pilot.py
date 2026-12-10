#!/usr/bin/env python3
"""ADR-003 E1d on pilot ids: the refinement sensitivity of the registered curve on the registered lattices.

``spec/PHASE1_PROTOCOL_v1.md`` section 5b (DIAGNOSTIC). ADR-003 E1d measured the effect of the
``k = 2`` block on the committed pilot points of ``N = 32`` only ("N = 16, 64, 128 sind nicht
gemessen"). This script closes that gap for the owner's choice A / B1 / B2 / B3 / C. Registered are
five (domain, N) pairs (``PREREGISTERED_TEST_SETS``: triangle 16, 32, 64, 128 and torus 32); the
default also measures torus 16, 64, 128, and every case says whether it is a registered pair. On the
preregistered domains it builds, for every evaluation lattice ``N`` in ``--eval-n`` (default the
registered ``16, 32, 64, 128``), the curve ``registered_baseline_curve`` produces (the call the
Phase 1 run will make: ``k = 1`` "none" and ``k = 2`` "linear", steps ``1 .. 64``, registered
timing protocol), on pilot ids outside every registered id range, and reports:

1. the front of all blocks and the block of each of its points;
2. every chord of that front between two blocks, its share of the front's log-time range, and how
   far the registered value lies below the block envelope (``_block_envelope_values``: in-block
   chords, floors held) and the measured points (attainment surface), maximum over the 1999
   interior abscissae of 2000 log-spaced intervals on the chord (a sampled maximum, as in the
   N = 32 log of 2026-12-03; for the measured points the supremum ``e0 / e1`` is given exactly),
   and, free of any grid, the log-log area between the registered front and each context reading
   in square decades (the set of outcomes that reading turns), split by chord type;
3. the exact chord lift of the front of all blocks over each block's front (``chord_lift``);
4. a map of hypothetical GINO outcomes (no model: median latencies ``1e-4 .. 10 s`` and upper IQM
   bounds ``1e-5 .. 10^-0.5`` on a log grid, step 0.1 decade), each read with
   ``phase1_protocol._sensitivity_readings`` -- the code ``refinement_sensitivity`` runs after the
   decision, not a copy -- and counted: registered ``advantage``, and per guarded and context
   reading how many registered claims it removes and adds, and how many cells are not
   ``interpolation_robust``, split by whether a turned rule sits on the chord between two blocks
   or on a chord inside one block. Cell counts depend on the resolution and the alignment of this
   grid (a band thinner than one grid step is hit or missed) and a share of cells is no
   probability; the areas of item 2 are the grid-free form;
5. (v2) how robust item 3 is against timing noise: the errors are deterministic, the median wall
   times are not, so every time is multiplied by an independent log-uniform factor in ``[1/f, f]``
   (seeded, ``f`` in 1.1, 1.25, 1.5, 2, 4; 2000 draws each) and the exact chord lift is recomputed;
   the same draws count how often the block pattern of the front stays the measured one.
   A guarded reading differs from the registered one only where a block's front is the stricter
   baseline, so "the guards change no cell" follows from "no lift" and is no second finding;
6. (v3) the deterministic distance of item 3 from a lift: by which factor the whole ``k = 2`` block
   must get cheaper (or dearer) against ``k = 1`` before the exact chord lift appears, on a ladder
   of 0.5 % steps up to a factor 40, and this machine's cost ratio ``k = 2`` / ``k = 1`` at equal
   step count. The margin belongs to that cost ratio; another machine or solver has another;
7. (v3) the mixture chord. A mixture of two measured configurations over the samples attains, in
   mean error and mean time, the straight line between their points (the convex-hull argument of
   ROC analysis, Provost and Fawcett 2001); the registered log-log chord is a power law, convex,
   and lies below that line. Per front: the log-log area between the registered front and the
   mixture chords of neighbouring front points, the part of the attained band (item 2) that not
   even a mixture of the two neighbours reaches.
   On every chord between two blocks also the part of the block-envelope band (item 2) that lies
   above the mixture line: outcomes a block envelope would turn into a claim although a mixture
   of the two neighbouring front points has the smaller mean error at the same mean time, and
   that part again if every mean time were 5, 10 or 25 % above the stored median (the line then
   moves right; the stored times are medians, mean times were not stored up to v3, see item 9; with
   measured means see items 10 and 11).
   Only neighbouring front points are mixed: where the front is not convex in linear coordinates
   a mixture of two points further apart reaches below the neighbours' line (and can reach below
   the registered front); item 11 computes that hull where the means are measured.
   Context only: the registered time statistic is a median over timed samples, the registered
   family holds single configurations, and inside one block the log-log chord is the natural
   model of a convergence order;
8. (v3) on the map of item 4, the block envelope with its own domain: where the registered rule
   does not evaluate (no extrapolation) the envelope still has a value behind a block's slowest
   front point (floor held) and above its coarsest error (fastest point suffices). Counted
   apart, because both regions are unbounded and their cell counts measure the window of the map,
   not the curve.
9. (v4, ADR-003 E1d decision A of 2026-12-05, follow-up) the mean wall time of every point beside its
   median: ``mean_wall_time_s`` (``CostAccuracyPoint``, arithmetic mean over the same timed calls as
   the median) is stored in each point, and per case ``mean_wall_times`` gives the range of mean
   over median over the points, the factor item 7 had to assume. A measurement fails its checks if
   a point lacks a finite positive mean (``mean_wall_time_stored``); a re-read applies the same
   check unless the measurement behind the stored report collected no means (``_means_required``),
   decided by the report and not by its points, so a v4 measurement whose means are all gone fails.
   (v5) Which reports may lack means is no longer taken from the report: the measurements that
   stored medians only are a closed set, the four committed runs of 2026-12-04
   (``_MEDIANS_ONLY_MEASUREMENTS``, sha256 of the LF-normalised bytes), and a report is exempt only
   if it is one of them or its ``reread_of`` chain, verified link by link against the files in this
   repository, ends in one of them. Its own schema label and its ``mean_wall_times_required`` do
   not count (cross-family review 1e3fa243, part 3: in v4 a re-read output that said
   ``mean_wall_times_required: false`` of itself switched the check off, and so did a v4
   measurement relabelled v3). Every report still states ``mean_wall_times_required``, as output;
10. (v5, the re-assessment of B3 that decision A of 2026-12-05 asked for) item 7's part of the
   block-envelope band above the mixture line, with the line drawn through the two neighbouring
   front points at their **measured** mean times instead of an assumed common factor: the best
   mixture of the two with mean time at most ``t`` (``_band_above_reach``), the straight line from
   ``(mean0, e0)`` to ``(mean1, e1)`` and ``e1`` behind ``mean1``; before ``mean0`` nothing is
   counted. With every mean ``f >= 1`` times its median it is item 7's value at ``f`` (the chord
   ends before ``f t1``). A time budget, as in the registered reading ``attained_points``, and
   continuous where a mean lies below its median (the first draft counted only mean times the
   mixture has exactly and cut the band off at ``mean1``; the 2000 sampled abscissae then missed
   their own quadrature by 2e-6 in CI). Per chord between two blocks
   ``block_envelope_above_mixture_at_measured_means``: the two ratios mean / median, the part of the
   band above the mixture (``area_decades2``), the area where the mixture lies below the registered
   chord (``mixture_below_registered_area_decades2``: a mean below its median moves the line left and
   can take it below; that depth is no part of B3's band, the registered rule says ``advantage``
   there already; the first v5 draft counted it into the band), and ``line_degenerate`` where the
   slower front point costs no more on average (``mean1 <= mean0``: it alone is the best mixture,
   from ``mean1`` on). None where the report stores no means. Context
   only, as item 7: the registered time statistic is a median, and the comparison holds only if
   mean time is accepted as cost;
11. (v5) item 10 without the restriction to neighbours: a mixture of **any** measured configurations
   attains, in mean time and mean error, every point of the lower convex hull of all 14 points at
   their measured mean times and none below it (``_mixture_hull``; the ROC convex hull of Provost and
   Fawcett 2001, realised by randomising between two classifiers). With a time budget ``t`` the best
   mixture reaches the hull at ``t`` (flat behind the most accurate vertex; before the fastest vertex
   nothing is counted). Per chord between two blocks the part of the block-envelope band above that
   hull (``block_envelope_above_mixture_hull_at_measured_means_area_decades2``, never larger than the
   band) and the area where the hull lies below the registered chord
   (``mixture_hull_below_registered_at_measured_means_area_decades2``), each never smaller than
   item 10's; per case the hull's vertices (``mixture_hull_at_measured_means``) with their block, step
   count and whether they are points of the median front (a non-convex front, or a point dominated by
   medians but not by means, makes the two differ). The ADR-003 log of 2026-12-05 computed such a hull
   once, outside the oracle and with the medians standing in for the means, for three curves. None
   where the report stores no means. Context only, as items 7 and 10.

``--dataset-seed`` measures another pilot dataset (the cross-check against pilot r2 then does not
apply and says so). ``--reread REPORT`` measures nothing: it takes the measured points of an earlier
report of this script, recomputes every reading (items 1 to 8, 10 and 11) and checks that the stored
front and map are reproduced; this is how a committed measurement gets items 5 to 11 without being re-timed.

No rule, threshold or registered number is read differently from the protocol: the script decides
nothing and fits no model. Times are this machine's, not the D5 machine's; the decision of a cell
near the front can move with them (ADR-003, r1 against r2).

Exit 0 iff the instrument checks hold (every curve is the registered one: 14 points, the ``k = 1``
block "none" on ``N``, the ``k = 2`` block "linear" on ``2 N``; at ``N = 32`` with the default seed
and ids the dataset digest and the deterministic errors equal the committed pilot r2 run of the same
blocks, errors to ``1e-12`` relative -- a missing reference file fails, it does not skip; no guarded
reading adds a claim anywhere on the map; under ``--reread`` the stored front blocks, lifts and map
counts are reproduced) and the source revision is bound; otherwise 1.

    python scripts/oracles/e1d_refinement_sensitivity_pilot.py --output results/<name>.json [--threads 4]
    python scripts/oracles/e1d_refinement_sensitivity_pilot.py --reread results/<report>.json --output ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="write the JSON report here (default: stdout)")
    parser.add_argument("--threads", type=int, default=None,
                        help="pin OMP/OpenBLAS/MKL and torch to this many threads (set before numpy loads)")
    parser.add_argument("--samples", type=int, default=50, help="pilot samples per domain and lattice (default 50)")
    parser.add_argument("--timed-samples", type=int, default=10, help="samples timed with the protocol (default 10)")
    parser.add_argument("--eval-n", nargs="+", type=int, default=[16, 32, 64, 128],
                        help="evaluation lattices (default: the registered 16 32 64 128)")
    parser.add_argument("--first-id", type=int, default=900100, help="first pilot sample id (default 900100)")
    parser.add_argument("--domains", nargs="+", default=["triangle_dirichlet", "torus_periodic"])
    parser.add_argument("--dataset-seed", type=int, default=1, help="pilot dataset seed (default 1, as pilot r2)")
    parser.add_argument("--reread", type=Path, default=None,
                        help="measure nothing: re-read the measured points of this earlier report")
    return parser.parse_args(argv)


_ARGS = _parse(sys.argv[1:]) if __name__ == "__main__" else None
if _ARGS is not None and _ARGS.threads is not None:
    if _ARGS.threads < 1:
        raise SystemExit("--threads must be >= 1")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(_ARGS.threads)      # read by the BLAS at load time, so before numpy

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src" / "toolkit"))
sys.path.insert(0, str(_REPO / "scripts" / "oracles"))

import numpy  # noqa: E402
import torch  # noqa: E402

import phase1_protocol_hex_v3 as pp  # noqa: E402
from heat_operator_task_hex_v3 import HeatOperatorTaskConfig, generate_dataset  # noqa: E402
from hex_fv_solver_hex_v3 import torus_hex_lattice, triangle_hex_lattice  # noqa: E402
from hex_heat_tri_reference_oracle import _report_source_binding, _source_revision  # noqa: E402

SCHEMA = "hexantk_e1d_refinement_sensitivity_pilot_v5"
_REREADABLE = ("hexantk_e1d_refinement_sensitivity_pilot_v1", "hexantk_e1d_refinement_sensitivity_pilot_v2",
               "hexantk_e1d_refinement_sensitivity_pilot_v3", "hexantk_e1d_refinement_sensitivity_pilot_v4", SCHEMA)
# Schemas whose measurements stored median times only. Since v5 no longer what decides (item 9): only the
# completeness test of the closed set below reads it.
_MEDIANS_ONLY = _REREADABLE[:3]
# Item 9 (v5): the measurements that stored medians only, a closed set -- sha256 of the LF-normalised bytes
# of the four committed runs of 2026-12-04 -> where they are. A report may lack means only if it is one of
# them or its reread_of chain, verified link by link in this repository, ends in one of them.
_MEDIANS_ONLY_MEASUREMENTS = {
    "29a1247174e6eec7d5d4be421388c640d0f62c7a15ef0b7701420e09b6fdd36b":
        "results/2026-12-04_e1d-refinement-sensitivity-pilot.json",
    "48bd2be60ad05764526b9ee1f3f7082c790294db202f8b30c054dc86415fde34": "results/2026-12-04_e1d-pilot_seed1-rep2.json",
    "1c4be113c9353b821c9ddf836a6c68f33bbed4f7f76bede2bcd6c1a71cd15dbe": "results/2026-12-04_e1d-pilot_seed2.json",
    "c8bf720bda3b9460b692f6cd8f02581c499bcc5a0e0924dfc65b6bfd7a2ece14": "results/2026-12-04_e1d-pilot_seed3.json",
}
_CHAIN_LIMIT = 8             # reread_of links followed at most; a longer chain counts as unverified
R2_DATASET_SEED = 1
FACTORIES = {"triangle_dirichlet": triangle_hex_lattice, "torus_periodic": torus_hex_lattice}
# Registered id ranges of the preregistration (section 2 [D3]); the pilot must avoid all of them.
_REGISTERED_RANGES = (range(0, 2000), range(100000, 100500), range(200000, 200500))
MAP_LATENCIES = tuple(10.0 ** (-4.0 + 0.1 * i) for i in range(51))      # 0.1 ms .. 10 s
MAP_UPPERS = tuple(10.0 ** (-5.0 + 0.1 * i) for i in range(46))         # 1e-5 .. 10^-0.5
CHORD_ABSCISSAE = 2000       # log-spaced intervals on a chord; the 1999 interior abscissae are sampled
_LN10 = math.log(10.0)
# Timing noise against "no lift": independent log-uniform factors in [1/f, f] on every median wall time.
PERTURBATION_FACTORS = (1.1, 1.25, 1.5, 2.0, 4.0)
PERTURBATION_DRAWS = 2000
PERTURBATION_SEED = 20261204
# Deterministic distance from a lift: every time of one block scaled by MARGIN_STEP ** m, m = 1, 2, ...
MARGIN_STEP = 1.005
MARGIN_LIMIT = 40.0
# The mixture line holds for mean times; the stored times are medians. Mean over median, assumed
# equal for both points of a chord (a skewed timing distribution has its mean above its median).
MIXTURE_MEAN_OVER_MEDIAN = (1.05, 1.1, 1.25)
# The committed pilot r2 (2026-11-05, refinements 1, 2, 4; same ids, seed and task): its "linear" run holds
# the k = 1 ("none") and k = 2 ("linear") blocks of N = 32. Errors are deterministic, times are not.
R2_REFERENCE = "results/2026-11-05_t1-baseline-refinement-pilot_r2_{domain}.json"
R2_RTOL = 1e-12


def _rows(points: list) -> list:
    keep = ("n_solve", "prolongation", "steps", "median_wall_time_s", "wall_time_ci_s", "mean_rel_l2",
            "mean_wall_time_s")
    return [{key: p[key] for key in keep if key in p} for p in points]


def _mean_wall_times(rows: list) -> dict:
    """Item 9: are mean times stored beside the medians, and mean over median per point (min, max)."""
    means = [p.get("mean_wall_time_s") for p in rows]
    stored = bool(rows) and all(isinstance(m, float) and math.isfinite(m) and m > 0.0 for m in means)
    if not stored:
        return {"stored": False, "mean_over_median_min": None, "mean_over_median_max": None}
    ratios = [m / p["median_wall_time_s"] for m, p in zip(means, rows)]
    return {"stored": True, "mean_over_median_min": min(ratios), "mean_over_median_max": max(ratios)}


def _mixture_over_registered(t0: float, e0: float, t1: float, e1: float) -> tuple:
    """Interior abscissae of one front chord and ln(mixture chord / registered chord) there.

    The registered value between two neighbouring front points is their log-log chord (a power law);
    the mixture chord is the straight line between them. Both agree at the two points.
    """
    x = numpy.exp(numpy.linspace(math.log(t0), math.log(t1), CHORD_ABSCISSAE + 1))[1:-1]
    registered = e0 * (x / t0) ** (math.log(e1 / e0) / math.log(t1 / t0))
    mixture = e0 + (e1 - e0) * (x - t0) / (t1 - t0)
    return x, numpy.log(mixture / registered)


def _mixture_hull(times: list, errors: list) -> list:
    """Item 11: indices of the lower convex hull of (time, error), from the fastest point to the most accurate.

    A mixture over the samples of any measured configurations attains every point of this hull in mean time
    and mean error, and none below it (the ROC convex hull, Provost and Fawcett 2001: a random choice between
    two classifiers realises the segment between them). Sorted by time, errors strictly falling; Andrew's
    monotone chain on the points sorted by (time, error).
    """
    hull: list = []
    for i in sorted(range(len(times)), key=lambda j: (times[j], errors[j])):
        while len(hull) >= 2 and ((times[hull[-1]] - times[hull[-2]]) * (errors[i] - errors[hull[-2]])
                                  - (errors[hull[-1]] - errors[hull[-2]]) * (times[i] - times[hull[-2]])) <= 0.0:
            hull.pop()
        hull.append(i)
    best = min(range(len(hull)), key=lambda j: errors[hull[j]])      # the first vertex with the smallest error
    return hull[:best + 1]


def _integral_from(u, g, start: float) -> float:
    """Integral of ``g`` over ``u >= start``, ``g`` linear between the ascending nodes ``u``.

    The start may fall between two nodes: it is inserted as a node, ``g`` there interpolated from its
    neighbours, so a jump of the integrand at the start costs no error of the order of the node spacing.
    """
    if start <= u[0]:
        return float(((g[1:] + g[:-1]) / 2.0 * numpy.diff(u)).sum())
    if start >= u[-1]:
        return 0.0
    j = int(numpy.searchsorted(u, start, side="right")) - 1
    at_start = g[j] + (g[j + 1] - g[j]) * (start - u[j]) / (u[j + 1] - u[j])
    rest = float(((g[j + 2:] + g[j + 1:-1]) / 2.0 * numpy.diff(u[j + 1:])).sum())
    return float((u[j + 1] - start) * (at_start + g[j + 1]) / 2.0 + rest)     # a float, not a numpy scalar


def _band_above_reach(x, envelope_log, registered_log, times: list, errors: list) -> tuple[float, float]:
    """Items 10 and 11: the part of the block-envelope band above the best mixture of these points, and the
    log-log area where that mixture lies below the registered chord (both in square decades).

    The band is the strip between the registered log-log chord (below) and the block envelope (above), where
    B3 turns a registered ``H0`` into ``advantage``. The best mixture with mean time at most ``x`` reaches
    their hull (``_mixture_hull``) at ``x``: flat behind the most accurate vertex, nothing before the fastest
    one (there no mixture has so small a mean time). Where it lies below the registered chord, the whole band
    at that time lies above it; the depth below the chord is no part of the band (the registered rule says
    ``advantage`` there already) and is the second number. Before v5 was merged both were one area, which
    exceeded the band six-fold where a mixture of points further apart reaches below the registered front
    (preview re-read of seed 3, torus 16, 2026-12-10). For the lines of items 2 and 7 (mean over median
    ``f >= 1``) the two agree: such a line never lies below the registered chord.
    ``x`` are the chord's 2001 log-spaced abscissae with both ends, ``envelope_log`` and ``registered_log`` the
    logs of the envelope and the registered chord there. Trapezoid rule over all of them: unlike items 2 and 7,
    whose integrand vanishes at the chord's ends, a mixture can reach below a front point's error (the first
    draft summed the interior abscissae only and missed its own quadrature by 3e-5 in CI).
    """
    hull = _mixture_hull(times, errors)
    reach = numpy.log(numpy.interp(x, [times[i] for i in hull], [errors[i] for i in hull]))
    u, start = numpy.log(x), math.log(times[hull[0]])
    band = numpy.maximum(envelope_log - numpy.maximum(reach, registered_log), 0.0)
    below = numpy.maximum(registered_log - reach, 0.0)
    return _integral_from(u, band, start) / _LN10 ** 2, _integral_from(u, below, start) / _LN10 ** 2


def _front(points: list, n: int) -> dict:
    """The front of all blocks, the block of each front point, and the chords between two blocks."""
    times = [p["median_wall_time_s"] for p in points]
    errors = [p["mean_rel_l2"] for p in points]
    index = [int(i) for i in pp.pareto_frontier(times, errors)]
    owner = [points[i]["n_solve"] // n for i in index]
    means = [p["mean_wall_time_s"] for p in points] if _mean_wall_times(points)["stored"] else None
    blocks = {k: ([p["median_wall_time_s"] for p in points if p["n_solve"] == k * n],
                  [p["mean_rel_l2"] for p in points if p["n_solve"] == k * n]) for k in pp._REGISTERED_REFINEMENTS}
    log_range = math.log(times[index[-1]] / times[index[0]]) if len(index) > 1 else 0.0
    chords = []
    for a in range(len(index) - 1):
        if owner[a] == owner[a + 1]:
            continue
        (t0, e0), (t1, e1) = (times[index[a]], errors[index[a]]), (times[index[a + 1]], errors[index[a + 1]])
        worst_env = worst_att = (1.0, None)
        log_ratio = []
        for x in numpy.exp(numpy.linspace(math.log(t0), math.log(t1), CHORD_ABSCISSAE + 1))[1:-1]:
            x = float(x)
            registered = pp.error_at_time(times, errors, x)
            envelope = min(v for v in (pp._block_envelope_values(bt, be, 1.0, x)[0] for bt, be in blocks.values())
                           if v is not None)
            attained = pp._attained_values(times, errors, 1.0, x)[0]
            if envelope / registered > worst_env[0]:
                worst_env = (envelope / registered, x)
            if attained / registered > worst_att[0]:
                worst_att = (attained / registered, x)
            log_ratio.append(math.log(envelope / registered))
        mix_x, mix_log = _mixture_over_registered(t0, e0, t1, e1)          # the same abscissae as above
        # where the envelope lies above the mixture line a mixture of the two front points beats the outcome
        above = numpy.maximum(numpy.asarray(log_ratio) - mix_log, 0.0)
        registered_log = math.log(e0) + (numpy.log(mix_x) - math.log(t0)) * math.log(e1 / e0) / math.log(t1 / t0)
        shifted = {}
        for f in MIXTURE_MEAN_OVER_MEDIAN:
            # both configurations cost f times their median on average: the line moves right by f. Left of
            # f * t0 no mixture of these two points has that mean time: not counted (the part can only shrink).
            at = mix_x / f
            line = numpy.log(e0 + (e1 - e0) * (numpy.maximum(at, t0) - t0) / (t1 - t0))
            part = numpy.where(at >= t0, numpy.maximum(numpy.asarray(log_ratio) + registered_log - line, 0.0), 0.0)
            shifted[str(f)] = math.log(t1 / t0) / CHORD_ABSCISSAE * float(part.sum()) / _LN10 ** 2
        measured = hull_area = hull_below = None
        if means is not None:
            # the envelope at the chord's two ends too: there the mixtures of items 10 and 11 can lie below it
            ends = [min(v for v in (pp._block_envelope_values(bt, be, 1.0, edge)[0] for bt, be in blocks.values())
                        if v is not None) for edge in (t0, t1)]
            grid = numpy.concatenate(([t0], mix_x, [t1]))
            envelope_log = numpy.concatenate(([math.log(ends[0])], numpy.asarray(log_ratio) + registered_log,
                                              [math.log(ends[1])]))
            chord_log = numpy.concatenate(([math.log(e0)], registered_log, [math.log(e1)]))
            # item 10: the best mixture of the two front points at their measured mean times (mean time <= t):
            # the line from (mean0, e0) to (mean1, e1), e1 behind mean1; where the slower front point costs no
            # more on average (mean1 <= mean0) it alone, from mean1 on
            m0, m1 = means[index[a]], means[index[a + 1]]
            band, below = _band_above_reach(grid, envelope_log, chord_log, [m0, m1], [e0, e1])
            measured = {"mean_over_median": [m0 / t0, m1 / t1], "line_degenerate": not m1 > m0,
                        "area_decades2": band, "mixture_below_registered_area_decades2": below}
            # item 11: the best mixture of all points (their hull)
            hull_area, hull_below = _band_above_reach(grid, envelope_log, chord_log, means, errors)
        chords.append({"from": {"k": owner[a], "time_s": t0, "rel_l2": e0},
                       "to": {"k": owner[a + 1], "time_s": t1, "rel_l2": e1},
                       "share_of_front_log_time_range": math.log(t1 / t0) / log_range if log_range else None,
                       "block_envelope_over_registered_max": worst_env[0],
                       "block_envelope_over_registered_at_s": worst_env[1],
                       # trapezoid over the sampled abscissae; the ratio is 1 at both ends of the chord
                       "block_envelope_band_area_decades2": (
                           math.log(t1 / t0) / CHORD_ABSCISSAE * sum(log_ratio) / _LN10 ** 2),
                       "attained_over_registered_max": worst_att[0],
                       "attained_over_registered_at_s": worst_att[1],
                       "attained_over_registered_sup": e0 / e1,        # exact, approached at t1, never attained
                       "mixture_over_registered_max": float(math.exp(mix_log.max())),
                       "mixture_over_registered_at_s": float(mix_x[int(mix_log.argmax())]),
                       "mixture_band_area_decades2": (
                           math.log(t1 / t0) / CHORD_ABSCISSAE * float(mix_log.sum()) / _LN10 ** 2),
                       "block_envelope_above_mixture_area_decades2": (
                           math.log(t1 / t0) / CHORD_ABSCISSAE * float(above.sum()) / _LN10 ** 2),
                       "block_envelope_above_mixture_if_mean_over_median": shifted,
                       "block_envelope_above_mixture_at_measured_means": measured,
                       "block_envelope_above_mixture_hull_at_measured_means_area_decades2": hull_area,
                       "mixture_hull_below_registered_at_measured_means_area_decades2": hull_below})
    lifts = {f"k={k}": pp.chord_lift(bt, be, times, errors, reference=f"k={k}").to_dict()
             for k, (bt, be) in blocks.items()}
    # Measured points against the registered front: on every chord the turned outcomes are the log-log
    # triangle between the step and the chord, area ln(t1 / t0) ln(e0 / e1) / 2 (exact).
    area = {"between_blocks": 0.0, "inside_one_block": 0.0}
    # The mixture chord against the registered front: the part of that triangle below the straight line.
    mixture = {"between_blocks": 0.0, "inside_one_block": 0.0}
    for a in range(len(index) - 1):
        kind = "inside_one_block" if owner[a] == owner[a + 1] else "between_blocks"
        (t0, e0), (t1, e1) = (times[index[a]], errors[index[a]]), (times[index[a + 1]], errors[index[a + 1]])
        area[kind] += math.log(t1 / t0) * math.log(e0 / e1) / 2.0 / _LN10 ** 2
        mixture[kind] += (math.log(t1 / t0) / CHORD_ABSCISSAE
                          * float(_mixture_over_registered(t0, e0, t1, e1)[1].sum()) / _LN10 ** 2)
    vertices = None if means is None else [
        {"k": points[i]["n_solve"] // n, "steps": points[i]["steps"], "mean_wall_time_s": means[i],
         "rel_l2": errors[i], "on_median_front": i in index} for i in _mixture_hull(means, errors)]
    return {"front_blocks": owner, "front_time_range_s": [times[index[0]], times[index[-1]]],
            "chords_between_blocks": chords, "chord_lifts": lifts, "mixture_hull_at_measured_means": vertices,
            "attained_band_area_decades2": {**area, "total": area["between_blocks"] + area["inside_one_block"]},
            "mixture_band_area_decades2": {**mixture,
                                           "total": mixture["between_blocks"] + mixture["inside_one_block"]}}


def _decision_map(points: list, n: int) -> dict:
    """Every hypothetical outcome read with the code refinement_sensitivity runs (no copy, no decision)."""
    names = ("reference_or_all", "every_front", "block_envelope", "attained_points")
    counts = {"cells": 0, "registered_advantage": 0, "registered_evaluable_any_rule": 0, "not_interpolation_robust": 0,
              "registered_lifted_at_gino_latency": 0, "not_robust_on_chord_between_blocks": 0,
              "not_robust_inside_one_block": 0}
    times = [p["median_wall_time_s"] for p in points]
    errors = [p["mean_rel_l2"] for p in points]
    index = [int(i) for i in pp.pareto_frontier(times, errors)]
    front_t, front_e = [times[i] for i in index], [errors[i] for i in index]
    owner = [points[i]["n_solve"] // n for i in index]

    def between_blocks(rule: int, latency: float, upper: float) -> bool:
        """Whether the operating point of a rule (0: time = latency, 1: error = upper) sits on a cross-block chord."""
        for a in range(len(index) - 1):
            inside = (front_t[a] <= latency <= front_t[a + 1]) if rule == 0 else (front_e[a] >= upper >= front_e[a + 1])
            if inside and owner[a] != owner[a + 1]:
                return True
        return False
    per_reading = {name: {"removes_claim": 0, "adds_claim": 0} for name in names}
    # The block envelope with its own domain: the smallest per-block value wherever one exists, also where
    # the registered rule does not evaluate. Both extra regions are unbounded: these counts measure the window.
    own = {"removes_claim": 0, "adds_claim": 0, "adds_in_registered_domain": 0,
           "adds_runtime_rule_behind_slowest_front_point": 0, "adds_accuracy_rule_above_coarsest_front_error": 0}
    examples: dict = {name: None for name in names}
    for latency in MAP_LATENCIES:
        for upper in MAP_UPPERS:
            union, _fronts, guarded, context, lifts = pp._sensitivity_readings(points, n, upper, latency)
            counts["cells"] += 1
            counts["registered_advantage"] += union.verdict == "advantage"
            counts["registered_evaluable_any_rule"] += any(r.evaluable for r in union.rules)
            counts["registered_lifted_at_gino_latency"] += any(
                lift.error_ratio_at_gino_latency is not None and lift.error_ratio_at_gino_latency > 1.0 + 1e-12
                for lift in lifts)
            robust, cross = True, False
            for reading in (*guarded, *context):
                if reading.verdict == union.verdict:
                    continue
                robust = False
                cross = cross or any(reading.rules[i].claim != union.rules[i].claim
                                     and between_blocks(i, latency, upper) for i in range(2))
                key = "removes_claim" if union.verdict == "advantage" else "adds_claim"
                per_reading[reading.name][key] += 1
                if examples[reading.name] is None:
                    examples[reading.name] = {"latency_s": latency, "upper_rel_l2": upper,
                                              "registered": union.verdict, "reading": reading.verdict}
            counts["not_interpolation_robust"] += not robust
            counts["not_robust_on_chord_between_blocks"] += (not robust) and cross
            counts["not_robust_inside_one_block"] += (not robust) and not cross
            envelope = next(r for r in context if r.name == "block_envelope")
            # per rule the values of every block, kept by the reading also where it does not evaluate
            base = [min((v for _, v in rule.values if v is not None), default=None) for rule in envelope.rules]
            runtime = base[0] is not None and upper < base[0]
            accuracy = base[1] is not None and latency < base[1]
            if (runtime or accuracy) == (union.verdict == "advantage"):
                continue
            if union.verdict == "advantage":
                own["removes_claim"] += 1
                continue
            own["adds_claim"] += 1
            if envelope.verdict == "advantage":
                own["adds_in_registered_domain"] += 1
            elif runtime and latency > front_t[-1]:
                own["adds_runtime_rule_behind_slowest_front_point"] += 1
            elif accuracy and upper > front_e[0]:
                own["adds_accuracy_rule_above_coarsest_front_error"] += 1
    return {"counts": counts, "per_reading": per_reading, "first_disagreement": examples,
            "block_envelope_own_domain": own}


def _lift_margin(points: list, n: int, *, step: float = MARGIN_STEP, limit: float = MARGIN_LIMIT) -> dict:
    """How far the measured times are from a chord lift when one whole block gets cheaper or dearer.

    Every time of the ``k = 2`` block is divided (cheaper) or multiplied (dearer) by ``step ** m``,
    ``m = 0, 1, 2, ...`` up to ``limit``, and the exact chord lift over either block is recomputed; the
    first factor with a lift is reported, ``None`` if there is none. ``m = 0`` is the curve as measured:
    a curve that is lifted already reports the factor 1 both ways. A lift can end again at a larger
    factor (the added point drops below the chord): the first factor is where it starts.
    ``per_point_equivalent`` is the square root: the same relative shift when every ``k = 2`` time
    moves one way and every ``k = 1`` time the other. Errors are deterministic and stay.
    """
    times = [p["median_wall_time_s"] for p in points]
    errors = [p["mean_rel_l2"] for p in points]
    owner = [p["n_solve"] // n for p in points]

    def lifted(ts: list) -> bool:
        return any(pp.chord_lift([t for t, o in zip(ts, owner) if o == k], [e for e, o in zip(errors, owner) if o == k],
                                 ts, errors, reference=f"k={k}").lifted for k in pp._REGISTERED_REFINEMENTS)

    def first(direction: int) -> float | None:
        # the 1e-9 keeps the last rung when the limit is an exact power of the step
        for m in range(math.floor(math.log(limit) / math.log(step) + 1e-9) + 1):
            factor = step ** m
            if lifted([t * factor ** direction if o == 2 else t for t, o in zip(times, owner)]):
                return factor
        return None

    cheaper, dearer = first(-1), first(+1)
    by_steps: dict = {}
    for p in points:
        by_steps.setdefault(p["steps"], {})[p["n_solve"] // n] = p["median_wall_time_s"]
    ratios = [v[2] / v[1] for v in by_steps.values() if 1 in v and 2 in v]
    return {"ladder": {"step": step, "limit": limit},
            "lifted_as_measured": lifted(times),
            "k2_cheaper_first_factor_with_lift": cheaper,
            "k2_cheaper_per_point_equivalent": None if cheaper is None else math.sqrt(cheaper),
            "k2_dearer_first_factor_with_lift": dearer,
            "cost_ratio_k2_over_k1_at_equal_steps": [min(ratios), max(ratios)] if ratios else None}


def _time_perturbation(points: list, n: int, domain: str, *, factors: tuple = PERTURBATION_FACTORS,
                       draws: int = PERTURBATION_DRAWS) -> dict:
    """How far the measured times are from a chord lift: lifts under seeded multiplicative timing noise.

    Errors are deterministic and stay; every median wall time is multiplied by an independent factor
    ``exp(U(-ln f, ln f))``. Per factor: in how many draws the front of all blocks is lifted over the
    ``k = 1`` front, over the ``k = 2`` front, over either. The stream depends on the seed, ``n``, the
    domain and the factor only, so the same points give the same counts.
    """
    times = numpy.array([p["median_wall_time_s"] for p in points], dtype=float)
    errors = [p["mean_rel_l2"] for p in points]
    owner = [p["n_solve"] // n for p in points]

    def pattern(ts: list) -> list:
        return [owner[int(i)] for i in pp.pareto_frontier(ts, errors)]

    measured = pattern(times.tolist())
    rows = []
    for factor in factors:
        rng = numpy.random.default_rng([PERTURBATION_SEED, n, sorted(FACTORIES).index(domain),
                                        int(round(1000 * factor))])
        hits = {k: 0 for k in pp._REGISTERED_REFINEMENTS}
        either = same_front = 0
        for _ in range(draws):
            noisy = (times * numpy.exp(rng.uniform(-math.log(factor), math.log(factor), size=times.size))).tolist()
            lifted = [pp.chord_lift([t for t, o in zip(noisy, owner) if o == k],
                                    [e for e, o in zip(errors, owner) if o == k],
                                    noisy, errors, reference=f"k={k}").lifted for k in hits]
            for k, flag in zip(hits, lifted):
                hits[k] += flag
            either += any(lifted)
            same_front += pattern(noisy) == measured
        rows.append({"factor": factor, "draws_lifted_over": {f"k={k}": v for k, v in hits.items()},
                     "draws_lifted_over_any": either, "draws_front_blocks_unchanged": same_front})
    clean = [r["factor"] for r in rows if r["draws_lifted_over_any"] == 0]
    first = [r["factor"] for r in rows if r["draws_lifted_over_any"] > 0]
    return {"distribution": "independent log-uniform factor in [1/f, f] on every median wall time; errors unchanged",
            "seed": PERTURBATION_SEED, "draws": draws, "factors": rows,
            # only meaningful as a pair: no lift in any draw up to the first, a lift in some draw from the second
            "largest_factor_without_lift": max((f for f in clean if not first or f < min(first)), default=None),
            "smallest_factor_with_lift": min(first, default=None)}


def _r2_check(domain: str, n: int, points: list, *, dataset_seed: int, sample_ids: list, dataset_sha256: str) -> dict:
    """At N = 32, default seed and ids: the dataset digest and the deterministic errors against pilot r2.

    Where the comparison does not apply it says why; where it applies and the committed reference is
    missing, it fails (v1 skipped silently).
    """
    name = R2_REFERENCE.format(domain=domain)
    if n != 32 or dataset_seed != R2_DATASET_SEED:
        return {"applicable": False, "reason": "pilot r2 holds N = 32 with dataset seed 1 only"}
    path = _REPO / name
    if not path.is_file():
        return {"applicable": True, "reference": name, "within_rtol": False, "reason": "reference file missing"}
    case = json.loads(path.read_text(encoding="utf-8"))["cases"][0]
    if list(case["sample_ids"]) != list(sample_ids):
        return {"applicable": False, "reason": "other sample ids than pilot r2"}
    reference = {(p["n_solve"], p["steps"]): p["mean_rel_l2"] for p in case["points"]["linear"]
                 if p["scheme"] == "cn" and p["n_solve"] in (n, 2 * n)}
    pairs = [(p["mean_rel_l2"], reference[(p["n_solve"], p["steps"])]) for p in points]
    deviation = max(abs(value - ref) / ref for value, ref in pairs)
    bitwise = all(value == ref for value, ref in pairs)
    same_data = case["dataset_sha256"] == dataset_sha256
    return {"applicable": True, "reference": name, "max_relative_deviation": deviation, "bitwise": bitwise,
            "same_dataset_sha256": same_data, "within_rtol": same_data and deviation <= R2_RTOL}


def _registered_pair(domain: str, n: int) -> str | None:
    """The preregistered test set of this (domain, N), or None: the default also measures unregistered pairs."""
    for name, (short, lattices, _ids) in pp.PREREGISTERED_TEST_SETS.items():
        if pp._LATTICE_DOMAIN[short] == domain and n in lattices:
            return name
    return None


def _registered_rows(rows: list, n: int) -> bool:
    steps = list(pp._DEFAULT_STEPS_GRID)
    return (len(rows) == 2 * len(steps)
            and [p["n_solve"] for p in rows] == [n] * len(steps) + [2 * n] * len(steps)
            and [p["prolongation"] for p in rows] == ["none"] * len(steps) + ["linear"] * len(steps)
            and [p["steps"] for p in rows] == steps + steps)


def _read_case(domain: str, n: int, rows: list, *, dataset_seed: int, sample_ids: list, dataset_sha256: str) -> dict:
    """Every reading of one measured curve (items 1 to 8) and the instrument checks; measures nothing."""
    front = _front(rows, n)
    decision_map = _decision_map(rows, n)
    r2 = _r2_check(domain, n, rows, dataset_seed=dataset_seed, sample_ids=sample_ids, dataset_sha256=dataset_sha256)
    own = decision_map["block_envelope_own_domain"]
    checks = {"registered_curve": _registered_rows(rows, n),
              "no_guarded_reading_adds_a_claim": all(decision_map["per_reading"][g]["adds_claim"] == 0
                                                     for g in ("reference_or_all", "every_front")),
              # every claim the envelope adds with its own domain is explained: inside the registered
              # domain it is the context reading's, outside it is one of the two extrapolations
              "own_domain_claims_are_classified": (
                  own["adds_in_registered_domain"] == decision_map["per_reading"]["block_envelope"]["adds_claim"]
                  and own["adds_claim"] == own["adds_in_registered_domain"]
                  + own["adds_runtime_rule_behind_slowest_front_point"]
                  + own["adds_accuracy_rule_above_coarsest_front_error"])}
    if r2["applicable"]:
        checks["errors_equal_committed_pilot_r2"] = r2["within_rtol"]
    return {"registered_test_set": _registered_pair(domain, n),
            "points": rows, "front": front, "decision_map": decision_map,
            "time_perturbation": _time_perturbation(rows, n, domain, factors=PERTURBATION_FACTORS,
                                                    draws=PERTURBATION_DRAWS),
            "lift_margin": _lift_margin(rows, n), "mean_wall_times": _mean_wall_times(rows),
            "pilot_r2_cross_check": r2, "checks": checks}


def _case(domain: str, n: int, args: argparse.Namespace) -> dict:
    config = HeatOperatorTaskConfig(domain=domain)
    lattice = FACTORIES[domain](n)
    ids = tuple(range(args.first_id, args.first_id + args.samples))
    data = generate_dataset(config, n=n, sample_ids=ids, dataset_seed=args.dataset_seed)
    started = time.perf_counter()
    curve = pp.registered_baseline_curve(config, data["u0"], data["uT"], lattice, timed_samples=args.timed_samples)
    elapsed = time.perf_counter() - started
    points = [p.to_dict() for p in curve]
    read = _read_case(domain, n, _rows(points), dataset_seed=args.dataset_seed, sample_ids=[ids[0], ids[-1]],
                      dataset_sha256=data["manifest"]["dataset_sha256"])
    # the rows drop scheme and lattice; the registered-curve check of a measurement covers them here
    read["checks"]["registered_curve"] = (read["checks"]["registered_curve"] and all(
        p["scheme"] == pp._REGISTERED_SCHEME and p["n"] == n for p in points))
    # item 9: a measurement of v4 must carry the mean times; fail closed if a point lacks one
    read["checks"]["mean_wall_time_stored"] = read["mean_wall_times"]["stored"]
    print(f"[E1D-PILOT] {domain} N={n}: curve {elapsed:.1f} s; front blocks {read['front']['front_blocks']}",
          file=sys.stderr)
    return {"domain": domain, "n": n, "num_nodes": lattice.num_nodes, "sample_ids": [ids[0], ids[-1]],
            "sample_count": len(ids), "timed_samples": args.timed_samples,
            "dataset_sha256": data["manifest"]["dataset_sha256"], "curve_wall_time_s": elapsed, **read}


def _reproduces(read: dict, stored: dict) -> bool:
    """The discrete readings of a stored case come back: front blocks, lift flags, chords, every map count."""
    old_front, old_map = stored["front"], stored["decision_map"]
    return (read["front"]["front_blocks"] == old_front["front_blocks"]
            and {k: v["lifted"] for k, v in read["front"]["chord_lifts"].items()}
            == {k: v["lifted"] for k, v in old_front["chord_lifts"].items()}
            and len(read["front"]["chords_between_blocks"]) == len(old_front["chords_between_blocks"])
            and all(read["decision_map"]["counts"][k] == v for k, v in old_map["counts"].items())
            and read["decision_map"]["per_reading"] == old_map["per_reading"])


def _lf_sha256(raw: bytes) -> str:
    """sha256 of the LF-normalised bytes: the same digest for a checkout with LF and with CRLF line ends."""
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def _digests(raw: bytes) -> frozenset:
    """Every digest a reread_of link may give for these bytes: as read, LF-normalised, CRLF (Windows checkout)."""
    lf = raw.replace(b"\r\n", b"\n")
    return frozenset(hashlib.sha256(b).hexdigest() for b in (raw, lf, lf.replace(b"\n", b"\r\n")))


def _same_measurement(stored: dict, origin: dict) -> bool:
    """A re-read copies the measured points: every case of the re-read report is the origin's, point for point."""
    keys = ("domain", "n", "sample_ids", "dataset_sha256", "points")
    cases, before = stored.get("cases"), origin.get("cases")
    return (isinstance(cases, list) and isinstance(before, list) and len(cases) == len(before)
            and stored.get("dataset_seed") == origin.get("dataset_seed")
            and all(isinstance(c, dict) and isinstance(b, dict) and all(c.get(k) == b.get(k) for k in keys)
                    for c, b in zip(cases, before)))


def _resolve_origin(stored: dict) -> tuple[dict, str] | None:
    """The report a re-read report names in ``reread_of``, verified, with its LF digest; None if any check fails.

    The link must name a file inside this repository whose bytes have the linked sha256, holding a report of
    this script with the same measured points (``_same_measurement``). Nothing the report says of itself counts.
    """
    origin = stored.get("reread_of")
    if not isinstance(origin, dict) or not isinstance(origin.get("path"), str) or not isinstance(
            origin.get("sha256"), str):
        return None
    root = _REPO.resolve(strict=True)
    try:
        # a link written on Windows has backslashes; strict: no dangling link, every ".." and symlink resolved
        path = (root / origin["path"].replace("\\", "/")).resolve(strict=True)
        if not path.is_relative_to(root):       # no absolute path, no "..", no symlink out of the repository
            return None
        raw = path.read_bytes()
        if origin["sha256"] not in _digests(raw):
            return None
        before = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):               # ValueError covers UnicodeDecodeError and JSONDecodeError
        return None
    if not isinstance(before, dict) or before.get("schema") not in _REREADABLE or not _same_measurement(stored, before):
        return None
    return before, _lf_sha256(raw)


def _means_required(stored: dict, digest: str) -> bool:
    """Whether the measurement behind a stored report collected mean times (item 9); ``digest``: ``_lf_sha256``.

    No only for a measurement of the closed set ``_MEDIANS_ONLY_MEASUREMENTS`` and for a re-read whose
    ``reread_of`` chain, verified link by link (``_resolve_origin``), ends in one of them. Everything else
    -- a measurement of any schema, a re-read of a file that is not here or not the same, a chain longer
    than ``_CHAIN_LIMIT`` -- requires the means (fail closed). The report's schema label and its own
    ``mean_wall_times_required`` are not read (cross-family review 1e3fa243, part 3).
    """
    for _ in range(_CHAIN_LIMIT + 1):
        if digest in _MEDIANS_ONLY_MEASUREMENTS:
            return False
        if stored.get("reread_of") is None:
            return True
        resolved = _resolve_origin(stored)
        if resolved is None:
            return True
        stored, digest = resolved
    return True


def _reread_case(stored: dict, dataset_seed: int, *, means_required: bool) -> dict:
    """One case of an earlier report read again from its measured points; the stored readings must come back.

    ``means_required`` comes from ``_means_required``, not from the points: a measurement of v4 or later
    whose points all lost their mean must fail, not pass as if it were one of the runs of 2026-12-04.
    """
    read = _read_case(stored["domain"], stored["n"], stored["points"], dataset_seed=dataset_seed,
                      sample_ids=stored["sample_ids"], dataset_sha256=stored["dataset_sha256"])
    if means_required:
        read["checks"]["mean_wall_time_stored"] = read["mean_wall_times"]["stored"]
    read["checks"]["reread_reproduces_stored_readings"] = _reproduces(read, stored)
    kept = {k: stored[k] for k in ("domain", "n", "num_nodes", "sample_ids", "sample_count", "timed_samples",
                                   "dataset_sha256", "curve_wall_time_s")}
    return {**kept, **read}


def _load_reread(path: Path) -> tuple[dict, dict, str]:
    """The stored report, its ``reread_of`` entry for the new report, and its LF digest (``_means_required``)."""
    raw = path.read_bytes()
    stored = json.loads(raw.decode("utf-8"))
    if stored.get("schema") not in _REREADABLE:
        raise SystemExit(f"--reread: {path} is not a report of this script (schema {stored.get('schema')!r})")
    if stored.get("chord_abscissae") != CHORD_ABSCISSAE or stored.get("map_grid", {}).get("latencies_s") != [
            MAP_LATENCIES[0], MAP_LATENCIES[-1], len(MAP_LATENCIES)] or stored["map_grid"].get("uppers_rel_l2") != [
            MAP_UPPERS[0], MAP_UPPERS[-1], len(MAP_UPPERS)]:
        raise SystemExit("--reread: the stored report used another map grid or chord sampling")
    try:
        shown = path.resolve().relative_to(_REPO.resolve()).as_posix()    # the same link on Windows and Linux
    except ValueError:
        shown = path.name
    return stored, {"path": shown, "sha256": hashlib.sha256(raw).hexdigest(), "schema": stored["schema"],
                    "source": stored["source"], "environment": stored["environment"]}, _lf_sha256(raw)


def build_report(args: argparse.Namespace) -> dict:
    reread_of = None
    if args.reread is not None:
        stored, reread_of, digest = _load_reread(args.reread)
        dataset_seed = stored["dataset_seed"]
        means_required = _means_required(stored, digest)
        cases = [_reread_case(case, dataset_seed, means_required=means_required) for case in stored["cases"]]
        environment = {"python": platform.python_version(), "numpy": numpy.__version__, "torch": torch.__version__,
                       "platform": platform.platform(), "machine": platform.machine(),
                       "note": "environment of the re-reading; the times were measured in reread_of.environment"}
    else:
        if args.samples < 1 or args.timed_samples < 1 or args.timed_samples > args.samples:
            raise SystemExit("need 1 <= --timed-samples <= --samples")
        ids = range(args.first_id, args.first_id + args.samples)
        if any(i in r for i in ids for r in _REGISTERED_RANGES):
            raise SystemExit("pilot ids overlap a registered id range of the preregistration")
        unknown = [d for d in args.domains if d not in FACTORIES]
        if unknown or any(n < 1 for n in args.eval_n):
            raise SystemExit(f"unknown domain {unknown} or non-positive lattice in --eval-n")
        if args.threads is not None:
            torch.set_num_threads(args.threads)
        dataset_seed = args.dataset_seed
        means_required = True                  # a measurement of this script collects the mean times
        cases = [_case(domain, n, args) for domain in args.domains for n in args.eval_n]
        environment = {
            "python": platform.python_version(), "numpy": numpy.__version__, "torch": torch.__version__,
            "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(), "threads_pinned": args.threads,
            "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                         "MKL_NUM_THREADS")},
        }
    return {
        "schema": SCHEMA,
        "grade": "diagnostic",
        "adr": "ADR-003 E1d",
        "claim_boundary": ("instrument measurement on pilot ids outside the registered id ranges; not a Phase 1 "
                           "result; no model fitted, the GINO outcomes of the map are hypothetical and a share of "
                           "map cells is no probability; wall times are this machine's, not the D5 machine's; the "
                           "perturbed times are synthetic noise, not measurements; decision support for the owner's "
                           "E1d choice (A / B1 / B2 / B3 / C), no rule changed"),
        "source": _source_revision(),
        "reread_of": reread_of,
        # item 9: whether the measurement behind this report collected mean times; output only, since v5
        # no re-read reads it back (the closed set and the verified reread_of chain decide)
        "mean_wall_times_required": means_required,
        "environment": environment,
        "registered": {"refinements": list(pp._REGISTERED_REFINEMENTS), "prolongation": pp._REGISTERED_PROLONGATION,
                       "scheme": pp._REGISTERED_SCHEME, "steps_grid": list(pp._DEFAULT_STEPS_GRID),
                       "timing_protocol": pp.TimingProtocol().canonical()},
        "map_grid": {"latencies_s": [MAP_LATENCIES[0], MAP_LATENCIES[-1], len(MAP_LATENCIES)],
                     "uppers_rel_l2": [MAP_UPPERS[0], MAP_UPPERS[-1], len(MAP_UPPERS)], "step_decades": 0.1},
        "chord_abscissae": CHORD_ABSCISSAE,
        "time_perturbation": {"factors": list(PERTURBATION_FACTORS), "draws": PERTURBATION_DRAWS,
                              "seed": PERTURBATION_SEED},
        "lift_margin": {"step": MARGIN_STEP, "limit": MARGIN_LIMIT},
        "mixture_mean_over_median": list(MIXTURE_MEAN_OVER_MEDIAN),
        "dataset_seed": dataset_seed,
        "cases": cases,
        "passed": bool(cases) and all(all(c["checks"].values()) for c in cases),
    }


def main(args: argparse.Namespace) -> int:
    report = build_report(args)
    text = json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if args.output:
        # LF on every platform (Issue #123): a re-read hashes these bytes, and the D5 candidate is Windows
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)
    for case in report["cases"]:
        m = case["decision_map"]
        chords = [(round(c["share_of_front_log_time_range"], 3), round(c["block_envelope_over_registered_max"], 3))
                  for c in case["front"]["chords_between_blocks"]]
        lifts = {k: v["lifted"] for k, v in case["front"]["chord_lifts"].items()}
        noise = case["time_perturbation"]
        margin, front = case["lift_margin"], case["front"]
        attained = front["attained_band_area_decades2"]["total"]      # zero for a front of one point
        share = round(front["mixture_band_area_decades2"]["total"] / attained, 3) if attained else None
        beaten = [[round(part / c["block_envelope_band_area_decades2"], 3)
                   for part in (c["block_envelope_above_mixture_area_decades2"],
                                *c["block_envelope_above_mixture_if_mean_over_median"].values())]
                  for c in front["chords_between_blocks"] if c["block_envelope_band_area_decades2"]]
        # item 10: the same share at the measured mean times (None: no means stored, or a degenerate line)
        at_means = [None if (c.get("block_envelope_above_mixture_at_measured_means") or {}).get("area_decades2") is None
                    else round(c["block_envelope_above_mixture_at_measured_means"]["area_decades2"]
                               / c["block_envelope_band_area_decades2"], 3)
                    for c in front["chords_between_blocks"] if c["block_envelope_band_area_decades2"]]
        at_hull = [None if c.get("block_envelope_above_mixture_hull_at_measured_means_area_decades2") is None
                   else round(c["block_envelope_above_mixture_hull_at_measured_means_area_decades2"]
                              / c["block_envelope_band_area_decades2"], 3)
                   for c in front["chords_between_blocks"] if c["block_envelope_band_area_decades2"]]
        hull_below = [None if c.get("mixture_hull_below_registered_at_measured_means_area_decades2") is None
                      else round(c["mixture_hull_below_registered_at_measured_means_area_decades2"], 5)
                      for c in front["chords_between_blocks"] if c["block_envelope_band_area_decades2"]]
        print(f"[E1D-PILOT] {case['domain']} N={case['n']}: front {case['front']['front_blocks']}; chords between "
              f"blocks {chords}; "
              f"lifted {lifts}; timing noise: no lift up to x{noise['largest_factor_without_lift']}, first at "
              f"x{noise['smallest_factor_with_lift']}; a lift needs k=2 cheaper by "
              f"x{margin['k2_cheaper_first_factor_with_lift']} (cost ratio k=2/k=1 "
              f"{margin['cost_ratio_k2_over_k1_at_equal_steps']}); mixture chord leaves {share} of the attained "
              f"band, of the envelope band between blocks {beaten} lies above the mixture line (mean over median 1, "
              f"{MIXTURE_MEAN_OVER_MEDIAN}), {at_means} at the measured means, {at_hull} above their mixture hull "
              f"(which lies {hull_below} square decades below the registered chord; mean over median of all "
              f"points {case['mean_wall_times']['mean_over_median_min']}.."
              f"{case['mean_wall_times']['mean_over_median_max']}); "
              f"envelope with its own "
              f"domain {m['block_envelope_own_domain']}; "
              f"map {m['counts']}; readings {m['per_reading']}; "
              f"checks {case['checks']}",
              file=sys.stderr)
    bound = _report_source_binding(report["source"], "E1D-PILOT")
    ok = report["passed"] and bound
    print(f"[E1D-PILOT] passed={report['passed']} bound={bound} | {'PASS' if ok else 'FAIL'}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(_ARGS))
