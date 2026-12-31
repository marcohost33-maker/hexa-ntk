"""
phase1_protocol_hex_v3.py
=========================
Phase 1 evaluation-protocol instruments (contract: spec/PHASE1_PROTOCOL_v1.md)
for sections 4-7 of spec/PREREGISTRATION_PHASE1_v1.md:

- the timing protocol (warm-up, repeats, median, percentile bootstrap);
- the mechanistic cost-accuracy curve (Crank-Nicolson baseline over a
  ``steps`` grid, accuracy and latency per point), since 2026-11-05 also with
  a spatial refinement of the solve (``N_solve = k N``, injection onto the
  evaluation nodes; spec section 2a, D-T1-2; a decision accepts only the
  registered refinements, ``k`` in ``(1, 2)`` since ADR-003 E1;
  ``registered_baseline_curve`` produces exactly that curve);
- the linear comparator beside the curve (spec section 2b, D-T1-1): the exact
  T1 linear map (an oracle from the basis) or a fitted POD-ridge map, timed
  with the same protocol; reported, read by no decision rule;
- the Pareto-efficient frontier with log-log interpolation and NO
  extrapolation;
- the IQM (trimmed mean, Agarwal et al. 2021) with its two-stage paired
  bootstrap (seeds and sample ids resampled independently -- a crossed
  design, Owen's pigeonhole bootstrap -- one index set shared by every test
  set so the resolution axis stays paired);
- the preregistered decision rules (equal runtime, equal accuracy, baseline
  floor, no claim outside the measured range);
- the refinement sensitivity of a decision (spec section 5b, ADR-003 E1d):
  a DIAGNOSTIC report of the verdict per registered block, of two guarded
  readings and of the exact chord lift; it changes no rule;
- the break-even query count;
- the run manifest with its SHA-256.

Dependencies: numpy, plus the T1 task module ``heat_operator_task_hex_v3``
(which imports torch for its dataset types), the FV solver's lattices and
``nested_node_index``, and ``linear_baseline_hex_v3`` (POD-ridge); earlier
versions claimed numpy alone (issue #82). Instruments only: nothing
here trains, tunes or scores a model on T1 data. Every result of these functions is a measurement of the instrument
on the numbers it was given, never a scientific claim.
"""

from __future__ import annotations

__all__ = [
    "PROTOCOL_ID",
    "PREREGISTERED_CONFIDENCE",
    "PREREGISTERED_BOOTSTRAP_RESAMPLES",
    "PREREGISTERED_IQM_PROPORTION",
    "TimingProtocol",
    "LatencyMeasurement",
    "measure_latency",
    "CostAccuracyPoint",
    "PROPOSED_REFINEMENTS",
    "baseline_cost_accuracy_curve",
    "registered_baseline_curve",
    "exact_linear_map",
    "LinearComparatorPoint",
    "linear_comparator_point",
    "COMPARATOR_ROLES",
    "SplitProbeRelation",
    "ComparatorSplitProbe",
    "comparator_split_probe",
    "pareto_frontier",
    "error_at_time",
    "time_at_error",
    "interquartile_mean",
    "BootstrapSummary",
    "PairingError",
    "ood_loss",
    "seed_t_upper",
    "paired_bootstrap_iqm",
    "PREREGISTERED_SEEDS",
    "PREREGISTERED_TEST_SAMPLES",
    "PREREGISTERED_TRAINING_SEEDS",
    "PREREGISTERED_TEST_SETS",
    "RuleVerdict",
    "DecisionSummary",
    "DecisionInputError",
    "DecisionProvenanceError",
    "decide_test_set",
    "PreregisteredDecision",
    "decide_preregistered",
    "verify_preregistered_decision",
    "FrontReading",
    "GuardedRule",
    "GuardedReading",
    "ChordLift",
    "RefinementSensitivity",
    "chord_lift",
    "refinement_sensitivity",
    "break_even_queries",
    "break_even_at_equal_accuracy",
    "RunManifestError",
    "file_sha256",
    "preregistration_status",
    "is_approved",
    "source_revision",
    "build_run_manifest",
    "FLOAT32_UNIT_ROUNDOFF",
    "FLOAT64_UNIT_ROUNDOFF",
    "cdist_rounding_margin",
    "RadiusStabilityVerdict",
    "radius_graph_stability",
]

import dataclasses
import datetime
import hashlib
import json
import math
import numbers
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from heat_operator_task_hex_v3 import (
    HeatOperatorTaskConfig,
    evaluate_predictions,
    evaluate_sample,
    mechanistic_baseline,
    mode_basis,
)
from hex_fv_solver_hex_v3 import (
    HexLattice,
    _check_lattice,
    nested_node_index,
    prolongate_linear,
    torus_hex_lattice,
    triangle_hex_lattice,
)
from linear_baseline_hex_v3 import LeakageError, LinearBaselineConfig, PODRidgeBaseline, _row_hashes

PROTOCOL_ID = "PHASE1_PROTOCOL_v1"
_MANIFEST_SCHEMA = "hexantk_phase1_run_manifest_v1"
_DEFAULT_STEPS_GRID = (1, 2, 4, 8, 16, 32, 64)
# Spatial refinement of the baseline solve, N_solve = k * N_eval (spec section 2a, D-T1-2).
# Owner decision 2026-11-08 (ADR-003 E1 = A, ENTSCHEIDE_LOG E1108-01: "faire lineare
# Prolongation k in (1,2)"): the DRAFT preregistration (:134-137) runs the curve for k in
# (1, 2), the k = 2 block from the timed linear prolongation of u0. k = 4 brings nothing on the
# fair path (pilot r2) and is not registered. This tuple changes with that text, never on its own.
_REGISTERED_REFINEMENTS = (1, 2)
#: The refinement set the D-T1-2 pilot measures (scripts/oracles/t1_baseline_refinement_pilot.py
#: default); k = 4 was measured and not registered (ADR-003 E1 = A, see above).
PROPOSED_REFINEMENTS = (1, 2, 4)
# How a refined solve gets its initial condition on k N (spec section 2a): "linear" is the
# piecewise-linear prolongation of u0 from N, inside the timed call (what a practitioner with u0
# on N can do); "exact" is the task's exact field of the mode coefficients, untimed (an oracle
# upper bound, information the model never sees). Only "linear" can be registered; the k = 1
# block carries "none".
_REGISTERED_PROLONGATION = "linear"
_PROLONGATIONS = ("linear", "exact")
# The scheme of a registered point: plain Crank-Nicolson. "cn_richardson_h" (section 2a,
# Richardson extrapolation in h between the levels n_solve / 2 and n_solve) is reported only.
_REGISTERED_SCHEME = "cn"
_SCHEMES = ("cn", "cn_richardson_h")
# The CG tolerance of the baseline. The preregistration names the method (:128-133,
# ``mechanistic_baseline`` as verified in Phase 0) but writes out no tolerance; this is
# the verified default, and decide_preregistered requires it (Equalita R5-F1; whether
# the preregistration should name it is an owner question).
_REGISTERED_BASELINE_RTOL = 1e-12
# The wall clock of the timing protocol (spec section 1, ``measure_latency``'s default). The
# producer takes any ``clock`` (tests pass a fake one); a point timed with another clock carries
# its name and is refused for a decision (self-check of the R5-F1 fix, same class: a producer
# parameter that sets the time values).
_REGISTERED_CLOCK = "time.perf_counter"
# The preregistered statistic, single source for every default below and for
# the binding in ``decide_test_set``: spec/PREREGISTRATION_PHASE1_v1.md
# section 5 ("the IQM of the five seed-level mean errors; its 95 % interval
# uses a two-stage paired bootstrap with 10 000 resamples") and section 6 ("the
# upper 95 % CI bound"); spec/PHASE1_PROTOCOL_v1.md sections 1, 4 and 5.
PREREGISTERED_CONFIDENCE = 0.95
PREREGISTERED_BOOTSTRAP_RESAMPLES = 10_000
PREREGISTERED_IQM_PROPORTION = 0.25
# Section 3 [D2] seeds 0-4 and [D3] 500 samples per test set: a summary over a
# subset of seeds or samples is another statistic (Equalita R2-P2-1).
PREREGISTERED_SEEDS = 5
# 97.5 % quantile of Student's t with PREREGISTERED_SEEDS - 1 degrees of freedom.
_T_975_DF4 = 2.7764451051977987
PREREGISTERED_TEST_SAMPLES = 500
# The wall times of a baseline point are those of the first 50 of the 500 test inputs
# (owner decision 2026-12-29, preregistration section 8); the errors use all of them.
PREREGISTERED_TIMED_SAMPLES = 50
# The seeds and test sets themselves (preregistration section 2, [D2] training
# seeds 0-4, [D3] sample-id table): the decision-grade entry
# ``decide_preregistered`` accepts raw errors only for these.
PREREGISTERED_TRAINING_SEEDS = (0, 1, 2, 3, 4)
PREREGISTERED_TEST_SETS: Mapping[str, Tuple[str, Tuple[int, ...], range]] = MappingProxyType({
    "id": ("triangle", (32,), range(100000, 100500)),
    "resolution_ood": ("triangle", (16, 64, 128), range(100000, 100500)),
    "composite_ood": ("torus", (32,), range(200000, 200500)),
})
# The registered domain names above as the lattice spells them (HexLattice.domain,
# heat_operator_task_hex_v3._DOMAINS): a baseline point carries the lattice's spelling.
_LATTICE_DOMAIN: Mapping[str, str] = MappingProxyType({"triangle": "triangle_dirichlet", "torus": "torus_periodic"})
_DECISION_SCHEMA = "hexantk_phase1_decision_record_v1"
_AUTHENTICITY = ("unattested: the record_sha256 is a self-digest; it shows that the record follows from "
                 "the named raw bytes, not who produced those bytes (no signature, no pipeline attestation)")
# \Z, not $: `$` also matches before a final "\n", so "a" * 40 + "\n" passed (HNT-R86-03, #82).
_HEX40 = re.compile(r"^[0-9a-f]{40}\Z")
_HEX64 = re.compile(r"^[0-9a-f]{64}\Z")
_ROOT = Path(__file__).resolve().parents[2]
# Run-manifest content fixed by spec/PREREGISTRATION_PHASE1_v1.md (Equalita R3 F2): the
# file itself (:222), the train pool 0..1999 of the [D3] table (:66) and D7 (:94).
_PREREGISTRATION_FILE = _ROOT / "spec" / "PREREGISTRATION_PHASE1_v1.md"
# The start of the status line of that file, and an approval (its section "Approval"). [0-9]: a \d also
# matches the digits of other scripts.
_STATUS_MARK = "**Status:** "
_APPROVED = re.compile(r"APPROVED ([0-9]{4}-[0-9]{2}-[0-9]{2})")
_REGISTERED_TRAIN_POOL = range(0, 2000)
_REGISTERED_NEURALOPERATOR = "2.0.0"


# ------------------------------------------------------------------
# Validation helpers (fail closed, spec section 8)
# ------------------------------------------------------------------


def _is_real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _finite_float(value: Any, *, name: str) -> float:
    if not _is_real(value):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive_float(value: Any, *, name: str) -> float:
    result = _finite_float(value, name=name)
    if result <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return result


def _non_negative_float(value: Any, *, name: str) -> float:
    result = _finite_float(value, name=name)
    if result < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return result


def _int_at_least(value: Any, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return int(value)


def _confidence(value: Any) -> float:
    result = _finite_float(value, name="confidence")
    if not 0.0 < result < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {value!r}")
    return result


def _proportion(value: Any) -> float:
    result = _finite_float(value, name="proportion")
    if not 0.0 <= result < 0.5:
        raise ValueError(f"proportion must lie in [0, 0.5), got {value!r}")
    return result


def _finite_vector(value: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be a real numeric array")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _positive_vector(value: Any, *, name: str) -> np.ndarray:
    arr = _finite_vector(value, name=name)
    if np.any(arr <= 0.0):
        raise ValueError(f"{name} must be > 0 (values are interpolated on a log scale)")
    return arr


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed))


def _finite_stat(fn: Callable[..., Any], arr: np.ndarray, **kwargs: Any) -> Any:
    """``fn`` (np.mean, np.median, np.quantile) on finite data, never inf (spec section 8).

    The sums inside a mean, the pair average of a median and the difference
    inside a quantile's interpolation overflow for finite values near the
    float limit (issue #82 F-E5: IQM([1e308] * 3) was inf). Only then the
    statistic is recomputed on a copy scaled by a power of two small enough
    for every intermediate to stay finite, and scaled back; both scalings are
    exact (outside the subnormal range). Wherever the plain evaluation is
    finite its result is returned unchanged, bit for bit -- also per element:
    only the non-finite entries of a row-wise result are replaced (Codex on
    #93: rescaling every row underflowed a row of 5e-324 to 0 next to one
    overflowing row).
    """
    with np.errstate(over="ignore", invalid="ignore"):
        out = fn(arr, **kwargs)
    if np.all(np.isfinite(out)):
        return out
    axis = kwargs.get("axis")
    n = arr.size if axis is None else arr.shape[axis]
    scale = 2.0 ** -(max(1, int(n)).bit_length() + 1)
    with np.errstate(under="ignore"):
        fallback = fn(arr * scale, **kwargs) / scale
    return np.where(np.isfinite(out), out, fallback)


def _percentile_interval(stats: np.ndarray, confidence: float) -> Tuple[float, float]:
    alpha = (1.0 - confidence) / 2.0
    low, high = _finite_stat(np.quantile, stats, q=[alpha, 1.0 - alpha])
    return float(low), float(high)


# ------------------------------------------------------------------
# Section 1: timing protocol
# ------------------------------------------------------------------


@dataclass(frozen=True)
class TimingProtocol:
    """Warm-up, repeats and the bootstrap of the median latency (spec section 1)."""

    warmup: int = 3
    repeats: int = 10
    bootstrap_resamples: int = PREREGISTERED_BOOTSTRAP_RESAMPLES
    seed: int = 0
    confidence: float = PREREGISTERED_CONFIDENCE

    def __post_init__(self) -> None:
        _int_at_least(self.warmup, name="warmup", minimum=0)
        _int_at_least(self.repeats, name="repeats", minimum=1)
        _int_at_least(self.bootstrap_resamples, name="bootstrap_resamples", minimum=1)
        _int_at_least(self.seed, name="seed", minimum=0)
        _confidence(self.confidence)

    def canonical(self) -> Dict[str, Any]:
        return {
            "warmup": int(self.warmup),
            "repeats": int(self.repeats),
            "bootstrap_resamples": int(self.bootstrap_resamples),
            "seed": int(self.seed),
            "confidence": float(self.confidence),
        }

    def digest(self) -> str:
        """SHA-256 of ``canonical()`` (as ``HeatOperatorTaskConfig.digest``); a baseline point carries it."""
        return hashlib.sha256(_canonical_json(self.canonical())).hexdigest()


@dataclass(frozen=True)
class LatencyMeasurement:
    """Timed calls of one callable: the median and its percentile bootstrap interval."""

    times_s: Tuple[float, ...]
    median_s: float
    ci_low_s: float
    ci_high_s: float
    protocol: TimingProtocol

    def to_dict(self) -> Dict[str, Any]:
        return {
            "times_s": list(self.times_s),
            "median_s": self.median_s,
            "ci_low_s": self.ci_low_s,
            "ci_high_s": self.ci_high_s,
            "protocol": self.protocol.canonical(),
        }


def _bootstrap_median_rows(rows: np.ndarray, protocol: TimingProtocol) -> Tuple[float, float]:
    """Cluster bootstrap of the median of all entries of ``rows`` (C clusters x R calls).

    Clusters are resampled with replacement; each drawn cluster contributes all
    its calls. With one cluster per call (C = repeats, R = 1) this is the plain
    bootstrap of the median over the calls.
    """
    clusters, calls = rows.shape
    rng = _rng(protocol.seed)
    index = rng.integers(0, clusters, size=(protocol.bootstrap_resamples, clusters))
    stats = np.empty(protocol.bootstrap_resamples, dtype=np.float64)
    chunk = max(1, 2_000_000 // (clusters * calls))
    for start in range(0, protocol.bootstrap_resamples, chunk):
        block = index[start:start + chunk]
        stats[start:start + block.shape[0]] = _finite_stat(
            np.median, rows[block].reshape(block.shape[0], clusters * calls), axis=1
        )
    return _percentile_interval(stats, protocol.confidence)


def measure_latency(
    fn: Callable[[], Any],
    protocol: TimingProtocol = TimingProtocol(),
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> LatencyMeasurement:
    """``warmup`` untimed calls, then ``repeats`` timed calls; median + bootstrap interval."""
    if not callable(fn):
        raise TypeError("fn must be callable")
    if not isinstance(protocol, TimingProtocol):
        raise TypeError("protocol must be a TimingProtocol")
    if not callable(clock):
        raise TypeError("clock must be callable")
    for _ in range(protocol.warmup):
        fn()
    times = []
    for _ in range(protocol.repeats):
        start = clock()
        fn()
        stop = clock()
        elapsed = _finite_float(stop, name="clock reading") - _finite_float(start, name="clock reading")
        if not math.isfinite(elapsed) or elapsed < 0.0:
            raise ValueError(f"timed call reported a duration of {elapsed!r} s; the clock is not monotone")
        times.append(elapsed)
    arr = np.asarray(times, dtype=np.float64)
    low, high = _bootstrap_median_rows(arr[:, None], protocol)
    return LatencyMeasurement(
        times_s=tuple(times), median_s=float(_finite_stat(np.median, arr)), ci_low_s=low, ci_high_s=high,
        protocol=protocol,
    )


# ------------------------------------------------------------------
# Section 2: mechanistic cost-accuracy curve
# ------------------------------------------------------------------


@dataclass(frozen=True)
class CostAccuracyPoint:
    """One ``(N, steps)`` point of the baseline's cost-accuracy curve (spec section 2).

    The point carries its own measurement coordinates (lattice ``n`` and
    ``domain``, ``steps``, ``sample_count``, ``timed_samples``), written by
    ``baseline_cost_accuracy_curve`` from the lattice and inputs it ran on.
    ``decide_preregistered`` checks them against the preregistration
    (Equalita R4-F1). Since Equalita R5-F1 the point also carries the settings
    that determine its values besides the lattice and the inputs: the task
    configuration (``kappa``, ``t_final`` and ``task_config_sha256``, the
    digest of the whole ``HeatOperatorTaskConfig``), the solver tolerance
    ``rtol``, and the timing protocol (``warmup``, ``repeats``,
    ``timing_protocol_sha256`` and ``clock``, the name of the clock the timed
    calls were read with: ``"time.perf_counter"`` or ``"custom:<name>"``).
    The fields after ``cg_iterations_mean`` have
    no default, so a construction from before they were added fails loudly.
    Since 2026-11-05 (D-T1-2, spec section 2a) the point also carries
    ``n_solve``, the lattice the solver ran on (``k * n`` for the refinement
    ``k``; the errors are always measured on the evaluation lattice ``n``,
    after injection of the fine solution onto its nodes, ``nested_node_index``),
    ``prolongation`` (how the initial condition reached ``n_solve``: ``"none"``
    for ``n_solve == n``, ``"linear"`` for the timed piecewise-linear
    prolongation from ``n``, ``"exact"`` for the untimed oracle field of the
    mode coefficients) and ``scheme`` (``"cn"``, or ``"cn_richardson_h"`` for
    the Richardson extrapolation in ``h`` of the levels ``n_solve / 2`` and
    ``n_solve`` at the same ``dt``, both solves and the combination timed).
    Since 2026-12-05 (ADR-003 E1d, decision A, follow-up) the point also
    carries ``mean_wall_time_s``, the arithmetic mean over the same timed calls
    as ``median_wall_time_s`` (``timed_samples`` x ``repeats``). The mixture
    reading of E1d holds for mean times, so the next run stores them beside the
    medians. No decision rule reads it and the decision record does not carry
    it (``_POINT_NOT_IN_RECORD``); like the fields above it has no default.
    """

    n: int
    steps: int
    dt: float
    sample_count: int
    timed_samples: int
    mean_rel_l2: float
    median_rel_l2: float
    mean_rel_h1: float
    mean_rel_max: float
    median_wall_time_s: float
    wall_time_ci_s: Tuple[float, float]
    cg_iterations_mean: float
    domain: str
    kappa: float
    t_final: float
    task_config_sha256: str
    rtol: float
    warmup: int
    repeats: int
    timing_protocol_sha256: str
    clock: str
    n_solve: int
    prolongation: str
    scheme: str
    mean_wall_time_s: float

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["wall_time_ci_s"] = list(self.wall_time_ci_s)
        return out


def _fields(value: Any, lattice: HexLattice, *, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{name} must be a real numeric array")
    arr = np.atleast_2d(np.asarray(arr, dtype=np.float64))
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != lattice.num_nodes:
        raise ValueError(f"{name} must have shape [S, {lattice.num_nodes}] with S >= 1, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _steps_grid(value: Any) -> Tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) == 0:
        raise TypeError("steps_grid must be a non-empty sequence of ints")
    grid = tuple(_int_at_least(s, name="steps", minimum=1) for s in value)
    if len(set(grid)) != len(grid):
        raise ValueError("steps_grid must not repeat a value")
    return grid


def _clock_name(clock: Callable[[], float]) -> str:
    """``"time.perf_counter"`` for the wall clock of section 1, else ``"custom:<name>"`` (self-check of R5-F1)."""
    if clock is time.perf_counter:
        return _REGISTERED_CLOCK
    return f"custom:{getattr(clock, '__qualname__', type(clock).__qualname__)}"


def _refinement_set(value: Any) -> Tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) == 0:
        raise TypeError("refinements must be a non-empty sequence of ints")
    ks = tuple(_int_at_least(k, name="refinement", minimum=1) for k in value)
    if len(set(ks)) != len(ks):
        raise ValueError("refinements must not repeat a value")
    for k in ks:
        if k & (k - 1):
            raise ValueError(f"refinement {k} is not a power of two (1, 2, 4, ...): only those nest the "
                             "evaluation nodes bitwise into the solve lattice (nested_node_index)")
    return ks


# Identity of an exact refined input (spec section 2a): the oracle initial condition restricted to
# the evaluation nodes must be the given u0 up to rounding of the mode sum (a different sample
# differs by O(1)). Measured 2026-11-05: bitwise equal on both domains (the nested coordinates are
# bitwise the coarse ones); the band is a guard against another SIMD path, not a tolerance in use.
_REFINED_INPUT_ULPS = 64.0


def _check_exact_input(fine_u0: np.ndarray, u0: np.ndarray, inject: np.ndarray, *, row: int) -> None:
    deviation = float(np.max(np.abs(fine_u0[inject] - u0)))
    scale = max(float(np.max(np.abs(u0))), np.finfo(np.float64).tiny)
    # Negated form (issue #130): finite coefficients can still overflow the mode sum to inf - inf = NaN,
    # and "deviation > band" is False for NaN, so that field passed as reproducing u0.
    if not deviation <= _REFINED_INPUT_ULPS * np.finfo(np.float64).eps * scale:
        raise ValueError(
            f"coefficients row {row} does not reproduce u0 on the evaluation nodes "
            f"(max deviation {deviation:.3e}): the refined solve would start from another initial condition")


def _coefficients(coefficients: Any, samples: int) -> np.ndarray:
    if coefficients is None:
        raise ValueError('prolongation="exact" needs the mode coefficients of the inputs (coefficients=...)')
    coeffs = np.asarray(coefficients)
    if coeffs.dtype == np.bool_ or np.iscomplexobj(coeffs) or not np.issubdtype(coeffs.dtype, np.number):
        raise TypeError("coefficients must be a real numeric array")
    coeffs = np.asarray(coeffs, dtype=np.float64)
    if coeffs.ndim != 2 or coeffs.shape[0] != samples:
        raise ValueError(f"coefficients must have shape [{samples}, K] (one row per input), got {coeffs.shape}")
    return coeffs


def _level(lattice: HexLattice, k: int) -> Tuple[HexLattice, Optional[np.ndarray]]:
    """The solve lattice of refinement ``k`` and the injection index onto the evaluation nodes (None for k = 1)."""
    if k == 1:
        return lattice, None
    factory = triangle_hex_lattice if lattice.domain == "triangle_dirichlet" else torus_hex_lattice
    fine = factory(k * int(lattice.n))
    return fine, nested_node_index(lattice, fine)


def baseline_cost_accuracy_curve(
    config: HeatOperatorTaskConfig,
    u0: Any,
    truth: Any,
    lattice: HexLattice,
    *,
    steps_grid: Sequence[int] = _DEFAULT_STEPS_GRID,
    protocol: TimingProtocol = TimingProtocol(),
    timed_samples: Optional[int] = None,
    rtol: float = _REGISTERED_BASELINE_RTOL,
    clock: Callable[[], float] = time.perf_counter,
    refinements: Sequence[int] = (1,),
    prolongation: str = _REGISTERED_PROLONGATION,
    coefficients: Any = None,
    richardson: bool = False,
) -> Tuple[CostAccuracyPoint, ...]:
    """The mechanistic baseline on every input, per ``(refinement, steps)``: accuracy and latency per point.

    ``refinements`` (spec section 2a, D-T1-2): the solver runs on the lattice
    ``k * lattice.n`` for every ``k`` (powers of two), and its solution is
    injected onto the evaluation nodes before the errors against ``truth`` are
    taken. ``k = 1`` is the evaluation lattice itself and uses ``u0`` as given.
    For ``k > 1`` the initial condition on the solve lattice comes from
    ``prolongation``: ``"linear"`` (default) interpolates ``u0`` piecewise
    linearly from ``lattice`` (``prolongate_linear``) inside the timed call, as a
    practitioner who has ``u0`` on ``N`` alone would; ``"exact"`` takes the
    task's exact field of the sample's mode ``coefficients`` (``[S, K]``, e.g.
    ``generate_dataset(...)["coefficients"]``), built outside the timed call, and
    checks that it reproduces ``u0`` on the evaluation nodes: an oracle upper
    bound, since the model never sees that field. ``richardson=True`` adds, for
    every ``k`` whose double is also in ``refinements``, the point
    ``scheme="cn_richardson_h"`` at ``n_solve = 2 k N``: both solves (same
    ``steps``, ``dt``) and ``(4 u_2k - u_k) / 3`` on the evaluation nodes in one
    timed call; its ``cg_iterations_mean`` sums both solves. Points come in the
    order ``for k in refinements: for steps in steps_grid`` for the plain
    scheme, then the Richardson pairs in the same order.
    """
    if not isinstance(config, HeatOperatorTaskConfig):
        raise TypeError("config must be a HeatOperatorTaskConfig")
    if not isinstance(lattice, HexLattice) or lattice.domain != config.domain:
        raise ValueError(f"lattice must be a {config.domain} HexLattice")
    if not isinstance(protocol, TimingProtocol):
        raise TypeError("protocol must be a TimingProtocol")
    inputs = _fields(u0, lattice, name="u0")
    targets = _fields(truth, lattice, name="truth")
    if inputs.shape != targets.shape:
        raise ValueError("u0 and truth must have the same shape")
    grid = _steps_grid(steps_grid)
    ks = _refinement_set(refinements)
    if not isinstance(prolongation, str) or prolongation not in _PROLONGATIONS:
        raise ValueError(f"prolongation must be one of {_PROLONGATIONS}, got {prolongation!r}")
    if not isinstance(richardson, bool):
        raise TypeError("richardson must be a bool")
    samples = inputs.shape[0]
    timed = samples if timed_samples is None else _int_at_least(timed_samples, name="timed_samples", minimum=1)
    if timed > samples:
        raise ValueError(f"timed_samples={timed} exceeds the {samples} samples")
    rtol = _positive_float(rtol, name="rtol")
    exact = prolongation == "exact" and any(k > 1 for k in ks)
    coeffs = _coefficients(coefficients, samples) if exact else None
    levels = {k: _level(lattice, k) for k in ks}
    # Equalita R5-F1: the settings the values depend on travel with every point, read once here.
    settings = {
        "kappa": float(config.kappa), "t_final": float(config.t_final), "task_config_sha256": config.digest(),
        "rtol": rtol, "warmup": int(protocol.warmup), "repeats": int(protocol.repeats),
        "timing_protocol_sha256": protocol.digest(), "clock": _clock_name(clock),
    }

    def exact_input(index: int, k: int) -> np.ndarray:
        """The oracle initial condition of sample ``index`` on level ``k`` (untimed; identity checked)."""
        fine, inject = levels[k]
        if k == 1:
            return inputs[index]
        field = evaluate_sample(config, coeffs[index], fine)[0]
        _check_exact_input(field, inputs[index], inject, row=index)
        return field

    def solve(start: np.ndarray, k: int, steps: int) -> Tuple[np.ndarray, int]:
        fine, inject = levels[k]
        out, info = mechanistic_baseline(config, start, fine, steps=steps, rtol=rtol)
        return (out if inject is None else out[inject]), int(info["cg_iterations"])

    def measure(steps: int, k: int, scheme: str) -> CostAccuracyPoint:
        predictions = np.empty_like(inputs)
        iterations = np.empty(samples, dtype=np.float64)
        rows = np.empty((timed, protocol.repeats), dtype=np.float64)
        n_solve = int(levels[k][0].n)
        for i in range(samples):
            holder: Dict[str, Any] = {}
            # "exact": the fine initial conditions are problem data, built before the clock runs.
            prepared = {} if not exact else (
                {k: exact_input(i, k)} if scheme == _REGISTERED_SCHEME else {k // 2: exact_input(i, k // 2),
                                                                              k: exact_input(i, k)})

            def run(index: int = i, holder: Dict[str, Any] = holder, prepared: Dict[int, np.ndarray] = prepared
                    ) -> None:
                if scheme == _REGISTERED_SCHEME:
                    start = prepared[k] if exact else (
                        inputs[index] if k == 1 else prolongate_linear(inputs[index], lattice, levels[k][0]))
                    holder["out"] = solve(start, k, steps)
                    return
                coarse_k = k // 2
                if exact:
                    start_c, start_f = prepared[coarse_k], prepared[k]
                else:
                    start_c = inputs[index] if coarse_k == 1 else prolongate_linear(inputs[index], lattice,
                                                                                    levels[coarse_k][0])
                    # The same interpolant evaluated on the finer nodes (linear of linear is linear).
                    start_f = prolongate_linear(start_c, levels[coarse_k][0], levels[k][0])
                out_c, it_c = solve(start_c, coarse_k, steps)
                out_f, it_f = solve(start_f, k, steps)
                holder["out"] = ((4.0 * out_f - out_c) / 3.0, it_c + it_f)

            if i < timed:
                rows[i] = measure_latency(run, protocol, clock=clock).times_s
            else:
                run()
            predictions[i], iterations[i] = holder["out"][0], float(holder["out"][1])
        metrics = evaluate_predictions(predictions, targets, lattice)
        rel_l2 = np.asarray(metrics["rel_l2"], dtype=np.float64)
        low, high = _bootstrap_median_rows(rows, protocol)
        return CostAccuracyPoint(
            n=int(lattice.n), steps=int(steps), dt=settings["t_final"] / steps,
            sample_count=int(samples), timed_samples=int(timed),
            mean_rel_l2=float(_finite_stat(np.mean, rel_l2)), median_rel_l2=float(_finite_stat(np.median, rel_l2)),
            mean_rel_h1=float(_finite_stat(np.mean, np.asarray(metrics["rel_h1"], dtype=np.float64))),
            mean_rel_max=float(_finite_stat(np.mean, np.asarray(metrics["rel_max"], dtype=np.float64))),
            median_wall_time_s=float(_finite_stat(np.median, rows)), wall_time_ci_s=(low, high),
            cg_iterations_mean=float(np.mean(iterations)), domain=str(lattice.domain), **settings,
            n_solve=n_solve, prolongation="none" if k == 1 and scheme == _REGISTERED_SCHEME else prolongation,
            scheme=scheme, mean_wall_time_s=float(_finite_stat(np.mean, rows)),
        )

    points = [measure(steps, k, _REGISTERED_SCHEME) for k in ks for steps in grid]
    if richardson:
        points += [measure(steps, 2 * k, "cn_richardson_h") for k in ks if 2 * k in ks for steps in grid]
    return tuple(points)


# ------------------------------------------------------------------
# Section 2b: linear comparator beside the curve (D-T1-1)
# ------------------------------------------------------------------


def registered_baseline_curve(
    config: HeatOperatorTaskConfig,
    u0: Any,
    truth: Any,
    lattice: HexLattice,
    *,
    timed_samples: Optional[int] = PREREGISTERED_TIMED_SAMPLES,
) -> Tuple[CostAccuracyPoint, ...]:
    """The curve ``decide_preregistered`` accepts, by construction (follow-up of ADR-003 E1, PR #116).

    ``baseline_cost_accuracy_curve`` keeps ``refinements=(1,)`` as its default, and a default call
    yields the seven evaluation-lattice points the decision refuses since E1. This producer takes no
    setting the preregistration fixes: the steps grid, the refinements ``_REGISTERED_REFINEMENTS``
    with the timed linear prolongation, the plain Crank-Nicolson scheme, the tolerance, the timing
    protocol and the clock are the registered ones. Only the data (``u0``, ``truth``, ``lattice``,
    ``config``) and ``timed_samples`` remain, and the decision checks those per point; the default
    of ``timed_samples`` is the registered 50, another value is for pilots.
    """
    return baseline_cost_accuracy_curve(
        config, u0, truth, lattice, steps_grid=_DEFAULT_STEPS_GRID, protocol=TimingProtocol(),
        timed_samples=timed_samples, rtol=_REGISTERED_BASELINE_RTOL, clock=time.perf_counter,
        refinements=_REGISTERED_REFINEMENTS, prolongation=_REGISTERED_PROLONGATION, richardson=False)


def exact_linear_map(config: HeatOperatorTaskConfig, lattice: HexLattice) -> Tuple[np.ndarray, np.ndarray]:
    """The T1 truth operator on the lattice nodes as factors ``(L, R)``: ``u(T) = L @ (R @ u0)`` (section 2b).

    With ``Phi`` the ``(M, K)`` matrix of the task's exact eigenfunctions at the nodes
    (``mode_basis``) and ``g_k = exp(-kappa lambda_k T)``: ``R = pinv(Phi)`` recovers the
    mode coefficients of any ``u0`` in the span of the basis (every task input is one),
    ``L = Phi diag(g)`` applies the exact semigroup. An oracle, not a learner: it uses the
    basis and no data. A learned linear map (``PODRidgeBaseline`` on the training split)
    reaches it when its training inputs span the ``K`` modes. A lattice on which the modes
    are not linearly independent (aliasing, numerical rank below ``K`` by the
    ``numpy.linalg.matrix_rank`` rule) is refused: nodal values do not determine the
    coefficients there.
    """
    if not isinstance(config, HeatOperatorTaskConfig):
        raise TypeError("config must be a HeatOperatorTaskConfig")
    if not isinstance(lattice, HexLattice) or lattice.domain != config.domain:
        raise ValueError(f"lattice must be a {config.domain} HexLattice")
    lattice = _check_lattice(lattice)
    basis = mode_basis(config)
    phi = np.stack([mode.evaluate(lattice.coords) for mode in basis], axis=1)
    singular = np.linalg.svd(phi, compute_uv=False)
    rank = int(np.sum(singular > max(phi.shape) * np.finfo(np.float64).eps * singular[0]))
    if rank < len(basis):
        raise ValueError(
            f"the {len(basis)} task modes have numerical rank {rank} on the n={lattice.n} {lattice.domain} "
            "nodes: nodal values do not determine the mode coefficients, no exact linear map")
    decay = np.array([math.exp(-float(config.kappa) * mode.eigenvalue * float(config.t_final)) for mode in basis])
    return np.ascontiguousarray(phi * decay[None, :]), np.ascontiguousarray(np.linalg.pinv(phi))


#: Information set of a comparator kind (section 2c, HNTK-98-01). The exact map reads the task
#: basis, which no learner sees: an upper bound, never reported as a fair competitor.
COMPARATOR_ROLES: Mapping[str, str] = MappingProxyType({
    "exact_linear_map": "oracle_upper_bound",
    "pod_ridge": "learned_from_train_split",
})


@dataclass(frozen=True)
class LinearComparatorPoint:
    """A linear map on the curve's test inputs, timed like the baseline (spec section 2b, D-T1-1).

    ``kind`` is ``"exact_linear_map"`` (the oracle ``exact_linear_map``, no data) or
    ``"pod_ridge"`` (a ``PODRidgeBaseline`` fitted on the training split). ``role`` says
    which of the two information sets the point used (section 2c, HNTK-98-01):
    ``"oracle_upper_bound"`` (the task basis, unavailable to any learner, never a fair
    competitor) or ``"learned_from_train_split"`` (the training pairs only). The timed
    call is the factorised application ``L @ (R @ u0)`` at batch size 1; ``rank`` is
    the inner dimension of the factors, ``operator_sha256`` binds both factors,
    ``num_train`` and ``train_ids_sha256`` the training ids (``0`` and ``None`` for
    the oracle). The other fields are those of ``CostAccuracyPoint``. A reported
    point beside the curve: no decision rule reads it (DRAFT preregistration).
    """

    kind: str
    role: str
    n: int
    domain: str
    sample_count: int
    timed_samples: int
    mean_rel_l2: float
    median_rel_l2: float
    mean_rel_h1: float
    mean_rel_max: float
    median_wall_time_s: float
    wall_time_ci_s: Tuple[float, float]
    rank: int
    num_train: int
    operator_sha256: str
    train_ids_sha256: Optional[str]
    kappa: float
    t_final: float
    task_config_sha256: str
    warmup: int
    repeats: int
    timing_protocol_sha256: str
    clock: str

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["wall_time_ci_s"] = list(self.wall_time_ci_s)
        return out


def linear_comparator_point(
    config: HeatOperatorTaskConfig,
    u0: Any,
    truth: Any,
    lattice: HexLattice,
    *,
    comparator: Any = "exact_linear_map",
    sample_ids: Optional[Sequence[int]] = None,
    protocol: TimingProtocol = TimingProtocol(),
    timed_samples: Optional[int] = None,
    clock: Callable[[], float] = time.perf_counter,
) -> LinearComparatorPoint:
    """Accuracy and latency of a linear map on the given inputs (spec section 2b, D-T1-1).

    ``comparator`` is ``"exact_linear_map"`` or a fitted ``PODRidgeBaseline``. A fitted
    map scores samples, so it needs ``sample_ids`` and runs its leakage guard
    (``predict`` raises ``LeakageError`` if a scored id or input row was trained on)
    before anything is timed. Predictions are the outputs of the timed call itself.
    """
    return _linear_comparator_run(config, u0, truth, lattice, comparator=comparator, sample_ids=sample_ids,
                                  protocol=protocol, timed_samples=timed_samples, clock=clock)[0]


def _linear_comparator_run(
    config: HeatOperatorTaskConfig,
    u0: Any,
    truth: Any,
    lattice: HexLattice,
    *,
    comparator: Any,
    sample_ids: Optional[Sequence[int]],
    protocol: TimingProtocol,
    timed_samples: Optional[int],
    clock: Callable[[], float],
) -> Tuple[LinearComparatorPoint, np.ndarray]:
    """``linear_comparator_point`` plus the predictions of its timed call (read-only copy; section 2c)."""
    if not isinstance(config, HeatOperatorTaskConfig):
        raise TypeError("config must be a HeatOperatorTaskConfig")
    if not isinstance(lattice, HexLattice) or lattice.domain != config.domain:
        raise ValueError(f"lattice must be a {config.domain} HexLattice")
    if not isinstance(protocol, TimingProtocol):
        raise TypeError("protocol must be a TimingProtocol")
    inputs = _fields(u0, lattice, name="u0")
    targets = _fields(truth, lattice, name="truth")
    if inputs.shape != targets.shape:
        raise ValueError("u0 and truth must have the same shape")
    samples = inputs.shape[0]
    timed = samples if timed_samples is None else _int_at_least(timed_samples, name="timed_samples", minimum=1)
    if timed > samples:
        raise ValueError(f"timed_samples={timed} exceeds the {samples} samples")
    if isinstance(comparator, str) and comparator == "exact_linear_map":
        left, right = exact_linear_map(config, lattice)
        kind, num_train, train_digest = "exact_linear_map", 0, None
    elif isinstance(comparator, PODRidgeBaseline):
        if comparator.num_nodes != lattice.num_nodes:
            raise ValueError(f"the comparator maps {comparator.num_nodes} nodes, the lattice has {lattice.num_nodes}")
        if sample_ids is None:
            raise ValueError("a fitted comparator scores samples: sample_ids are needed for its leakage guard")
        comparator.predict(inputs, sample_ids)
        left, right = comparator.factors()
        train_ids = sorted(comparator.train_ids)
        kind, num_train = "pod_ridge", len(train_ids)
        train_digest = hashlib.sha256(_canonical_json(train_ids)).hexdigest()
    else:
        raise TypeError('comparator must be "exact_linear_map" or a fitted PODRidgeBaseline')
    left = np.ascontiguousarray(left, dtype=np.float64)
    right = np.ascontiguousarray(right, dtype=np.float64)
    operator_digest = hashlib.sha256(_canonical_json(
        {"left": _array_sha256(left), "right": _array_sha256(right)})).hexdigest()
    predictions = np.empty_like(inputs)
    rows = np.empty((timed, protocol.repeats), dtype=np.float64)
    for i in range(samples):
        holder: Dict[str, Any] = {}

        def run(index: int = i, holder: Dict[str, Any] = holder) -> None:
            holder["out"] = left @ (right @ inputs[index])

        if i < timed:
            rows[i] = measure_latency(run, protocol, clock=clock).times_s
        else:
            run()
        predictions[i] = holder["out"]
    metrics = evaluate_predictions(predictions, targets, lattice)
    rel_l2 = np.asarray(metrics["rel_l2"], dtype=np.float64)
    low, high = _bootstrap_median_rows(rows, protocol)
    predictions.flags.writeable = False
    return LinearComparatorPoint(
        kind=kind, role=COMPARATOR_ROLES[kind], n=int(lattice.n), domain=str(lattice.domain),
        sample_count=int(samples), timed_samples=int(timed),
        mean_rel_l2=float(_finite_stat(np.mean, rel_l2)), median_rel_l2=float(_finite_stat(np.median, rel_l2)),
        mean_rel_h1=float(_finite_stat(np.mean, np.asarray(metrics["rel_h1"], dtype=np.float64))),
        mean_rel_max=float(_finite_stat(np.mean, np.asarray(metrics["rel_max"], dtype=np.float64))),
        median_wall_time_s=float(_finite_stat(np.median, rows)), wall_time_ci_s=(low, high),
        rank=int(right.shape[0]), num_train=int(num_train), operator_sha256=operator_digest,
        train_ids_sha256=train_digest, kappa=float(config.kappa), t_final=float(config.t_final),
        task_config_sha256=config.digest(), warmup=int(protocol.warmup), repeats=int(protocol.repeats),
        timing_protocol_sha256=protocol.digest(), clock=_clock_name(clock),
    ), predictions


# ------------------------------------------------------------------
# Section 2c: end-to-end split probe of the fitted comparator (HNTK-98-01)
# ------------------------------------------------------------------

# Tolerance of the training-order relation (section 2c): a permuted training set changes the
# summation order inside the SVDs, so the refit operator agrees with the first only up to
# rounding. Measured on the synthetic fixtures of the tests: <= 1e-13 relative; the default
# leaves three orders of headroom and is still far below any learned-map error that matters.
_ORDER_TOLERANCE = 1e-10


@dataclass(frozen=True)
class SplitProbeRelation:
    """One metamorphic relation of ``comparator_split_probe``: its name, whether it holds, a measured detail."""

    name: str
    holds: bool
    detail: str


@dataclass(frozen=True)
class ComparatorSplitProbe:
    """Result of ``comparator_split_probe`` (spec section 2c). ``passed`` is the AND of every relation.

    ``order_max_rel`` is the measured relative Frobenius distance between the operator fitted on
    the training set and on its reversed order; ``recovery_max_rel`` the largest relative L2
    distance between the learned and the reference predictions on the test inputs (``None``
    without a reference). The digests bind the split and the fitted operator.
    """

    passed: bool
    relations: Tuple[SplitProbeRelation, ...]
    num_train: int
    num_test: int
    train_ids_sha256: str
    test_ids_sha256: str
    operator_sha256: str
    order_max_rel: float
    recovery_max_rel: Optional[float]

    def failed(self) -> Tuple[str, ...]:
        return tuple(r.name for r in self.relations if not r.holds)

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["relations"] = [asdict(r) for r in self.relations]
        return out


def _ids_digest(ids: Sequence[int]) -> str:
    return hashlib.sha256(_canonical_json(sorted(int(i) for i in ids))).hexdigest()


def _factor_digest(model: PODRidgeBaseline) -> str:
    left, right = model.factors()
    return hashlib.sha256(_canonical_json({
        "left": _array_sha256(np.ascontiguousarray(left, dtype=np.float64)),
        "right": _array_sha256(np.ascontiguousarray(right, dtype=np.float64)),
    })).hexdigest()


def _raises_leakage(fn: Callable[[], Any]) -> Tuple[bool, str]:
    try:
        fn()
    except LeakageError as exc:
        return True, f"LeakageError: {exc}"
    return False, "accepted without LeakageError"


def _factored_relative_distance(a: Tuple[np.ndarray, np.ndarray], b: Tuple[np.ndarray, np.ndarray]) -> float:
    """``||A - B||_F / ||B||_F`` for ``A = La @ Ra`` and ``B = Lb @ Rb`` without forming an (M, M) matrix.

    ``A - B = [La, -Lb] @ [Ra; Rb]``. With thin QR ``[La, -Lb] = Q1 S1`` and ``[Ra; Rb]^T = Q2 S2``,
    ``||A - B||_F = ||S1 @ S2^T||_F`` (orthonormal columns preserve the Frobenius norm); likewise
    ``||B||_F`` from the QR of ``Lb`` and ``Rb^T``. Memory O(M r), time O(M r^2) instead of the
    3 M^2 float64 of the dense difference (6 GiB on torus_hex_lattice(128), Codex P2 on #114).
    Householder QR is backward stable, so the rounding is of the order of the dense evaluation's;
    the Gram form ``||A||^2 + ||B||^2 - 2 tr(A^T B)`` is not used: it cancels catastrophically when
    ``A ~ B``, which is the case this relation measures. A zero ``B`` gives NaN/inf, and the
    relation's ``<=`` then fails closed, as the dense quotient did.

    The Frobenius norm of each product is taken with an exact power-of-two scaling of that product
    (its largest entry to [0.5, 1)): numpy squares the entries unscaled, so a nonzero, representable
    operator near 1e-200 gave 0/0 (NaN) and one near 1e200 inf/inf, and ``training_order`` failed for
    a representable map (Codex P2 on #114 at 7dbaa5f). Wherever the squares neither under- nor
    overflow the result is bitwise the one of the plain norm. The factors and their products are
    not scaled: scaling each triangular factor by its own largest entry (d902897) flushed the small
    cross terms that carry ``A - B`` to zero and returned 0.0 for operators that differ
    (``La = 2^1000 e1``, ``Ra = 2^-1000 e1^T``, ``Lb = 2^-100 e2``, ``Rb = 2^100 e2^T``: 0.0 instead
    of sqrt(2); independent review 2026-11-30), which passes any tolerance.
    """
    la, ra = (np.asarray(f, dtype=np.float64) for f in a)
    lb, rb = (np.asarray(f, dtype=np.float64) for f in b)
    s1 = np.linalg.qr(np.hstack([la, -lb]), mode="r")
    s2 = np.linalg.qr(np.vstack([ra, rb]).T, mode="r")
    t1 = np.linalg.qr(lb, mode="r")
    t2 = np.linalg.qr(rb.T, mode="r")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return float(np.float64(_frobenius_norm(s1 @ s2.T)) / np.float64(_frobenius_norm(t1 @ t2.T)))


def _frobenius_norm(x: np.ndarray) -> float:
    """``||x||_F`` with an exact power-of-two scaling, so the squares neither under- nor overflow.

    Bitwise ``np.linalg.norm(x)`` wherever that one neither under- nor overflows; non-finite entries
    give a non-finite norm, a zero matrix 0.0.
    """
    top = float(np.max(np.abs(x))) if x.size else 0.0
    if top == 0.0 or not math.isfinite(top):
        return float(np.linalg.norm(x))
    exponent = math.frexp(top)[1]
    return float(np.ldexp(np.linalg.norm(np.ldexp(x, -exponent)), exponent))


def _replacement_inputs(x_test: np.ndarray, keep: int, train_rows: set) -> np.ndarray:
    """Test inputs with every row but ``keep`` overwritten by fresh content disjoint from the training rows.

    The probe's own perturbation must not violate its split precondition: ``2 x + 0.5`` can
    reproduce a training row (e.g. train ``[2.5]``, test ``[1.0], [2.0]``), and the scored path
    then rightly raises ``LeakageError`` (Codex P2 on #114). The shift is advanced until no
    overwritten row hashes like a training row (canonical bytes, ``-0.0 -> 0.0``); deterministic.
    Where ``2 x`` leaves binary64 (``|x| > 2^1023``, a finite input), ``x / 2 + shift`` is used, which
    cannot overflow: a non-finite replacement would make the scored path refuse its own input
    (``ValueError``, review 2026-11-30 on #114).

    The shift of row j is ``(0.5 + step) * u_j`` with ``u_j = max(1, 2^(e_j - 2 - L))``, ``e_j`` the
    binary exponent of the row's largest entry and ``L`` the bit length of the number of steps ``n``.
    A unit shift rounds away on a row near ``1e307``, so every step gave the same row and a halved
    test row equal to a training row exhausted the attempts (train ``[[5e307]]``, test
    ``[[1e308], [8e307]]``; Codex P2 on #114 at 7dbaa5f). With ``u_j``: (a) ordinary rows
    (``|x| < 2^(1 + L)``) keep the unit shift; (b) every step moves a row by at least two of its ulps
    (``L <= 48``), so the steps of one branch give distinct rows; (c) the whole shift stays below
    ``2^(e_j - 2)``, so the halved branch (``|x / 2| < 2^1023``) is finite for every step and each
    step yields a candidate. A row then meets a given training row at most once per branch, so
    ``n = 2 * rows * train + 1`` steps always find a free shift. A first version tied ``u_j`` to
    ``2^(e_j - 20)``; the halved branch overflowed from step ``2^20`` on, those steps gave no
    candidate and ``2^20`` crafted training rows exhausted the bound (independent review
    2026-11-30). Exhaustion would raise ``ValueError``, which the relation reports as not holding.
    """
    rows = x_test.shape[0]
    steps = 2 * rows * len(train_rows) + 1
    for step in range(steps):
        others = None
        for factor in (2.0, 0.5):
            with np.errstate(over="ignore", invalid="ignore"):
                base = x_test[::-1] * factor
                if not np.all(np.isfinite(base)):
                    continue
                unit = _replacement_shift_unit(np.max(np.abs(base), axis=1), steps)
                candidate = base + ((0.5 + step) * unit)[:, None]
            if np.all(np.isfinite(candidate)):
                others = candidate
                break
        if others is None:
            raise ValueError("no finite replacement inputs (unreachable: the halved branch is finite)")
        others[keep] = x_test[keep]
        hashes = _row_hashes(others)
        if not any(h in train_rows for j, h in enumerate(hashes) if j != keep):
            return others
    raise ValueError("no replacement inputs disjoint from the training rows (unreachable by counting)")


def _replacement_shift_unit(top: np.ndarray, steps: int) -> np.ndarray:
    """Shift unit ``u_j = max(1, 2^(e_j - 2 - L))`` of ``_replacement_inputs``; ``top`` = each row's max |entry|.

    ``e_j`` is the binary exponent of ``top_j`` and ``L`` the bit length of ``steps``. For every
    step ``k < steps``: ``(0.5 + k) * u_j < 2^(e_j - 2)`` where ``u_j > 1`` (the halved branch,
    ``top < 2^1023``, stays finite), and ``u_j`` is at least two ulps of any value below
    ``2^(e_j + 1)`` (distinct steps give distinct rows). Sized for ``steps < 2^48``; more raise.
    """
    bits = int(steps).bit_length()
    if bits > 48:
        raise ValueError(f"{steps} replacement steps exceed the 2^48 the shift unit is sized for")
    exponents = np.array([math.frexp(float(t))[1] for t in np.ravel(top)], dtype=np.int64)
    return np.maximum(1.0, np.ldexp(1.0, exponents - 2 - bits))


def _substitute_targets(y_test: np.ndarray, predictions: np.ndarray, lattice: HexLattice) -> Optional[np.ndarray]:
    """Other finite targets for ``targets_do_not_enter_the_prediction`` on which the metrics are defined.

    Candidates, in order: ``-y[::-1]`` (reversal and negation are exact and keep every metric
    denominator of the given targets), ``y[::-1]`` (where negation gives the targets back), ``-y``,
    ``y / 2`` and ``2 y`` (powers of two). Kept denominators are not enough: a reversed row meets
    another prediction, and their ratio need not be a binary64 number (rows ``1e200`` and ``1e-200``).
    The first candidate that differs from ``y`` and that the metrics accept against the base
    predictions is returned; ``None`` if there is none (review 2026-11-30 on #114).
    """
    for candidate in (-y_test[::-1], y_test[::-1], -y_test, np.ldexp(y_test, -1), np.ldexp(y_test, 1)):
        if np.array_equal(candidate, y_test):
            continue
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                evaluate_predictions(predictions, candidate, lattice)
        except ValueError:
            continue
        return np.ascontiguousarray(candidate)
    return None


def comparator_split_probe(
    config: HeatOperatorTaskConfig,
    lattice: HexLattice,
    train_u0: Any,
    train_ut: Any,
    train_ids: Sequence[int],
    test_u0: Any,
    test_truth: Any,
    test_ids: Sequence[int],
    *,
    linear_config: Optional[LinearBaselineConfig] = None,
    reference: Any = None,
    recovery_tolerance: Optional[float] = None,
    order_tolerance: float = _ORDER_TOLERANCE,
) -> ComparatorSplitProbe:
    """End-to-end metamorphic probe of the train/test separation of the fitted comparator (section 2c).

    Fits a ``PODRidgeBaseline`` (weights: the lattice's cell area) on the training pairs, runs
    ``linear_comparator_point`` on the test set and checks relations that must hold if, and
    only if, the scored path sees the training pairs and nothing of the test targets:

    - ``split_disjoint`` (precondition, fail closed): no id and no input row (canonical bytes,
      ``-0.0 -> 0.0``) is in both sets; otherwise ``LeakageError`` before any fit;
    - ``id_leak_refused`` / ``row_leak_refused``: a test input under a training id, and a
      training input under a fresh id, raise ``LeakageError`` in ``linear_comparator_point``;
    - ``ids_do_not_enter_the_fit``: relabelling the training ids leaves the operator bitwise
      equal (ids feed the guard only);
    - ``refit_bitwise``: a second fit on the same pairs gives the same operator bytes;
    - ``training_order``: the reversed training order gives the operator up to
      ``order_tolerance`` (relative Frobenius norm; summation order differs in the SVDs),
      computed from the factors, never from dense (M, M) operators;
    - ``targets_do_not_enter_the_prediction``: replacing the test targets by other finite
      fields leaves ``operator_sha256`` and the predictions bitwise equal, and the reported
      error changes exactly when an independent evaluation of the same predictions says it
      must (the targets are read by the metrics only; amendment 2026-11-29);
    - ``samples_are_independent``: reversing the test set and overwriting all other inputs
      (with content disjoint from the training rows) leaves the prediction of every sample
      bitwise equal (no cross-sample information);
    - ``point_is_bound``: the point's ``operator_sha256``, ``num_train``, ``train_ids_sha256``
      and ``role`` (``"learned_from_train_split"``) match the probe's own fit;
    - ``recovers_reference`` (only with ``reference``, an ``(M, M)`` matrix or factors
      ``(L, R)``): the learned predictions are within ``recovery_tolerance`` (relative L2 per
      sample) of the reference's.

    Before the owner approves the preregistration, call it on synthetic data only: it fits a
    model, and nothing may be fitted on T1 data before approval (section 2b). A passed probe
    certifies the separation of this path on these arrays, not the accuracy of a model.
    """
    if not isinstance(config, HeatOperatorTaskConfig):
        raise TypeError("config must be a HeatOperatorTaskConfig")
    if not isinstance(lattice, HexLattice) or lattice.domain != config.domain:
        raise ValueError(f"lattice must be a {config.domain} HexLattice")
    x_train = _fields(train_u0, lattice, name="train_u0")
    y_train = _fields(train_ut, lattice, name="train_ut")
    x_test = _fields(test_u0, lattice, name="test_u0")
    y_test = _fields(test_truth, lattice, name="test_truth")
    if x_train.shape != y_train.shape or x_test.shape != y_test.shape:
        raise ValueError("inputs and targets of each split must have the same shape")
    if x_test.shape[0] < 2:
        raise ValueError("the probe needs at least 2 test samples (sample independence)")
    tol = _positive_float(order_tolerance, name="order_tolerance")
    if (reference is None) != (recovery_tolerance is None):
        raise ValueError("reference and recovery_tolerance come together")
    rec_tol = None if recovery_tolerance is None else _positive_float(recovery_tolerance, name="recovery_tolerance")
    tr_ids = [int(i) for i in train_ids]
    te_ids = [int(i) for i in test_ids]
    # Precondition: a split that shares an id or an input row is refused before anything is fitted.
    shared_ids = sorted(set(tr_ids) & set(te_ids))
    if shared_ids:
        raise LeakageError(f"{len(shared_ids)} sample ids are in both splits, e.g. {shared_ids[:5]}")
    shared_rows = set(_row_hashes(x_train)) & set(_row_hashes(x_test))
    if shared_rows:
        raise LeakageError(f"{len(shared_rows)} input rows are in both splits (content match after -0.0 -> 0.0)")
    weights = np.full(lattice.num_nodes, float(lattice.cell_area))

    def fit(x: np.ndarray, y: np.ndarray, ids: Sequence[int]) -> PODRidgeBaseline:
        return PODRidgeBaseline(weights, linear_config).fit(x, y, ids)

    model = fit(x_train, y_train, tr_ids)
    digest = _factor_digest(model)
    relations: List[SplitProbeRelation] = [SplitProbeRelation(
        "split_disjoint", True, f"{len(tr_ids)} train / {len(te_ids)} test ids and rows disjoint")]
    timing = TimingProtocol(warmup=0, repeats=1, bootstrap_resamples=1)

    def run(inputs: np.ndarray, truth: np.ndarray, ids: Sequence[int]) -> Tuple[LinearComparatorPoint, np.ndarray]:
        # The scored path itself: guard, timed call, metrics; its predictions are those of the timed call.
        return _linear_comparator_run(config, inputs, truth, lattice, comparator=model, sample_ids=ids,
                                      protocol=timing, timed_samples=1, clock=time.perf_counter)

    def point(inputs: np.ndarray, truth: np.ndarray, ids: Sequence[int]) -> LinearComparatorPoint:
        return run(inputs, truth, ids)[0]

    fresh = max(tr_ids + te_ids) + 1
    holds, detail = _raises_leakage(lambda: point(x_test[:1], y_test[:1], [tr_ids[0]]))
    relations.append(SplitProbeRelation("id_leak_refused", holds, detail))
    holds, detail = _raises_leakage(lambda: point(x_train[:1], y_train[:1], [fresh]))
    relations.append(SplitProbeRelation("row_leak_refused", holds, detail))

    relabelled = [fresh + 1 + i for i in range(len(tr_ids))]
    same = _factor_digest(fit(x_train, y_train, relabelled)) == digest
    relations.append(SplitProbeRelation("ids_do_not_enter_the_fit", same,
                                        "operator bytes equal" if same else "operator bytes differ"))
    same = _factor_digest(fit(x_train, y_train, tr_ids)) == digest
    relations.append(SplitProbeRelation("refit_bitwise", same,
                                        "operator bytes equal" if same else "operator bytes differ"))
    order_rel = _factored_relative_distance(fit(x_train[::-1], y_train[::-1], tr_ids[::-1]).factors(),
                                            model.factors())
    relations.append(SplitProbeRelation("training_order", order_rel <= tol,
                                        f"relative Frobenius distance {order_rel:.3e} (tolerance {tol:.1e})"))

    base, predictions = run(x_test, y_test, te_ids)
    # Other finite targets inside the metrics' domain (_substitute_targets): first the rows reversed and
    # negated, which keeps every metric denominator; the former "+ 1.0" made a row of -1 a zero target
    # and the probe raised ValueError (Codex P2 on #114, 2026-11-29). Kept denominators do not keep the
    # ratios representable (review 2026-11-30), so each candidate is first evaluated against the base
    # predictions. Where the scored path or the metrics still refuse, the relation is reported as not
    # holding, with the reason: the probe reports its relations instead of raising (fail closed).

    def metric_of(preds: np.ndarray, truth: np.ndarray) -> float:
        return float(_finite_stat(np.mean, np.asarray(evaluate_predictions(preds, truth, lattice)["rel_l2"],
                                                       dtype=np.float64)))

    other_truth = _substitute_targets(y_test, predictions, lattice)
    if other_truth is None:
        holds, detail = False, "not evaluable: no substitute targets on which the metrics accept the predictions"
    else:
        try:
            swapped, swapped_predictions = run(x_test, other_truth, te_ids)
            same_operator = swapped.operator_sha256 == base.operator_sha256
            same_predictions = bool(np.array_equal(swapped_predictions, predictions))
            # Control that the metric reads the targets it is given: the reported error moves exactly when
            # an independent evaluation of the same predictions against the two target sets says it must.
            # Not "the error moved" unconditionally: a target-independent prediction can leave it unchanged
            # (inputs in the null space: predictions 0, rel. L2 = 1 for every nonzero target), and that is
            # no separation failure (Codex P2 on #114). A path that ignores the targets it is given fails.
            must_move = metric_of(swapped_predictions, other_truth) != metric_of(predictions, y_test)
            metric_reads_targets = (swapped.mean_rel_l2 != base.mean_rel_l2) == must_move
            holds = same_operator and same_predictions and metric_reads_targets
            detail = (f"operator equal: {same_operator}, predictions equal: {same_predictions}, "
                      f"metric reads the given targets: {metric_reads_targets} "
                      f"({base.mean_rel_l2:.3e} -> {swapped.mean_rel_l2:.3e})")
        except ValueError as exc:  # LeakageError included: ids and inputs are those the base run accepted
            holds, detail = False, f"the scored path refused substitute targets: {type(exc).__name__}: {exc}"
    relations.append(SplitProbeRelation("targets_do_not_enter_the_prediction", holds, detail))

    detail = "every prediction bitwise equal under reversal and replacement of the other inputs"
    try:
        reversed_pred = run(x_test[::-1], y_test[::-1], te_ids[::-1])[1][::-1]
        independent = bool(np.array_equal(reversed_pred, predictions))
        train_rows = set(_row_hashes(x_train))
        for i in range(x_test.shape[0]):
            others = _replacement_inputs(x_test, i, train_rows)
            independent = independent and bool(np.array_equal(run(others, y_test, te_ids)[1][i], predictions[i]))
        if not independent:
            detail = "a prediction depends on another test input"
    except ValueError as exc:
        # The other rows' predictions are scored too, and a replaced row can be too large for its target,
        # a ratio the metrics refuse (review 2026-11-30): not evaluable, so not holding.
        independent = False
        detail = f"not evaluable: the scored path refused a replaced test set: {type(exc).__name__}: {exc}"
    relations.append(SplitProbeRelation("samples_are_independent", independent, detail))

    bound = (base.operator_sha256 == digest and base.num_train == len(tr_ids)
             and base.train_ids_sha256 == _ids_digest(tr_ids) and base.kind == "pod_ridge"
             and base.role == COMPARATOR_ROLES["pod_ridge"])
    relations.append(SplitProbeRelation(
        "point_is_bound", bound, f"operator {base.operator_sha256[:12]}, num_train {base.num_train}, role {base.role}"))

    recovery: Optional[float] = None
    if reference is not None:
        if isinstance(reference, tuple):
            if len(reference) != 2:
                raise ValueError("reference factors must be a pair (L, R)")
            left, right = (np.asarray(f, dtype=np.float64) for f in reference)
            expected = np.stack([left @ (right @ row) for row in x_test])
        else:
            matrix = np.asarray(reference, dtype=np.float64)
            if matrix.shape != (lattice.num_nodes, lattice.num_nodes):
                raise ValueError(f"reference must be ({lattice.num_nodes}, {lattice.num_nodes}) or factors (L, R)")
            expected = x_test @ matrix.T
        if expected.shape != predictions.shape or not np.all(np.isfinite(expected)):
            raise ValueError("reference predictions must be finite and match the test set")
        scale = np.linalg.norm(expected, axis=1)
        if np.any(scale == 0.0):
            raise ValueError("a reference prediction is zero: relative recovery undefined")
        recovery = float(np.max(np.linalg.norm(predictions - expected, axis=1) / scale))
        relations.append(SplitProbeRelation(
            "recovers_reference", recovery <= rec_tol,
            f"max relative L2 to the reference {recovery:.3e} (tolerance {rec_tol:.1e})"))

    return ComparatorSplitProbe(
        passed=all(r.holds for r in relations), relations=tuple(relations), num_train=len(tr_ids),
        num_test=len(te_ids), train_ids_sha256=_ids_digest(tr_ids), test_ids_sha256=_ids_digest(te_ids),
        operator_sha256=digest, order_max_rel=order_rel, recovery_max_rel=recovery,
    )


# ------------------------------------------------------------------
# Section 3: Pareto frontier and log-log interpolation (no extrapolation)
# ------------------------------------------------------------------


def _frontier_arrays(times: Any, errors: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = _positive_vector(times, name="times")
    e = _positive_vector(errors, name="errors")
    if t.shape != e.shape:
        raise ValueError("times and errors must have the same length")
    order = np.lexsort((e, t))  # by time, then by error
    keep = []
    best = math.inf
    for k in order:
        if e[k] < best:
            keep.append(int(k))
            best = e[k]
    index = np.asarray(keep, dtype=np.int64)
    return index, t[index], e[index]


def pareto_frontier(times: Any, errors: Any) -> np.ndarray:
    """Indices of the non-dominated points, sorted by time (error strictly decreasing)."""
    return _frontier_arrays(times, errors)[0]


def _clamped(value: float, low: float, high: float) -> float:
    """``value`` inside the interval of its two measured neighbours: ``exp(interp(log))`` can land an ulp
    outside, and a claim must not rest on that (owner decision 2026-12-29, spec section 3)."""
    return float(min(max(value, low), high))


def error_at_time(times: Any, errors: Any, t: Any) -> Optional[float]:
    """Frontier error at time ``t`` by log-log interpolation; ``None`` outside the measured range."""
    _, ft, fe = _frontier_arrays(times, errors)
    t = _positive_float(t, name="t")
    if t < ft[0] or t > ft[-1]:
        return None
    hit = np.flatnonzero(ft == t)
    if hit.size:  # a measured point answers exactly, without log/exp rounding
        return float(fe[hit[0]])
    i = int(np.searchsorted(ft, t))  # ft[i - 1] < t < ft[i]
    return _clamped(math.exp(np.interp(math.log(t), np.log(ft), np.log(fe))), fe[i], fe[i - 1])


def time_at_error(times: Any, errors: Any, e: Any) -> Optional[float]:
    """Frontier time reaching error ``e`` by log-log interpolation; ``None`` outside the measured range."""
    _, ft, fe = _frontier_arrays(times, errors)
    e = _positive_float(e, name="e")
    if e < fe[-1] or e > fe[0]:
        return None
    hit = np.flatnonzero(fe == e)
    if hit.size:  # a measured point answers exactly, without log/exp rounding
        return float(ft[hit[0]])
    # np.interp needs increasing abscissae: the frontier error decreases with time.
    i = int(np.count_nonzero(fe > e))  # fe[i - 1] > e > fe[i]
    return _clamped(math.exp(np.interp(math.log(e), np.log(fe[::-1]), np.log(ft[::-1]))), ft[i - 1], ft[i])


# ------------------------------------------------------------------
# Section 4: IQM and the two-stage paired bootstrap
# ------------------------------------------------------------------


def _iqm_rows(rows: np.ndarray, proportion: float) -> np.ndarray:
    """Row-wise trimmed mean: drop int(proportion * n) values at each end."""
    n = rows.shape[1]
    cut = int(proportion * n)
    ordered = np.sort(rows, axis=1)
    return _finite_stat(np.mean, ordered[:, cut:n - cut], axis=1)


def interquartile_mean(values: Any, proportion: float = PREREGISTERED_IQM_PROPORTION) -> float:
    """Trimmed mean (Agarwal et al. 2021): for five values the mean of the middle three."""
    arr = _finite_vector(values, name="values")
    return float(_iqm_rows(arr[None, :], _proportion(proportion))[0])


@dataclass(frozen=True)
class BootstrapSummary:
    """Point estimate and percentile interval of the IQM of the seed-level means."""

    point: float
    low: float
    high: float
    n_seeds: int
    n_samples: int
    n_resamples: int
    seed: int
    confidence: float
    proportion: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PairingError(ValueError):
    """Error matrices were to share bootstrap index sets without sharing their sample ids.

    The same resampled column index means the same sample only if column ``j``
    holds the same ``sample_id`` in every matrix. Equal array shapes do not
    make a physical pairing: the triangle test sets share ids 100000..100499,
    the torus OOD set uses 200000..200499 (GPT-6 R2, 2026-10-19).
    """


def _sample_id_list(value: Any, *, name: str, length: int) -> Tuple[int, ...]:
    out = _distinct_ints(value, name=name)
    if len(out) != length:
        raise ValueError(f"{name} names {len(out)} values for {length} rows or columns")
    return out


def _paired_sample_ids(table: Mapping[str, np.ndarray], sample_ids: Any) -> Optional[Tuple[int, ...]]:
    """Column ids shared by every matrix; ``PairingError`` unless the pairing is by id."""
    n_samples = next(iter(table.values())).shape[1]
    if sample_ids is None:
        if len(table) > 1:
            raise PairingError(
                f"{len(table)} error matrices would share one sample-id draw, but no sample_ids were "
                "given; equal shapes are not a pairing. Pass sample_ids per test set, or bootstrap "
                "the test sets separately.")
        return None
    if not isinstance(sample_ids, Mapping):
        if len(table) > 1:
            raise PairingError("several error matrices need sample_ids as a mapping test set -> ids")
        return _sample_id_list(sample_ids, name="sample_ids", length=n_samples)
    if set(sample_ids) != set(table):
        raise ValueError(f"sample_ids must name exactly the test sets {sorted(table)}, got {sorted(sample_ids)}")
    lists = {name: _sample_id_list(sample_ids[name], name=f"sample_ids[{name!r}]", length=n_samples)
             for name in table}
    first_name, first = next(iter(lists.items()))
    for name, ids in lists.items():
        if ids != first:
            same_set = set(ids) == set(first)
            raise PairingError(
                f"test sets {first_name!r} and {name!r} "
                + ("hold the same sample ids in a different column order; align the columns first"
                   if same_set else "do not share their sample ids")
                + " -- one sample-id draw for both would pair different samples")
    return first


def _error_table(errors: Any) -> Dict[str, np.ndarray]:
    if isinstance(errors, Mapping):
        items = list(errors.items())
        if not items:
            raise ValueError("errors must name at least one test set")
    else:
        items = [("", errors)]
    table: Dict[str, np.ndarray] = {}
    shape = None
    for name, value in items:
        if not isinstance(name, str):
            raise TypeError("test-set names must be strings")
        arr = np.asarray(value)
        if arr.dtype == np.bool_ or np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
            raise TypeError(f"errors[{name!r}] must be a real numeric array")
        # C order: numpy's mean along a row sums pairwise only over contiguous
        # memory, so a Fortran-ordered or index-permuted view of the same values
        # rounded the point estimate differently (found 2026-10-21, HEX-P1-01 fix).
        arr = np.ascontiguousarray(arr, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"errors[{name!r}] must be a non-empty [seeds, samples] matrix, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"errors[{name!r}] must be finite")
        if shape is None:
            shape = arr.shape
        elif arr.shape != shape:
            raise ValueError("every error matrix must share the seed axis and the sample-id axis (same shape)")
        table[name] = arr
    return table


def paired_bootstrap_iqm(
    errors: Any,
    *,
    sample_ids: Any = None,
    n_resamples: int = PREREGISTERED_BOOTSTRAP_RESAMPLES,
    seed: int = 0,
    confidence: float = PREREGISTERED_CONFIDENCE,
    proportion: float = PREREGISTERED_IQM_PROPORTION,
    chunk_elements: int = 4_000_000,
) -> Dict[str, BootstrapSummary]:
    """IQM of the seed-level means with a two-stage paired bootstrap (spec section 4).

    ``errors``: one ``[seeds, samples]`` matrix, or a mapping test set -> matrix
    (all the same shape). Seeds are resampled first, then sample ids; the same
    index sets are applied to every matrix. ``chunk_elements`` bounds memory
    only; the result depends on ``(seed, n_resamples, S, M)`` alone.

    ``sample_ids`` names the sample id of every column: one sequence for a
    single matrix, a mapping test set -> sequence for several. Several
    matrices are paired only when every one holds the same ids in the same
    column order; without ``sample_ids``, or with different ids, they raise
    ``PairingError`` (equal shape is no pairing).
    """
    table = _error_table(errors)
    _paired_sample_ids(table, sample_ids)
    n_resamples = _int_at_least(n_resamples, name="n_resamples", minimum=1)
    seed = _int_at_least(seed, name="seed", minimum=0)
    confidence = _confidence(confidence)
    proportion = _proportion(proportion)
    chunk_elements = _int_at_least(chunk_elements, name="chunk_elements", minimum=1)
    n_seeds, n_samples = next(iter(table.values())).shape
    rng = _rng(seed)
    seed_index = rng.integers(0, n_seeds, size=(n_resamples, n_seeds))
    sample_index = rng.integers(0, n_samples, size=(n_resamples, n_samples))
    stats = {name: np.empty(n_resamples, dtype=np.float64) for name in table}
    chunk = max(1, chunk_elements // (n_seeds * n_samples))
    for start in range(0, n_resamples, chunk):
        rows = seed_index[start:start + chunk]
        cols = sample_index[start:start + chunk]
        for name, arr in table.items():
            resampled = arr[rows[:, :, None], cols[:, None, :]]  # (b, S, M)
            stats[name][start:start + rows.shape[0]] = _iqm_rows(
                _finite_stat(np.mean, resampled, axis=2), proportion)
    out: Dict[str, BootstrapSummary] = {}
    for name, arr in table.items():
        low, high = _percentile_interval(stats[name], confidence)
        out[name] = BootstrapSummary(
            point=interquartile_mean(_finite_stat(np.mean, arr, axis=1), proportion), low=low, high=high,
            n_seeds=int(n_seeds), n_samples=int(n_samples), n_resamples=int(n_resamples),
            seed=int(seed), confidence=float(confidence), proportion=float(proportion),
        )
    return out


def seed_t_upper(errors: Any) -> float:
    """Upper 95 % bound of the mean error from a Student-t interval on the logarithms of the seed means (section 4b).

    Second opinion on the registered bootstrap bound, which resamples five seeds and is too narrow when they
    spread. The variance of the sample draw is added to the one between the seeds. No decision rule reads it.
    """
    table = _error_table(errors)[""]
    if table.shape[0] != PREREGISTERED_SEEDS or table.shape[1] < 2:
        raise ValueError(f"the t quantile is the one of {PREREGISTERED_SEEDS} seeds, and at least 2 samples are needed")
    seeds = _finite_stat(np.mean, table, axis=1)
    if np.any(seeds <= 0.0):
        raise ValueError("every seed needs a positive mean error")
    logs, samples = np.log(seeds), _finite_stat(np.mean, table, axis=0)
    of_samples = np.var(samples, ddof=1) / samples.size / float(np.mean(samples)) ** 2
    spread = math.sqrt(float(np.var(logs, ddof=1)) / logs.size + float(of_samples))
    return math.exp(float(np.mean(logs)) + _T_975_DF4 * spread)


def ood_loss(
    reference: Any, shifted: Any, *, reference_ids: Any, shifted_ids: Any,
    n_resamples: int = PREREGISTERED_BOOTSTRAP_RESAMPLES, seed: int = 0,
) -> Dict[str, Any]:
    """Accuracy lost on one OOD axis: IQM of the shifted set minus IQM of the reference (spec section 4a).

    Both arguments are ``[seeds, samples]`` tables of the same trained seeds. One draw of the seeds
    serves both. Equal ids: one draw of the ids serves both, too (the resolution axis). Disjoint
    ids: each table gets its own draw. Overlapping or reordered ids raise ``PairingError``.
    A negative loss is reported as it is. No decision rule reads this.
    """
    ref, new = _error_table(reference)[""], _error_table(shifted)[""]
    if ref.shape[0] != new.shape[0]:
        raise ValueError("both tables need the same training seeds")
    ref_ids = _sample_id_list(reference_ids, name="reference_ids", length=ref.shape[1])
    new_ids = _sample_id_list(shifted_ids, name="shifted_ids", length=new.shape[1])
    paired = ref_ids == new_ids
    if not paired and set(ref_ids) & set(new_ids):
        raise PairingError("the sample ids overlap without being the same list: neither paired nor independent")
    n_resamples = _int_at_least(n_resamples, name="n_resamples", minimum=1)
    seed = _int_at_least(seed, name="seed", minimum=0)
    rng = _rng(seed)
    n_seeds = ref.shape[0]
    rows = rng.integers(0, n_seeds, size=(n_resamples, n_seeds))
    ref_cols = rng.integers(0, ref.shape[1], size=(n_resamples, ref.shape[1]))
    new_cols = ref_cols if paired else rng.integers(0, new.shape[1], size=(n_resamples, new.shape[1]))

    def replicates(table: np.ndarray, cols: np.ndarray) -> np.ndarray:
        # Every seed's mean on one id draw first: the drawn seeds only pick from these.
        means = np.stack([_finite_stat(np.mean, row[cols], axis=1) for row in table], axis=1)
        return _iqm_rows(np.take_along_axis(means, rows, axis=1), PREREGISTERED_IQM_PROPORTION)

    low, high = _percentile_interval(replicates(new, new_cols) - replicates(ref, ref_cols), PREREGISTERED_CONFIDENCE)
    ref_iqm, new_iqm = (interquartile_mean(_finite_stat(np.mean, t, axis=1)) for t in (ref, new))
    return {"reference_iqm": ref_iqm, "shifted_iqm": new_iqm, "loss": new_iqm - ref_iqm, "low": low, "high": high,
            "paired_by_sample_id": paired, "n_resamples": n_resamples, "seed": seed,
            "confidence": PREREGISTERED_CONFIDENCE}


# ------------------------------------------------------------------
# Section 5: decision rules
# ------------------------------------------------------------------


@dataclass(frozen=True)
class RuleVerdict:
    rule: str
    evaluable: bool
    claim: bool
    reason: str
    gino_upper_rel_l2: float
    gino_latency_s: float
    baseline_value: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DecisionSummary:
    """DIAGNOSTIC verdict of both rules on a caller-supplied summary (``decide_test_set``).

    ``gino`` is the bootstrap summary the rules used; ``to_dict`` carries it so
    the confidence level, the resample count and the trimming proportion stay
    visible next to the verdict, and marks the record ``"grade": "diagnostic"``:
    nothing ties the summary to measured errors, so this is never a
    preregistered decision (HEX-P1-01). The decision-grade record is
    ``PreregisteredDecision`` from ``decide_preregistered``.
    """

    test_set: str
    n: int
    verdict: str
    rules: Tuple[RuleVerdict, ...]
    gino: BootstrapSummary

    def to_dict(self) -> Dict[str, Any]:
        return {"grade": "diagnostic", "test_set": self.test_set, "n": self.n, "verdict": self.verdict,
                "rules": [r.to_dict() for r in self.rules], "gino": self.gino.to_dict()}


class DecisionInputError(ValueError):
    """The GINO summary handed to the decision rule is not the preregistered statistic.

    Raised when the confidence level, the resample count, the trimming
    proportion, the seed count or the per-test-set sample count differ from the
    preregistered values, or when the summary is not a finite, non-negative,
    ordered interval (``0 <= low <= point <= high``). A rule
    evaluated on another statistic would be a different, unregistered test.
    ``decide_preregistered`` raises it too for raw data outside the registered
    seeds, test sets, sample ids or lattices.
    """


class DecisionProvenanceError(ValueError):
    """A decision record or run manifest does not follow from the data it names.

    Raised when a ``PreregisteredDecision`` changed after it was computed, when
    a serialised record's self-digest does not match its body, when the record
    differs from the one recomputed from the raw errors, or when the run
    manifest was edited after its digest was taken (HEX-P1-01).
    """


def _preregistered_summary(gino: BootstrapSummary) -> Tuple[float, float, float]:
    """``(low, point, high)`` of ``gino`` after binding it to the preregistered statistic."""
    binding = (
        ("confidence", gino.confidence, PREREGISTERED_CONFIDENCE, numbers.Real),
        ("n_resamples", gino.n_resamples, PREREGISTERED_BOOTSTRAP_RESAMPLES, numbers.Integral),
        ("proportion", gino.proportion, PREREGISTERED_IQM_PROPORTION, numbers.Real),
        ("n_seeds", gino.n_seeds, PREREGISTERED_SEEDS, numbers.Integral),
        ("n_samples", gino.n_samples, PREREGISTERED_TEST_SAMPLES, numbers.Integral),
    )
    for name, value, expected, kind in binding:
        # Compare as Python numbers: under NEP 50 np.float32(0.95) == 0.95 is True
        # although its value is 0.949999988 (Equalita R2 P3).
        if (isinstance(value, bool) or not isinstance(value, kind)
                or (float(value) if kind is numbers.Real else int(value)) != expected):
            raise DecisionInputError(
                f"gino.{name} = {value!r}, but the preregistered decision statistic uses "
                f"{name} = {expected!r} (spec/PREREGISTRATION_PHASE1_v1.md sections 3, 5-6)")
    bounds = []
    for name in ("low", "point", "high"):
        value = getattr(gino, name)
        if not _is_real(value) or not math.isfinite(float(value)):
            raise DecisionInputError(f"gino.{name} must be a finite real number, got {value!r}")
        bounds.append(float(value))
    low, point, high = bounds
    if not 0.0 <= low <= point <= high:
        raise DecisionInputError(
            f"gino must satisfy 0 <= low <= point <= high (rel_l2 is non-negative), "
            f"got low={low!r}, point={point!r}, high={high!r}")
    return low, point, high


def decide_test_set(
    *,
    test_set: str,
    n: int,
    gino: BootstrapSummary,
    gino_latency_s: Any,
    baseline_times_s: Any,
    baseline_errors: Any,
) -> DecisionSummary:
    """DIAGNOSTIC low-level helper: both rules on a caller-supplied summary (spec section 5).

    Not a preregistered decision (HEX-P1-01, GPT-6 2026-10-21): ``gino`` is a
    public frozen dataclass, and its labels are checked, not its origin. A
    ``dataclasses.replace(summary, low=..., point=..., high=...)`` with intact
    labels passes and can turn ``H0`` into ``advantage``. The result is marked
    ``"grade": "diagnostic"``; the decision-grade entry is
    ``decide_preregistered``, which takes the raw errors and computes the
    summary itself.

    ``gino`` must carry the preregistered labels (confidence
    ``PREREGISTERED_CONFIDENCE``, ``PREREGISTERED_BOOTSTRAP_RESAMPLES`` resamples,
    trimming ``PREREGISTERED_IQM_PROPORTION``, 5 seeds, 500 samples) with a finite
    ordered interval; anything else raises ``DecisionInputError`` before a rule
    is evaluated.
    """
    if not isinstance(test_set, str) or not test_set:
        raise TypeError("test_set must be a non-empty string")
    n = _int_at_least(n, name="n", minimum=1)
    if not isinstance(gino, BootstrapSummary):
        raise TypeError("gino must be a BootstrapSummary")
    # The rule uses the validated value, not a second read of gino.high (TOCTOU,
    # Equalita R2 P3).
    _, _, high = _preregistered_summary(gino)
    # Codex #80 (426c97f): raw errors are >= 0 (section 5a), so an all-zero table gives
    # high == 0; both rules are defined for it (runtime compares, accuracy hits the floor).
    upper = _non_negative_float(high, name="gino.high")
    latency = _positive_float(gino_latency_s, name="gino_latency_s")
    runtime, accuracy, verdict = _rules(upper, latency, baseline_times_s, baseline_errors)
    return DecisionSummary(test_set=test_set, n=n, verdict=verdict, rules=(runtime, accuracy), gino=gino)


def _rules(
    upper: float, latency: float, baseline_times_s: Any, baseline_errors: Any,
) -> Tuple[RuleVerdict, RuleVerdict, str]:
    """Equal runtime, equal accuracy and the verdict on a validated upper bound and latency."""
    _, ft, fe = _frontier_arrays(baseline_times_s, baseline_errors)
    # "Measured range" of preregistration section 6 is read as the range of the
    # Pareto-efficient part (the interpolation never leaves it). A dominated
    # point can extend the measured times or errors beyond it; the reasons name
    # both ranges so the narrower, conservative one is visible (E3, 2026-10-20).
    measured_t = _positive_vector(baseline_times_s, name="baseline_times_s")
    measured_e = _positive_vector(baseline_errors, name="baseline_errors")

    e_base = error_at_time(ft, fe, latency)
    if e_base is None:
        runtime = RuleVerdict(
            "equal_runtime", False, False,
            f"GINO latency {latency:.6g} s lies outside the time range of the baseline's Pareto "
            f"frontier [{ft[0]:.6g}, {ft[-1]:.6g}] s (all measured points: "
            f"[{float(measured_t.min()):.6g}, {float(measured_t.max()):.6g}] s); "
            "no equal-runtime claim (no extrapolation)",
            upper, latency, None)
    else:
        claim = upper < e_base
        runtime = RuleVerdict(
            "equal_runtime", True, claim,
            (f"upper IQM bound {upper:.6g} {'<' if claim else '>='} baseline error "
             f"{e_base:.6g} at {latency:.6g} s"),
            upper, latency, e_base)

    floor, coarsest = float(fe[-1]), float(fe[0])
    if upper < floor:
        accuracy = RuleVerdict(
            "equal_accuracy", False, False,
            f"baseline floor: the measured baseline does not reach rel_l2 {upper:.6g} "
            f"(floor {floor:.6g}); no speed claim",
            upper, latency, None)
    elif upper > coarsest:
        accuracy = RuleVerdict(
            "equal_accuracy", False, False,
            f"rel_l2 {upper:.6g} lies above the coarsest error of the baseline's Pareto frontier "
            f"{coarsest:.6g} (all measured points up to {float(measured_e.max()):.6g}); "
            "no equal-accuracy claim (no extrapolation)",
            upper, latency, None)
    else:
        t_base = time_at_error(ft, fe, upper)
        assert t_base is not None  # inside [floor, coarsest] by construction
        claim = latency < t_base
        accuracy = RuleVerdict(
            "equal_accuracy", True, claim,
            (f"GINO latency {latency:.6g} s {'<' if claim else '>='} baseline time "
             f"{t_base:.6g} s at rel_l2 {upper:.6g}"),
            upper, latency, t_base)

    verdict = "advantage" if (runtime.claim or accuracy.claim) else "H0"
    return runtime, accuracy, verdict


# ------------------------------------------------------------------
# Section 5a: the decision-grade entry (HEX-P1-01)
# ------------------------------------------------------------------


def _canonical_json(body: Any) -> bytes:
    return json.dumps(body, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _array_sha256(arr: np.ndarray) -> str:
    """SHA-256 of a float array's canonical bytes: little-endian float64, C order, -0.0 as 0.0, shape header."""
    canon = np.ascontiguousarray((np.asarray(arr, dtype=np.float64) + 0.0).astype("<f8"))
    header = _canonical_json({"dtype": "<f8", "order": "C", "shape": list(canon.shape)})
    return hashlib.sha256(header + b"\n" + canon.tobytes()).hexdigest()


def _distinct_ints(value: Any, *, name: str) -> Tuple[int, ...]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, (Sequence, np.ndarray, range)):
        raise TypeError(f"{name} must be a sequence of non-negative ints")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral) or item < 0:
            raise TypeError(f"{name} must contain non-negative ints, got {item!r}")
        out.append(int(item))
    if len(set(out)) != len(out):
        raise ValueError(f"{name} must not repeat a value")
    return tuple(out)


def _verified_run_manifest(run_manifest: Any) -> Dict[str, Any]:
    """The manifest rebuilt from its own fields; ``DecisionProvenanceError`` if it was edited after digesting."""
    if not isinstance(run_manifest, Mapping):
        raise DecisionProvenanceError("run_manifest must be the mapping returned by build_run_manifest")
    fields = {k: v for k, v in run_manifest.items() if k not in ("schema", "protocol", "manifest_sha256")}
    try:
        rebuilt = build_run_manifest(fields)
    except RunManifestError as exc:
        raise DecisionProvenanceError(f"run_manifest is not a valid run manifest: {exc}") from exc
    if (run_manifest.get("schema") != _MANIFEST_SCHEMA or run_manifest.get("protocol") != PROTOCOL_ID
            or run_manifest.get("manifest_sha256") != rebuilt["manifest_sha256"]):
        raise DecisionProvenanceError(
            "run_manifest does not match its manifest_sha256 (edited after build_run_manifest, "
            "or not built by it)")
    return rebuilt


def _check_registered_manifest_content(manifest: Mapping[str, Any], test_set: str) -> None:
    """Equalita R3 F2: the manifest fields the preregistration fixes; ``DecisionProvenanceError`` otherwise.

    Only what spec/PREREGISTRATION_PHASE1_v1.md states is checked (file:line in each
    message). Not checked, because the preregistration does not fix it: the machine
    name (D5 still open, :263), the metric spec file behind ``metric_spec_sha256``
    (:230 "the instrument spec", PHASE1_PROTOCOL_v1.md section 7 names another file),
    the exact 1800/200 split (needs ``split_dataset_by_trajectory``), the torch version.
    """
    pool = _REGISTERED_TRAIN_POOL
    for part in ("train", "val"):
        outside = [i for i in manifest["split_ids"][part] if i not in pool]
        if outside:
            # :66 train pool 0..1999; :71-75 the split comes from the pool and the disjoint
            # id ranges keep every test set out of the split and out of model selection.
            raise DecisionProvenanceError(
                f"run_manifest split_ids[{part!r}] holds ids outside the registered train pool "
                f"{pool.start}..{pool.stop - 1} (preregistration :66, :71-75), e.g. {outside[:3]}")
    if test_set not in manifest["datasets"]:
        # :87-88 and :223: the dataset_sha256 of every set goes into the manifest.
        raise DecisionProvenanceError(
            f"run_manifest datasets name no digest for the decided test set {test_set!r} "
            "(preregistration :87-88, :223)")
    try:
        registered = file_sha256(_PREREGISTRATION_FILE)
    except OSError as exc:
        raise DecisionProvenanceError(f"the preregistration file cannot be read: {exc}") from exc
    if manifest["preregistration"]["sha256"] != registered:
        # :222 "this file's version and SHA-256".
        raise DecisionProvenanceError(
            f"run_manifest preregistration sha256 {manifest['preregistration']['sha256']} is not the "
            f"file_sha256 {registered} of {_PREREGISTRATION_FILE.name} (preregistration :222)")
    hardware = manifest["hardware"]
    if hardware["cuda"] is not False:
        # :140-143 same CPU machine for the algorithmic comparison; :262 D5 "compute = CPU, no GPU".
        raise DecisionProvenanceError(
            f"run_manifest hardware cuda = {hardware['cuda']!r}; the registered compute is CPU without "
            "GPU, recorded as cuda = False (preregistration :140-143, :262)")
    if hardware["dtype"] != "float32":
        # :103 "Precision: float32 for training".
        raise DecisionProvenanceError(
            f"run_manifest hardware dtype = {hardware['dtype']!r}; registered is float32 "
            "(preregistration :103)")
    for key in ("amp", "autocast"):
        # :103 float32 for training (no mixed precision); :122 and :228 dtype/AMP go into the
        # manifest, so `amp` must be recorded, as False (Equalita R4-F3). An `autocast` entry,
        # where present, must be False too. Other spellings are not recognised (owner, R4-F5).
        if (key == "amp" or key in hardware) and hardware.get(key) is not False:
            raise DecisionProvenanceError(
                f"run_manifest hardware {key} = {hardware.get(key, '<missing>')!r}; registered is float32 "
                f"without AMP, recorded as {key} = False (preregistration :103, :122, :228)")
    if manifest["backend"].get("neuraloperator") != _REGISTERED_NEURALOPERATOR:
        # :94 D7 neuraloperator==2.0.0.
        raise DecisionProvenanceError(
            f"run_manifest backend neuraloperator = {manifest['backend'].get('neuraloperator')!r}; "
            f"registered is {_REGISTERED_NEURALOPERATOR} (preregistration :94, D7)")


def _latency_times(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
        raise TypeError("gino_latency_times_s must be a real numeric array of timed calls")
    # The layout first: one row per timed input, one column per repeat, nothing else is the registered
    # measurement (HEXA-TIM-01 for the repeats; owner decision 2026-12-29 for the inputs).
    expected = (PREREGISTERED_TIMED_SAMPLES, TimingProtocol().repeats)
    if arr.shape != expected:
        raise DecisionInputError(
            f"gino_latency_times_s must have shape {expected}: the timed repeats of the first {expected[0]} test "
            f"inputs, the ones the baseline is timed on (preregistration sections 4 and 8), got shape {arr.shape}")
    arr = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("gino_latency_times_s must be finite and > 0")
    return arr


def _point_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise DecisionInputError(f"{name} must be an int, got {value!r}")
    return int(value)


def _point_float(value: Any, *, name: str, minimum: Optional[float] = None, strict: bool = False) -> float:
    """One conversion to a plain float; finite, and ``> minimum`` (strict) or ``>= minimum``."""
    if not _is_real(value):
        raise DecisionInputError(f"{name} must be a finite real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and (result <= minimum if strict else result < minimum)):
        bound = "" if minimum is None else f" {'>' if strict else '>='} {minimum:g}"
        raise DecisionInputError(f"{name} must be a finite real number{bound}, got {value!r}")
    return result


def _point_str(value: Any, *, name: str) -> str:
    if not isinstance(value, str):
        raise DecisionInputError(f"{name} must be a str, got {value!r}")
    # str.__str__ copies the characters into a plain str: a subclass's __eq__/__ne__/__str__ do not reach
    # the checks or the record (Equalita R5-F3).
    return str.__str__(value)


# Read order of one point: every field exactly once, converted to a plain value (Equalita R5-F3).
_POINT_INTS = ("n", "steps", "sample_count", "timed_samples", "warmup", "repeats", "n_solve")
_POINT_STRS = ("domain", "task_config_sha256", "timing_protocol_sha256", "clock", "prolongation", "scheme")
# (field, lower bound, strict): R5-F4 plausibility of the fields that only enter the record.
_POINT_FLOATS = (
    ("dt", 0.0, True), ("kappa", 0.0, True), ("t_final", 0.0, True), ("rtol", 0.0, True),
    ("mean_rel_l2", 0.0, True), ("median_wall_time_s", 0.0, True),
    ("median_rel_l2", 0.0, False), ("mean_rel_h1", 0.0, False), ("mean_rel_max", 0.0, False),
    ("cg_iterations_mean", 0.0, False),
)
# Point fields the decision neither reads nor records (2026-12-05, ADR-003 E1d decision A, follow-up): the
# record keeps its format, and a point differing only here gets the same record.
_POINT_NOT_IN_RECORD = ("mean_wall_time_s",)


def _point_copy(point: "CostAccuracyPoint") -> Dict[str, Any]:
    """The point as plain ints, floats and strs, each field read once; checks and record use only this copy."""
    copy: Dict[str, Any] = {}
    for field in _POINT_INTS:
        copy[field] = _point_int(getattr(point, field), name=f"baseline_curve {field}")
    for field in _POINT_STRS:
        copy[field] = _point_str(getattr(point, field), name=f"baseline_curve {field}")
    for field, minimum, strict in _POINT_FLOATS:
        copy[field] = _point_float(getattr(point, field), name=f"baseline_curve {field}", minimum=minimum,
                                   strict=strict)
    ci = point.wall_time_ci_s
    if isinstance(ci, (str, bytes)) or not isinstance(ci, Sequence):
        raise DecisionInputError(f"baseline_curve wall_time_ci_s must be a (low, high) pair, got {ci!r}")
    ci = tuple(ci)
    if len(ci) != 2:
        raise DecisionInputError(f"baseline_curve wall_time_ci_s must be a (low, high) pair, got {ci!r}")
    low, high = (_point_float(c, name="baseline_curve wall_time_ci_s", minimum=0.0) for c in ci)
    if low > high:
        # R5-F4: an interval is ordered. Whether it contains the median is not required: the
        # percentile bootstrap does not guarantee it, and a genuine curve must not be refused.
        raise DecisionInputError(f"baseline_curve wall_time_ci_s ({low!r}, {high!r}) is not ordered low <= high")
    copy["wall_time_ci_s"] = [low, high]
    if set(copy) != {f.name for f in dataclasses.fields(CostAccuracyPoint)} - set(_POINT_NOT_IN_RECORD):
        raise AssertionError("_point_copy does not cover every CostAccuracyPoint field")  # pragma: no cover
    return copy


def _registered_baseline_points(curve: Any, *, test_set: str, n: int) -> List[Dict[str, Any]]:
    """Equalita R4-F1: every baseline point checked by its own coordinates; the record's point list.

    R3 bound only the number of values, R4 found that a genuine curve measured on another
    steps grid (1, 8, 16, 24, 32, 48, 64) or on another lattice (n = 64 under n = 32) still
    reached "advantage" while the record named the registered steps and n. Here the
    coordinates come with each point (``baseline_cost_accuracy_curve`` writes them from the
    lattice and inputs it ran on) and are compared with the preregistration; the record is
    written from the checked points. R5 found the same class on the settings: a genuine curve
    solved with kappa = 2 or T = 0.02 reached "advantage" too; the point now also carries the
    task configuration, the tolerance and the timing protocol, checked here. Each point is read
    once into plain values (R5-F3); the checks and the record use only that copy. Types and
    plausibility come first (R5-F4), then the coordinates in a fixed order (steps, n, n_solve,
    domain, kappa, t_final, dt, task configuration digest, rtol, warm-ups, repeats, timing
    protocol digest, clock, sample count, timed samples), so each refusal names the first one
    that differs. ``n_solve`` (D-T1-2, spec section 2a) must be ``k * n`` for the registered
    refinements ``_REGISTERED_REFINEMENTS``, one block of the steps grid per ``k`` in that order;
    the DRAFT preregistration registers ``k`` in ``(1, 2)`` (owner decision 2026-11-08, ADR-003
    E1 = A), so the registered curve has 14 points: the steps grid at ``n_solve = n``, then at
    ``n_solve = 2 n`` with the timed linear prolongation.
    """
    if isinstance(curve, (str, bytes, Mapping, np.ndarray)) or not isinstance(curve, Sequence):
        curve = None
    else:
        # One snapshot for every check and for the record: a sequence that yields other points on
        # a second pass must not have one set checked and another recorded (self-check, TOCTOU).
        curve = tuple(curve)
    if curve is None or any(type(p) is not CostAccuracyPoint for p in curve):
        raise TypeError(
            "baseline_curve must be the tuple of CostAccuracyPoint returned by baseline_cost_accuracy_curve; "
            "bare time/error lists carry no steps, lattice or sample count and are not accepted "
            "(API change 2026-10-21, Equalita R4-F1)")
    grid = _DEFAULT_STEPS_GRID * len(_REGISTERED_REFINEMENTS)
    refinement_of_point = tuple(k for k in _REGISTERED_REFINEMENTS for _ in _DEFAULT_STEPS_GRID)
    domain = _LATTICE_DOMAIN[PREREGISTERED_TEST_SETS[test_set][0]]
    # Equalita R5-F1: the settings a point must have been computed with. [D1] task configuration
    # of the test set's domain (preregistration :51-55), timing protocol 3 warm-ups / 10 measured
    # repeats with the registered bootstrap (:145, spec section 1), the baseline's CG tolerance.
    registered_config = HeatOperatorTaskConfig(domain=domain)
    registered_timing = TimingProtocol()
    # R5-F3: every field of every point read once into plain values; checks and record use only these.
    points = [_point_copy(p) for p in curve]
    steps = tuple(p["steps"] for p in points)
    if steps != grid:
        # :134-137 the baseline runs with steps 1, 2, 4, 8, 16, 32, 64. A subset, another grid
        # or another order is another frontier (a chord lies above a convex curve).
        raise DecisionInputError(
            f"baseline_curve steps {list(steps)} are not the registered steps {list(grid)}, one point "
            "each in that order (preregistration :134-137)")
    for p, k in zip(points, refinement_of_point):
        at = f"baseline_curve point steps={p['steps']}"
        if p["n"] != n:
            # :134-135 the curve runs on the evaluation lattice N_eval itself.
            raise DecisionInputError(
                f"{at} was measured on lattice n = {p['n']}, the decision is "
                f"for n = {n} (preregistration :134-135, the evaluation lattice)")
        if p["n_solve"] != k * n:
            # D-T1-2: a refined solve (n_solve = 2n, 4n) is a stronger baseline, but which
            # refinements form the curve is registered, not chosen per run (forking paths).
            raise DecisionInputError(
                f"{at} was solved on lattice n_solve = {p['n_solve']}; the registered curve solves on "
                f"n_solve = {k * n} (refinements {list(_REGISTERED_REFINEMENTS)}, one block of the steps grid "
                "per k in that order; preregistration :134-137, ADR-003 E1 = A)")
        if p["scheme"] != _REGISTERED_SCHEME:
            # Richardson extrapolation (section 2a) is reported beside the curve; the registered
            # baseline is plain Crank-Nicolson (preregistration :128-133, mechanistic_baseline).
            raise DecisionInputError(
                f"{at} carries scheme {p['scheme']!r}; the registered baseline is {_REGISTERED_SCHEME!r} "
                "(preregistration :128-133; cn_richardson_h is reported only, spec section 2a)")
        expected_prolongation = "none" if k == 1 else _REGISTERED_PROLONGATION
        if p["prolongation"] != expected_prolongation:
            # The oracle initial condition ("exact") is information the model never sees; a
            # registered refined point starts from the timed prolongation of u0 on n.
            raise DecisionInputError(
                f"{at} carries prolongation {p['prolongation']!r}; a registered point on n_solve = {k * n} "
                f"carries {expected_prolongation!r} (spec section 2a)")
        if p["domain"] != domain:
            raise DecisionInputError(
                f"{at} was measured on domain {p['domain']!r}, test set "
                f"{test_set!r} is registered on {domain!r} (preregistration :62-68 [D3])")
        for field in ("kappa", "t_final"):
            # R5-F1: a solver kappa = 2 or T = 0.02 against the registered truth reached "advantage".
            registered = float(getattr(registered_config, field))
            if p[field] != registered:
                raise DecisionInputError(
                    f"{at} was solved with {field} = {p[field]!r}; the preregistered task configuration "
                    f"has {field} = {registered!r} (preregistration :51-55 [D1])")
        if p["dt"] != p["t_final"] / p["steps"]:
            # mechanistic_baseline steps with dt = T / steps (spec/HEAT_OPERATOR_TASK_v1.md section 6).
            raise DecisionInputError(
                f"{at} has dt = {p['dt']!r}, not t_final / steps = {p['t_final'] / p['steps']!r}")
        if p["task_config_sha256"] != registered_config.digest():
            # The whole [D1] configuration, lambda_cutoff and spectral decay included.
            raise DecisionInputError(
                f"{at} carries task configuration digest {p['task_config_sha256']!r}, not the digest of the "
                f"preregistered [D1] configuration {registered_config.canonical()} (preregistration :51-55)")
        if p["rtol"] != _REGISTERED_BASELINE_RTOL:
            raise DecisionInputError(
                f"{at} was solved with rtol = {p['rtol']!r}; the baseline's tolerance is "
                f"{_REGISTERED_BASELINE_RTOL!r} (mechanistic_baseline as verified, preregistration :128-133)")
        for field in ("warmup", "repeats"):
            registered = int(getattr(registered_timing, field))
            if p[field] != registered:
                raise DecisionInputError(
                    f"{at} was timed with {field} = {p[field]}; the preregistered timing protocol has "
                    f"3 warm-up runs and 10 measured repeats, {field} = {registered} (preregistration :145)")
        if p["timing_protocol_sha256"] != registered_timing.digest():
            # Bootstrap resamples, seed and confidence of wall_time_ci_s (spec section 1).
            raise DecisionInputError(
                f"{at} carries timing protocol digest {p['timing_protocol_sha256']!r}, not the digest of "
                f"the preregistered protocol {registered_timing.canonical()} (preregistration :145)")
        if p["clock"] != _REGISTERED_CLOCK:
            raise DecisionInputError(
                f"{at} was timed with clock {p['clock']!r}; the latency is wall time read with "
                f"{_REGISTERED_CLOCK!r} (spec section 1, preregistration :145)")
        if p["sample_count"] != PREREGISTERED_TEST_SAMPLES:
            # :62-68 [D3] 500 ids per test set; :136 "on the same test inputs".
            raise DecisionInputError(
                f"{at} has sample_count {p['sample_count']}; the curve runs on "
                f"the {PREREGISTERED_TEST_SAMPLES} registered test inputs (preregistration :62-68, :136)")
        if p["timed_samples"] != PREREGISTERED_TIMED_SAMPLES:
            raise DecisionInputError(
                f"{at} has timed_samples {p['timed_samples']}; the registered wall times are those of the "
                f"first {PREREGISTERED_TIMED_SAMPLES} test inputs (preregistration :134-137, section 8)")
    times = [p["median_wall_time_s"] for p in points]
    errors = [p["mean_rel_l2"] for p in points]
    # Self-check after R3 F1: two genuine points copied to seven pass a count check. This
    # catches only the literal repetition of a value; copies shifted by 1 ulp or 1e-12, or
    # chord points, pass (Equalita R4-F2): the values themselves cannot show where they were
    # measured, only a recomputation or an attestation can (claim boundary, authenticity).
    if len(set(times)) != len(times) or len(set(errors)) != len(errors):
        raise DecisionInputError(
            "baseline_curve must not repeat a time or an error: one measured point per registered "
            f"steps value {list(grid)} (preregistration :134-137)")
    return points


@dataclass(frozen=True)
class PreregisteredDecision:
    """Decision-grade verdict for one test set and lattice, computed from raw errors.

    Produced only by ``decide_preregistered``. ``record_sha256`` is the digest of
    the canonical record; ``to_dict`` recomputes it and raises
    ``DecisionProvenanceError`` if any field was replaced afterwards
    (``dataclasses.replace`` included). The digest protects against drift, not
    against a deliberate forger who also fabricates the raw bytes: that needs a
    signature or a pipeline attestation (``provenance["authenticity"]``).
    """

    test_set: str
    n: int
    verdict: str
    rules: Tuple[RuleVerdict, ...]
    gino: BootstrapSummary
    gino_latency_s: float
    provenance_json: str
    record_sha256: str

    @property
    def provenance(self) -> Dict[str, Any]:
        return json.loads(self.provenance_json)

    def _body(self) -> Dict[str, Any]:
        return {
            "schema": _DECISION_SCHEMA,
            "protocol": PROTOCOL_ID,
            # "preregistered" only under an approved text (2026-12-30): the digest check alone passes a DRAFT.
            "grade": "preregistered" if is_approved(self.provenance["preregistration_status"]) else "draft",
            "test_set": self.test_set,
            "domain": PREREGISTERED_TEST_SETS.get(self.test_set, (None,))[0],
            "n": self.n,
            "verdict": self.verdict,
            "rules": [r.to_dict() for r in self.rules],
            "gino": self.gino.to_dict(),
            "gino_latency_s": self.gino_latency_s,
            "provenance": self.provenance,
        }

    def to_dict(self) -> Dict[str, Any]:
        body = self._body()
        digest = hashlib.sha256(_canonical_json(body)).hexdigest()
        if digest != self.record_sha256:
            raise DecisionProvenanceError(
                "the decision changed after decide_preregistered computed it (record_sha256 mismatch)")
        return {**body, "record_sha256": digest}


def decide_preregistered(
    *,
    test_set: str,
    n: int,
    errors: Any,
    sample_ids: Any,
    seeds: Any,
    run_manifest: Mapping[str, Any],
    gino_latency_times_s: Any,
    baseline_curve: Any,
) -> PreregisteredDecision:
    """Both preregistered rules from GINO's raw per-sample errors (spec section 5a, HEX-P1-01).

    - ``errors``: the ``[5, 500]`` ``rel_l2`` table of one test set and lattice,
      row ``i`` = training seed ``seeds[i]``, column ``j`` = ``sample_ids[j]``;
    - ``seeds`` must be the registered training seeds, ``sample_ids`` the
      registered ids of ``test_set``, ``n`` one of its registered lattices;
    - ``run_manifest`` is the output of ``build_run_manifest`` (git SHA,
      dataset digests, split ids, backend, hardware, seed set) and must still
      match its digest; its seed set must equal ``seeds``, and the content the
      preregistration fixes must hold (``_check_registered_manifest_content``:
      split ids in the train pool, the test set's dataset digest, the
      preregistration file's digest, CPU without CUDA, float32 without AMP,
      neuraloperator 2.0.0), else ``DecisionProvenanceError``;
    - ``gino_latency_times_s``: the timed calls, shape (50, 10): one row per timed
      input, the first 50 test inputs as for the baseline (since 2026-12-29), and
      ``TimingProtocol().repeats`` calls each; any other shape raises
      ``DecisionInputError``. The latency is their median, as for the baseline
      curve. Which inputs were timed and the warm-ups are not visible in these numbers.
    - ``baseline_curve``: the tuple of ``CostAccuracyPoint`` returned by
      ``baseline_cost_accuracy_curve`` (Equalita R4-F1, API change 2026-10-21:
      the former two float lists ``baseline_times_s``/``baseline_errors`` are
      no longer parameters, and a sequence of anything but ``CostAccuracyPoint``
      raises ``TypeError``). Every point carries its measurement coordinates and
      each is checked against the preregistration, else ``DecisionInputError``:
      the ``steps`` of the points, in order, are exactly 1, 2, 4, ..., 64
      (preregistration :134-137); every point's ``n`` is the decided lattice
      and its ``domain`` the test set's domain; every ``sample_count`` is the
      500 registered test inputs (:62-68 [D3], :136 "on the same test
      inputs"); every ``timed_samples`` is 50 (since 2026-12-29). Since Equalita R5-F1
      also the settings: ``kappa`` and ``t_final`` of [D1] (:51-55), ``dt ==
      t_final / steps``, ``task_config_sha256`` the digest of the [D1]
      configuration of the domain, ``rtol`` the baseline's 1e-12, ``warmup``
      3 and ``repeats`` 10 (:145), ``timing_protocol_sha256`` the digest of
      ``TimingProtocol()`` and ``clock`` ``"time.perf_counter"``. Every field is read once into a plain value
      (R5-F3) and checked for plausibility (R5-F4: finite, errors, times and
      iteration counts ``>= 0``, the interval ordered). The record's baseline
      fields are this checked copy, never constants or arguments.

    Rows and columns are put into ascending seed and sample-id order, so the
    result does not depend on the caller's order, and the bootstrap and the
    IQM are computed here with the preregistered settings. No parameter
    accepts a summary of GINO's errors; the baseline curve enters as its
    per-point summaries (mean ``rel_l2``, median wall time; spec section 2).
    The record binds SHA-256 digests of the canonical raw
    bytes, the sample ids, the latency calls and the run manifest, every
    baseline point with its own coordinates, and the seed list;
    ``verify_preregistered_decision`` recomputes it from the raw data.
    """
    if not isinstance(test_set, str) or test_set not in PREREGISTERED_TEST_SETS:
        raise DecisionInputError(
            f"test_set must be one of the registered test sets {sorted(PREREGISTERED_TEST_SETS)}, got {test_set!r}")
    _, lattices, registered_ids = PREREGISTERED_TEST_SETS[test_set]
    n = _int_at_least(n, name="n", minimum=1)
    if n not in lattices:
        raise DecisionInputError(f"test set {test_set!r} is registered on N in {list(lattices)}, got N = {n}")
    if isinstance(errors, Mapping):
        raise TypeError("errors must be the single [seeds, samples] table of this test set and lattice")
    raw = _error_table(errors)[""]
    if raw.shape != (PREREGISTERED_SEEDS, PREREGISTERED_TEST_SAMPLES):
        raise DecisionInputError(
            f"errors must have the registered shape ({PREREGISTERED_SEEDS}, {PREREGISTERED_TEST_SAMPLES}) "
            f"(seeds x sample ids), got {raw.shape}")
    if np.any(raw < 0.0):
        raise DecisionInputError("errors must be >= 0 (rel_l2 is non-negative)")
    seed_list = _distinct_ints(seeds, name="seeds")
    if sorted(seed_list) != list(PREREGISTERED_TRAINING_SEEDS) or len(seed_list) != raw.shape[0]:
        raise DecisionInputError(
            f"seeds must be the registered training seeds {list(PREREGISTERED_TRAINING_SEEDS)} "
            f"in row order, got {list(seed_list)}")
    ids = _sample_id_list(sample_ids, name="sample_ids", length=raw.shape[1])
    if sorted(ids) != list(registered_ids):
        raise DecisionInputError(
            f"sample_ids must be the registered ids {registered_ids.start}..{registered_ids.stop - 1} "
            f"of test set {test_set!r}")
    manifest = _verified_run_manifest(run_manifest)
    if sorted(manifest["seeds"]) != sorted(seed_list):
        raise DecisionProvenanceError(
            f"run_manifest seeds {manifest['seeds']} differ from the error table's seeds {list(seed_list)}")
    _check_registered_manifest_content(manifest, test_set)
    latency_calls = _latency_times(gino_latency_times_s)
    points = _registered_baseline_points(baseline_curve, test_set=test_set, n=n)
    times = np.array([p["median_wall_time_s"] for p in points], dtype=np.float64)
    curve_errors = np.array([p["mean_rel_l2"] for p in points], dtype=np.float64)

    rows = np.argsort(np.asarray(seed_list), kind="stable")
    cols = np.argsort(np.asarray(ids), kind="stable")
    canonical = np.ascontiguousarray(raw[rows][:, cols])
    canonical_ids = tuple(sorted(ids))
    summary = paired_bootstrap_iqm({test_set: canonical}, sample_ids={test_set: canonical_ids})[test_set]
    _, _, high = _preregistered_summary(summary)
    # Codex #80 (426c97f): raw errors are >= 0 (section 5a), so an all-zero table gives
    # high == 0; both rules are defined for it (runtime compares, accuracy hits the floor).
    upper = _non_negative_float(high, name="gino.high")
    latency = float(_finite_stat(np.median, np.asarray(latency_calls, dtype=np.float64)))
    runtime, accuracy, verdict = _rules(upper, latency, times, curve_errors)

    provenance = {
        "raw_errors_sha256": _array_sha256(canonical),
        "raw_errors_layout": "rel_l2 [seed, sample], rows by ascending seed, columns by ascending sample_id",
        "seeds": sorted(seed_list),
        "sample_ids_sha256": hashlib.sha256(_canonical_json(list(canonical_ids))).hexdigest(),
        "sample_id_range": [canonical_ids[0], canonical_ids[-1]],
        "gino_latency_times_sha256": _array_sha256(latency_calls),
        "gino_latency_times_shape": list(latency_calls.shape),
        # Written from the checked points (Equalita R4-F1), not from _DEFAULT_STEPS_GRID or n.
        "baseline_points": points,
        "baseline_times_s": [p["median_wall_time_s"] for p in points],
        "baseline_errors": [p["mean_rel_l2"] for p in points],
        "baseline_steps": [p["steps"] for p in points],
        "baseline_n": sorted({p["n"] for p in points}),
        "baseline_n_solve": [p["n_solve"] for p in points],
        "baseline_prolongation": [p["prolongation"] for p in points],
        "baseline_scheme": [p["scheme"] for p in points],
        "run_manifest_sha256": manifest["manifest_sha256"],
        "git_sha": manifest["git_sha"],
        "preregistration": manifest["preregistration"],
        "preregistration_status": preregistration_status(),
        "datasets": manifest["datasets"],
        "backend": manifest["backend"],
        "hardware": manifest["hardware"],
        "authenticity": _AUTHENTICITY,
    }
    provenance_json = _canonical_json(provenance).decode("utf-8")
    draft = PreregisteredDecision(
        test_set=test_set, n=n, verdict=verdict, rules=(runtime, accuracy), gino=summary,
        gino_latency_s=latency, provenance_json=provenance_json, record_sha256="")
    digest = hashlib.sha256(_canonical_json(draft._body())).hexdigest()
    return dataclasses.replace(draft, record_sha256=digest)


def verify_preregistered_decision(record: Any, **raw: Any) -> PreregisteredDecision:
    """Recompute a serialised decision record from its raw data; ``DecisionProvenanceError`` on any difference.

    ``record`` is ``PreregisteredDecision.to_dict()`` (also after a JSON round
    trip); ``raw`` are the keyword arguments of ``decide_preregistered``. First
    the self-digest is checked (drift), then the whole record is compared with
    the one recomputed from the raw data (a summary, verdict or digest that does
    not follow from them). A forger who also fabricates the raw bytes is not
    caught here (``provenance["authenticity"]``).
    """
    if not isinstance(record, Mapping) or not isinstance(record.get("record_sha256"), str):
        raise DecisionProvenanceError("record must be a mapping with a record_sha256")
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    try:
        payload = _canonical_json(body)
    except (TypeError, ValueError) as exc:
        raise DecisionProvenanceError(f"record is not canonical JSON: {exc}") from exc
    if hashlib.sha256(payload).hexdigest() != record["record_sha256"]:
        raise DecisionProvenanceError("record_sha256 does not match the record body (edited after it was computed)")
    recomputed = decide_preregistered(**raw)
    expected = recomputed.to_dict()
    if _canonical_json(expected) != _canonical_json(dict(record)):
        differing = sorted(k for k in set(expected) | set(record) if expected.get(k) != record.get(k))
        raise DecisionProvenanceError(f"record does not follow from the raw data; differing fields: {differing}")
    return recomputed


# ------------------------------------------------------------------
# Section 5b: refinement sensitivity of a decision (ADR-003 E1d, DIAGNOSTIC)
# ------------------------------------------------------------------

_SENSITIVITY_SCHEMA = "hexantk_phase1_refinement_sensitivity_v1"
# A ratio counts as a lift above this rounding floor of exp(interp(log)): two fronts that agree
# mathematically (a refined point exactly on a chord) differ by a few ulps, not by 1e-12.
_LIFT_ROUNDING_FLOOR = 1e-12


@dataclass(frozen=True)
class FrontReading:
    """Both rules read on the Pareto front of one block of the registered curve (or of all blocks)."""

    name: str
    refinements: Tuple[int, ...]
    verdict: str
    rules: Tuple[RuleVerdict, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "refinements": list(self.refinements), "verdict": self.verdict,
                "rules": [r.to_dict() for r in self.rules]}


@dataclass(frozen=True)
class GuardedRule:
    """One rule read on several fronts at once: the smallest baseline value that is defined.

    Guarded readings (``RefinementSensitivity.guarded``) are tied to the registered rule: the rule
    is evaluable only where the registered rule (front of all blocks) is, and ``claim`` holds
    exactly when the registered rule and every other front on which the rule is evaluable grant
    it. A guarded reading is therefore never weaker than the registered decision. (The first
    version skipped a non-evaluable front of all blocks and could claim from a dominated block
    where the registered rule refuses; independent review 2026-12-03, finding 1.)
    ``extended_domain`` marks a value that exists although the reference front (``k = 1``) has
    none: the case E1 wants (decidable where the evaluation lattice alone is not).

    Context readings (``RefinementSensitivity.context``) use the same record for one baseline
    value per block (``values``) under another reading of "between two measured points"; they are
    evaluated only where the registered rule is, and they may be weaker or stronger than it.
    """

    rule: str
    evaluable: bool
    claim: bool
    baseline_value: Optional[float]
    basis: Optional[str]
    extended_domain: bool
    values: Tuple[Tuple[str, Optional[float]], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {"rule": self.rule, "evaluable": self.evaluable, "claim": self.claim,
                "baseline_value": self.baseline_value, "basis": self.basis,
                "extended_domain": self.extended_domain, "values": {k: v for k, v in self.values}}


@dataclass(frozen=True)
class GuardedReading:
    name: str
    fronts: Tuple[str, ...]
    verdict: str
    rules: Tuple[GuardedRule, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "fronts": list(self.fronts), "verdict": self.verdict,
                "rules": [r.to_dict() for r in self.rules]}


@dataclass(frozen=True)
class ChordLift:
    """How far the front of all blocks lies above the reference front, inside the range both cover.

    ``error_ratio_max`` is the largest ``e_all(t) / e_reference(t)`` over the common time range and
    ``time_ratio_max`` the largest ``t_all(e) / t_reference(e)`` over the common error range; a
    value above 1 means the added blocks weakened the interpolated baseline there. Both fronts are
    piecewise linear in log-log coordinates, so the maximum is attained at a knot of one of them
    or at an end of the common range: the values are exact maxima, not a sampled estimate.
    ``None`` when the two fronts share no range.
    """

    reference: str
    error_ratio_max: Optional[float]
    error_ratio_at_time_s: Optional[float]
    time_ratio_max: Optional[float]
    time_ratio_at_rel_l2: Optional[float]
    error_ratio_at_gino_latency: Optional[float]
    time_ratio_at_gino_bound: Optional[float]
    lifted: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RefinementSensitivity:
    """DIAGNOSTIC report beside one decision record: does the verdict depend on the refined blocks?

    Never a decision: ``registered_verdict`` is the verdict of ``decide_preregistered`` and stays
    the only registered one; the report changes no rule (ADR-003 E1d, option A).
    ``chord_lifts`` holds one lift per registered block (front of all blocks over that block's
    front); ``chord_lift`` is the one over the reference block ``k = 1``.
    ``interpolation_robust`` is true when every guarded and every context reading gives the
    registered verdict: the verdict then does not depend on how the baseline is read between
    measured points.
    """

    test_set: str
    n: int
    decision_record_sha256: str
    registered_verdict: str
    fronts: Tuple[FrontReading, ...]
    guarded: Tuple[GuardedReading, ...]
    context: Tuple[GuardedReading, ...]
    chord_lifts: Tuple[ChordLift, ...]
    guards_agree: bool
    interpolation_robust: bool

    @property
    def chord_lift(self) -> ChordLift:
        return self.chord_lifts[0]

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": _SENSITIVITY_SCHEMA, "protocol": PROTOCOL_ID, "grade": "diagnostic",
                "adr": "ADR-003 E1d", "test_set": self.test_set, "n": self.n,
                "decision_record_sha256": self.decision_record_sha256,
                "registered_verdict": self.registered_verdict,
                "fronts": [f.to_dict() for f in self.fronts],
                "guarded": [g.to_dict() for g in self.guarded],
                "context": [g.to_dict() for g in self.context],
                "chord_lifts": [c.to_dict() for c in self.chord_lifts],
                "guards_agree": self.guards_agree, "interpolation_robust": self.interpolation_robust}


def _guarded_rule(index: int, readings: Sequence[FrontReading], reference: str,
                  registered: FrontReading) -> GuardedRule:
    rule = readings[0].rules[index].rule
    values = tuple((f.name, f.rules[index].baseline_value if f.rules[index].evaluable else None) for f in readings)
    if not registered.rules[index].evaluable:
        # The front of all blocks refuses (no extrapolation, or the baseline floor): so does the guard.
        # A block that is evaluable there is dominated at that operating point and proves nothing.
        return GuardedRule(rule, False, False, None, None, False, values)
    defined = [(v, name) for name, v in values if v is not None]
    # min() keeps the first of equal values: the reference front names the basis when it ties.
    value, basis = min(defined, key=lambda pair: pair[0])
    claims = [f.rules[index].claim for f in (*readings, registered) if f.rules[index].evaluable]
    return GuardedRule(rule, True, all(claims), value, basis, dict(values)[reference] is None, values)


def _guarded_reading(name: str, readings: Sequence[FrontReading], reference: str,
                     registered: FrontReading) -> GuardedReading:
    rules = tuple(_guarded_rule(i, readings, reference, registered) for i in range(2))
    verdict = "advantage" if any(r.claim for r in rules) else "H0"
    return GuardedReading(name, tuple(f.name for f in readings), verdict, rules)


def _context_reading(
    name: str, values: Sequence[Tuple[Tuple[str, Optional[float]], ...]], registered: FrontReading,
) -> GuardedReading:
    """Both rules on the smallest of ``values[rule]``, only where the registered rule is evaluable."""
    rules = []
    for index, per_front in enumerate(values):
        base = registered.rules[index]
        defined = [(v, front) for front, v in per_front if v is not None]
        if not base.evaluable or not defined:
            rules.append(GuardedRule(base.rule, False, False, None, None, False, tuple(per_front)))
            continue
        value, basis = min(defined, key=lambda pair: pair[0])
        gino = base.gino_upper_rel_l2 if index == 0 else base.gino_latency_s
        rules.append(GuardedRule(base.rule, True, gino < value, value, basis, False, tuple(per_front)))
    verdict = "advantage" if any(r.claim for r in rules) else "H0"
    return GuardedReading(name, tuple(front for front, _ in values[0]), verdict, tuple(rules))


def _block_envelope_values(times: Any, errors: Any, upper: float, latency: float) -> Tuple[
        Optional[float], Optional[float]]:
    """One block's baseline value per rule: log-log interpolation inside the block, held beyond it.

    The chord inside one block joins two runs of the same solver on the same lattice; where an
    integer step count lies between them it is a candidate for a run, not a measured one (the
    registered grid 1, 2, 4, ... has none between 1 and 2, and the pilot errors are not log-linear
    in the step count). A chord between points of two blocks has no such candidate. Beyond the
    block's slowest front point its floor stays reached (the run just ends earlier), above its
    coarsest error its fastest point already suffices. Only ``attained_points`` assumes nothing.
    """
    _, ft, fe = _frontier_arrays(times, errors)
    e_base = None if latency < ft[0] else error_at_time(ft, fe, min(latency, float(ft[-1])))
    if upper < fe[-1]:
        t_base = None
    elif upper >= fe[0]:
        t_base = float(ft[0])
    else:
        t_base = time_at_error(ft, fe, upper)
    return e_base, t_base


def _attained_values(times: Sequence[float], errors: Sequence[float], upper: float, latency: float) -> Tuple[
        Optional[float], Optional[float]]:
    """The baseline value per rule from measured points alone (attainment surface, no interpolation)."""
    in_time = [e for t, e in zip(times, errors) if t <= latency]
    in_error = [t for t, e in zip(times, errors) if e <= upper]
    return (min(in_time) if in_time else None), (min(in_error) if in_error else None)


def _max_ratio(
    read_all: Callable[[float], Optional[float]], read_reference: Callable[[float], Optional[float]],
    knots: Sequence[float], low: float, high: float,
) -> Tuple[Optional[float], Optional[float]]:
    """Largest ``read_all(x) / read_reference(x)`` over the knots inside ``[low, high]`` and its ends."""
    if low > high:
        return None, None
    best: Tuple[Optional[float], Optional[float]] = (None, None)
    for x in sorted({low, high, *(k for k in knots if low <= k <= high)}):
        a, b = read_all(x), read_reference(x)
        assert a is not None and b is not None  # x lies inside both fronts by construction
        ratio = _ratio(a, b)
        if best[0] is None or ratio > best[0]:
            best = (ratio, x)
    return best


def _ratio(a: Optional[float], b: Optional[float]) -> Optional[float]:
    """``a / b``, capped at the largest float: the record stays strict JSON for extreme curves."""
    return None if a is None or b is None else min(a / b, sys.float_info.max)


def chord_lift(
    reference_times: Any, reference_errors: Any, all_times: Any, all_errors: Any,
    *, reference: str = "k=1", gino_latency_s: Any = None, gino_upper_rel_l2: Any = None,
) -> ChordLift:
    """The lift of the front of ``all_*`` over the front of ``reference_*`` (see ``ChordLift``)."""
    _, rt, re_ = _frontier_arrays(reference_times, reference_errors)
    _, at, ae = _frontier_arrays(all_times, all_errors)
    e_max, e_at = _max_ratio(
        lambda t: error_at_time(at, ae, t), lambda t: error_at_time(rt, re_, t),
        [float(x) for x in (*rt, *at)], max(float(rt[0]), float(at[0])), min(float(rt[-1]), float(at[-1])))
    t_max, t_at = _max_ratio(
        lambda e: time_at_error(at, ae, e), lambda e: time_at_error(rt, re_, e),
        [float(x) for x in (*re_, *ae)], max(float(re_[-1]), float(ae[-1])), min(float(re_[0]), float(ae[0])))
    at_latency = at_bound = None
    if gino_latency_s is not None:
        latency = _positive_float(gino_latency_s, name="gino_latency_s")
        at_latency = _ratio(error_at_time(at, ae, latency), error_at_time(rt, re_, latency))
    if gino_upper_rel_l2 is not None:
        upper = _non_negative_float(gino_upper_rel_l2, name="gino_upper_rel_l2")
        if upper > 0.0:  # a zero bound lies below every floor: no time on either front
            at_bound = _ratio(time_at_error(at, ae, upper), time_at_error(rt, re_, upper))
    lifted = any(r is not None and r > 1.0 + _LIFT_ROUNDING_FLOOR for r in (e_max, t_max))
    return ChordLift(reference, e_max, e_at, t_max, t_at, at_latency, at_bound, lifted)


def refinement_sensitivity(**raw: Any) -> RefinementSensitivity:
    """DIAGNOSTIC: the registered decision read block by block (ADR-003 E1d, option A; no rule changed).

    ``raw`` are the keyword arguments of ``decide_preregistered``, which runs first: every check of
    the decision applies, and the points read here are its checked copy. Why the report exists
    (review of PR #116, F3): between two measured points the baseline is the straight log-log line,
    so a refined point that no measured point dominates, but that lies above the chord of the
    ``k = 1`` points, joins the front and raises it. More baseline points can then turn ``H0`` into
    ``advantage`` inside the range the ``k = 1`` block already decided.

    The report holds (1) both rules on the front of every registered block alone and on the front
    of all blocks (the latter is the registered decision; an internal tripwire checks it is
    identical); (2) two guarded readings, each rule on the smallest defined baseline value and
    only where the registered rule is evaluable: ``"reference_or_all"`` over the ``k = 1`` front
    and the front of all blocks (option B of E1d as worded in the ADR) and ``"every_front"`` over
    all of them (the same guard without singling out ``k = 1``: a ``k = 1`` point above a chord of
    the ``k = 2`` block is the mirror case). A guarded reading claims only where the registered
    rule claims, so it can remove an ``advantage`` and never add one; (3) two context readings of
    "between two measured points", again only where the registered rule is evaluable:
    ``"block_envelope"`` interpolates inside each block only (a chord between two lattices has no
    step count that could realize it; an in-block chord is an assumption too, see
    ``_block_envelope_values``) and ``"attained_points"`` uses measured points alone (the
    attainment surface). Per rule the values are ordered ``every_front <= block_envelope <=
    attained_points`` and ``every_front <= registered <= attained_points``, up to the rounding of
    ``exp(interp(log))`` (an ulp or two between knots; an interpolated value never leaves the
    interval of its two neighbours, and measured points and held floors are exact);
    ``block_envelope`` can lie on either side of the registered value (above: the registered
    front holds a chord between two blocks; below: the chord lift of F3 or its mirror); (4) the
    exact chord lift of
    the front of all blocks over each block's front. ``guards_agree`` is false as soon as a
    guarded reading differs from the registered verdict, ``interpolation_robust`` as soon as any
    guarded or context reading does; such a decision must be reported with all readings (option
    A). The verdict of one block alone is context, not a criterion: a block that is weaker
    everywhere grants ``advantage`` on its own while the front of all blocks ignores it.
    """
    decision = decide_preregistered(**raw)

    def tripwire(union: FrontReading) -> None:
        if (union.verdict, tuple(r.to_dict() for r in union.rules)) != (
                decision.verdict, tuple(r.to_dict() for r in decision.rules)):
            raise DecisionProvenanceError(
                "the front of all registered blocks does not reproduce the decision record (internal inconsistency)")

    union, fronts, guarded, context, lifts = _sensitivity_readings(
        decision.provenance["baseline_points"], decision.n, decision.rules[0].gino_upper_rel_l2,
        decision.gino_latency_s, check=tripwire)
    agree = all(g.verdict == decision.verdict for g in guarded)
    robust = agree and all(c.verdict == decision.verdict for c in context)
    return RefinementSensitivity(
        test_set=decision.test_set, n=decision.n, decision_record_sha256=decision.record_sha256,
        registered_verdict=decision.verdict, fronts=fronts, guarded=guarded, context=context,
        chord_lifts=lifts, guards_agree=agree, interpolation_robust=robust)


def _sensitivity_readings(
    points: Sequence[Mapping[str, Any]], n: int, upper: float, latency: float,
    *, check: Optional[Callable[[FrontReading], None]] = None,
) -> Tuple[FrontReading, Tuple[FrontReading, ...], Tuple[GuardedReading, ...], Tuple[GuardedReading, ...],
           Tuple[ChordLift, ...]]:
    """The readings of ``refinement_sensitivity`` for one GINO outcome ``(upper, latency)``.

    ``points`` are the checked baseline points of a decision record (``n_solve``,
    ``median_wall_time_s``, ``mean_rel_l2``), ``n`` its lattice, ``upper`` the upper IQM bound and
    ``latency`` the median latency. Returns the front of all blocks (whose verdict is the registered
    one), every front, the guarded and the context readings and the chord lifts. Split out
    (2026-12-04) so that the pilot oracle reads its points over a grid of hypothetical outcomes with
    this code instead of a copy; it checks nothing a decision checks and decides nothing.
    ``check`` is called with the front of all blocks before any guarded or context reading or lift
    is computed: ``refinement_sensitivity`` passes its tripwire, so an inconsistent state stops
    where it stopped before the split.
    """

    def reading(name: str, ks: Tuple[int, ...]) -> Tuple[FrontReading, List[float], List[float]]:
        block = [p for p in points if p["n_solve"] in {k * n for k in ks}]
        times = [p["median_wall_time_s"] for p in block]
        errors = [p["mean_rel_l2"] for p in block]
        runtime, accuracy, verdict = _rules(upper, latency, times, errors)
        return FrontReading(name, ks, verdict, (runtime, accuracy)), times, errors

    per_block = [reading(f"k={k}", (k,)) for k in _REGISTERED_REFINEMENTS]
    union, all_times, all_errors = reading("all", tuple(_REGISTERED_REFINEMENTS))
    if check is not None:
        check(union)
    fronts = tuple(f for f, _, _ in per_block) + (union,)
    reference = per_block[0][0]
    guarded = (_guarded_reading("reference_or_all", (reference, union), reference.name, union),
               _guarded_reading("every_front", fronts, reference.name, union))
    envelope = [_block_envelope_values(t, e, upper, latency) for _, t, e in per_block]
    attained = _attained_values(all_times, all_errors, upper, latency)
    context = (
        _context_reading("block_envelope", [tuple((f.name, v[i]) for (f, _, _), v in zip(per_block, envelope))
                                            for i in range(2)], union),
        _context_reading("attained_points", [(("points", attained[i]),) for i in range(2)], union))
    lifts = tuple(chord_lift(t, e, all_times, all_errors, reference=f.name, gino_latency_s=latency,
                             gino_upper_rel_l2=upper) for f, t, e in per_block)
    return union, fronts, guarded, context, lifts


# ------------------------------------------------------------------
# Section 6: break-even
# ------------------------------------------------------------------


def break_even_queries(
    training_time_s: Any,
    data_generation_time_s: Any,
    gino_latency_s: Any,
    baseline_latency_s: Any,
) -> Optional[int]:
    """Smallest q with q * (baseline - gino) >= training + data; None if GINO is not faster."""
    training = _non_negative_float(training_time_s, name="training_time_s")
    data = _non_negative_float(data_generation_time_s, name="data_generation_time_s")
    gino = _positive_float(gino_latency_s, name="gino_latency_s")
    baseline = _positive_float(baseline_latency_s, name="baseline_latency_s")
    if baseline <= gino:
        return None
    quotient = (training + data) / (baseline - gino)
    if math.isfinite(quotient):
        return int(math.ceil(quotient))  # the v1 float evaluation, unchanged wherever it is finite
    # HNT-R86-04: finite inputs, yet the sum or the quotient overflowed and ceil(inf) raised a
    # raw OverflowError. Evaluate exactly on the given binary64 values instead (Python ints
    # are unbounded); the count is then astronomically large, never a practical budget.
    fixed = Fraction(training) + Fraction(data)
    saving = Fraction(baseline) - Fraction(gino)
    return -((-fixed) // saving)


def break_even_at_equal_accuracy(
    training_time_s: Any,
    data_generation_time_s: Any,
    gino_upper_rel_l2: Any,
    gino_latency_s: Any,
    baseline_times_s: Any,
    baseline_errors: Any,
) -> Optional[int]:
    """Break-even with the baseline latency bound to the equal-accuracy rule (section 6).

    ``break_even_queries`` takes any baseline latency; section 6 defines it as
    the ``time_at_error`` of the equal-accuracy rule (issue #82: the binding was
    prose only). Here it is recomputed from the baseline frontier at the GINO
    upper error bound, never passed in; ``None`` where that rule is not
    evaluable (bound below the baseline floor or above its coarsest error: no
    extrapolation) or where GINO is not faster.
    """
    # >= 0 like gino.high in the decision path: an all-zero error table gives 0,
    # which lies below the (positive) baseline floor -> not evaluable, None
    # (Codex on #93: a positive-only check raised ValueError there).
    upper = _non_negative_float(gino_upper_rel_l2, name="gino_upper_rel_l2")
    _, ft, fe = _frontier_arrays(baseline_times_s, baseline_errors)
    if upper < float(fe[-1]) or upper > float(fe[0]):
        return None
    t_base = time_at_error(ft, fe, upper)  # inside [floor, coarsest]: never None
    return break_even_queries(training_time_s, data_generation_time_s, gino_latency_s, t_base)


# ------------------------------------------------------------------
# Section 7: run manifest
# ------------------------------------------------------------------


class RunManifestError(ValueError):
    """A run manifest field is missing, empty, mistyped or not representable."""


_REQUIRED_MANIFEST_KEYS = (
    "git_sha", "preregistration", "datasets", "split_ids", "backend", "config_digest",
    "seeds", "hardware", "reference_spec_ids", "metric_spec_sha256", "result_digests",
)
# worktree_dirty: source_revision() returns it next to git_sha, so
# {**fields, **source_revision()} must build (issue #82 F-E3: it raised
# "unknown manifest keys"; section 7 says a dirty tree is recorded, not hidden).
_OPTIONAL_MANIFEST_KEYS = ("extra", "worktree_dirty")
_REQUIRED_HARDWARE_KEYS = ("machine", "threads", "dtype", "cuda")


def file_sha256(path: Any) -> str:
    """Full SHA-256 (hex) of a file's LF-normalised bytes, as the provenance gate hashes."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def preregistration_status(path: Optional[Path] = None) -> str:
    """``"DRAFT"`` or ``"APPROVED <YYYY-MM-DD>"`` from the one status line of the preregistration file.

    The file becomes binding only by that line (its section "Approval"). It is the third line, between
    two empty ones under the title: there it cannot stand in a code block or a comment, and the next
    line cannot continue it. After DRAFT a remark may follow, after the date nothing. Any other form, or
    a second status, raises ``DecisionProvenanceError``: unreadable is not approved.
    """
    source = _PREREGISTRATION_FILE if path is None else Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DecisionProvenanceError(f"the preregistration file cannot be read: {exc}") from exc
    # split, not splitlines: that also cuts at U+2028 and others, where a reader sees no new line.
    lines = text.split("\n")
    title, above, line, below = (lines + [""] * 4)[:4]
    rest = line.removeprefix(_STATUS_MARK)
    status = "DRAFT" if re.match(r"DRAFT(?![\w-])", rest) else rest
    if (not title.startswith("# ") or above or below or not line.startswith(_STATUS_MARK)
            or text.count(_STATUS_MARK.strip()) != 1 or not (status == "DRAFT" or is_approved(status))):
        raise DecisionProvenanceError(
            f"{source.name} needs exactly one status, alone on its third line under the title: '**Status:** DRAFT' or "
            f"'**Status:** APPROVED <YYYY-MM-DD>' with nothing after the date, got "
            f"{[row for row in lines if _STATUS_MARK.strip() in row]}")
    return status


def is_approved(status: Any) -> bool:
    """Whether ``status`` is exactly ``"APPROVED <YYYY-MM-DD>"`` with a date of the calendar."""
    match = _APPROVED.fullmatch(status) if type(status) is str else None
    try:
        return match is not None and bool(datetime.date.fromisoformat(match.group(1)))
    except ValueError:
        return False


def source_revision(root: Optional[Path] = None) -> Dict[str, Any]:
    """Git HEAD and whether the work tree is dirty; raises RunManifestError if git cannot answer."""
    root = _ROOT if root is None else Path(root)
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True, stdin=subprocess.DEVNULL).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                                text=True, check=True, stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RunManifestError(f"git did not answer in {root}: {exc}") from exc
    if not _HEX40.match(head):
        raise RunManifestError(f"git HEAD is not a 40-hex sha: {head!r}")
    return {"git_sha": head, "worktree_dirty": bool(status.strip())}


def _hex(value: Any, *, name: str, pattern: re.Pattern) -> str:
    if not isinstance(value, str) or not pattern.match(value):
        raise RunManifestError(f"{name} must be a lowercase hex digest of the expected length, got {value!r}")
    return value


def _non_empty_str(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RunManifestError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _str_mapping(value: Any, *, name: str, allow_empty: bool = False) -> Dict[str, str]:
    if not isinstance(value, Mapping):
        raise RunManifestError(f"{name} must be a mapping, got {type(value).__name__}")
    if not value and not allow_empty:
        raise RunManifestError(f"{name} must not be empty")
    out = {}
    for key, item in value.items():
        out[_non_empty_str(key, name=f"{name} key")] = _non_empty_str(item, name=f"{name}[{key!r}]")
    return out


def _int_list(value: Any, *, name: str, distinct: bool) -> list:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) == 0:
        raise RunManifestError(f"{name} must be a non-empty list of non-negative ints")
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral) or item < 0:
            raise RunManifestError(f"{name} must contain non-negative ints, got {item!r}")
        out.append(int(item))
    if distinct and len(set(out)) != len(out):
        raise RunManifestError(f"{name} must not repeat a value")
    return out


def _json_safe(value: Any, *, name: str) -> Any:
    """Plain JSON data only (no NaN/inf, no foreign objects), returned as a copy."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        result = float(value)
        if not math.isfinite(result):
            raise RunManifestError(f"{name} must be finite, got {value!r}")
        return result
    if isinstance(value, Mapping):
        return {_non_empty_str(k, name=f"{name} key"): _json_safe(v, name=f"{name}[{k!r}]")
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, name=f"{name}[{i}]") for i, v in enumerate(value)]
    raise RunManifestError(f"{name} holds a non-JSON value of type {type(value).__name__}")


def build_run_manifest(fields: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate the preregistration's run record (spec section 7) and digest it."""
    if not isinstance(fields, Mapping):
        raise RunManifestError("fields must be a mapping")
    unknown = sorted(set(fields) - set(_REQUIRED_MANIFEST_KEYS) - set(_OPTIONAL_MANIFEST_KEYS))
    if unknown:
        raise RunManifestError(f"unknown manifest keys: {unknown}")
    missing = [k for k in _REQUIRED_MANIFEST_KEYS if k not in fields]
    if missing:
        raise RunManifestError(f"missing manifest keys: {missing}")

    prereg = fields["preregistration"]
    if not isinstance(prereg, Mapping) or set(prereg) != {"version", "sha256"}:
        raise RunManifestError("preregistration must be a mapping with exactly 'version' and 'sha256'")
    split = fields["split_ids"]
    if not isinstance(split, Mapping) or set(split) != {"train", "val"}:
        raise RunManifestError("split_ids must be a mapping with exactly 'train' and 'val'")
    train = _int_list(split["train"], name="split_ids['train']", distinct=True)
    val = _int_list(split["val"], name="split_ids['val']", distinct=True)
    if set(train) & set(val):
        raise RunManifestError("split_ids['train'] and split_ids['val'] must be disjoint")
    hardware = fields["hardware"]
    if not isinstance(hardware, Mapping) or any(k not in hardware for k in _REQUIRED_HARDWARE_KEYS):
        raise RunManifestError(f"hardware must contain {list(_REQUIRED_HARDWARE_KEYS)}")
    # Codex #80 (1aefb18): the required values must carry substance, not only exist
    # (section 7); "" and null would leave the latency comparison without its machine.
    _non_empty_str(hardware["machine"], name="hardware['machine']")
    _non_empty_str(hardware["dtype"], name="hardware['dtype']")
    threads = hardware["threads"]
    if isinstance(threads, (bool, np.bool_)) or not isinstance(threads, numbers.Integral) or threads < 1:
        raise RunManifestError(f"hardware['threads'] must be an int >= 1, got {threads!r}")
    # cuda: False/True or a version string such as "12.4" (a preregistered decision then
    # requires False, section 5a); null or "" records nothing.
    cuda = hardware["cuda"]
    if not (isinstance(cuda, bool) or (isinstance(cuda, str) and cuda.strip())):
        raise RunManifestError(f"hardware['cuda'] must be a bool or a non-empty version string, got {cuda!r}")
    ids = fields["reference_spec_ids"]
    if isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence) or len(ids) == 0:
        raise RunManifestError("reference_spec_ids must be a non-empty list of strings")

    body: Dict[str, Any] = {
        "schema": _MANIFEST_SCHEMA,
        "protocol": PROTOCOL_ID,
        "git_sha": _hex(fields["git_sha"], name="git_sha", pattern=_HEX40),
        "preregistration": {
            "version": _non_empty_str(prereg["version"], name="preregistration['version']"),
            "sha256": _hex(prereg["sha256"], name="preregistration['sha256']", pattern=_HEX64),
        },
        "datasets": {k: _hex(v, name=f"datasets[{k!r}]", pattern=_HEX64)
                     for k, v in _str_mapping(fields["datasets"], name="datasets").items()},
        "split_ids": {"train": train, "val": val},
        "backend": _str_mapping(fields["backend"], name="backend"),
        "config_digest": _hex(fields["config_digest"], name="config_digest", pattern=_HEX64),
        "seeds": _int_list(fields["seeds"], name="seeds", distinct=True),
        "hardware": _json_safe(hardware, name="hardware"),
        "reference_spec_ids": [_non_empty_str(i, name="reference_spec_ids item") for i in ids],
        "metric_spec_sha256": _hex(fields["metric_spec_sha256"], name="metric_spec_sha256", pattern=_HEX64),
        # Codex #80 (426c97f): each value is a digest, not just a string (an empty mapping
        # stays valid before results exist).
        "result_digests": {k: _hex(v, name=f"result_digests[{k!r}]", pattern=_HEX64)
                           for k, v in _str_mapping(fields["result_digests"], name="result_digests",
                                                    allow_empty=True).items()},
    }
    if "worktree_dirty" in fields:
        dirty = fields["worktree_dirty"]
        if not isinstance(dirty, bool):
            raise RunManifestError(f"worktree_dirty must be a bool, got {dirty!r}")
        body["worktree_dirty"] = dirty
    if "extra" in fields:
        extra = fields["extra"]
        if not isinstance(extra, Mapping):
            raise RunManifestError("extra must be a mapping")
        body["extra"] = _json_safe(extra, name="extra")
    payload = json.dumps(body, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    body["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    return body


# ------------------------------------------------------------------
# Section 11: D4 decision support -- float-order stability of a radius graph
# (GPT-6 HEX-P2-02). A tool for the owner; it decides nothing and changes
# neither the adapter's tie band (1e-6 r) nor any preregistered threshold.
# ------------------------------------------------------------------


FLOAT32_UNIT_ROUNDOFF = 2.0 ** -24
FLOAT64_UNIT_ROUNDOFF = 2.0 ** -53


def _gamma(k: int, u: float) -> float:
    """Higham's gamma_k = k u / (1 - k u)."""
    if k * u >= 1.0:
        raise ValueError(f"gamma_{k} is undefined for unit roundoff {u!r}")
    return k * u / (1.0 - k * u)


def cdist_rounding_margin(
    radius: Any,
    *,
    max_point_norm: Any,
    unit_roundoff: Any = FLOAT32_UNIT_ROUNDOFF,
    input_abs_error: Any = 0.0,
) -> float:
    """Relative margin above which a computed distance decides ``d <= radius`` exactly, in ANY summation order.

    Model (ATen ``_euclidean_dist``, the matmul path of ``torch.cdist`` that
    neuraloperator's native neighbour search uses for more than 25 points):
    ``s = [-2x, |x|^2, 1] . [y, 1, |y|^2]``, then ``sqrt``. With IEEE
    arithmetic of unit roundoff ``u``, Higham (2002, eq. 3.5 and lemma 3.3)
    bounds the computed square for every summation order (blocked, FMA or
    not) by ``|s_hat - s| <= gamma_6 (|x| + |y|)^2 <= gamma_6 (2 R)^2 = eps``,
    ``R = max_point_norm``; the square root adds a relative ``u``.
    ``input_abs_error`` bounds ``|x_hat - x| + |y_hat - y|`` (rounding of the
    coordinates themselves); ``max_point_norm`` bounds the norm of the
    coordinates as computed. The comparison ``d_hat <= r`` runs against the
    radius rounded to the working precision (torch casts the Python scalar to
    the tensor dtype), ``|r_hat - r| <= u r``.

    A pair with ``d >= r (1 + m)`` stays a non-edge if
    ``(1 - u) sqrt((r (1 + m) - e_in)^2 - eps) > r (1 + u)``; a pair with
    ``d <= r (1 - m)`` stays an edge if
    ``(1 + u) sqrt((r (1 - m) + e_in)^2 + eps) <= r (1 - u)``. Both are
    monotone in ``d``; the returned ``m`` is the larger of the two boundary
    values, so every pair with ``|d - r| > m r`` is decided as in exact
    arithmetic. ``ValueError`` if no margin below 1 can guarantee it.
    """
    r = _positive_float(radius, name="radius")
    big_r = _positive_float(max_point_norm, name="max_point_norm")
    u = _non_negative_float(unit_roundoff, name="unit_roundoff")
    e_in = _non_negative_float(input_abs_error, name="input_abs_error")
    eps = _gamma(6, u) * (2.0 * big_r) ** 2
    above = (e_in + math.sqrt((r * (1.0 + u) / (1.0 - u)) ** 2 + eps)) / r - 1.0
    inner = (r * (1.0 - u) / (1.0 + u)) ** 2 - eps
    if inner <= 0.0:
        raise ValueError(f"rounding of size {eps!r} on r^2 = {r * r!r} can turn any edge into a non-edge")
    below = 1.0 - (math.sqrt(inner) - e_in) / r
    margin = max(above, below, 0.0)
    if not margin < 1.0:  # NaN fails closed as well
        raise ValueError(f"no margin below 1 guarantees an exact decision (got {margin!r})")
    return margin


@dataclass(frozen=True)
class RadiusStabilityVerdict:
    """Whether a radius candidate may enter the D4 grid under a pre-specified float error budget.

    ``status``: ``"stable"`` (margin above the budget and no measured flip
    contradicting it: no flip for any summation
    order within the budget), ``"frozen_order_required"`` (not stable, but
    measured flip-free on one frozen hardware/kernel order, which must then be
    pinned in the run manifest), ``"refused"`` otherwise. Margin and budget are
    relative to the radius.
    """

    status: str
    min_relative_margin: float
    budget_relative: float
    margin_over_budget: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def radius_graph_stability(
    min_relative_margin: Any,
    *,
    budget_relative: Any,
    frozen_order_flips: Optional[int] = None,
) -> RadiusStabilityVerdict:
    """D4 criterion of HEX-P2-02: a candidate is stable only if ``min |d - r| / r`` exceeds the float budget.

    ``budget_relative`` is the float error budget relative to ``r``, fixed
    BEFORE the candidates are compared (for instance ``cdist_rounding_margin``
    for an order-independent bound, or an owner-specified measured budget).
    Equality is not stable, and neither is a margin above the budget when
    ``frozen_order_flips > 0`` (the measurement contradicts the budget:
    ``"refused"``). ``frozen_order_flips`` is the flip count measured on
    the one frozen hardware/kernel order the owner pins (``None``: no frozen
    order). Every argument is validated; NaN or inf raises ``ValueError``.
    This is not a tie band: the adapter's ``1e-6 r`` stays as it is and is
    never widened after the fact.
    """
    margin = _non_negative_float(min_relative_margin, name="min_relative_margin")
    budget = _positive_float(budget_relative, name="budget_relative")
    if frozen_order_flips is not None:
        frozen_order_flips = _int_at_least(frozen_order_flips, name="frozen_order_flips", minimum=0)
    ratio = margin / budget
    if margin > budget and frozen_order_flips:
        # Equalita R3 F4: flips measured on the frozen order contradict the budget the margin
        # clears (the budget or the measurement is wrong); "stable" would be fail-open.
        return RadiusStabilityVerdict(
            "refused", margin, budget, ratio,
            f"min |d - r| / r = {margin:.6g} exceeds the float budget {budget:.6g}, but "
            f"{frozen_order_flips} measured flips on the frozen order contradict that budget")
    if margin > budget:
        return RadiusStabilityVerdict(
            "stable", margin, budget, ratio,
            f"min |d - r| / r = {margin:.6g} exceeds the float budget {budget:.6g}: no flip within the budget")
    if frozen_order_flips == 0:
        return RadiusStabilityVerdict(
            "frozen_order_required", margin, budget, ratio,
            f"min |d - r| / r = {margin:.6g} does not exceed the float budget {budget:.6g}; flip-free only on "
            "the measured frozen hardware/kernel order, which the run manifest must pin")
    detail = ("no frozen order given" if frozen_order_flips is None
              else f"{frozen_order_flips} flips on the frozen order")
    return RadiusStabilityVerdict(
        "refused", margin, budget, ratio,
        f"min |d - r| / r = {margin:.6g} does not exceed the float budget {budget:.6g} ({detail})")
