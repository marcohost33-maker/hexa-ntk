"""
abstain_gate_hex_v3.py
======================
Split-conformal ABSTAIN gate for learned-operator (surrogate) predictions.
Contract: spec/ABSTAIN_GATE_v1.md (PROPOSED instrument, not part of the preregistration).

A learned operator may answer a query only if a calibrated novelty score says the
query looks like the calibration population; otherwise the gate returns ABSTAIN and
the caller runs the numerical reference solver. The gate decides on scores, it does
not compute features: any scorer (the exact k-NN scorer below, or
``physicsnemo.experimental.uq.ood.KNNScorer`` in a separate environment) delivers
per-sample component scores.

Guarantee (spec section 3). Calibration happens per GROUP (all variants of one
building, one geometry, one case family): the group score is the maximum combined
score of its samples and the threshold is the k-th smallest of the n group scores,
k = ceil((n + 1)(1 - alpha)), computed exactly from the value of alpha. If the
calibration groups and a new group are exchangeable and the scorer and the component
scales were fixed independently, then for finite scores and novelty alone

    P(every sample of the new group is accepted) >= 1 - alpha,

and for continuous, tie-free group scores this probability is k / (n + 1) <=
1 - alpha + 1 / (n + 1). For conditionally IID continuous scores, across calibration draws the acceptance rate is
Beta(k, n + 1 - k) distributed (``conditional_miscoverage_probability``). If k > n
no finite threshold has the guarantee and calibration is refused
(``InsufficientCalibrationError``) instead of falling back to the maximum.

Claim boundary: the gate bounds false abstention on in-distribution groups. It says
nothing about detection power on shifted queries and nothing about the prediction
error of accepted queries; both are measured (``risk_coverage_curve``, ``aurc``,
``selective_report``), per stratum, never pooled into one verdict
(spec/STRESS_SHIFT_CONTRACT_v1.md). No trained model, no physics result. No
PhysicsNeMo import: PhysicsNeMo 2.3.0 requires torch >= 2.13.0 and this repository
pins torch 2.6.0; this module needs numpy only.
"""

from __future__ import annotations

__all__ = [
    "REASONS",
    "GATE_SCHEMA",
    "GateContractError",
    "InsufficientCalibrationError",
    "GroupLeakageError",
    "alpha_fraction",
    "conformal_rank",
    "min_calibration_groups",
    "conditional_miscoverage_probability",
    "calibration_groups_for_conditional_validity",
    "knn_novelty_scores",
    "component_scales_from_reference",
    "group_maxima",
    "check_disjoint_groups",
    "one_sample_per_group",
    "GateDecision",
    "AbstainGate",
    "calibrate_abstain_gate",
    "calibrate_mondrian",
    "decide_mondrian",
    "risk_coverage_curve",
    "aurc",
    "optimal_aurc",
    "selective_report",
]

from collections import Counter
import hashlib
import json
import math
import numbers
import re
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

#: Reason codes of a decision, in priority order (the first that applies wins).
REASONS: Tuple[str, ...] = ("non_finite", "hard_reject", "unknown_stratum", "novelty", "accept")

GATE_SCHEMA = "hexantk-abstain-gate/v1"

#: Normalisation offset of the k-NN scorer, the same as PhysicsNeMo 2.3.0 KNNScorer.
_KNN_NORM_EPS = 1e-8

#: Upper bound of float64 elements in one k-NN difference block (32 MiB).
_KNN_BLOCK_ELEMENTS = 1 << 22

_HEX64 = re.compile(r"[0-9a-f]{64}")


class GateContractError(ValueError):
    """A gate input violates spec/ABSTAIN_GATE_v1.md (fail-closed)."""


class InsufficientCalibrationError(GateContractError):
    """Too few calibration groups: k = ceil((n + 1)(1 - alpha)) exceeds n."""


class GroupLeakageError(GateContractError):
    """The same group label appears in two splits that must be disjoint."""


# --------------------------------------------------------------------------- alpha


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def alpha_fraction(alpha: Any) -> Fraction:
    """Return ``alpha`` as an exact fraction in (0, 1).

    A str is parsed exactly ("0.05" and "1/20" are 1/20). A float is read as its
    shortest round-trip decimal, ``repr`` (0.3 is 3/10, not the binary
    0.29999999999999998889...), so a float from a config or JSON gives the rank
    of the decimal written there, the same rank as Q-Forge and as the str, and
    the record states that decimal. Other real types are widened to float first
    (np.float32(0.3) is 0.30000001192092896); pass a str or a Fraction for any
    other value. bool, complex, NaN, inf and values outside (0, 1) are refused.
    """
    if isinstance(alpha, str):
        try:
            value = Fraction(alpha.strip())
        except (ValueError, ZeroDivisionError):
            raise GateContractError(f"alpha {alpha!r} is not a number") from None
    elif _is_bool(alpha) or not isinstance(alpha, numbers.Real):
        raise GateContractError(f"alpha must be a real number or a str, got {alpha!r}")
    elif isinstance(alpha, (Fraction, numbers.Integral)):
        value = Fraction(alpha)
    else:
        as_float = float(alpha)
        if not math.isfinite(as_float):
            raise GateContractError(f"alpha must be finite, got {alpha!r}")
        value = Fraction(repr(as_float))
    if not (0 < value < 1):
        raise GateContractError(f"alpha must lie in (0, 1), got {alpha!r}")
    return value


def _count(n: Any, name: str) -> int:
    if _is_bool(n) or not isinstance(n, numbers.Integral):
        raise GateContractError(f"{name} must be an int, got {n!r}")
    value = int(n)
    if value < 1:
        raise GateContractError(f"{name} must be >= 1, got {value}")
    return value


def conformal_rank(n: Any, alpha: Any) -> int:
    """k = ceil((n + 1)(1 - alpha)), exact; ``InsufficientCalibrationError`` if k > n."""
    n = _count(n, "n")
    a = alpha_fraction(alpha)
    k = math.ceil((n + 1) * (1 - a))
    if k > n:
        raise InsufficientCalibrationError(
            f"alpha={a} needs at least {min_calibration_groups(a)} calibration groups, got {n}; "
            "with fewer no finite threshold has the guarantee")
    return k


def min_calibration_groups(alpha: Any) -> int:
    """Smallest n with ceil((n + 1)(1 - alpha)) <= n, i.e. n >= (1 - alpha) / alpha."""
    a = alpha_fraction(alpha)
    return max(1, math.ceil((1 - a) / a))


def _log_factorials(n: int) -> np.ndarray:
    return np.array([math.lgamma(i + 1.0) for i in range(n + 1)])


def _binomial_tail_ge(n: int, p: float, k: int, log_fact: np.ndarray) -> float:
    """P(Binomial(n, p) >= k) for 0 < p < 1 and 1 <= k <= n, summed in log space."""
    j = np.arange(k, n + 1)
    logs = log_fact[n] - log_fact[j] - log_fact[n - j] + j * math.log(p) + (n - j) * math.log1p(-p)
    top = float(logs.max())
    return min(1.0, math.exp(top) * float(np.sum(np.exp(logs - top))))


def _real_scalar(value: Any, name: str) -> float:
    if _is_bool(value) or not isinstance(value, numbers.Real):
        raise GateContractError(f"{name} must be a real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise GateContractError(f"{name} must be finite, got {value!r}")
    return result


def _acceptance_quantile_point(alpha: Fraction, epsilon: Any) -> float:
    eps = _real_scalar(epsilon, "epsilon")
    x = float(1 - alpha) - eps
    if not (eps >= 0.0 and x > 0.0):
        raise GateContractError(f"epsilon must satisfy 0 <= epsilon < 1 - alpha, got {epsilon!r}")
    return x


def conditional_miscoverage_probability(n: Any, alpha: Any, epsilon: Any) -> float:
    """P(realised acceptance rate < 1 - alpha - epsilon) over the calibration draw.

    For IID continuous group scores given the fit, the acceptance rate of new in-distribution
    groups, conditional on the calibration set, is Beta(k, n + 1 - k) (Vovk 2012);
    its CDF at x is P(Binomial(n, x) >= k). A planning aid for the number of
    calibration groups, not a property of a measured run.
    """
    k = conformal_rank(n, alpha)
    x = _acceptance_quantile_point(alpha_fraction(alpha), epsilon)
    return _binomial_tail_ge(int(n), x, k, _log_factorials(int(n)))


def calibration_groups_for_conditional_validity(alpha: Any, epsilon: Any, delta: Any, *,
                                                n_max: int = 5000) -> int:
    """Smallest n such that EVERY n' in [n, n_max] has miscoverage probability <= delta.

    The probability is a sawtooth in n (k = ceil((n + 1)(1 - alpha)) stays put every
    ~1/alpha steps), so the smallest single n that meets delta can be a fragile hit:
    for alpha = 1/20, epsilon = 0.02, delta = 0.1, n = 32..38 meet it with k = n (the
    threshold is the maximum), n = 39 does not, and the bound holds for good only from
    n = 201 on. This returns the n from which on the bound holds up to the horizon
    ``n_max``; ``GateContractError`` if n_max fails.
    """
    a = alpha_fraction(alpha)
    x = _acceptance_quantile_point(a, epsilon)
    d = _real_scalar(delta, "delta")
    if not (0.0 < d < 1.0):
        raise GateContractError(f"delta must lie in (0, 1), got {delta!r}")
    n_max = _count(n_max, "n_max")
    n_min = min_calibration_groups(a)
    if n_max < n_min:
        raise GateContractError(f"n_max={n_max} is below the minimum {n_min} calibration groups")
    log_fact = _log_factorials(n_max)
    last_failure = None
    for n in range(n_min, n_max + 1):
        if _binomial_tail_ge(n, x, math.ceil((n + 1) * (1 - a)), log_fact) > d:
            last_failure = n
    if last_failure == n_max:
        raise GateContractError(f"n_max={n_max} does not reach delta={d} for alpha={a}, epsilon={epsilon!r}")
    return n_min if last_failure is None else last_failure + 1


# --------------------------------------------------------------------------- arrays


def _real_array(values: Any, name: str, *, ndim: Tuple[int, ...]) -> np.ndarray:
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:  # ragged nested sequences and the like
        raise GateContractError(f"{name} is not an array: {exc}") from None
    if array.dtype == np.bool_ or array.dtype.kind not in "iuf":
        raise GateContractError(f"{name} must be a real numeric array, got dtype {array.dtype}")
    if array.ndim not in ndim:
        raise GateContractError(f"{name} must have ndim in {ndim}, got shape {array.shape}")
    return array.astype(np.float64, copy=False)


def _score_matrix(scores: Any, name: str, m: Optional[int]) -> np.ndarray:
    array = _real_array(scores, name, ndim=(1, 2))
    if array.ndim == 1:
        array = array[:, None]
    if array.shape[1] < 1:
        raise GateContractError(f"{name} has no score columns")
    if m is not None and array.shape[1] != m:
        raise GateContractError(f"{name} has {array.shape[1]} components, the gate has {m}")
    return array


def _row_norms(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        return np.sqrt((x * x).sum(axis=1))


def _knn_mean(ref: np.ndarray, query: np.ndarray, k: int, exclude_self: bool) -> np.ndarray:
    """Mean of the k smallest exact Euclidean distances, blocked over queries and references."""
    n_ref, dim = ref.shape
    ref_chunk = max(1, min(n_ref, _KNN_BLOCK_ELEMENTS // dim))
    query_chunk = max(1, _KNN_BLOCK_ELEMENTS // (ref_chunk * dim))
    out = np.empty(query.shape[0])
    for q0 in range(0, query.shape[0], query_chunk):
        block = query[q0:q0 + query_chunk]
        nearest = np.empty((block.shape[0], 0))
        for r0 in range(0, n_ref, ref_chunk):
            rows = ref[r0:r0 + ref_chunk]
            with np.errstate(over="ignore", invalid="ignore"):
                dist = np.sqrt(((block[:, None, :] - rows[None, :, :]) ** 2).sum(axis=2))
            if exclude_self:
                lo, hi = max(q0, r0), min(q0 + block.shape[0], r0 + rows.shape[0])
                if lo < hi:
                    diag = np.arange(lo, hi)
                    dist[diag - q0, diag - r0] = np.inf
            candidates = np.concatenate((nearest, dist), axis=1)
            keep = min(k, candidates.shape[1])
            nearest = np.partition(candidates, keep - 1, axis=1)[:, :keep]
        out[q0:q0 + block.shape[0]] = nearest.mean(axis=1)
    return out


def knn_novelty_scores(reference: Any, query: Any = None, k: int = 10, *, normalize: bool = True,
                       leave_one_out: bool = False) -> np.ndarray:
    """Mean Euclidean distance of each query row to its k nearest reference rows.

    Same definition as PhysicsNeMo 2.3.0 ``KNNScorer`` (rows divided by their L2 norm
    plus 1e-8 when ``normalize``, so a zero vector stays zero and the magnitude of a
    row is lost; k capped at the number of reference rows), computed exactly from
    coordinate differences in float64 blocks of bounded memory. ``leave_one_out=True``
    scores each reference row against the others (query must be None, k capped at
    N - 1, as ``KNNScorer.reference_scores``): only the row itself is excluded,
    duplicates stay neighbours. Unlike ``KNNScorer.score``, which raises on a
    non-finite query, a query row with a non-finite entry or norm gets +inf, so one
    bad sample abstains alone instead of failing the batch.
    """
    if _is_bool(k) or not isinstance(k, numbers.Integral) or int(k) < 1:
        raise GateContractError(f"k must be a positive int, got {k!r}")
    if not isinstance(normalize, bool) or not isinstance(leave_one_out, bool):
        raise GateContractError("normalize and leave_one_out must be bool")
    ref = _real_array(reference, "reference", ndim=(2,))
    if ref.shape[0] < 1 or ref.shape[1] < 1:
        raise GateContractError(f"reference must have at least one row and column, got {ref.shape}")
    ref_norms = _row_norms(ref)
    if not (np.isfinite(ref).all() and np.isfinite(ref_norms).all()):
        raise GateContractError("reference features and their norms must be finite")
    if leave_one_out:
        if query is not None:
            raise GateContractError("leave_one_out scores the reference itself; query must be None")
        if ref.shape[0] < 2:
            raise GateContractError("leave_one_out needs at least two reference rows")
        q, q_norms, k_eff = ref, ref_norms, min(int(k), ref.shape[0] - 1)
    else:
        if query is None:
            raise GateContractError("query is required unless leave_one_out=True")
        q = _real_array(query, "query", ndim=(2,))
        if q.shape[1] != ref.shape[1]:
            raise GateContractError(f"query has {q.shape[1]} features, reference {ref.shape[1]}")
        q_norms, k_eff = _row_norms(q), min(int(k), ref.shape[0])
    valid = np.isfinite(q).all(axis=1) & np.isfinite(q_norms)
    q = q[valid]
    if normalize:
        ref = ref / (ref_norms[:, None] + _KNN_NORM_EPS)
        q = q / (q_norms[valid][:, None] + _KNN_NORM_EPS)
    out = np.full(valid.shape[0], np.inf)
    if q.shape[0]:
        out[valid] = _knn_mean(ref, q, k_eff, exclude_self=leave_one_out)
    return out


def component_scales_from_reference(reference_scores: Any) -> np.ndarray:
    """Per-component median of scores on the REFERENCE split (never calibration).

    Combining incommensurable components (a feature distance and a balance residual)
    needs a scale; it must come from groups outside calibration and test, otherwise
    the calibration scores are no longer exchangeable with the test score.
    """
    array = _score_matrix(reference_scores, "reference_scores", None)
    if array.shape[0] < 1 or not np.isfinite(array).all():
        raise GateContractError("reference_scores must be non-empty and finite")
    scales = np.median(array, axis=0)
    if not (scales > 0).all():
        raise GateContractError(f"every component scale must be > 0, got {scales.tolist()}")
    return scales


# --------------------------------------------------------------------------- groups


def _label_sequence(values: Any, name: str) -> List[Any]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (Sequence, np.ndarray)):
        raise GateContractError(f"{name} must be a sequence of labels")
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise GateContractError(f"{name} must be one-dimensional")
    return list(values)


def _group_labels(groups: Any, n: Optional[int], name: str) -> List[str]:
    """Canonical group labels: int (not bool) or non-empty str, compared as str.

    7 and "7" are the same group everywhere (fail-closed: a split that uses ints and
    another that uses strings cannot hide a leak).
    """
    labels = _label_sequence(groups, name)
    if n is not None and len(labels) != n:
        raise GateContractError(f"{name} has {len(labels)} labels for {n} samples")
    out: List[str] = []
    for label in labels:
        if _is_bool(label):
            raise GateContractError(f"{name}: bool is not a group label")
        if isinstance(label, numbers.Integral):
            out.append(str(int(label)))
        elif isinstance(label, str) and label:
            out.append(str(label))
        else:
            raise GateContractError(f"{name}: group labels must be int or non-empty str, got {label!r}")
    return out


def _labels_digest(labels: Iterable[str]) -> str:
    payload = json.dumps(sorted(set(labels)), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def group_maxima(scores: Any, groups: Any) -> Tuple[Tuple[str, ...], np.ndarray]:
    """Per-group maximum of 1-D scores, groups in order of first appearance; NaN refused."""
    values = _real_array(scores, "scores", ndim=(1,))
    if np.isnan(values).any():
        raise GateContractError("scores must not be NaN")
    labels = _group_labels(groups, values.shape[0], "groups")
    order: Dict[str, int] = {}
    index = np.array([order.setdefault(label, len(order)) for label in labels], dtype=np.intp)
    maxima = np.full(len(order), -np.inf)
    np.maximum.at(maxima, index, values)
    return tuple(order), maxima


def check_disjoint_groups(**splits: Any) -> None:
    """Raise ``GroupLeakageError`` if any label appears in two of the named splits."""
    seen: Dict[str, str] = {}
    for split, groups in splits.items():
        if groups is None:
            continue
        for label in dict.fromkeys(_group_labels(groups, None, split)):
            if label in seen:
                raise GroupLeakageError(f"group {label!r} is in both {seen[label]!r} and {split!r}")
            seen[label] = split


def one_sample_per_group(groups: Any, seed: Any) -> np.ndarray:
    """Indices of one uniformly drawn sample per group (sorted), reproducible from ``seed``.

    Calibrating on these instead of on group maxima gives the per-sample guarantee
    P(a randomly drawn sample of a new group is accepted) >= 1 - alpha (single
    subsampling, Dunn, Wasserman and Ramdas 2023); group maxima give the stronger
    simultaneous one for every sample of the group. Spec section 4.
    """
    if _is_bool(seed) or not isinstance(seed, numbers.Integral) or int(seed) < 0:
        raise GateContractError(f"seed must be a non-negative int, got {seed!r}")
    labels = _group_labels(groups, None, "groups")
    members: Dict[str, List[int]] = {}
    for i, label in enumerate(labels):
        members.setdefault(label, []).append(i)
    rng = np.random.default_rng(int(seed))
    return np.sort(np.array([rows[int(rng.integers(len(rows)))] for rows in members.values()], dtype=np.intp))


# --------------------------------------------------------------------------- gate


@dataclass(frozen=True, eq=False)
class GateDecision:
    """Per-sample outcome of ``AbstainGate.decide`` or ``decide_mondrian``.

    ``p_values``: conformal p-value (1 + #{group maxima >= s}) / (n + 1) of the
    combined score, rounded for reporting. Use decide (or at_alpha then decide)
    for exact rank decisions. A hard rejection can override a high p. NaN where the row
    abstains for a non-statistical reason (non-finite score, unknown stratum).
    """

    abstain: np.ndarray
    reasons: Tuple[str, ...]
    combined_scores: np.ndarray
    thresholds: np.ndarray
    p_values: np.ndarray

    @property
    def coverage(self) -> float:
        """Accepted fraction (NaN for an empty batch)."""
        return float(np.mean(~self.abstain)) if self.abstain.size else math.nan

    def reason_counts(self) -> Dict[str, int]:
        return {reason: self.reasons.count(reason) for reason in REASONS}


@dataclass(frozen=True)
class AbstainGate:
    """A calibrated gate; build it with ``calibrate_abstain_gate`` or ``from_dict``.

    ``calibration_maxima`` are the n sorted group scores; ``threshold`` is the
    rank-th of them. Group labels stay in memory for leakage checks and are written
    by ``to_dict`` only on request.
    """

    alpha: Fraction
    rank: int
    threshold: float
    calibration_maxima: Tuple[float, ...]
    component_names: Tuple[str, ...]
    component_scales: Tuple[float, ...]
    calibration_digest: str
    reference_digest: Optional[str]
    group_size_range: Tuple[int, int]
    calibration_groups: Optional[frozenset] = None
    reference_groups: Optional[frozenset] = None

    @property
    def n_groups(self) -> int:
        return len(self.calibration_maxima)

    def combined_scores(self, scores: Any) -> np.ndarray:
        """max_j(score_j / scale_j) per row; +inf for a row with any non-finite component."""
        matrix = _score_matrix(scores, "scores", len(self.component_names))
        return _combine(matrix, self.component_scales)

    def p_values(self, combined: Any) -> np.ndarray:
        """Conformal p-values of 1-D COMBINED scores (``combined_scores``); NaN for non-finite ones."""
        combined = _real_array(combined, "combined", ndim=(1,))
        maxima = np.asarray(self.calibration_maxima)
        at_least = maxima.size - np.searchsorted(maxima, combined, side="left")
        p = (1.0 + at_least) / (maxima.size + 1.0)
        return np.where(np.isfinite(combined), p, np.nan)

    def at_alpha(self, alpha: Any) -> "AbstainGate":
        """The same calibration at another alpha (threshold re-read from the stored maxima)."""
        rank = conformal_rank(self.n_groups, alpha)
        return replace(self, alpha=alpha_fraction(alpha), rank=rank, threshold=self.calibration_maxima[rank - 1])

    def decide(self, scores: Any, *, hard_reject: Any = None) -> GateDecision:
        """ABSTAIN if a component is not finite, the caller's hard check fails, or the
        combined score exceeds the threshold (a score equal to it is accepted).

        ``hard_reject`` (bool per row) is the caller's admissibility check, e.g. a
        physical parameter outside the solver contract. It is outside the conformal
        guarantee: its abstentions on in-distribution groups add to alpha and are
        reported under their own reason.
        """
        matrix = _score_matrix(scores, "scores", len(self.component_names))
        hard = _hard_reject(hard_reject, matrix.shape[0])
        combined = _combine(matrix, self.component_scales)
        finite = np.isfinite(combined)
        novel = combined > self.threshold
        reasons = tuple(_reason(f, h, True, v) for f, h, v in zip(finite, hard, novel))
        return GateDecision(abstain=~finite | hard | novel, reasons=reasons, combined_scores=combined,
                            thresholds=np.full(matrix.shape[0], self.threshold), p_values=self.p_values(combined))

    def check_test_groups(self, test_groups: Any) -> None:
        """``GroupLeakageError`` if a test group was used for calibration or for the reference fit."""
        if self.calibration_groups is None:
            raise GateContractError("a leakage check needs a gate that carries its calibration labels")
        check_disjoint_groups(reference=sorted(self.reference_groups or ()),
                              calibration=sorted(self.calibration_groups),
                              test=sorted(set(_group_labels(test_groups, None, "test_groups"))))

    def to_dict(self, *, include_group_labels: bool = False) -> Dict[str, Any]:
        """JSON-ready record (floats as exact hex); group labels only on request."""
        record: Dict[str, Any] = {
            "schema": GATE_SCHEMA,
            "alpha": f"{self.alpha.numerator}/{self.alpha.denominator}",
            "alpha_float": float(self.alpha),
            "n_groups": self.n_groups,
            "rank": self.rank,
            "threshold": float(self.threshold).hex(),
            "threshold_float": float(self.threshold),
            "calibration_maxima": [float(v).hex() for v in self.calibration_maxima],
            "component_names": list(self.component_names),
            "component_scales": [float(s).hex() for s in self.component_scales],
            "calibration_digest": self.calibration_digest,
            "reference_digest": self.reference_digest,
            "group_size_range": list(self.group_size_range),
        }
        if include_group_labels:
            if self.calibration_groups is None:
                raise GateContractError("this gate carries no calibration labels")
            record["calibration_groups"] = sorted(self.calibration_groups)
            if self.reference_groups is not None:
                record["reference_groups"] = sorted(self.reference_groups)
        return record

    @classmethod
    def from_split_record(cls, record: Mapping[str, Any], *, expected_calibration: Any,
                          expected_reference: Any) -> "AbstainGate":
        """Read a labelled record against an independently supplied split.

        Use the experiment manifest, never fields copied from the record.
        Pass None only when the design uses no reference fit. Repeated rows
        in the design may share a group. Compare unique group memberships.
        """
        gate = cls.from_dict(record)
        calibration = frozenset(_group_labels(expected_calibration, None, "expected_calibration"))
        reference = (None if expected_reference is None else
                     frozenset(_group_labels(expected_reference, None, "expected_reference")))
        if not calibration or calibration != gate.calibration_groups:
            raise GateContractError("calibration groups differ from the independent split")
        if reference != gate.reference_groups:
            raise GateContractError("reference groups differ from the independent split")
        return gate

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "AbstainGate":
        """Rebuild a gate record and re-check it (rank, threshold, digests, scales)."""
        if not isinstance(record, Mapping) or record.get("schema") != GATE_SCHEMA:
            raise GateContractError(f"not a {GATE_SCHEMA} record")
        try:
            num, den = (int(part) for part in str(record["alpha"]).split("/"))
            alpha = alpha_fraction(Fraction(num, den))
            maxima = tuple(float.fromhex(v) for v in _list(record["calibration_maxima"], "calibration_maxima"))
            names = tuple(_list(record["component_names"], "component_names"))
            scales = tuple(float.fromhex(s) for s in _list(record["component_scales"], "component_scales"))
            threshold = float.fromhex(record["threshold"])
            size_range = tuple(_count(v, "group_size_range") for v in _list(record["group_size_range"], "sizes"))
        except GateContractError:
            raise
        except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
            raise GateContractError(f"malformed gate record: {exc!r}") from None
        if not maxima or not all(math.isfinite(v) for v in maxima) or list(maxima) != sorted(maxima):
            raise GateContractError("calibration_maxima must be non-empty, finite and sorted")
        rank = conformal_rank(len(maxima), alpha)
        checks = {
            "n_groups": (record.get("n_groups"), len(maxima)),
            "rank": (record.get("rank"), rank),
            "threshold": (threshold, maxima[rank - 1]),
            "alpha_float": (record.get("alpha_float", float(alpha)), float(alpha)),
            "threshold_float": (record.get("threshold_float", threshold), threshold),
        }
        for key in ("rank", "n_groups"):
            _count(record.get(key), key)
        for key, (stored, expected) in checks.items():
            if _is_bool(stored) or stored != expected:
                raise GateContractError(f"record {key} {stored!r} != recomputed {expected!r}")
        _check_components(names, scales)
        if len(size_range) != 2 or size_range[0] > size_range[1]:
            raise GateContractError(f"group_size_range must be [min, max], got {list(size_range)!r}")
        digest = record.get("calibration_digest")
        if "reference_digest" not in record:
            raise GateContractError("missing reference_digest, use explicit null only without a reference fit")
        ref_digest = record["reference_digest"]
        if not isinstance(digest, str) or not _HEX64.fullmatch(digest) or not (
                ref_digest is None or isinstance(ref_digest, str) and _HEX64.fullmatch(ref_digest)):
            raise GateContractError("calibration_digest / reference_digest must be 64 lower-case hex digits")
        groups = _labels_from_record(record, "calibration_groups", digest, len(maxima))
        reference = _labels_from_record(record, "reference_groups", ref_digest, None)
        if (reference is not None and groups is None) or (
                groups is not None and ref_digest is not None and reference is None):
            raise GateContractError("partial group labels cannot support leakage checks")
        if reference is not None:
            if not reference:
                raise GateContractError("empty reference set")
            check_disjoint_groups(reference=sorted(reference), calibration=sorted(groups))
        return cls(alpha=alpha, rank=rank, threshold=threshold, calibration_maxima=maxima, component_names=names,
                   component_scales=scales, calibration_digest=digest, reference_digest=ref_digest,
                   group_size_range=(size_range[0], size_range[1]), calibration_groups=groups,
                   reference_groups=reference)


def _list(value: Any, name: str) -> list:
    if not isinstance(value, list):
        raise GateContractError(f"{name} must be a list")
    return value


def _labels_from_record(record: Mapping[str, Any], key: str, digest: Optional[str],
                        n: Optional[int]) -> Optional[frozenset]:
    if key not in record:
        return None
    raw = _group_labels(_list(record[key], key), None, key)
    labels = set(raw)
    if len(labels) != len(raw):
        raise GateContractError(f"duplicate labels in {key}")
    if (n is not None and len(labels) != n) or digest is None or _labels_digest(labels) != digest:
        raise GateContractError(f"{key} do not match their digest / group count")
    return frozenset(labels)


def _combine(matrix: np.ndarray, scales: Sequence[float]) -> np.ndarray:
    finite = np.isfinite(matrix).all(axis=1)
    combined = np.full(matrix.shape[0], np.inf)
    if finite.any():
        with np.errstate(over="ignore"):
            combined[finite] = (matrix[finite] / np.asarray(scales)).max(axis=1)
    return combined


def _hard_reject(hard_reject: Any, n: int) -> np.ndarray:
    if hard_reject is None:
        return np.zeros(n, dtype=bool)
    hard = np.asarray(hard_reject)
    if hard.dtype != np.bool_ or hard.shape != (n,):
        raise GateContractError(f"hard_reject must be a bool array of shape ({n},)")
    return hard


def _reason(finite: bool, hard: bool, known: bool, novel: bool) -> str:
    if not finite:
        return "non_finite"
    if hard:
        return "hard_reject"
    if not known:
        return "unknown_stratum"
    return "novelty" if novel else "accept"


def _check_components(names: Tuple[str, ...], scales: Tuple[float, ...]) -> None:
    if not all(isinstance(n, str) and n for n in names):
        raise GateContractError("component names must be non-empty str")
    if not names or len(names) != len(scales) or len(set(names)) != len(names):
        raise GateContractError(f"component names {names!r} must be unique and match {len(scales)} scales")
    if not all(math.isfinite(s) and s > 0 for s in scales):
        raise GateContractError(f"component scales must be finite and > 0, got {scales!r}")


def calibrate_abstain_gate(calibration_scores: Any, calibration_groups: Any, alpha: Any, *,
                           component_names: Optional[Sequence[str]] = None,
                           component_scales: Any = None,
                           reference_groups: Any = None) -> AbstainGate:
    """Calibrate the threshold on group maxima of the combined score.

    ``calibration_scores``: (n_samples,) or (n_samples, m) component scores of the
    calibration samples, computed by a scorer fitted on OTHER groups (for the k-NN
    scorer: ``knn_novelty_scores(reference, calibration)``, never leave-one-out).
    ``component_scales``: required for m > 1 (``component_scales_from_reference``);
    for m = 1 the default scale is 1. ``reference_groups``: the groups the scorer and
    scales were fitted on; a label shared with calibration raises ``GroupLeakageError``.
    """
    matrix = _score_matrix(calibration_scores, "calibration_scores", None)
    m = matrix.shape[1]
    if matrix.shape[0] < 1:
        raise InsufficientCalibrationError("no calibration samples")
    if not np.isfinite(matrix).all():
        raise GateContractError("calibration scores must be finite (fail-closed, no silent drop)")
    names = tuple(component_names) if component_names is not None else (
        ("score",) if m == 1 else tuple(f"c{j}" for j in range(m)))
    if component_scales is None:
        if m != 1:
            raise GateContractError("m > 1 components need component_scales fitted on the reference split")
        scales: Tuple[float, ...] = (1.0,)
    else:
        scales = tuple(float(s) for s in _real_array(component_scales, "component_scales", ndim=(1,)))
    _check_components(names, scales)
    if len(names) != m:
        raise GateContractError(f"{len(names)} component names for {m} score columns")
    labels = _group_labels(calibration_groups, matrix.shape[0], "calibration_groups")
    reference = None
    if reference_groups is not None:
        reference = frozenset(_group_labels(reference_groups, None, "reference_groups"))
        if not reference:
            raise GateContractError("reference_groups must not be empty when given")
        check_disjoint_groups(reference=sorted(reference), calibration=labels)
    combined = _combine(matrix, scales)
    if not np.isfinite(combined).all():
        raise GateContractError("a combined calibration score overflows; check the component scales")
    group_ids, maxima = group_maxima(combined, labels)
    rank = conformal_rank(len(group_ids), alpha)
    ordered = tuple(float(v) for v in np.sort(maxima))
    sizes = np.array(list(Counter(labels).values()))
    return AbstainGate(alpha=alpha_fraction(alpha), rank=rank, threshold=ordered[rank - 1],
                       calibration_maxima=ordered, component_names=names, component_scales=scales,
                       calibration_digest=_labels_digest(labels),
                       reference_digest=None if reference is None else _labels_digest(reference),
                       group_size_range=(int(sizes.min()), int(sizes.max())),
                       calibration_groups=frozenset(group_ids), reference_groups=reference)


# --------------------------------------------------------------------------- Mondrian


def _strata(strata: Any, n: int) -> List[str]:
    values = _label_sequence(strata, "strata")
    if len(values) != n:
        raise GateContractError(f"strata has {len(values)} entries for {n} samples")
    out = []
    for value in values:
        if _is_bool(value) or not isinstance(value, (str, numbers.Integral)) or value == "":
            raise GateContractError(f"strata labels must be int or non-empty str, got {value!r}")
        out.append(str(value))
    return out


def calibrate_mondrian(calibration_scores: Any, calibration_groups: Any, calibration_strata: Any, alpha: Any,
                       **kwargs: Any) -> Dict[str, AbstainGate]:
    """One gate per stratum (e.g. geometry kind): P(accept | stratum) >= 1 - alpha for each.

    Every group must lie in one stratum and every stratum needs
    ``min_calibration_groups(alpha)`` groups of its own (Mondrian conformal, Vovk et
    al. 2005). Keyword arguments go to ``calibrate_abstain_gate`` unchanged, so all
    strata share one combined-score definition.
    """
    matrix = _score_matrix(calibration_scores, "calibration_scores", None)
    labels = _group_labels(calibration_groups, matrix.shape[0], "calibration_groups")
    strata = _strata(calibration_strata, matrix.shape[0])
    if not labels:
        raise InsufficientCalibrationError("no Mondrian samples")
    home: Dict[str, str] = {}
    for label, stratum in zip(labels, strata):
        if home.setdefault(label, stratum) != stratum:
            raise GateContractError(f"group {label!r} lies in strata {home[label]!r} and {stratum!r}")
    gates: Dict[str, AbstainGate] = {}
    for stratum in dict.fromkeys(strata):
        rows = np.array([i for i, s in enumerate(strata) if s == stratum])
        try:
            gates[stratum] = calibrate_abstain_gate(matrix[rows], [labels[i] for i in rows], alpha, **kwargs)
        except InsufficientCalibrationError as exc:
            raise InsufficientCalibrationError(f"stratum {stratum!r}: {exc}") from None
    return gates


def decide_mondrian(gates: Mapping[str, AbstainGate], scores: Any, strata: Any, *,
                    hard_reject: Any = None) -> GateDecision:
    """Decide each row with the gate of its stratum; a stratum without a gate abstains."""
    if not isinstance(gates, Mapping) or not gates or not all(isinstance(g, AbstainGate) for g in gates.values()):
        raise GateContractError("gates must be a non-empty mapping of stratum -> AbstainGate")
    first = next(iter(gates.values()))
    seen = set()
    for g in gates.values():
        if g.alpha != first.alpha or g.reference_digest != first.reference_digest:
            raise GateContractError("Mondrian gates require a common alpha and reference")
        if g.calibration_groups is not None:
            if not seen.isdisjoint(g.calibration_groups):
                raise GroupLeakageError("overlapping calibration groups across strata")
            seen.update(g.calibration_groups)
    if any((g.component_names, g.component_scales) != (first.component_names, first.component_scales)
           for g in gates.values()):
        raise GateContractError("all stratum gates must share component names and scales")
    matrix = _score_matrix(scores, "scores", len(first.component_names))
    n = matrix.shape[0]
    labels = _strata(strata, n)
    hard = _hard_reject(hard_reject, n)
    combined = _combine(matrix, first.component_scales)
    thresholds = np.full(n, np.nan)
    p_values = np.full(n, np.nan)
    for stratum in set(labels) & set(gates):
        rows = np.array([i for i, s in enumerate(labels) if s == stratum])
        thresholds[rows] = gates[stratum].threshold
        p_values[rows] = gates[stratum].p_values(combined[rows])
    known = ~np.isnan(thresholds)
    finite = np.isfinite(combined)
    novel = np.zeros(n, dtype=bool)
    novel[known] = combined[known] > thresholds[known]
    reasons = tuple(_reason(f, h, kn, v) for f, h, kn, v in zip(finite, hard, known, novel))
    p_values[~finite] = np.nan
    return GateDecision(abstain=~finite | hard | ~known | novel, reasons=reasons, combined_scores=combined,
                        thresholds=thresholds, p_values=p_values)


# --------------------------------------------------------------------------- metrics


def _losses(losses: Any, n: int, name: str = "losses") -> np.ndarray:
    array = _real_array(losses, name, ndim=(1,))
    if array.shape[0] != n:
        raise GateContractError(f"{name} has {array.shape[0]} entries for {n} samples")
    return array


def _ranked(novelty: Any, losses: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    score = _real_array(novelty, "novelty", ndim=(1,))
    loss = _losses(losses, score.shape[0])
    if score.shape[0] < 1:
        raise GateContractError("risk-coverage needs at least one sample")
    if np.isnan(score).any():
        raise GateContractError("novelty must not be NaN")
    if not (np.isfinite(loss).all() and (loss >= 0).all()):
        raise GateContractError("losses must be finite and >= 0")
    order = np.argsort(score, kind="stable")
    sorted_score, sorted_loss = score[order], loss[order]
    ends = np.flatnonzero(np.r_[sorted_score[1:] != sorted_score[:-1], True])
    return sorted_score, sorted_loss, np.r_[0, ends[:-1] + 1], ends


def _safe_mean(values: np.ndarray) -> float:
    # Losses are finite, nonnegative. Preserve the standard path at ordinary scales.
    peak = float(values.max())
    if peak <= np.finfo(float).max / (2 * values.size):
        return float(values.mean())
    return peak * min(1.0, math.fsum(values / peak) / values.size)


def risk_coverage_curve(novelty: Any, losses: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Achievable operating points: (threshold, coverage, selective risk), ascending.

    Accepting all samples with novelty <= t gives coverage c(t) and selective risk
    r(t) = mean loss of the accepted samples. Samples with equal novelty enter
    together, so the points do not depend on the input order. Losses: finite, >= 0,
    lower is better. Novelty: no NaN (+inf allowed, accepted last).
    """
    sorted_score, sorted_loss, _, ends = _ranked(novelty, losses)
    accepted = ends + 1
    if sorted_loss.max() > np.finfo(float).max / (2 * sorted_loss.size):
        # Incremental prefix mean avoids both overflowing a sum and scaling
        # early small losses by a much larger, later observation.
        means = np.empty_like(sorted_loss)
        mean = 0.0
        for i, value in enumerate(sorted_loss):
            mean += (float(value) - mean) / (i + 1)
            means[i] = mean
        return sorted_score[ends], accepted / sorted_score.shape[0], means[ends]
    return sorted_score[ends], accepted / sorted_score.shape[0], np.cumsum(sorted_loss)[ends] / accepted


def aurc(novelty: Any, losses: Any) -> float:
    """Area under the risk-coverage curve, (1/n) sum_k E[r_k].

    r_k is the selective risk of the k least novel samples (Geifman et al. 2019).
    Within a block of equal novelty the order is not defined; E[r_k] is the mean over
    all orders of the block (its cumulative loss interpolated linearly), so the value
    does not depend on the input order, equals the usual AURC without ties, and is
    never below ``optimal_aurc``.
    """
    _, sorted_loss, starts, ends = _ranked(novelty, losses)
    n = sorted_loss.shape[0]
    peak = float(sorted_loss.max())
    if peak > np.finfo(float).max / (2 * n):
        # Positive rescaling preserves the tie order and scales all risks linearly.
        return peak * min(1.0, aurc(novelty, _real_array(losses, "losses", ndim=(1,)) / peak))
    sizes = ends - starts + 1
    block_sum = np.add.reduceat(sorted_loss, starts)
    before = np.r_[0.0, np.cumsum(block_sum)[:-1]]
    block = np.repeat(np.arange(starts.shape[0]), sizes)
    position = np.arange(1, n + 1)
    cumulative = before[block] + (position - starts[block]) * (block_sum / sizes)[block]
    return math.fsum(cumulative / position) / n


def optimal_aurc(losses: Any) -> float:
    """AURC of the oracle order (ascending loss); E-AURC = aurc - optimal_aurc >= 0."""
    loss = _real_array(losses, "losses", ndim=(1,))
    return aurc(loss, loss)


def selective_report(decision: GateDecision, losses: Any, strata: Any = None, *, test_groups: Any = None,
                     gate: Union[AbstainGate, Mapping[str, AbstainGate], None] = None) -> Dict[str, Any]:
    """Coverage and selective risk per stratum (e.g. geometry kind or shift axis).

    Never a pooled verdict: each stratum reports n, accepted count, coverage, the
    selective risk (mean loss of the accepted samples, None if none accepted), the
    full risk, AURC and E-AURC on the combined score (None unless every loss of the
    stratum is finite) and abstentions by reason, so a model cannot look good by
    abstaining often. Losses of abstained samples may be NaN; accepted ones must be
    finite and >= 0. With ``test_groups`` and ``gate`` (one gate or a Mondrian
    mapping) the test groups must be disjoint from calibration and reference groups.
    """
    if not isinstance(decision, GateDecision):
        raise GateContractError("decision must be a GateDecision")
    n = decision.abstain.shape[0]
    loss = _losses(losses, n)
    accepted = ~decision.abstain
    if not (np.isfinite(loss[accepted]).all() and (loss[accepted] >= 0).all()):
        raise GateContractError("losses of accepted samples must be finite and >= 0")
    if test_groups is not None:
        gates = [gate] if isinstance(gate, AbstainGate) else list(gate.values()) if isinstance(gate, Mapping) else []
        if not gates:
            raise GateContractError("a leakage check needs the gate (or the Mondrian gates)")
        group_ids = _group_labels(test_groups, n, "test_groups")
        for one in gates:
            one.check_test_groups(test_groups)
    labels = ["all"] * n if strata is None else _strata(strata, n)
    report: Dict[str, Any] = {}
    for stratum in dict.fromkeys(labels):
        idx = np.array([i for i, s in enumerate(labels) if s == stratum])
        acc = idx[accepted[idx]]
        full = loss[idx]
        complete = bool(np.isfinite(full).all() and (full >= 0).all())
        ranked_scores = np.nan_to_num(decision.combined_scores[idx], nan=np.inf, posinf=np.inf, neginf=-np.inf)
        area = aurc(ranked_scores, full) if complete else None
        best = optimal_aurc(full) if complete else None
        report[stratum] = {
            "n": int(idx.size),
            "accepted": int(acc.size),
            "coverage": acc.size / idx.size,
            "selective_risk": _safe_mean(loss[acc]) if acc.size else None,
            "full_risk": _safe_mean(full) if complete else None,
            "aurc": area,
            "e_aurc": None if area is None else area - best,
            "abstain_reasons": {r: sum(decision.reasons[i] == r for i in idx) for r in REASONS if r != "accept"},
        }
        if test_groups is not None:
            ids = {group_ids[i] for i in idx}
            rejected = {group_ids[i] for i in idx if not accepted[i]}
            count = len(ids) - len(rejected)
            report[stratum].update(groups=len(ids), groups_all_accepted=count, group_coverage=count / len(ids))
    return report
