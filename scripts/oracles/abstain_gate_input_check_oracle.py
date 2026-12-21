#!/usr/bin/env python3
"""Input check for the split-conformal ABSTAIN gate (spec/ABSTAIN_GATE_v1.md section 9).

Measures the claims behind the ConformalPhysicsAbstainGate proposed in the input
"Technische Gesamtpruefung" of 2026-12-21 (section 3.5) against
src/toolkit/abstain_gate_hex_v3.py. Synthetic data only; no model, no physics
result.

A  PhysicsNeMo 2.3.0 KNNScorer, executed from the file
   physicsnemo/experimental/uq/ood/distance.py of the wheel (path argument): score
   parity with knn_novelty_scores, and what one non-finite query row does to a batch.
   Needs torch and jaxtyping; skipped without --physicsnemo-distance.
B  The input's threshold rule q = min(1, ceil((n+1)(1-alpha))/n) with
   torch.quantile(..., interpolation="higher") against the exact rank, over a grid.
C  Group-level (building) against sample-level calibration, Monte Carlo.
D  Union with a box test on reference parameters, Monte Carlo and exact.
E  normalize=True against a pure magnitude shift.
F  The variant in "Systemaudit Hausatelier und HEXA-GENPIX" (2026-12-21 20:29): k-NN threshold
   quantile(reference_scores(), 0.99) * 1.5 on the fitted reference itself (leave one out, siblings of a
   building stay neighbours), decision = max over a call's rows; Monte Carlo against the gate.

Usage: python -I scripts/oracles/abstain_gate_input_check_oracle.py [--physicsnemo-distance PATH] [--out JSON]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "toolkit"))

from abstain_gate_hex_v3 import (  # noqa: E402
    InsufficientCalibrationError,
    calibrate_abstain_gate,
    conformal_rank,
    knn_novelty_scores,
    one_sample_per_group,
)

ALPHA = Fraction(1, 10)

try:
    import torch
except ImportError:  # the B grid then uses numpy's identical "higher" rule
    torch = None


def input_threshold_index(n: int, alpha: Fraction) -> int:
    """0-based sorted index that torch.quantile(q, "higher") reads for the input's q."""
    q = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return math.ceil(q * (n - 1))


def part_a(distance_path: Optional[str]) -> Dict[str, Any]:
    if distance_path is None:
        return {"status": "not run (no --physicsnemo-distance)"}
    if torch is None:
        return {"status": "not run (torch missing)"}
    path = Path(distance_path)
    spec = importlib.util.spec_from_file_location("physicsnemo_ood_distance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(2026_12_21)
    ref = rng.normal(size=(300, 8))
    ref[7] = ref[3]
    query = rng.normal(size=(120, 8)) * 1.5
    parity = []
    for normalize in (True, False):
        for k in (1, 10, 299, 400):
            scorer = module.KNNScorer(k=k, normalize=normalize, query_chunk_size=37, reference_chunk_size=53)
            scorer.fit(torch.tensor(ref, dtype=torch.float64))
            theirs = scorer.score(torch.tensor(query, dtype=torch.float64)).numpy()
            theirs_loo = scorer.reference_scores().numpy()
            ours = knn_novelty_scores(ref, query, k, normalize=normalize)
            ours_loo = knn_novelty_scores(ref, k=k, normalize=normalize, leave_one_out=True)
            parity.append({"normalize": normalize, "k": k,
                           "max_abs_diff_score": float(np.max(np.abs(theirs - ours))),
                           "max_abs_diff_reference_scores": float(np.max(np.abs(theirs_loo - ours_loo)))})
    scorer = module.KNNScorer(k=10)
    scorer.fit(torch.tensor(ref, dtype=torch.float64))
    bad = query[:5].copy()
    bad[2, 0] = np.nan
    try:
        scorer.score(torch.tensor(bad, dtype=torch.float64))
        batch = "no exception"
    except ValueError as exc:
        batch = f"ValueError: {exc}"
    ours_bad = knn_novelty_scores(ref, bad, 10)
    return {
        "status": "run",
        "distance_py_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "parity": parity,
        "parity_max_abs_diff": max(max(p["max_abs_diff_score"], p["max_abs_diff_reference_scores"]) for p in parity),
        "knnscorer_batch_with_one_nan_row": batch,
        "knn_novelty_scores_same_batch": ["inf" if math.isinf(v) else round(float(v), 6) for v in ours_bad],
    }


def part_b() -> Dict[str, Any]:
    exact_cases = looser = invalid = 0
    worst = None
    torch_checked = 0
    rng = np.random.default_rng(7)
    for alpha in (Fraction(1, 100), Fraction(1, 20), Fraction(1, 10), Fraction(1, 5)):
        for n in range(1, 201):
            k = math.ceil((n + 1) * (1 - alpha))
            index = input_threshold_index(n, alpha)
            values = np.sort(rng.permutation(n).astype(np.float64))
            if torch is not None:
                q = min(1.0, k / n)
                got = float(torch.quantile(torch.tensor(values), q, interpolation="higher"))
                assert got == values[index], (n, alpha, got, values[index])
                torch_checked += 1
            if k > n:
                invalid += 1
                coverage = Fraction(n, n + 1)
                gap = (1 - alpha) - coverage
                if worst is None or gap > worst[2]:
                    worst = (n, str(alpha), gap)
                assert index == n - 1
            elif index == k - 1:
                exact_cases += 1
            else:
                assert index == k, (n, alpha, index, k)
                looser += 1
    return {
        "grid": "alpha in {1/100, 1/20, 1/10, 1/5}, n = 1..200",
        "exact_rank": exact_cases,
        "one_rank_too_high": looser,
        "k_greater_n_uses_maximum": invalid,
        "worst_case_k_greater_n": {"n": worst[0], "alpha": worst[1],
                                   "coverage": f"{worst[0]}/{worst[0] + 1}",
                                   "shortfall_below_1_minus_alpha": float(worst[2])},
        "torch_quantile_checked_cases": torch_checked,
    }


def buildings(rng: np.random.Generator, count: int, variants: int, dim: int, shift: float = 0.0) -> np.ndarray:
    centre = rng.normal(size=(count, 1, dim)) + shift
    return (centre + 0.35 * rng.normal(size=(count, variants, dim))).reshape(count * variants, dim)


def part_c() -> Dict[str, Any]:
    rng = np.random.default_rng(31)
    trials, variants, dim = 200, 5, 4
    n_ref, n_cal, n_test = 60, 40, 200
    methods = ("input_sample_level", "gate_group_max", "gate_one_sample_per_group")
    rates = {name: [] for name in methods}
    per_sample = {name: [] for name in methods}
    for _ in range(trials):
        ref = buildings(rng, n_ref, variants, dim)
        cal = knn_novelty_scores(ref, buildings(rng, n_cal, variants, dim), 10, normalize=False)
        test = knn_novelty_scores(ref, buildings(rng, n_test, variants, dim), 10, normalize=False)
        sorted_cal = np.sort(cal)
        tau_input = sorted_cal[input_threshold_index(cal.size, ALPHA)]
        groups = np.repeat(np.arange(n_cal), variants)
        tau_gate = calibrate_abstain_gate(cal, groups, ALPHA).threshold
        picked = one_sample_per_group(groups, int(rng.integers(2**31)))
        tau_one = calibrate_abstain_gate(cal[picked], groups[picked], ALPHA).threshold
        for name, tau in zip(methods, (tau_input, tau_gate, tau_one)):
            abstain = (test > tau).reshape(n_test, variants)
            rates[name].append(float(abstain.any(axis=1).mean()))
            per_sample[name].append(float(abstain.mean()))
    k = conformal_rank(n_cal, ALPHA)
    return {
        "setup": f"{trials} trials, buildings with {variants} correlated variants, dim {dim}, reference "
                 f"{n_ref} / calibration {n_cal} / test {n_test} buildings, k-NN k=10 normalize=False, alpha 1/10",
        "building_false_abstain_rate": {key: round(float(np.mean(v)), 4) for key, v in rates.items()},
        "sample_false_abstain_rate": {key: round(float(np.mean(v)), 4) for key, v in per_sample.items()},
        "exact_acceptance_k_over_n_plus_1": f"{k}/{n_cal + 1} = {k / (n_cal + 1):.4f} (group max: per building; "
                                            "one sample per group: per sample)",
        "monte_carlo_standard_error": {key: round(float(np.std(v) / math.sqrt(trials)), 4)
                                       for key, v in (("building_gate_group_max", rates["gate_group_max"]),
                                                      ("sample_gate_one_per_group",
                                                       per_sample["gate_one_sample_per_group"]))},
    }


def part_d() -> Dict[str, Any]:
    rng = np.random.default_rng(41)
    dim, n_ref, trials, n_test = 6, 50, 400, 500
    outside = []
    for _ in range(trials):
        ref = rng.uniform(size=(n_ref, dim))
        test = rng.uniform(size=(n_test, dim))
        inside = ((test >= ref.min(axis=0)) & (test <= ref.max(axis=0))).all(axis=1)
        outside.append(float(1.0 - inside.mean()))
    exact = 1.0 - ((n_ref - 1) / (n_ref + 1)) ** dim
    return {
        "setup": f"{dim} independent uniform parameters, box = min/max of {n_ref} reference rows, ID test rows",
        "extra_false_abstain_monte_carlo": round(float(np.mean(outside)), 4),
        "extra_false_abstain_exact": round(exact, 4),
        "bound_2d_over_n_plus_1": round(2 * dim / (n_ref + 1), 4),
        "consequence": "the union with the box test abstains on about this share of in-distribution rows on top "
                       "of alpha; physical admissibility belongs in hard_reject with fixed contract bounds",
    }


def part_e() -> Dict[str, Any]:
    rng = np.random.default_rng(51)
    ref = rng.normal(size=(200, 4))
    cal = rng.normal(size=(60, 4))
    shifted = 10.0 * rng.normal(size=(200, 4))
    out = {}
    for normalize in (True, False):
        gate = calibrate_abstain_gate(knn_novelty_scores(ref, cal, 10, normalize=normalize), list(range(60)), ALPHA)
        decision = gate.decide(knn_novelty_scores(ref, shifted, 10, normalize=normalize))
        accepted = round(1 - float(decision.abstain.mean()), 4)
        out[f"normalize={normalize}"] = {"accepted_share_of_10x_scaled_queries": accepted}
    return out


def part_f() -> Dict[str, Any]:
    rng = np.random.default_rng(61)
    trials, variants, dim, k = 200, 5, 4, 10
    n_ref, n_cal, n_test = 60, 40, 200
    offset, ood_shift = 3.0, np.array([2.0, 0.0, 0.0, 0.0])
    keys = ("loo_q99_unscaled_sample", "loo_group_q99_unscaled_sample", "audit_sample", "audit_building",
            "gate_group_max_building", "audit_ood_building", "gate_ood_building")
    acc: Dict[str, list] = {key: [] for key in keys}
    for _ in range(trials):
        ref = buildings(rng, n_ref, variants, dim) + offset
        loo = knn_novelty_scores(ref, None, k, normalize=True, leave_one_out=True)
        group_loo = np.concatenate([
            knn_novelty_scores(np.delete(ref, slice(b * variants, (b + 1) * variants), axis=0),
                               ref[b * variants:(b + 1) * variants], k, normalize=True)
            for b in range(n_ref)])
        tau_audit = float(np.quantile(loo, 0.99)) * 1.5
        cal = knn_novelty_scores(ref, buildings(rng, n_cal, variants, dim) + offset, k, normalize=True)
        tau_gate = calibrate_abstain_gate(cal, np.repeat(np.arange(n_cal), variants), ALPHA).threshold
        test = knn_novelty_scores(ref, buildings(rng, n_test, variants, dim) + offset, k, normalize=True)
        ood = knn_novelty_scores(ref, buildings(rng, n_test, variants, dim) + offset + ood_shift, k,
                                 normalize=True)
        acc["loo_q99_unscaled_sample"].append(float((test > np.quantile(loo, 0.99)).mean()))
        acc["loo_group_q99_unscaled_sample"].append(float((test > np.quantile(group_loo, 0.99)).mean()))
        acc["audit_sample"].append(float((test > tau_audit).mean()))
        acc["audit_building"].append(float((test.reshape(n_test, variants).max(axis=1) > tau_audit).mean()))
        acc["gate_group_max_building"].append(float((test.reshape(n_test, variants).max(axis=1) > tau_gate).mean()))
        acc["audit_ood_building"].append(float((ood.reshape(n_test, variants).max(axis=1) > tau_audit).mean()))
        acc["gate_ood_building"].append(float((ood.reshape(n_test, variants).max(axis=1) > tau_gate).mean()))
    mean = {key: round(float(np.mean(v)), 4) for key, v in acc.items()}
    return {
        "setup": f"{trials} trials, buildings with {variants} correlated variants, dim {dim}, offset {offset}, "
                 f"reference {n_ref} / calibration {n_cal} (gate only) / test {n_test} buildings, k-NN k={k} "
                 f"normalize=True as in the audit, OOD shift {ood_shift.tolist()}, gate alpha 1/10 on group maxima",
        "id_false_abstain": {
            "per_sample_unscaled_q99_of_loo_reference_scores (nominal 1 %)": mean["loo_q99_unscaled_sample"],
            "per_sample_unscaled_q99_with_the_whole_building_left_out": mean["loo_group_q99_unscaled_sample"],
            "per_sample_audit_q99_times_1.5": mean["audit_sample"],
            "per_building_audit_q99_times_1.5_max_over_variants": mean["audit_building"],
            "per_building_gate_group_max (guarantee <= 0.1, exact 4/41)": mean["gate_group_max_building"],
        },
        "ood_buildings_abstained": {"audit_q99_times_1.5": mean["audit_ood_building"],
                                    "gate_group_max": mean["gate_ood_building"]},
        "reading": "the audit's false-abstain level is set by the factor 1.5, not by a stated alpha; "
                   "leave-one-out on the fitted reference keeps a building's siblings as neighbours",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--physicsnemo-distance", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    try:
        calibrate_abstain_gate(np.arange(10.0), list(range(10)), Fraction(1, 20))
        refused = "no"
    except InsufficientCalibrationError as exc:
        refused = str(exc)
    result = {
        "oracle": "abstain_gate_input_check_oracle",
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "torch": None if torch is None else torch.__version__},
        "A_physicsnemo_knnscorer": part_a(args.physicsnemo_distance),
        "B_input_threshold_rule": part_b(),
        "B_gate_refuses_n10_alpha_1_20": refused,
        "C_group_vs_sample_calibration": part_c(),
        "D_union_with_box_test": part_d(),
        "E_normalize_magnitude_blind_spot": part_e(),
        "F_systemaudit_variant": part_f(),
    }
    text = json.dumps(result, indent=2, sort_keys=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
