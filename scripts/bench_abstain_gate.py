#!/usr/bin/env python3
"""Cost of the ABSTAIN gate (spec/ABSTAIN_GATE_v1.md) on CPU, and the price of exact k-NN distances.

Measures, each as median and interquartile range in milliseconds over ``--reps``
timed calls after one untimed call:

* k-NN novelty scores of ``--queries`` rows against N reference rows (N x dim from
  the grid below, k = 10, normalize=True), three ways:
  ``knn_novelty_scores`` (numpy, exact coordinate differences in a fixed order of
  summation, blocks of at most 2^16 distances), the PhysicsNeMo 2.3.0 ``KNNScorer`` kernel
  (``torch.cdist(..., compute_mode="donot_use_mm_for_euclid_dist")`` + ``topk``,
  re-typed here so that no PhysicsNeMo install is needed), and ``torch.cdist`` with
  its default matrix-product mode (fast, not exact). Each torch score is compared
  with the numpy score (largest absolute difference); the numpy kernel's peak of
  extra memory is taken with ``tracemalloc``.
* ``KnnScorer`` construction (copy, SHA-256 and one preparation of the reference) for
  the largest N, and ``KnnScorer.score`` for 1 and 10 query rows (the reference is
  not prepared again per call).
* the gate itself: ``calibrate_abstain_gate`` on ``--groups`` groups of 5 rows,
  ``decide`` and ``decide_mondrian`` (4 strata) on ``--rows`` rows with 1 % non-finite
  rows and 1 % hard rejects, ``to_dict`` + ``from_dict`` of a labelled record.

Prints one JSON object. Timings are machine dependent; the JSON carries the numpy
and torch versions, the thread count and the platform. No statement about detection
power is made here (that is scripts/oracles/abstain_gate_input_check_oracle.py).

Usage: python scripts/bench_abstain_gate.py [--reps 5] [--queries 1000] [--rows 100000]
                                            [--groups 2000] [--threads 4] [--quick]
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
import tracemalloc
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "toolkit"))

from abstain_gate_hex_v3 import (  # noqa: E402
    AbstainGate,
    KnnScorer,
    calibrate_abstain_gate,
    calibrate_mondrian,
    decide_mondrian,
    knn_novelty_scores,
)

K = 10
EPS = 1e-8  # PhysicsNeMo 2.3.0 KNNScorer normalisation offset


def timed(fn: Callable[[], Any], reps: int) -> Dict[str, float]:
    fn()  # untimed: first-call allocations, lazy imports
    samples: List[float] = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    q = statistics.quantiles(samples, n=4) if len(samples) > 1 else [samples[0]] * 3
    return {"median_ms": round(statistics.median(samples), 3), "iqr_ms": round(q[2] - q[0], 3), "reps": reps}


def torch_knn(torch: Any, ref: np.ndarray, query: np.ndarray, mode: str) -> np.ndarray:
    r = torch.from_numpy(ref)
    q = torch.from_numpy(query)
    r = r / (torch.linalg.vector_norm(r, dim=1, keepdim=True) + EPS)
    q = q / (torch.linalg.vector_norm(q, dim=1, keepdim=True) + EPS)
    dist = torch.cdist(q, r, compute_mode=mode)
    return dist.topk(min(K, r.shape[0]), dim=1, largest=False).values.mean(dim=1).numpy()


def knn_grid(args: argparse.Namespace, torch: Any) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(20261223)
    out = []
    grid = [(2000, 8), (2000, 64)] if args.quick else [(2000, 8), (2000, 64), (20000, 8), (20000, 64)]
    for n_ref, dim in grid:
        ref = rng.normal(size=(n_ref, dim))
        query = rng.normal(size=(args.queries, dim))
        exact = knn_novelty_scores(ref, query, K, normalize=True)
        tracemalloc.start()
        knn_novelty_scores(ref, query, K, normalize=True)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        row: Dict[str, Any] = {"n_ref": n_ref, "dim": dim, "queries": args.queries, "k": K,
                               "numpy_exact": timed(lambda: knn_novelty_scores(ref, query, K, normalize=True),
                                                    args.reps),
                               "numpy_exact_peak_extra_mib": round(peak / 2**20, 1)}
        row["numpy_exact"]["queries_per_s"] = round(args.queries / row["numpy_exact"]["median_ms"] * 1e3)
        if torch is not None:
            for name, mode in (("torch_cdist_exact_physicsnemo_kernel", "donot_use_mm_for_euclid_dist"),
                               ("torch_cdist_mm", "use_mm_for_euclid_dist")):
                row[name] = timed(lambda mode=mode: torch_knn(torch, ref, query, mode), args.reps)
                row[name]["max_abs_diff_to_numpy"] = float(np.abs(torch_knn(torch, ref, query, mode) - exact).max())
        out.append(row)
    return out


def gate_costs(args: argparse.Namespace) -> Dict[str, Any]:
    rng = np.random.default_rng(20261224)
    alpha = Fraction(1, 20)
    groups = np.repeat(np.arange(args.groups), 5)
    cal = rng.gamma(2.0, size=groups.size)
    reference = [f"ref{i}" for i in range(200)]
    settings = {"kind": "bench/v1", "k": K}
    gate = calibrate_abstain_gate(cal, groups, alpha, scorer=settings, reference_groups=reference)
    scores = rng.gamma(2.0, size=args.rows)
    scores[rng.random(args.rows) < 0.01] = np.nan
    hard = rng.random(args.rows) < 0.01
    strata_cal = np.array(["a", "b", "c", "d"])[groups % 4]
    gates = calibrate_mondrian(cal, groups, strata_cal, alpha, scorer=settings)
    strata = np.array(["a", "b", "c", "d"])[rng.integers(0, 4, size=args.rows)].tolist()
    record = gate.to_dict(include_group_labels=True)
    ref_rows = rng.normal(size=(2000 if args.quick else 20000, 64))
    scorer = KnnScorer(ref_rows, K)
    one, ten = rng.normal(size=(1, 64)), rng.normal(size=(10, 64))
    return {
        "calibration_rows": int(groups.size), "calibration_groups": args.groups, "decide_rows": args.rows,
        "knn_scorer_init_sha256": timed(lambda: KnnScorer(ref_rows, K), args.reps) | {"n_ref": ref_rows.shape[0],
                                                                                       "dim": 64},
        "knn_scorer_score_1_query": timed(lambda: scorer.score(one), args.reps),
        "knn_scorer_score_10_queries": timed(lambda: scorer.score(ten), args.reps),
        "calibrate_abstain_gate": timed(lambda: calibrate_abstain_gate(cal, groups, alpha, scorer=settings,
                                                                       reference_groups=reference), args.reps),
        "decide": timed(lambda: gate.decide(scores, hard_reject=hard, scorer=settings), args.reps),
        "decide_mondrian_4_strata": timed(lambda: decide_mondrian(gates, scores, strata, hard_reject=hard,
                                                                  scorer=settings), args.reps),
        "record_round_trip": timed(lambda: AbstainGate.from_dict(json.loads(json.dumps(record))), args.reps),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--groups", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--quick", action="store_true", help="small grid for a smoke run")
    args = parser.parse_args()
    try:
        import torch
        torch.set_num_threads(args.threads)
    except ImportError:  # the numpy rows and the gate rows need no torch
        torch = None
    result = {
        "script": "scripts/bench_abstain_gate.py",
        "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
        "torch": None if torch is None else torch.__version__,
        "torch_threads": None if torch is None else torch.get_num_threads(),
        "knn": knn_grid(args, torch),
        "gate": gate_costs(args),
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
