#!/usr/bin/env python3
"""ADR-003 E1d on pilot ids: the refinement sensitivity of the registered curve on every registered lattice.

``spec/PHASE1_PROTOCOL_v1.md`` section 5b (DIAGNOSTIC). ADR-003 E1d measured the effect of the
``k = 2`` block on the committed pilot points of ``N = 32`` only ("N = 16, 64, 128 sind nicht
gemessen"). This script closes that gap for the owner's choice A / B1 / B2 / B3 / C. On the
preregistered domains it builds, for every evaluation lattice ``N`` in ``--eval-n`` (default the
registered ``16, 32, 64, 128``), the curve ``registered_baseline_curve`` produces (the call the
Phase 1 run will make: ``k = 1`` "none" and ``k = 2`` "linear", steps ``1 .. 64``, registered
timing protocol), on pilot ids outside every registered id range, and reports:

1. the front of all blocks and the block of each of its points;
2. every chord of that front between two blocks, its share of the front's log-time range, and how
   far the registered value lies below the block envelope (``_block_envelope_values``: in-block
   chords, floors held) and the measured points (attainment surface), maximum over 2000
   log-spaced abscissae inside the chord (a sampled maximum, as in the N = 32 log of 2026-12-03);
3. the exact chord lift of the front of all blocks over each block's front (``chord_lift``);
4. a map of hypothetical GINO outcomes (no model: median latencies ``1e-4 .. 10 s`` and upper IQM
   bounds ``1e-5 .. 10^-0.5`` on a log grid, step 0.1 decade), each read with
   ``phase1_protocol._sensitivity_readings`` -- the code ``refinement_sensitivity`` runs after the
   decision, not a copy -- and counted: registered ``advantage``, and per guarded and context
   reading how many registered claims it removes and adds, and how many cells are not
   ``interpolation_robust``.

No rule, threshold or registered number is read differently from the protocol: the script decides
nothing and fits no model. Times are this machine's, not the D5 machine's; the decision of a cell
near the front can move with them (ADR-003, r1 against r2).

Exit 0 iff the instrument checks hold (every curve is the registered one: 14 points, the ``k = 1``
block "none" on ``N``, the ``k = 2`` block "linear" on ``2 N``; at ``N = 32`` the deterministic errors
equal the committed pilot r2 errors of the same blocks to ``1e-12`` relative; no guarded reading adds
a claim anywhere on the map) and the source revision is bound; otherwise 1.

    python scripts/oracles/e1d_refinement_sensitivity_pilot.py --output results/<name>.json [--threads 4]
"""
from __future__ import annotations

import argparse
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

SCHEMA = "hexantk_e1d_refinement_sensitivity_pilot_v1"
DATASET_SEED = 1
FACTORIES = {"triangle_dirichlet": triangle_hex_lattice, "torus_periodic": torus_hex_lattice}
# Registered id ranges of the preregistration (section 2 [D3]); the pilot must avoid all of them.
_REGISTERED_RANGES = (range(0, 2000), range(100000, 100500), range(200000, 200500))
MAP_LATENCIES = tuple(10.0 ** (-4.0 + 0.1 * i) for i in range(51))      # 0.1 ms .. 10 s
MAP_UPPERS = tuple(10.0 ** (-5.0 + 0.1 * i) for i in range(46))         # 1e-5 .. 10^-0.5
CHORD_ABSCISSAE = 2000
# The committed pilot r2 (2026-11-05, refinements 1, 2, 4; same ids, seed and task): its "linear" run holds
# the k = 1 ("none") and k = 2 ("linear") blocks of N = 32. Errors are deterministic, times are not.
R2_REFERENCE = "results/2026-11-05_t1-baseline-refinement-pilot_r2_{domain}.json"
R2_RTOL = 1e-12


def _rows(points: list) -> list:
    return [{"n_solve": p["n_solve"], "prolongation": p["prolongation"], "steps": p["steps"],
             "median_wall_time_s": p["median_wall_time_s"], "mean_rel_l2": p["mean_rel_l2"]} for p in points]


def _front(points: list, n: int) -> dict:
    """The front of all blocks, the block of each front point, and the chords between two blocks."""
    times = [p["median_wall_time_s"] for p in points]
    errors = [p["mean_rel_l2"] for p in points]
    index = [int(i) for i in pp.pareto_frontier(times, errors)]
    owner = [points[i]["n_solve"] // n for i in index]
    blocks = {k: ([p["median_wall_time_s"] for p in points if p["n_solve"] == k * n],
                  [p["mean_rel_l2"] for p in points if p["n_solve"] == k * n]) for k in pp._REGISTERED_REFINEMENTS}
    log_range = math.log(times[index[-1]] / times[index[0]]) if len(index) > 1 else 0.0
    chords = []
    for a in range(len(index) - 1):
        if owner[a] == owner[a + 1]:
            continue
        (t0, e0), (t1, e1) = (times[index[a]], errors[index[a]]), (times[index[a + 1]], errors[index[a + 1]])
        worst_env = worst_att = (1.0, None)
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
        chords.append({"from": {"k": owner[a], "time_s": t0, "rel_l2": e0},
                       "to": {"k": owner[a + 1], "time_s": t1, "rel_l2": e1},
                       "share_of_front_log_time_range": math.log(t1 / t0) / log_range if log_range else None,
                       "block_envelope_over_registered_max": worst_env[0],
                       "block_envelope_over_registered_at_s": worst_env[1],
                       "attained_over_registered_max": worst_att[0],
                       "attained_over_registered_at_s": worst_att[1]})
    lifts = {f"k={k}": pp.chord_lift(bt, be, times, errors, reference=f"k={k}").to_dict()
             for k, (bt, be) in blocks.items()}
    return {"front_blocks": owner, "front_time_range_s": [times[index[0]], times[index[-1]]],
            "chords_between_blocks": chords, "chord_lifts": lifts}


def _decision_map(points: list, n: int) -> dict:
    """Every hypothetical outcome read with the code refinement_sensitivity runs (no copy, no decision)."""
    names = ("reference_or_all", "every_front", "block_envelope", "attained_points")
    counts = {"cells": 0, "registered_advantage": 0, "registered_evaluable_any_rule": 0, "not_interpolation_robust": 0,
              "registered_lifted_at_gino_latency": 0}
    per_reading = {name: {"removes_claim": 0, "adds_claim": 0} for name in names}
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
            robust = True
            for reading in (*guarded, *context):
                if reading.verdict == union.verdict:
                    continue
                robust = False
                key = "removes_claim" if union.verdict == "advantage" else "adds_claim"
                per_reading[reading.name][key] += 1
                if examples[reading.name] is None:
                    examples[reading.name] = {"latency_s": latency, "upper_rel_l2": upper,
                                              "registered": union.verdict, "reading": reading.verdict}
            counts["not_interpolation_robust"] += not robust
    return {"counts": counts, "per_reading": per_reading, "first_disagreement": examples}


def _r2_check(domain: str, n: int, points: list) -> dict | None:
    """At N = 32: the deterministic errors against the committed pilot r2 run of the same blocks."""
    path = _REPO / R2_REFERENCE.format(domain=domain)
    if n != 32 or not path.is_file():
        return None
    case = json.loads(path.read_text(encoding="utf-8"))["cases"][0]
    reference = {(p["n_solve"], p["steps"]): p["mean_rel_l2"] for p in case["points"]["linear"]
                 if p["scheme"] == "cn" and p["n_solve"] in (n, 2 * n)}
    pairs = [(p["mean_rel_l2"], reference[(p["n_solve"], p["steps"])]) for p in points]
    deviation = max(abs(value - ref) / ref for value, ref in pairs)
    bitwise = all(value == ref for value, ref in pairs)
    return {"reference": R2_REFERENCE.format(domain=domain), "max_relative_deviation": deviation,
            "bitwise": bitwise, "within_rtol": deviation <= R2_RTOL}


def _case(domain: str, n: int, args: argparse.Namespace) -> dict:
    config = HeatOperatorTaskConfig(domain=domain)
    lattice = FACTORIES[domain](n)
    ids = tuple(range(args.first_id, args.first_id + args.samples))
    data = generate_dataset(config, n=n, sample_ids=ids, dataset_seed=DATASET_SEED)
    started = time.perf_counter()
    curve = pp.registered_baseline_curve(config, data["u0"], data["uT"], lattice, timed_samples=args.timed_samples)
    elapsed = time.perf_counter() - started
    points = [p.to_dict() for p in curve]
    registered = (len(points) == 2 * len(pp._DEFAULT_STEPS_GRID)
                  and [p["n_solve"] for p in points] == [n] * 7 + [2 * n] * 7
                  and [p["prolongation"] for p in points] == ["none"] * 7 + ["linear"] * 7
                  and all(p["scheme"] == pp._REGISTERED_SCHEME and p["n"] == n for p in points))
    front = _front(points, n)
    decision_map = _decision_map(points, n)
    r2 = _r2_check(domain, n, points)
    checks = {"registered_curve": registered,
              "no_guarded_reading_adds_a_claim": all(decision_map["per_reading"][g]["adds_claim"] == 0
                                                     for g in ("reference_or_all", "every_front"))}
    if r2 is not None:
        checks["errors_equal_committed_pilot_r2"] = r2["within_rtol"]
    print(f"[E1D-PILOT] {domain} N={n}: curve {elapsed:.1f} s; front blocks {front['front_blocks']}",
          file=sys.stderr)
    return {"domain": domain, "n": n, "num_nodes": lattice.num_nodes, "sample_ids": [ids[0], ids[-1]],
            "sample_count": len(ids), "timed_samples": args.timed_samples,
            "dataset_sha256": data["manifest"]["dataset_sha256"], "curve_wall_time_s": elapsed,
            "points": _rows(points), "front": front, "decision_map": decision_map,
            "pilot_r2_cross_check": r2, "checks": checks}


def build_report(args: argparse.Namespace) -> dict:
    if args.samples < 1 or args.timed_samples < 1 or args.timed_samples > args.samples:
        raise SystemExit("need 1 <= --timed-samples <= --samples")
    ids = range(args.first_id, args.first_id + args.samples)
    if any(i in r for i in ids for r in _REGISTERED_RANGES):
        raise SystemExit("pilot ids overlap a registered id range of the preregistration")
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    cases = [_case(domain, n, args) for domain in args.domains for n in args.eval_n]
    return {
        "schema": SCHEMA,
        "grade": "diagnostic",
        "adr": "ADR-003 E1d",
        "claim_boundary": ("instrument measurement on pilot ids outside the registered id ranges; not a Phase 1 "
                           "result; no model fitted, the GINO outcomes of the map are hypothetical; wall times are "
                           "this machine's, not the D5 machine's; decision support for the owner's E1d choice "
                           "(A / B1 / B2 / B3 / C), no rule changed"),
        "source": _source_revision(),
        "environment": {
            "python": platform.python_version(), "numpy": numpy.__version__, "torch": torch.__version__,
            "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "torch_threads": torch.get_num_threads(), "threads_pinned": args.threads,
            "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                         "MKL_NUM_THREADS")},
        },
        "registered": {"refinements": list(pp._REGISTERED_REFINEMENTS), "prolongation": pp._REGISTERED_PROLONGATION,
                       "scheme": pp._REGISTERED_SCHEME, "steps_grid": list(pp._DEFAULT_STEPS_GRID),
                       "timing_protocol": pp.TimingProtocol().canonical()},
        "map_grid": {"latencies_s": [MAP_LATENCIES[0], MAP_LATENCIES[-1], len(MAP_LATENCIES)],
                     "uppers_rel_l2": [MAP_UPPERS[0], MAP_UPPERS[-1], len(MAP_UPPERS)], "step_decades": 0.1},
        "chord_abscissae": CHORD_ABSCISSAE,
        "dataset_seed": DATASET_SEED,
        "cases": cases,
        "passed": all(all(c["checks"].values()) for c in cases),
    }


def main(args: argparse.Namespace) -> int:
    report = build_report(args)
    text = json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    for case in report["cases"]:
        m = case["decision_map"]
        chords = [(round(c["share_of_front_log_time_range"], 3), round(c["block_envelope_over_registered_max"], 3))
                  for c in case["front"]["chords_between_blocks"]]
        lifts = {k: v["lifted"] for k, v in case["front"]["chord_lifts"].items()}
        print(f"[E1D-PILOT] {case['domain']} N={case['n']}: front {case['front']['front_blocks']}; chords between "
              f"blocks {chords}; "
              f"lifted {lifts}; map {m['counts']}; readings {m['per_reading']}; checks {case['checks']}",
              file=sys.stderr)
    bound = _report_source_binding(report["source"], "E1D-PILOT")
    ok = report["passed"] and bound
    print(f"[E1D-PILOT] passed={report['passed']} bound={bound} | {'PASS' if ok else 'FAIL'}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(_ARGS))
