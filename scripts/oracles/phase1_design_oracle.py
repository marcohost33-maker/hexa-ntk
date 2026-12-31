#!/usr/bin/env python3
"""What can Phase 1 find at all? Three measurements about its design, none about a model.

    python scripts/oracles/phase1_design_oracle.py --part reach      # needs neuraloperator, about 80 s
    python scripts/oracles/phase1_design_oracle.py --part front      # NumPy only, about 25 s
    python scripts/oracles/phase1_design_oracle.py --part interval   # NumPy only, about 60 s

``reach``: the error GINO has to stay below on every registered test set and lattice, for each of the eight
registered configurations. Both decision rules read one number: on the Pareto front (error falls as time rises)
"upper bound < baseline error at GINO's latency" and "latency < baseline time at the upper bound" are the same
statement. So the baseline error at GINO's latency is the bar. A latency beyond the slowest useful
baseline point leaves both rules without a claim, whatever GINO's error is; the table says "None".
Latencies are measured here, GINO's with random weights (it does not depend on them) and the
baseline's on pilot ids outside every registered range. The baseline's errors are those of the stored pilot
(``results/2026-12-10_e1d-pilot-v4_run-a.json``, 50 pilot samples). No model is fit or scored.

``front``: where the baseline's front ends in time with the registered step counts (up to 64) and with 128 and
256 steps added, on the lattices where GINO is about as slow as that end (pilot ids, solver only).

``interval``: how often the registered upper 95 % bound lies below the true value (nominal 2.5 %), for
simulated error tables with a known spread between the five seeds. Only an upper bound that is too low can give
a false "advantage". Next to it: a Student-t bound on the logarithms of the five seed means
(``phase1_protocol_hex_v3.seed_t_upper``). "True value" is the expected value of the registered statistic.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_name] = "1" if "interval" in sys.argv else "4"

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / "src" / "toolkit")]

import numpy as np  # noqa: E402

import phase1_protocol_hex_v3 as pp  # noqa: E402

_PILOT = _REPO / "results" / "2026-12-10_e1d-pilot-v4_run-a.json"
_PILOT_IDS = range(900_000, 900_002)
_SPREADS = (*(("lognormal", s) for s in (0.02, 0.05, 0.1, 0.3)), ("one bad seed in ten", 1.0))


def required_errors(repeats: int) -> dict:
    import torch

    import phase1_run_hex_v3 as run
    from gino_training_hex_v3 import GinoRunnerModule
    from heat_operator_task_hex_v3 import HeatOperatorTaskConfig, generate_dataset

    torch.set_num_threads(4)
    pilot = {(c["domain"], c["n"]): c["points"] for c in json.loads(_PILOT.read_text(encoding="utf-8"))["cases"]}
    protocol = pp.TimingProtocol(warmup=1, repeats=repeats, bootstrap_resamples=10)
    out = {}
    for test_set, n in run.registered_plan().pairs:
        domain = run._domain(test_set)
        config = HeatOperatorTaskConfig(domain=domain)
        data = generate_dataset(config, n=n, dataset_seed=1, sample_ids=_PILOT_IDS)
        curve = pp.baseline_cost_accuracy_curve(config, data["u0"], data["uT"], data["lattice"], protocol=protocol,
                                                timed_samples=1, refinements=pp._REGISTERED_REFINEMENTS)
        errors = {(p["steps"], p["n_solve"]): p["mean_rel_l2"] for p in pilot[domain, n]
                  if p["prolongation"] in ("none", pp._REGISTERED_PROLONGATION)}
        xy = [p.median_wall_time_s for p in curve], [errors[p.steps, p.n_solve] for p in curve]
        row = {}
        for entry in run.REGISTERED_GRID:
            module = GinoRunnerModule(entry.gino_config(), data["lattice"]).eval()
            latency = pp.measure_latency(lambda: run.Phase1Run._call(module, data["u0"][0]), protocol).median_s
            row[entry.name] = {"latency_s": latency, "error_to_beat": pp.error_at_time(*xy, latency)}
        _, times, floor = pp._frontier_arrays(*xy)
        out[f"{test_set}_n{n}"] = {"front_times_s": [float(times[0]), float(times[-1])],
                                   "front_floor": float(floor[-1]), "configurations": row}
        bars = {k: v["error_to_beat"] and f"{100 * v['error_to_beat']:.3g} %" for k, v in row.items()}
        print(f"{test_set} N={n}: baseline {1e3 * times[0]:.1f}..{1e3 * times[-1]:.1f} ms, GINO "
              f"{1e3 * min(v['latency_s'] for v in row.values()):.1f}.."
              f"{1e3 * max(v['latency_s'] for v in row.values()):.1f} ms, error to beat {bars}", flush=True)
    return out


def front_ends(repeats: int) -> list:
    from heat_operator_task_hex_v3 import HeatOperatorTaskConfig, generate_dataset

    import phase1_run_hex_v3 as run

    protocol, out = pp.TimingProtocol(warmup=1, repeats=repeats, bootstrap_resamples=10), []
    for test_set, n in (("resolution_ood", 16), ("id", 32), ("composite_ood", 32)):
        config = HeatOperatorTaskConfig(domain=run._domain(test_set))
        data = generate_dataset(config, n=n, dataset_seed=1, sample_ids=range(900_000, 900_006))
        curve = pp.baseline_cost_accuracy_curve(
            config, data["u0"], data["uT"], data["lattice"], protocol=protocol, timed_samples=2,
            steps_grid=(*pp._DEFAULT_STEPS_GRID, 128, 256), refinements=pp._REGISTERED_REFINEMENTS)
        for last in (64, 128, 256):
            points = [p for p in curve if p.steps <= last]
            _, times, errors = pp._frontier_arrays([p.median_wall_time_s for p in points],
                                                   [p.mean_rel_l2 for p in points])
            out.append({"test_set": test_set, "n": n, "steps_up_to": last, "front_ends_at_s": float(times[-1]),
                        "floor": float(errors[-1])})
            print(f"{test_set} N={n}, steps up to {last}: front ends at {1e3 * times[-1]:.1f} ms, "
                  f"floor {100 * errors[-1]:.4g} %", flush=True)
    return out


def _seed_factors(rng: np.random.Generator, kind: str, spread: float, shape: tuple) -> np.ndarray:
    if kind == "lognormal":
        return np.exp(spread * rng.standard_normal(shape))
    return np.exp(0.05 * rng.standard_normal(shape)) * np.where(rng.random(shape) < 0.1, 1.0 + spread, 1.0)


def _simulate(job: tuple) -> tuple:
    kind, spread, seed, tables, resamples = job
    truth = float(np.mean(pp._iqm_rows(_seed_factors(np.random.default_rng(1), kind, spread, (400_000, 5)),
                                       pp.PREREGISTERED_IQM_PROPORTION)))
    rng, registered, student = np.random.default_rng(seed), 0, 0
    for _ in range(tables):
        table = _seed_factors(rng, kind, spread, (5, 1)) * np.exp(0.4 * rng.standard_normal((1, 500)) - 0.08) \
            * np.exp(0.2 * rng.standard_normal((5, 500)) - 0.02)  # samples of unequal difficulty; both means are 1
        registered += pp.paired_bootstrap_iqm(table, sample_ids=range(500), n_resamples=resamples)[""].high < truth
        student += pp.seed_t_upper(table) < truth
    return kind, spread, registered, student, tables


def interval_errors(tables: int, resamples: int) -> list:
    workers = min(4, os.cpu_count() or 1)
    jobs = [(kind, spread, 100 + w, tables // workers, resamples) for kind, spread in _SPREADS for w in range(workers)]
    totals: dict = {}
    with ProcessPoolExecutor(workers) as pool:
        for kind, spread, registered, student, count in pool.map(_simulate, jobs):
            row = totals.setdefault((kind, spread), [0, 0, 0])
            for i, value in enumerate((registered, student, count)):
                row[i] += int(value)
    out = []
    for (kind, spread), (registered, student, count) in totals.items():
        out.append({"seed_factor": kind, "spread": spread, "tables": count,
                    "registered_bound_too_low": registered / count, "seed_t_bound_too_low": student / count})
        print(f"{kind} {spread}: bound below the truth: registered {100 * registered / count:.1f} %, "
              f"Student-t on seeds {100 * student / count:.1f} % (nominal 2.5 %, {count} tables)", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=("reach", "front", "interval"), required=True)
    parser.add_argument("--repeats", type=int, default=3, help="reach, front: timed calls per point")
    parser.add_argument("--tables", type=int, default=2000, help="interval: simulated error tables per spread")
    parser.add_argument("--resamples", type=int, default=1000, help="interval: bootstrap resamples (registered: 10000)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.part == "interval":
        result = interval_errors(args.tables, args.resamples)
    else:
        result = (required_errors if args.part == "reach" else front_ends)(args.repeats)
    if args.output:
        args.output.write_text(json.dumps({"part": args.part, "source": pp.source_revision(_REPO), "result": result},
                                          indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
