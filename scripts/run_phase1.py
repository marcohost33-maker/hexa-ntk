#!/usr/bin/env python3
"""Run, continue or check Phase 1 (contract: ``spec/PHASE1_RUN_v1.md``).

    python scripts/run_phase1.py --check                         # what still blocks the registered run
    python scripts/run_phase1.py --mode rehearsal                # every stage on synthetic tensors, minutes
    python scripts/run_phase1.py --mode rehearsal --scale full --output DIR   # registered measurement shapes
    python scripts/run_phase1.py --mode registered --output DIR  # refused until the text is APPROVED

The same command with the same DIR continues an interrupted run. DIR must lie outside the
repository: a file in it would make the work tree dirty.

Exit codes: 0 complete (``--check``: nothing blocks); 1 refused, or blocked under ``--check``;
3 incomplete (budget); 4 no decision (failed runs).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

_THREADS = 4  # preregistration section 8, D5
if __name__ == "__main__":
    # Before NumPy is imported: OpenBLAS reads its thread count once, and
    # torch.set_num_threads does not reach it. GINO and the baseline need one thread policy.
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_name] = str(_THREADS)

_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO / "src" / "toolkit"), str(_REPO / "scripts" / "oracles")]

import torch  # noqa: E402

import gino_radius_tie_survey as survey  # noqa: E402
import phase1_protocol_hex_v3 as pp  # noqa: E402
import phase1_run_hex_v3 as run  # noqa: E402

_EXIT = {"complete": 0, "incomplete": 3, "no_decision": 4}


def radius_flips(config, domain: str, n: int) -> int:
    """Edges that differ between the float32 and float64 graphs, plus ties and backend mismatches."""
    backend, version = survey._backend_search()
    if backend is None:
        raise run.Phase1RunError(f"the radius survey needs neuraloperator {survey.BACKEND_PIN}, found {version}")
    lattice = survey._lattice(domain, n)
    radius = float(config.radius_factor) * float(survey.triangle_hex_lattice(survey._TRAINING_N).h)
    study = survey._graph_study(lattice, config.latent_resolution, radius, backend)
    return sum(study["flips"].values()) + study["mismatches"] + int(survey._radius_ties(lattice, config))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("rehearsal", "registered"))
    parser.add_argument("--scale", choices=("tiny", "full"), help="rehearsal only (default: tiny)")
    parser.add_argument("--max-n", type=int, choices=(32, 64, 128),
                        help="rehearsal only: largest test lattice (default: 32 for tiny, 128 for full)")
    parser.add_argument("--output", type=Path,
                        help="run directory (new, or one to continue); a rehearsal without it uses a temporary one")
    parser.add_argument("--deviation", metavar="REASON",
                        help="continue a run with changed code; the reason is recorded in the run and its manifest")
    parser.add_argument("--check", action="store_true", help="list what blocks the registered run and stop")
    args = parser.parse_args(argv)
    if args.check:
        plan = run.registered_plan()
        torch.set_num_threads(plan.threads)
        environment = {**run.environment_record(), "power": run.power_source()}
        problems = run.preflight(plan, environment, pp.source_revision(_REPO), radius_flips)
        print("\n".join(f"[BLOCKED] {p}" for p in problems) or "[READY] nothing blocks the registered run")
        return 1 if problems else 0
    if args.mode is None or (args.output is None and args.mode == "registered"):
        parser.error("--mode is required (or --check), and --output for a registered run")
    if args.mode == "registered":
        if args.scale or args.max_n:
            parser.error("--scale and --max-n are for rehearsals; the registered plan is fixed")
        plan = run.registered_plan()
    else:
        scale = args.scale or "tiny"
        plan = run.rehearsal_plan(scale, max_n=args.max_n or {"tiny": 32, "full": 128}[scale])
    if args.output is None:
        with tempfile.TemporaryDirectory() as tmp:
            return _run(plan, Path(tmp) / "run", args.deviation)
    if args.output.resolve().is_relative_to(_REPO):
        parser.error("--output must lie outside the repository (it would make the work tree dirty)")
    return _run(plan, args.output, args.deviation)


def _run(plan: run.Phase1Plan, output: Path, deviation: str | None) -> int:
    try:
        report = run.Phase1Run(output, plan, radius_flips=radius_flips, deviation=deviation,
                               progress=lambda line: print(line, file=sys.stderr, flush=True)).execute()
    except run.Phase1RunError as exc:
        print(f"[REFUSED] {exc}", file=sys.stderr)
        return 1
    totals = {k: round(v, 1) for k, v in report["step_seconds"].items() if k.startswith("total/")}
    print(json.dumps({k: report[k] for k in ("mode", "data", "status", "reason", "failed_runs", "starts",
                                             "selection_seed_repeats_bitwise")} | {"seconds": totals}, indent=1))
    return _EXIT[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
