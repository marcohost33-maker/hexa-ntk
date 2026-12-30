#!/usr/bin/env python3
"""Run, continue or check Phase 1 (contract: ``spec/PHASE1_RUN_v1.md``).

    python scripts/run_phase1.py --check                         # what still blocks the registered run
    python scripts/run_phase1.py --mode rehearsal                # every stage on synthetic tensors, minutes
    python scripts/run_phase1.py --mode rehearsal --scale full --output DIR   # registered measurement shapes
    python scripts/run_phase1.py --mode registered --output DIR  # refused until the text is APPROVED

    python scripts/run_phase1.py --status DIR                    # how far is it, is it alive; changes nothing
    python scripts/run_phase1.py --verify DIR                    # does the directory support its result

``--restarts N`` starts the run again, up to N times, after it died without a result.
The same command with the same DIR continues an interrupted run. DIR must lie outside the
repository: a file in it would make the work tree dirty.

Exit codes: 0 complete (``--check``: nothing blocks); 1 refused, or blocked under ``--check``;
3 incomplete (budget); 4 no decision (failed runs); 5 died of an unexpected error (continue it);
6 ended, but the check of the written files found problems.
``--verify``: 0 no problem found, 1 problems.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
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
import phase1_verify_hex_v3 as verify  # noqa: E402

_EXIT = {"complete": 0, "incomplete": 3, "no_decision": 4}
_DIED = 5
_PROBLEMS = 6
_RESTART_WAIT_S = 30.0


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
    parser.add_argument("--restarts", type=int, default=0, metavar="N",
                        help="start again up to N times after a crash (needs --output)")
    parser.add_argument("--status", type=Path, metavar="DIR", help="show the progress of a run and stop")
    parser.add_argument("--verify", type=Path, metavar="DIR", help="check a run directory from its files and stop")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.status or args.verify:
        try:
            shown = run.run_status(args.status) if args.status else verify.verify_run(args.verify)
        except run.Phase1RunError as exc:
            print(f"[REFUSED] {exc}", file=sys.stderr)
            return 1
        print(json.dumps(shown, indent=1))
        return 1 if shown.get("problems") else 0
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
    if args.restarts:
        if args.restarts < 0 or args.output is None:
            parser.error("--restarts needs a positive number and --output")
        return _supervise(argv, args.restarts)
    if args.output is None:
        with tempfile.TemporaryDirectory() as tmp:
            return _run(plan, Path(tmp) / "run", args.deviation)
    if args.output.resolve().is_relative_to(_REPO):
        parser.error("--output must lie outside the repository (it would make the work tree dirty)")
    return _run(plan, args.output, args.deviation)


def _supervise(argv: list[str], restarts: int) -> int:
    """The run in a process of its own, so that even a crash of the interpreter is survived."""
    at = next(i for i, word in enumerate(argv) if word.split("=")[0] == "--restarts")
    child = [*argv[:at], *argv[at + (1 if "=" in argv[at] else 2):]]
    for left in range(restarts, -1, -1):
        code = subprocess.run([sys.executable, str(Path(__file__).resolve()), *child]).returncode
        if code in (0, 1, 2, 3, 4, _PROBLEMS):  # a result or a refusal: starting again changes nothing
            return code
        print(f"[DIED] exit code {code}, {left} restarts left", file=sys.stderr, flush=True)
        if left:
            time.sleep(_RESTART_WAIT_S)
    return _DIED


def _run(plan: run.Phase1Plan, output: Path, deviation: str | None) -> int:
    try:
        report = run.Phase1Run(output, plan, radius_flips=radius_flips, deviation=deviation,
                               progress=lambda line: print(line, file=sys.stderr, flush=True)).execute()
        problems = verify.verify_run(output)["problems"]
    except run.Phase1RunError as exc:
        print(f"[REFUSED] {exc}", file=sys.stderr)
        return 1
    except Exception:
        traceback.print_exc()
        return _DIED
    totals = {k: round(v, 1) for k, v in report["step_seconds"].items() if k.startswith("total/")}
    print(json.dumps({k: report[k] for k in ("mode", "data", "status", "reason", "failed_runs", "starts",
                                             "selection_seed_repeats_bitwise")}
                     | {"problems": problems, "seconds": totals}, indent=1))
    return _PROBLEMS if problems else _EXIT[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
