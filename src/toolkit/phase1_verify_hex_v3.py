"""
phase1_verify_hex_v3.py
=======================
Checks a finished (or interrupted) Phase 1 run directory from its files alone.
Contract: ``spec/PHASE1_RUN_v1.md`` section 7a.

``Phase1Run`` checks what it reads while it runs. This module asks afterwards whether the directory as a whole
supports the reported result: nothing edited, nothing missing, the preregistered order kept, every test set evaluated
once per seed, the selection and every decision reproducible from the raw numbers. It trains nothing, applies no model
and writes nothing. It cannot tell a directory that was fabricated as a whole (protocol section 5a, "unattested").
"""
from __future__ import annotations

__all__ = ["verify_run"]

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

import phase1_protocol_hex_v3 as pp
import phase1_run_hex_v3 as pr

_CLOCK_TOLERANCE_S = 1.0


def verify_run(directory: Any) -> Dict[str, Any]:
    """``{"problems": [...], "complete": bool, "steps": int, "decisions_recomputed": int, ...}``; reads only."""
    root = Path(directory).resolve()
    if not (root / "plan.json").exists():
        raise pr.Phase1RunError(f"{root} holds no plan.json")
    problems: List[str] = []
    frozen = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    raw = frozen["plan"]
    registered = raw["mode"] == "registered"
    if registered and raw != pr.registered_plan().canonical():
        problems.append("plan.json is not the preregistered plan")
    if registered and not pp.is_approved(frozen["preregistration"]["status"]):
        problems.append(f"the run started under status {frozen['preregistration']['status']}")
    if registered and frozen["data"] != pr.T1Data.kind:
        problems.append(f"the run used {frozen['data']} data")
    if registered and frozen["worktree_dirty"]:
        problems.append("the run started with uncommitted code")
    plan_sha256 = hashlib.sha256(pr._json_bytes(frozen)).hexdigest()
    ledger = pr.Phase1Run(root, pr.rehearsal_plan())  # for ``events`` alone
    revisions = {frozen["git_sha"], *(row["git_sha"] for row in ledger.events("deviation"))}

    steps: Dict[str, Any] = {}
    for path in sorted((root / "steps").rglob("*.json")):
        name = path.relative_to(root / "steps").with_suffix("").as_posix()
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
            steps[name] = body["result"]
            digest = hashlib.sha256(pr._json_bytes(body["result"])).hexdigest()
        except (ValueError, KeyError, TypeError) as exc:
            problems.append(f"{name}: unreadable ({type(exc).__name__})")
            continue
        if digest != body.get("result_sha256"):
            problems.append(f"{name}: edited after it was written")
        if (body.get("step"), body.get("plan_sha256"), body.get("mode")) != (name, plan_sha256, raw["mode"]):
            problems.append(f"{name}: belongs to another plan, step or mode")
        if body.get("git_sha") not in revisions:
            problems.append(f"{name}: computed by revision {body.get('git_sha')}, which the run does not record")

    if "finished" in steps:
        problems += [f"{name}: missing" for name in pr.stored_step_names(raw) if name not in steps]
    grid = [g["name"] for g in raw["grid"]]
    seeds, pairs = raw["final_seeds"], [(t, n) for t, n in raw["pairs"]]
    problems += _order(ledger, steps, raw)
    problems += _selection(steps, grid)
    problems += _weights(root, steps, seeds)
    problems += _manifest(root, steps)
    problems += _latency(steps, raw)
    recomputed = 0
    for test_set, n in pairs:
        key = f"{test_set}_n{n}"
        if registered and f"decision/{key}" in steps:
            found = _decision(steps, test_set, n, seeds)
            problems += found
            recomputed += not found
    if registered and "ood_loss" in steps:
        problems += _ood_loss(steps, seeds, pairs)
    return {"mode": raw["mode"], "problems": problems, "complete": "finished" in steps, "steps": len(steps),
            "decisions_recomputed": recomputed, "deviations": len(revisions) - 1}


def _order(ledger: pr.Phase1Run, steps: Dict[str, Any], raw: Dict[str, Any]) -> List[str]:
    """Test sets after all training and the selection, one evaluation per seed, budgets, a clock that runs forward."""
    out = []
    path = ledger.dir / "ledger.jsonl"
    if not path.exists():
        return ["ledger.jsonl is missing"]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if _is_json(line)]
    starts = [(i, row["step"]) for i, row in enumerate(rows) if row["event"] == "step_started"]
    before = [i for i, name in starts if name == "selection" or name.startswith("train/")]
    tests = [i for i, name in starts if name.startswith("test/")]
    if tests and before and min(tests) < max(before):
        out.append("a test set was evaluated before the training and the selection had ended")
    for name in sorted(set(steps) - {step for _, step in starts}):
        out.append(f"{name}: no start in the ledger")
    finished = [row["step"] for row in rows if row["event"] == "step_finished"]
    for name in sorted({s for s in finished if finished.count(s) > 1}):
        out.append(f"{name}: finished more than once")
    times = [row["time"] for row in rows]
    if any(b < a - _CLOCK_TOLERANCE_S for a, b in zip(times, times[1:])):
        out.append("the system clock was set back during the run; budgets and durations are not reliable")
    for phase, kinds in (("training", ("train/",)), ("measurement", ("test/", "latency", "baseline/", "comparator/"))):
        begun = [row["time"] for row in rows if row["event"] == f"{phase}_started"]
        late = [row["step"] for row in rows if begun and row["event"] == "step_started"
                and row["step"].startswith(kinds) and row["time"] - begun[0] > raw[f"{phase}_budget_s"] + 1.0]
        if late:
            out.append(f"started after the {phase} budget: {late}")
    return out


def _is_json(line: str) -> bool:
    try:
        return isinstance(json.loads(line), dict)
    except ValueError:
        return False  # a line that a crash cut off


def _selection(steps: Dict[str, Any], grid: List[str]) -> List[str]:
    if "selection" not in steps:
        return []
    runs = [steps.get(f"train/{name}") for name in grid]
    if None in runs:
        return ["selection: a grid configuration has no result"]
    finished = [r for r in runs if r["status"] == "finished"]
    best = min(finished, key=lambda r: r["val_mean_rel_l2"])["grid_entry"] if finished else None
    if best != steps["selection"]["selected"]:
        return [f"selection: the validation errors select {best}, the run used {steps['selection']['selected']}"]
    wrong = [name for name, r in steps.items() if name.startswith("train/final_") and r["grid_entry"] != best]
    return [f"{name}: trained another configuration than the selected one" for name in wrong]


def _weights(root: Path, steps: Dict[str, Any], seeds: List[int]) -> List[str]:
    out = []
    for seed in seeds:
        result = steps.get(f"train/final_seed{seed}")
        if not result or result["status"] != "finished":
            continue
        path = root / "weights" / result["weights"]
        if not path.exists():
            out.append(f"weights of seed {seed} are missing")
            continue
        try:
            same = pr._state_sha256(torch.load(path, map_location="cpu", weights_only=True)) == result["weights_sha256"]
        except (RuntimeError, EOFError, ValueError, OSError, pickle.UnpicklingError):
            same = False
        if not same:
            out.append(f"weights of seed {seed} are not the ones training wrote")
    return out


def _manifest(root: Path, steps: Dict[str, Any]) -> List[str]:
    if "manifest" not in steps:
        return []
    try:
        manifest = pp._verified_run_manifest(steps["manifest"])
    except (ValueError, TypeError) as exc:
        return [f"manifest: {exc}"]
    out = []
    for name, digest in manifest["result_digests"].items():
        path = root / "steps" / f"{name}.json"
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            out.append(f"manifest: {name} is missing or not the file the manifest names")
    if manifest["datasets"] != steps.get("data", {}).get("datasets"):
        out.append("manifest: other dataset digests than the ones frozen before training")
    return out


def _latency(steps: Dict[str, Any], raw: Dict[str, Any]) -> List[str]:
    """GINO's latency names the inputs it was timed on: the first ones of the test set, as registered."""
    out, count = [], raw["timed_samples"]
    for key in (f"{t}_n{n}" for t, n in raw["pairs"]):
        timed, test = steps.get(f"latency/{key}"), steps.get(f"test/{key}_seed{raw['final_seeds'][0]}")
        if timed is not None and (test is None or len(timed["times_s"]) != count
                                  or timed.get("sample_ids") != test["sample_ids"][:count]):
            out.append(f"latency/{key}: not timed on the first {count} inputs of the test set")
    return out


def _decision(steps: Dict[str, Any], test_set: str, n: int, seeds: List[int]) -> List[str]:
    key = f"{test_set}_n{n}"
    try:
        tests = [steps[f"test/{key}_seed{s}"] for s in seeds]
        if any(t["sample_ids"] != tests[0]["sample_ids"] for t in tests):
            return [f"decision/{key}: the seeds were not evaluated on the same samples"]
        pp.verify_preregistered_decision(
            steps[f"decision/{key}"]["record"], test_set=test_set, n=n,
            errors=np.array([t["rel_l2"] for t in tests]), sample_ids=tests[0]["sample_ids"], seeds=list(seeds),
            run_manifest=steps["manifest"], gino_latency_times_s=np.array(steps[f"latency/{key}"]["times_s"]),
            baseline_curve=tuple(pp.CostAccuracyPoint(**{**p, "wall_time_ci_s": tuple(p["wall_time_ci_s"])})
                                 for p in steps[f"baseline/{key}"]))
    except KeyError as exc:
        return [f"decision/{key}: {exc} is missing"]
    except (ValueError, TypeError) as exc:
        return [f"decision/{key}: {exc}"]
    return []


def _ood_loss(steps: Dict[str, Any], seeds: List[int], pairs: List[Any]) -> List[str]:
    def table(key: str) -> Any:
        rows = [steps[f"test/{key}_seed{s}"] for s in seeds]
        return np.array([r["rel_l2"] for r in rows]), rows[0]["sample_ids"]

    needed = [f"test/{t}_n{n}_seed{s}" for t, n in pairs for s in seeds]
    if any(name not in steps for name in needed):
        return ["ood_loss: test results are missing"]
    reference, ids = table("id_n32")
    out = []
    for test_set, n in pairs:
        if test_set == "id":
            continue
        shifted, shifted_ids = table(f"{test_set}_n{n}")
        again = pp.ood_loss(reference, shifted, reference_ids=ids, shifted_ids=shifted_ids)
        if json.loads(json.dumps(again)) != steps["ood_loss"].get(f"{test_set}_n{n}"):
            out.append(f"ood_loss: {test_set} N={n} does not follow from the test errors")
    return out
