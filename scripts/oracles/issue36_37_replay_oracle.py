#!/usr/bin/env python3
"""Replay of the evidence for issues #36 and #37 (2026-09-25), whose scripts never reached the repository (#40 P3-4).

Reads both states from the history of ``main``: OLD = 6929097 (tests only, code before the fix) and NEW = ff4041c.

differential  valid inputs give the same result in both states: 400 random ``save_best_model_checkpoint``
              sequences (saved, reason, best value, epoch in the file) and 200 random trajectory splits.
controls      one invalid input per issue on which the two states must differ, so that the comparison can see a change.
mutants       the eleven mutants M1..M10 of the log, rebuilt from its one-line descriptions, against the
              three test classes of the fix at NEW; the same classes against the code of OLD.

The sequences are new: the log names the seed and the ranges, not the sampler. Equal counts of saved checkpoints
are therefore not expected, equal results of the two states are.
Needs the full history (``git fetch --unshallow``) and torch. Usage: python scripts/oracles/issue36_37_replay_oracle.py
[--jobs N] [--out JSON]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[2]
OLD, NEW = "6929097", "ff4041c"
CK, DS, RU = "checkpoint_integration_hex_v3.py", "dataset_split_hex_v3.py", "runner_hex_v3.py"

# Runs inside one state; both states get the same bytes on stdin and must print the same bytes.
WORKER = r'''
import json, random, sys, tempfile
from fractions import Fraction
import torch
from checkpoint_integration_hex_v3 import BestCheckpointPolicy, CheckpointIntegrationManager
from dataset_split_hex_v3 import split_dataset_by_trajectory

rng, out = random.Random(20260925), []
model = torch.nn.Linear(1, 1)
kinds = {"float": float, "int": lambda v: int(v * 8), "Fraction": Fraction, "Tensor": lambda v: torch.tensor(v)}

def bits(value):
    return None if value is None else float(value).hex()

for case in range(400):
    kind = rng.choice(sorted(kinds))
    with tempfile.TemporaryDirectory() as root:
        policy = BestCheckpointPolicy(mode=rng.choice(("min", "max")), min_delta=rng.choice((0.0, 0.01, 0.5)))
        manager = CheckpointIntegrationManager(root, is_main_process=rng.random() < 0.8, best_policy=policy)
        steps = []
        for epoch in range(rng.randint(2, 7)):
            value = kinds[kind](rng.randint(-64, 64) / 16 if rng.random() < 0.5 else rng.uniform(-4, 4))
            r = manager.save_best_model_checkpoint(model=model, metric_value=value, metric_name="m", epoch=epoch)
            stored = None
            if r["saved"]:
                extra = torch.load(manager.best_model_path, weights_only=False)["extra"]
                stored = [extra["epoch"], bits(extra["metric_value"])]
            steps.append([r["saved"], r["reason"], bits(manager.best_metric_value), stored])
    out.append([kind, steps])

class Samples(list):
    samples = property(list)

def split(samples, **options):
    parts = split_dataset_by_trajectory(Samples(samples), val_fraction=0.25, **options)
    return [list(p.sample_indices) for p in parts]

for case in range(200):
    kind, by_dt = rng.choice(("int", "float", "Tensor")), rng.random() < 0.5
    make = {"int": int, "float": float, "Tensor": lambda v: torch.tensor(v)}[kind]
    data = [{"trajectory_id": make(rng.randint(0, 11)), "dt": rng.choice((0.1, 0.2))}
            for _ in range(rng.randint(24, 60))]
    out.append([kind, by_dt, split(data, seed=case, group_by_dt=by_dt)])

def outcome(call):
    try:
        return call()
    except Exception as exc:
        return type(exc).__name__

def nan_best():
    with tempfile.TemporaryDirectory() as root:
        m = CheckpointIntegrationManager(root)
        m.save_best_model_checkpoint(model=model, metric_value=float("nan"), metric_name="m", epoch=0)
        return m.save_best_model_checkpoint(model=model, metric_value=0.5, metric_name="m", epoch=1)["saved"]

ids = [{"trajectory_id": v} for v in (1.5, 1.7, 2.0, 3.0, 4.0)]
controls = {"nan_as_best_metric": outcome(nan_best),
            "non_integral_trajectory_id": outcome(lambda: split(ids, seed=0) and "accepted")}
print(json.dumps({"cases": out, "controls": controls}, sort_keys=True))
'''

MUTANTS: Tuple[Tuple[str, str, str, str], ...] = (
    ("M1", DS,
     "        # int(inf) -> OverflowError, int(nan) -> ValueError.\n        raise ValueError(message) from exc\n",
     "        raise ValueError(message) from None\n"),
    ("M2", DS, "    if isinstance(value, (numbers.Real, Decimal)) and trajectory_id != value:\n", "    if False:\n"),
    ("M3", DS, "    except (OverflowError, ValueError) as exc:\n        # int(inf)",
     "    except OverflowError as exc:\n        # int(inf)"),
    ("M4", DS, "            raise ValueError(\"Sample 'trajectory_id' tensor must be scalar-like\")\n        value",
     "            pass\n        value"),
    ("M5", CK, "    if not math.isfinite(result):\n", "    if False:\n"),
    ("M6", CK, "(10**400, Fraction(10**400)).\n        raise ValueError(message) from exc\n",
     "(10**400, Fraction(10**400)).\n        raise ValueError(message) from None\n"),
    ("M7a", CK, "never be saved.\n        self.best_metric_value = metric\n", "never be saved.\n"),
    ("M7b", CK, "        AtomicCheckpointWriter.save_model_state_dict_atomic(\n            self.best_model_path,\n",
     "        self.best_metric_value = metric\n        AtomicCheckpointWriter.save_model_state_dict_atomic(\n"
     "            self.best_model_path,\n"),
    ("M8", CK, "        if not self.is_main_process:\n            self.best_metric_value = metric\n",
     "        if not self.is_main_process:\n"),
    ("M9", RU, "        if _is_non_finite_metric(metric_value):\n", "        if False:\n"),
    ("M10", RU, "    except (TypeError, ValueError, OverflowError):\n        return False\n",
     "    except (TypeError, ValueError, OverflowError):\n        return True\n"),
)

# The three classes the log ran; failures it recorded for the old code and for each mutant.
CLASSES = ("test_dataset_split_hex_v3.TestSplitValidation", "test_checkpoint_integration_hex_v3.TestBestMetricContract",
           "test_runner_hex_v3.TestNonFiniteValidationMetric")
RECORDED = {"old code": 33, "M1": 6, "M2": 5, "M3": 2, "M4": 1, "M5": 10, "M6": 2, "M7a": 10, "M7b": 1, "M8": 1,
            "M9": 4, "M10": 1}


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, encoding="utf-8").stdout


def export(revision: str, target: Path) -> Path:
    """The toolkit of ``revision`` as plain files; the engine too, which some modules load by path."""
    for name in git("ls-tree", "-r", "--name-only", revision, "src").splitlines():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(git("show", f"{revision}:{name}"), encoding="utf-8", newline="\n")
    return target / "src" / "toolkit"


def python(cwd: Path, *args: str, **kwargs: Any) -> "subprocess.CompletedProcess[str]":
    env = {**os.environ, "PYTHONPATH": str(cwd), "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, encoding="utf-8",
                          timeout=600, **kwargs)


def results(toolkit: Path) -> Dict[str, Any]:
    done = python(toolkit, "-", input=WORKER)
    if done.returncode:
        raise RuntimeError(done.stderr)
    return json.loads(done.stdout)


def run_mutant(mutant: Tuple[str, str, str, str], scratch: Path, revision: str = NEW) -> Dict[str, Any]:
    name, file, original, replacement = mutant
    toolkit = export(revision, scratch / name)
    if file:
        source = (toolkit / file).read_text(encoding="utf-8")
        if source.count(original) != 1:
            raise RuntimeError(f"{name}: {source.count(original)} sites instead of one")
        (toolkit / file).write_text(source.replace(original, replacement), encoding="utf-8", newline="\n")
    done = python(toolkit, "-m", "unittest", *CLASSES)
    ran = re.search(r"^Ran (\d+) tests", done.stderr, re.M)
    if ran is None or "unittest.loader._FailedTest" in done.stderr:
        raise RuntimeError(f"{name}: the tests did not load\n{done.stderr}")
    last = done.stderr.strip().splitlines()[-1]
    return {"name": name, "tests": int(ran[1]), "red": done.returncode != 0, "result": last,
            "failed": sum(int(n) for n in re.findall(r"(?:failures|errors)=(\d+)", last)),
            "failed_in_the_log": RECORDED.get(name, 0)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for revision in (OLD, NEW):
        if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{revision}^{{commit}}"],
                          capture_output=True).returncode:
            print(f"[REPLAY-36-37] ERROR: commit {revision} is not in this clone; git fetch --unshallow origin")
            return 2
    with tempfile.TemporaryDirectory() as tmp, concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        scratch = Path(tmp)
        states = [pool.submit(lambda r=r: results(export(r, scratch / r))) for r in (OLD, NEW)]
        probes = [pool.submit(run_mutant, ("old code", "", "", ""), scratch, OLD)]
        probes += [pool.submit(run_mutant, m, scratch) for m in (("new code", "", "", ""), *MUTANTS)]
        old, new = (s.result() for s in states)
        red, green, *mutants = (p.result() for p in probes)
    checkpoints = [c for c in new["cases"] if len(c) == 2]
    steps = [s for _, sequence in checkpoints for s in sequence]
    splits = [c for c in new["cases"] if len(c) == 3]
    report = {
        "schema": "hexantk_issue36_37_replay_v1",
        "old": git("rev-parse", OLD).strip(), "new": git("rev-parse", NEW).strip(), "python": platform.python_version(),
        "differential": {
            "cases": len(new["cases"]), "equal": sum(a == b for a, b in zip(old["cases"], new["cases"], strict=True)),
            "save_best_calls": len(steps), "saved": sum(s[0] for s in steps),
            "splits": len(splits)},
        "controls": {name: {"old": old["controls"][name], "new": new["controls"][name]} for name in new["controls"]},
        "test_classes": CLASSES, "old_code": red, "new_code": green, "mutants": mutants,
    }
    ok = (report["differential"]["equal"] == len(new["cases"]) == 600 and red["red"] and not green["red"]
          and all(m["red"] and m["tests"] == green["tests"] for m in mutants)
          and all(c["old"] != c["new"] for c in report["controls"].values()))
    report["passed"] = ok
    text = json.dumps(report, indent=1) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    print(f"[REPLAY-36-37] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
