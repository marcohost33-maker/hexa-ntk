#!/usr/bin/env python3
"""rel_h1 of T1 before and after 2026-12-29, both against exact arithmetic (HEAT_OPERATOR_TASK_v1 section 3).

``before`` is the former evaluation, copied here: sqrt(-A v . (L_h v)) with a band of 64 eps max(1, |energy|).
``after`` is the edge sum of src/toolkit/heat_operator_task_hex_v3.py. The exact value takes the same binary64
error p - t and truth t and sums the squared edge differences as fractions.

A  Crank-Nicolson predictions on the T1 lattices: does the change move a number of the study?
B  Torus, prediction = truth + constant: how often is it refused, how large is the noise?
C  The same field at scales from 1e-300 to 1e300.

Synthetic fields only; no model, no training, no test set of the study.
Usage: python scripts/oracles/h1_seminorm_rounding_oracle.py [--out JSON]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

TOOLKIT = Path(__file__).resolve().parents[2] / "src" / "toolkit"
sys.path.insert(0, str(TOOLKIT))

import heat_operator_task_hex_v3 as task  # noqa: E402
from hex_fv_solver_hex_v3 import HexLattice, apply_hex_laplacian  # noqa: E402

SEED = 20261229
OFFSETS = (1.0, 0.1, 0.5, 3.0, 10.0, 300.0, -0.7, 1e-3)
SCALES = (1e-300, 1e-170, 1e-162, 1e-160, 1e-155, 1e-100, 1.0, 1e100, 1e150, 1e160, 1e300)


def before(pred: np.ndarray, truth: np.ndarray, lattice: HexLattice) -> float:
    def seminorm(v: np.ndarray) -> float:
        energy = -lattice.cell_area * float(v @ apply_hex_laplacian(v, lattice))
        if not math.isfinite(energy):
            raise ValueError("discrete H1 energy must be finite")
        if energy < -64.0 * np.finfo(np.float64).eps * max(1.0, abs(energy)):
            raise ValueError("discrete H1 energy must be non-negative")
        return math.sqrt(max(energy, 0.0))

    denominator = seminorm(truth)
    if denominator <= 0.0:
        raise ValueError("H1 seminorm of the truth is zero")
    return seminorm(pred - truth) / denominator


def after(pred: np.ndarray, truth: np.ndarray, lattice: HexLattice) -> float:
    return float(task.relative_h1_seminorm(pred, truth, lattice)[0])


def exact(pred: np.ndarray, truth: np.ndarray, lattice: HexLattice) -> float:
    def energy(v: np.ndarray) -> Fraction:
        values = [Fraction(x) for x in v.tolist()]
        return sum(((values[i] - (values[j] if j >= 0 else 0)) ** 2
                    for i, row in enumerate(lattice.neighbors.tolist()) for j in row if j < 0 or j > i), Fraction(0))

    return math.sqrt(energy(pred - truth) / energy(truth))


def attempt(metric: Callable[..., float], *args: Any) -> Optional[float]:
    with np.errstate(all="ignore"):
        try:
            return metric(*args)
        except ValueError:
            return None


def study_lattices() -> List[Dict[str, Any]]:
    out = []
    for domain in ("triangle_dirichlet", "torus_periodic"):
        config = task.HeatOperatorTaskConfig(domain=domain)
        for n in (16, 32, 64):
            data = task.generate_dataset(config, n=n, sample_ids=range(3), dataset_seed=SEED)
            worst = {"before": 0.0, "after": 0.0}
            smallest = math.inf
            for u0, truth in zip(data["u0"], data["uT"]):
                for steps in (2, 8, 32):
                    pred, _ = task.mechanistic_baseline(config, u0, data["lattice"], steps=steps)
                    reference = exact(pred, truth, data["lattice"])
                    smallest = min(smallest, reference)
                    for name, metric in (("before", before), ("after", after)):
                        value = metric(pred, truth, data["lattice"])
                        worst[name] = max(worst[name], abs(value / reference - 1.0))
            out.append({"domain": domain, "n": n, "cases": 9, "smallest_rel_h1": smallest,
                        "worst_relative_error_before": worst["before"], "worst_relative_error_after": worst["after"]})
    return out


def constant_offsets() -> List[Dict[str, Any]]:
    config = task.HeatOperatorTaskConfig(domain="torus_periodic")
    out = []
    for n in (16, 32, 64):
        data = task.generate_dataset(config, n=n, sample_ids=range(8), dataset_seed=SEED)
        row: Dict[str, Any] = {"n": n, "cases": 8 * len(OFFSETS)}
        for name, metric in (("before", before), ("after", after)):
            values = [attempt(metric, truth + c, truth, data["lattice"]) for truth in data["uT"] for c in OFFSETS]
            row[f"refused_{name}"] = sum(v is None for v in values)
            row[f"largest_{name}"] = max(v for v in values if v is not None)
        row["largest_exact"] = max(exact(t + c, t, data["lattice"]) for t in data["uT"][:2] for c in OFFSETS)
        out.append(row)
    return out


def scales() -> List[Dict[str, Any]]:
    config = task.HeatOperatorTaskConfig()
    data = task.generate_dataset(config, n=16, sample_ids=[0], dataset_seed=SEED)
    truth = data["uT"][0]
    return [{"scale": s, **{name: attempt(metric, 1.01 * (s * truth), s * truth, data["lattice"])
                            for name, metric in (("before", before), ("after", after))}} for s in SCALES]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = (TOOLKIT / "heat_operator_task_hex_v3.py").read_bytes().replace(b"\r\n", b"\n")
    report = {
        "schema": "hexantk_h1_seminorm_rounding_v1",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(), "seed": SEED,
        "A_study_lattices": study_lattices(), "B_constant_offset_torus": constant_offsets(), "C_scales": scales(),
    }
    ok = (all(r["worst_relative_error_after"] < 1e-14 for r in report["A_study_lattices"])
          and all(r["refused_after"] == 0 and r["largest_after"] < 1e-12 for r in report["B_constant_offset_torus"])
          and all(r["after"] is not None and abs(r["after"] - 0.01) < 1e-13 for r in report["C_scales"]))
    report["passed"] = ok
    text = json.dumps(report, indent=1, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    print(f"[H1-ROUNDING] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
