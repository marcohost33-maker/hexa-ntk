#!/usr/bin/env python3
"""Neumann layer (spec/HEX_NEUMANN_v1.md): verification, and what a boundary-condition shift of T1 can measure.

A  Complete discrete spectrum: the closed-form modes with m + n <= N are all eigenvectors of L; the eigenvalues
   of the assembled matrix are compared one by one with the closed form.
B  Second order for a variable coefficient whose normal derivative is not zero (u - div(kappa grad u) = f).
C  Crank-Nicolson against the exact semi-discrete solution (all modes of the lattice), and conservation.
D  The boundary shift. The same u0 (T1 fields: Dirichlet eigenfunctions) is evolved with zero boundary values
   (u_D, closed form) and with no flux (u_N, cosine expansion on N = 32, 64, 128, extrapolated). A model whose
   input is u0 and the nodes returns ONE field p for both. By the triangle inequality, per sample,

       |p - u_D| + |p - u_N| >= |u_D - u_N| = d,

   so a model exact on Dirichlet has the relative error d / |u_N| on Neumann, and no p has both relative errors
   below d / (|u_D| + |u_N|) (attained on the segment between the two solutions).
   That is a bound per sample. The study scores the MEAN of each test set, and a model may favour one equation on
   some samples and the other on others: the bound for the larger of the two means is lower (smallest_worst_mean).
E  The registered torus axis. The input is again the nodes and u0, without the periodic identification. The same
   torus fields on the same nodes are evolved periodically (the truth of T1), and on the rectangle [0, 1] x
   [0, sqrt(3)/2] with no flux and with zero boundary values, all three in closed form.

Synthetic samples (their own seed); no model, no training, no registered test set.
Usage: python scripts/oracles/neumann_boundary_shift_oracle.py [--out JSON]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

TOOLKIT = Path(__file__).resolve().parents[2] / "src" / "toolkit"
sys.path.insert(0, str(TOOLKIT))

import heat_operator_task_hex_v3 as task  # noqa: E402
import hex_neumann_hex_v3 as nm  # noqa: E402
from hex_fv_solver_hex_v3 import torus_hex_lattice  # noqa: E402

SEED = 20261229
SAMPLES = 1000
N = 32
LEVELS = (32, 64, 128)
TIMES = (0.0025, 0.005, 0.01, 0.02, 0.04)
#: Modes with exp(-lambda T) below this are left out of the expansion of u(T).
CUTOFF = 1e-12
SOURCES = ("src/toolkit/hex_neumann_hex_v3.py", "src/toolkit/hex_fv_solver_hex_v3.py",
           "src/toolkit/heat_operator_task_hex_v3.py", "src/toolkit/reference_case_hex_v3.py",
           "scripts/oracles/neumann_boundary_shift_oracle.py")


def modes_up_to(level: int, bound: float = math.inf) -> List[nm.NeumannMode]:
    """One mode per independent function: m <= n, m + n <= level, eigenvalue <= bound."""
    found = [nm.NeumannMode(m, n, parity) for m in range(level // 2 + 1) for n in range(m, level - m + 1)
             for parity in (("cos",) if m == n else ("cos", "sin"))]
    return [mode for mode in found if mode.eigenvalue <= bound]


def dense(lattice: nm.NeumannTriangleLattice, kappa: Any = 1.0) -> np.ndarray:
    diag, off = nm.assemble_neumann_operator(lattice, kappa)
    matrix = np.diag(diag)
    for slot in range(6):
        rows = np.nonzero(lattice.neighbors[:, slot] >= 0)[0]
        matrix[rows, lattice.neighbors[rows, slot]] += off[rows, slot]
    return matrix


def spectrum(level: int) -> Dict[str, Any]:
    lattice = nm.neumann_triangle_lattice(level)
    root = np.sqrt(lattice.cell_sixths / 6.0)
    # Similar to the symmetric D^(1/2) L D^(-1/2), so eigvalsh applies.
    symmetric = root[:, None] * dense(lattice) / root[None, :]
    computed = np.sort(np.linalg.eigvalsh(-0.5 * (symmetric + symmetric.T)))
    modes = modes_up_to(level)
    closed = np.sort([mode.discrete_eigenvalue(lattice.h) for mode in modes])
    residual = max(float(np.max(np.abs(nm.apply_neumann_laplacian(phi, lattice) + lam * phi)))
                   for phi, lam in ((mode.evaluate(lattice.coords), mode.discrete_eigenvalue(lattice.h))
                                    for mode in modes))
    return {"n": level, "nodes": lattice.num_nodes, "modes": len(modes),
            "eigenvalue_error": float(np.max(np.abs(computed - closed)) / closed[-1]),
            "eigenvector_residual": residual / float(closed[-1])}


def manufactured_errors(levels: Sequence[int]) -> List[Dict[str, float]]:
    parts = ((1.0, nm.NeumannMode(1, 0)), (0.5, nm.NeumannMode(1, 2, "sin")), (0.3, nm.NeumannMode(2, 2)))

    def kappa(x: np.ndarray) -> np.ndarray:
        return 1.0 + 0.3 * np.sin(2.0 * x[:, 0]) + 0.2 * x[:, 1]

    out = []
    for level in levels:
        lattice = nm.neumann_triangle_lattice(level)
        x = lattice.coords
        u = sum(a * mode.evaluate(x) for a, mode in parts)
        grad = sum(a * mode.gradient(x) for a, mode in parts)
        laplace = sum(-a * mode.eigenvalue * mode.evaluate(x) for a, mode in parts)
        grad_kappa = np.stack([0.6 * np.cos(2.0 * x[:, 0]), np.full(len(x), 0.2)], axis=1)
        f = u - (grad_kappa * grad).sum(axis=1) - kappa(x) * laplace
        error = np.linalg.solve(np.eye(len(x)) - dense(lattice, nm.neumann_edge_conductances(lattice, kappa)), f) - u
        out.append({"n": level, "l2": math.sqrt(float(lattice.cell_areas @ error**2)),
                    "max": float(np.max(np.abs(error)))})
    for coarse, fine in zip(out, out[1:]):
        for norm in ("l2", "max"):
            fine[f"order_{norm}"] = math.log(coarse[norm] / fine[norm]) / math.log(fine["n"] / coarse["n"])
    return out


def dirichlet_fields(coefficients: np.ndarray, coords: np.ndarray, t: float) -> np.ndarray:
    """sum a_i exp(-lambda_i t) phi_i at any points, shape (S, M)."""
    basis = task.mode_basis(task.HeatOperatorTaskConfig())
    values = np.stack([mode.evaluate(coords) for mode in basis])
    decay = np.exp(-np.array([mode.eigenvalue for mode in basis]) * t)
    return (coefficients * decay) @ values


def neumann_solution(u0: np.ndarray, level: int, times: Sequence[float], out_coords: np.ndarray, *,
                     semi_discrete: bool = False) -> np.ndarray:
    """No-flux solution of the fields u0 (S, nodes of ``level``) at ``out_coords``, shape (T, S, K)."""
    lattice = nm.neumann_triangle_lattice(level)
    phi = lattice.cell_sixths / 6.0
    out = np.zeros((len(times), u0.shape[0], out_coords.shape[0]))
    bound = math.inf if semi_discrete else -math.log(CUTOFF) / min(times)
    for mode in modes_up_to(level, bound):
        values = mode.evaluate(lattice.coords)
        a = u0 @ (phi * values) / float(phi @ values**2)
        lam = mode.discrete_eigenvalue(lattice.h) if semi_discrete else mode.eigenvalue
        decay = np.exp(-lam * np.asarray(times))
        out += decay[:, None, None] * np.outer(a, mode.evaluate(out_coords))[None]
    return out


def sample_block() -> np.ndarray:
    config = task.HeatOperatorTaskConfig()
    return np.stack([task.sample_coefficients(config, SEED, k) for k in range(SAMPLES)])


def crank_nicolson_check(coefficients: np.ndarray) -> Dict[str, Any]:
    lattice = nm.neumann_triangle_lattice(N)
    t = task.HeatOperatorTaskConfig().t_final
    u0 = dirichlet_fields(coefficients[:1], lattice.coords, 0.0)
    exact = neumann_solution(u0, N, (t,), lattice.coords, semi_discrete=True)[0, 0]
    before = nm.cell_integral(u0[0], lattice)
    # The residual r = b - A x of a step changes the integral by cell area * sum(r) <= cell area * sqrt(M) |r|, and
    # |r| <= relative residual * |b|. For dt/2 * |L| <= 2 (Gershgorin, |L| <= 12 w = 8 / h^2) the norm of b is at most
    # the cell-weighted norm of u0. Conservation is therefore exact up to the CG tolerance, not up to rounding.
    weighted_norm = math.sqrt(float((lattice.cell_sixths / 6.0) @ u0[0] ** 2))
    cell_area = math.sqrt(3.0) / 2.0 * lattice.h**2
    rows = []
    for steps in (32, 64, 128, 256):
        if 0.5 * t / steps * 8.0 * N**2 > 2.0:
            raise ValueError("the bound on the integral needs a smaller time step")
        u, info = nm.neumann_crank_nicolson_heat(u0[0], lattice, kappa=1.0, dt=t / steps, steps=steps)
        rows.append({"steps": steps, "relative_l2": float(np.linalg.norm(u - exact) / np.linalg.norm(exact)),
                     "integral_drift": abs(nm.cell_integral(u, lattice) - before),
                     "integral_drift_bound": steps * cell_area * math.sqrt(lattice.num_nodes)
                     * info["max_relative_residual"] * weighted_norm,
                     "cg_iterations": info["cg_iterations"]})
    for coarse, fine in zip(rows, rows[1:]):
        fine["order"] = math.log2(coarse["relative_l2"] / fine["relative_l2"])
    return {"n": N, "t_final": t, "integral": before, "rows": rows}


def summary(values: np.ndarray) -> Dict[str, float]:
    low, median, high = np.quantile(values, [0.05, 0.5, 0.95])
    return {"min": float(values.min()), "q05": float(low), "median": float(median), "mean": float(values.mean()),
            "standard_error": float(values.std(ddof=1) / math.sqrt(values.size)),
            "q95": float(high), "max": float(values.max())}


def smallest_worst_mean(only_a: np.ndarray, only_b: np.ndarray) -> Dict[str, float]:
    """min over all models of max(mean error on A, mean error on B), with its proof.

    A model exact on B has the errors ``only_a`` on A, one exact on A has ``only_b`` on B. Per sample the best trades
    are (s only_a, (1 - s) only_b), 0 <= s <= 1. ``value`` is the error of one such model; ``certificate`` is the
    lower bound mean(min(q only_a, (1 - q) only_b)) for one weight q, valid for every model. Equal: optimal.
    """
    order = np.argsort(only_a / only_b, kind="stable")
    a, b = only_a[order], only_b[order]
    # The first k samples are solved for B (error a on A), the others for A (error b on B).
    on_a = np.concatenate([[0.0], np.cumsum(a)])
    on_b = np.concatenate([[0.0], np.cumsum(b[::-1])])[::-1]
    k = int(np.nonzero(on_a >= on_b)[0][0]) - 1
    share = (on_b[k] - on_a[k]) / (a[k] + b[k])
    value = max(on_a[k] + share * a[k], on_b[k] - share * b[k]) / a.size
    q = b[k] / (a[k] + b[k])
    return {"value": float(value), "certificate": float(np.minimum(q * only_a, (1.0 - q) * only_b).mean())}


def compare(u_a: np.ndarray, u_b: np.ndarray) -> Dict[str, Any]:
    """Two solutions of one input, shape (S, K): errors of a model that returns one field for both."""
    d, norm_a, norm_b = (np.linalg.norm(v, axis=1) for v in (u_a - u_b, u_a, u_b))
    bound = d / (norm_a + norm_b)
    midpoint = (norm_b[:, None] * u_a + norm_a[:, None] * u_b) / (norm_a + norm_b)[:, None]
    attained = np.maximum(np.linalg.norm(midpoint - u_a, axis=1) / norm_a,
                          np.linalg.norm(midpoint - u_b, axis=1) / norm_b)
    return {"exact_on_a_error_on_b": summary(d / norm_b), "exact_on_b_error_on_a": summary(d / norm_a),
            "worst_of_both_per_sample": summary(bound),
            "worst_of_both_means": smallest_worst_mean(d / norm_a, d / norm_b),
            "bound_attained_to": float(np.max(np.abs(attained - bound)))}


def interval_heat(frequency: int, kind: str, wall: str, x: np.ndarray, t: float) -> np.ndarray:
    """Heat equation on [0, 1] for cos or sin(2 pi frequency x), with ``wall`` "periodic", "no_flux" or "zero"."""
    a = 2.0 * math.pi * frequency
    if wall == "periodic" or (wall, kind) in (("no_flux", "cos"), ("zero", "sin")):   # an eigenfunction
        return math.exp(-a * a * t) * (np.cos(a * x) if kind == "cos" else np.sin(a * x))
    b = math.pi * np.arange(1, 200, 2)   # only odd half waves have a coefficient
    if wall == "no_flux":
        return np.cos(np.outer(x, b)) @ (4.0 * a / (a * a - b * b) * np.exp(-b * b * t))
    return np.sin(np.outer(x, b)) @ (4.0 * b / (b * b - a * a) * np.exp(-b * b * t))


def interval_check() -> float:
    """interval_heat against finite volumes of the interval (independent), extrapolated; largest deviation."""
    worst = 0.0
    for wall, kind in (("no_flux", "sin"), ("zero", "cos")):
        for frequency in (1, 3):
            coarse = []
            for cells in (243, 729):   # every centre of the coarse grid is a centre of the fine one
                x = (np.arange(cells) + 0.5) / cells
                beside = np.diag(np.ones(cells - 1), 1)
                matrix = beside + beside.T - 2.0 * np.eye(cells)
                matrix[0, 0] = matrix[-1, -1] = -1.0 if wall == "no_flux" else -3.0
                values, vectors = np.linalg.eigh(matrix * cells**2)
                u0 = np.sin(2.0 * math.pi * frequency * x) if kind == "sin" else np.cos(2.0 * math.pi * frequency * x)
                u = vectors @ (np.exp(values * TIMES[0]) * (vectors.T @ u0))
                coarse.append(u if cells == 243 else u[1::3])
            x = (np.arange(243) + 0.5) / 243
            extrapolated = coarse[1] + (coarse[1] - coarse[0]) / 8.0
            worst = max(worst, float(np.max(np.abs(extrapolated - interval_heat(frequency, kind, wall, x, TIMES[0])))))
    return worst


def torus_axis() -> List[Dict[str, Any]]:
    config = task.HeatOperatorTaskConfig(domain="torus_periodic")
    basis = task.mode_basis(config)
    coefficients = np.stack([task.sample_coefficients(config, SEED, k) for k in range(SAMPLES)])
    lattice = torus_hex_lattice(N)
    height = math.sqrt(3.0) / 2.0
    x, y = lattice.coords[:, 0], lattice.coords[:, 1] / height

    def fields(wall: str, t: float) -> np.ndarray:
        values = []
        for mode in basis:
            cx, sx = (interval_heat(mode.p, kind, wall, x, t) for kind in ("cos", "sin"))
            cy, sy = (interval_heat(mode.q, kind, wall, y, t / height**2) for kind in ("cos", "sin"))
            values.append(cx * cy - sx * sy if mode.parity == "cos" else sx * cy + cx * sy)
        return coefficients @ np.stack(values)

    rows = []
    for t in TIMES:
        periodic = fields("periodic", t)
        truth = np.stack([sum(c * math.exp(-mode.eigenvalue * t) * mode.evaluate(lattice.coords)
                              for c, mode in zip(row, basis)) for row in coefficients[:3]])
        rows.append({"t_final": t, "periodic_is_the_t1_truth_to": float(np.max(np.abs(periodic[:3] - truth))),
                     "a_no_flux_b_periodic": compare(fields("no_flux", t), periodic),
                     "a_zero_b_periodic": compare(fields("zero", t), periodic)})
    return rows


def boundary_shift(coefficients: np.ndarray) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    coarse = nm.neumann_triangle_lattice(N)
    points = coarse.coords[nm.interior_node_index(coarse)]
    solutions = []
    for level in LEVELS:
        u0 = dirichlet_fields(coefficients, nm.neumann_triangle_lattice(level).coords, 0.0)
        solutions.append(neumann_solution(u0, level, TIMES, points))
    # The projection of u0 has error O(h^2): the even mirror image of u0 has a kink at the boundary.
    extrapolated = [fine + (fine - rough) / 3.0 for rough, fine in zip(solutions, solutions[1:])]
    u_n = extrapolated[-1]

    def relative(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.linalg.norm(a - b, axis=2) / np.linalg.norm(b, axis=2)))

    steps = [relative(rough, fine) for rough, fine in zip(solutions, solutions[1:])]
    convergence = {"levels": list(LEVELS), "worst_relative_change": steps, "ratio": steps[0] / steps[1],
                   "worst_change_of_extrapolation": relative(extrapolated[0], extrapolated[1])}
    rows = []
    for k, t in enumerate(TIMES):
        u_d = dirichlet_fields(coefficients, points, t)
        rows.append({"t_final": t, "a_dirichlet_b_neumann": compare(u_d, u_n[k])})
    return rows, convergence


def run() -> Dict[str, Any]:
    coefficients = sample_block()
    shift, convergence = boundary_shift(coefficients)
    torus = torus_axis()
    pairs = [row["a_dirichlet_b_neumann"] for row in shift]
    pairs += [row[key] for row in torus for key in ("a_no_flux_b_periodic", "a_zero_b_periodic")]
    report = {
        "schema": "hexantk_neumann_boundary_shift_v2",
        "spectrum": [spectrum(level) for level in (3, 4, 5, 8, 16, 32)],
        "variable_kappa": manufactured_errors((8, 16, 32, 48)),
        "crank_nicolson": crank_nicolson_check(coefficients),
        "boundary_shift": {"n": N, "samples": SAMPLES, "dataset_seed": SEED, "convergence": convergence, "rows": shift},
        "torus_axis": {"n": N, "samples": SAMPLES, "dataset_seed": SEED, "interval_check": interval_check(),
                       "rows": torus},
    }
    root = TOOLKIT.parents[1]
    report["provenance"] = {
        "sha256": {name: hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                   for name in SOURCES},
        "numpy": np.__version__, "python": platform.python_version(), "machine": platform.machine()}
    cn = report["crank_nicolson"]
    report["checks"] = {
        "spectrum_complete": all(row["modes"] == row["nodes"] for row in report["spectrum"]),
        "spectrum_exact": all(max(row["eigenvalue_error"], row["eigenvector_residual"]) < 1e-12
                              for row in report["spectrum"]),
        "second_order_in_space": all(abs(row[key] - 2.0) < 0.1 for row in report["variable_kappa"][1:]
                                     for key in ("order_l2", "order_max")),
        "crank_nicolson_second_order": abs(cn["rows"][-1]["order"] - 2.0) < 0.1,
        "integral_conserved": all(row["integral_drift"] <= row["integral_drift_bound"] < 1e-8 for row in cn["rows"]),
        "reference_converged": convergence["worst_change_of_extrapolation"] < 1e-3,
        "bound_per_sample_attained": all(pair["bound_attained_to"] < 1e-12 for pair in pairs),
        "bound_of_means_optimal": all(abs(pair["worst_of_both_means"]["value"]
                                          - pair["worst_of_both_means"]["certificate"]) < 1e-12 for pair in pairs),
        "bound_of_means_not_above_mean_of_bounds": all(
            pair["worst_of_both_means"]["value"] <= pair["worst_of_both_per_sample"]["mean"] + 1e-12 for pair in pairs),
        "torus_solutions_confirmed": report["torus_axis"]["interval_check"] < 1e-6 and all(
            row["periodic_is_the_t1_truth_to"] < 1e-12 for row in torus),
    }
    report["verdict"] = "PASS" if all(report["checks"].values()) else "FAIL"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run()
    text = json.dumps(report, indent=1, allow_nan=False)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
