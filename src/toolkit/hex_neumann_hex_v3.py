"""
hex_neumann_hex_v3.py
=====================
Homogeneous Neumann (no-flux) heat layer on the unit equilateral triangle
(contract: spec/HEX_NEUMANN_v1.md). Same domain and same hex mesh as the
Dirichlet triangle of hex_fv_solver_hex_v3.py, other boundary condition: the
instrument for a pure boundary-condition axis (preregistration, D6).

Unknowns: ALL nodes of the closed triangle, i, j >= 0, i + j <= n. The Voronoi
cells are clipped at the boundary, so an edge node owns half a hexagon and a
corner node a sixth, and the face of an edge along the boundary is halved:

    (L u)_i = w / phi_i * sum_s f_is c_is (u_n(i,s) - u_i),   w = 2 / (3 h^2)

with the cell fraction phi in {1, 1/2, 1/6} and the face fraction f in {1, 1/2}
(0 where there is no neighbour). For constant kappa this is the stencil of the
even mirror image. ``phi L`` is symmetric, ``L`` is not.

The module has its own lattice type: every consumer of ``HexLattice`` reads slot
-1 as "Dirichlet node with value 0" and must refuse this lattice, not misread it.

Claim boundary: homogeneous Neumann data, regular lattice, isotropic kappa > 0.
No Robin or inhomogeneous flux, no steady solve (singular), not wired into T1.
"""

from __future__ import annotations

__all__ = [
    "NeumannTriangleLattice",
    "NeumannMode",
    "neumann_triangle_lattice",
    "interior_node_index",
    "neumann_edge_conductances",
    "apply_neumann_laplacian",
    "assemble_neumann_operator",
    "cell_integral",
    "neumann_explicit_euler_heat",
    "neumann_crank_nicolson_heat",
]

import functools
import math
import numbers
from dataclasses import dataclass
from typing import Any, Callable, Dict, Tuple

import numpy as np

from hex_fv_solver_hex_v3 import (
    LATTICE_SLOTS,
    SLOT_DIRECTIONS,
    Coefficient,
    _engine,
    _freeze,
    _int_at_least,
    _positive_finite,
    _same_array,
    conjugate_gradient,
    positivity_max_dt,
    triangle_hex_lattice,
)
from reference_case_hex_v3 import _GROUP, _check_coords, _discrete_eigenvalue

_SQRT3 = math.sqrt(3.0)


# ------------------------------------------------------------------
# Lattice (spec section 2)
# ------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class NeumannTriangleLattice:
    """Nodes of the closed unit triangle, spacing h = 1/n, with the clipped Voronoi cells.

    ``neighbors[i, s] == -1``: there is no neighbour and no face (the slot leaves
    the triangle). ``face_fraction`` is 1 inside, 1/2 for an edge along the
    boundary, 0 without a neighbour. ``cell_sixths`` is the cell area in sixths
    of a full hexagon: 6 inside, 3 on an edge, 1 at a corner. Arrays are read-only.
    """

    n: int
    h: float
    coords: np.ndarray
    neighbors: np.ndarray
    face_fraction: np.ndarray
    cell_sixths: np.ndarray

    @property
    def num_nodes(self) -> int:
        return int(self.coords.shape[0])

    @property
    def cell_areas(self) -> np.ndarray:
        """Area of every clipped cell; the sum is the area of the triangle, sqrt(3)/4."""
        return _SQRT3 / 2.0 * self.h * self.h * self.cell_sixths / 6.0


def _node_ij(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Axial indices in node order: for j in 0..n, for i in 0..n-j."""
    ii = np.concatenate([np.arange(n - j + 1, dtype=np.int64) for j in range(n + 1)])
    jj = np.concatenate([np.full(n - j + 1, j, dtype=np.int64) for j in range(n + 1)])
    return ii, jj


def _index_table(n: int) -> np.ndarray:
    ii, jj = _node_ij(n)
    table = np.full((n + 1, n + 1), -1, dtype=np.int64)
    table[ii, jj] = np.arange(ii.size, dtype=np.int64)
    return table


def _sides(i: np.ndarray, j: np.ndarray, n: int) -> np.ndarray:
    """Membership of a node in the three sides i = 0, j = 0, i + j = n, shape (K, 3)."""
    return np.stack([i == 0, j == 0, i + j == n], axis=1)


def neumann_triangle_lattice(n: int) -> NeumannTriangleLattice:
    """All (n + 1)(n + 2)/2 nodes of the closed unit triangle, n >= 3."""
    n = _int_at_least(n, name="n", minimum=3)
    ii, jj = _node_ij(n)
    table = _index_table(n)
    h = 1.0 / n
    coords = np.stack([h * (ii + 0.5 * jj), h * jj * (_SQRT3 / 2.0)], axis=1)
    sides = _sides(ii, jj, n)
    neighbors = np.empty((ii.size, 6), dtype=np.int64)
    face = np.zeros((ii.size, 6))
    for slot, (di, dj) in enumerate(LATTICE_SLOTS):
        ni, nj = ii + di, jj + dj
        inside = (ni >= 0) & (nj >= 0) & (ni + nj <= n)
        neighbors[:, slot] = np.where(inside, table[np.clip(ni, 0, n), np.clip(nj, 0, n)], -1)
        # Both ends on ONE side: the edge runs along the boundary and has half a face. For n >= 3
        # the two ends of an edge that cuts a corner lie on different sides: a full face.
        along = np.any(sides & _sides(ni, nj, n), axis=1)
        face[:, slot] = np.where(inside, np.where(along, 0.5, 1.0), 0.0)
    sixths = np.array([6, 3, 1], dtype=np.int64)[sides.sum(axis=1)]
    _freeze(coords, neighbors, face, sixths)
    return NeumannTriangleLattice(n=n, h=h, coords=coords, neighbors=neighbors, face_fraction=face,
                                  cell_sixths=sixths)


@functools.lru_cache(maxsize=8)
def _canonical_lattice(n: int) -> NeumannTriangleLattice:
    """Private reference copy (never handed to callers)."""
    return neumann_triangle_lattice(n)


def _check_lattice(lattice: Any) -> NeumannTriangleLattice:
    """Accept only a lattice equal to the factory output; compute on the private copy."""
    if not isinstance(lattice, NeumannTriangleLattice):
        raise TypeError("lattice must be a NeumannTriangleLattice")
    n = lattice.n
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n < 3:
        raise ValueError(f"lattice.n must be an int >= 3, got {n!r}")
    canonical = _canonical_lattice(int(n))
    h = lattice.h
    if (
        isinstance(h, bool)
        or not isinstance(h, numbers.Real)
        or not float(h) == canonical.h
        or not all(
            _same_array(getattr(lattice, name), getattr(canonical, name))
            for name in ("coords", "neighbors", "face_fraction", "cell_sixths")
        )
    ):
        raise ValueError(f"lattice does not match the canonical lattice for n={int(n)}; "
                         "build it with neumann_triangle_lattice")
    return canonical


def interior_node_index(lattice: NeumannTriangleLattice) -> np.ndarray:
    """Index of every node of ``triangle_hex_lattice(n)`` in ``lattice`` (read-only int64).

    ``u[interior_node_index(lattice)]`` is the Neumann field on the unknowns of the
    Dirichlet problem, at bitwise the same coordinates (checked).
    """
    lattice = _check_lattice(lattice)
    n = lattice.n
    ii, jj = _node_ij(n)
    # Both factories run over j first, then i, so a mask keeps the order.
    index = np.nonzero((ii >= 1) & (jj >= 1) & (ii + jj <= n - 1))[0].astype(np.int64)
    if not np.array_equal(lattice.coords[index], triangle_hex_lattice(n).coords):
        raise ValueError(  # pragma: no cover - would mean two different coordinate formulas
            f"the interior nodes for n={n} are not bitwise the nodes of the Dirichlet triangle")
    index.flags.writeable = False
    return index


def _check_field(u: Any, lattice: NeumannTriangleLattice, *, name: str = "u") -> np.ndarray:
    arr = np.asarray(u, dtype=np.float64)
    if arr.shape != (lattice.num_nodes,):
        raise ValueError(f"{name} must have shape ({lattice.num_nodes},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def cell_integral(u: Any, lattice: NeumannTriangleLattice) -> float:
    """Integral of u over the triangle: the sum of cell area times node value.

    Conserved by the no-flux heat equation. It is also the trapezoidal rule of the
    triangulation (the integral of the piecewise linear interpolant).
    """
    lattice = _check_lattice(lattice)
    arr = _check_field(u, lattice)
    return _SQRT3 / 2.0 * lattice.h * lattice.h * float((lattice.cell_sixths * arr).sum()) / 6.0


# ------------------------------------------------------------------
# Conductances and operator (spec section 3)
# ------------------------------------------------------------------


def neumann_edge_conductances(lattice: NeumannTriangleLattice, kappa: Callable[[np.ndarray], Any]) -> np.ndarray:
    """kappa at every edge midpoint, exactly symmetric, 0 where there is no edge; read-only (M, 6)."""
    lattice = _check_lattice(lattice)
    if not callable(kappa):
        raise TypeError("kappa must be callable on (K, 2) coordinates")
    c = np.zeros(lattice.neighbors.shape)
    for slot in range(3):
        rows = np.nonzero(lattice.neighbors[:, slot] >= 0)[0]
        # Only midpoints of existing edges: kappa is never asked for a value outside the triangle.
        values = np.asarray(kappa(lattice.coords[rows] + 0.5 * lattice.h * SLOT_DIRECTIONS[slot]), dtype=np.float64)
        if values.shape != (rows.size,):
            raise ValueError(f"kappa must return shape ({rows.size},), got {values.shape}")
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError("kappa must be finite and > 0 at every edge midpoint")
        c[rows, slot] = values
        c[lattice.neighbors[rows, slot], slot + 3] = values
    _freeze(c)
    return c


def _conductance(kappa: Any, lattice: NeumannTriangleLattice) -> np.ndarray:
    edge = lattice.neighbors >= 0
    if not isinstance(kappa, np.ndarray):
        return np.where(edge, _positive_finite(kappa, name="kappa"), 0.0)
    c = np.asarray(kappa, dtype=np.float64)
    if c.shape != edge.shape:
        raise ValueError(f"conductance must have shape {edge.shape}, got {c.shape}")
    if not np.all(np.isfinite(c)) or np.any(c[edge] <= 0.0):
        raise ValueError("conductance must be finite and > 0 on every edge")
    if np.any(c[~edge] != 0.0):
        raise ValueError("conductance must be 0 where there is no edge (no flux through the boundary)")
    for slot in range(3):
        rows = np.nonzero(edge[:, slot])[0]
        if not np.array_equal(c[rows, slot], c[lattice.neighbors[rows, slot], slot + 3]):
            raise ValueError("conductance must be symmetric: c[i, s] == c[n(i, s), s + 3] on every edge")
    return c


def _coupling(lattice: NeumannTriangleLattice, kappa: Coefficient) -> np.ndarray:
    """w f_is c_is, the symmetric edge weights; every slot without an edge is 0."""
    weight = float(_engine().hex_laplacian_stencil_weight(lattice.h))
    return weight * (lattice.face_fraction * _conductance(kappa, lattice))


def _net_flux(coupling: np.ndarray, neighbors: np.ndarray, u: np.ndarray) -> np.ndarray:
    """(phi L u)_i = sum_s coupling_is (u_n(i,s) - u_i).

    In differences, not as diag * u + off * u: a constant field gives exactly 0.
    """
    return (coupling * (u[np.maximum(neighbors, 0)] - u[:, None])).sum(axis=1)


def apply_neumann_laplacian(u: Any, lattice: NeumannTriangleLattice, kappa: Coefficient = 1.0) -> np.ndarray:
    """(L u)_i = w / phi_i * sum_s f_is c_is (u_n(i,s) - u_i) (spec section 3)."""
    lattice = _check_lattice(lattice)
    arr = _check_field(u, lattice)
    return 6.0 * _net_flux(_coupling(lattice, kappa), lattice.neighbors, arr) / lattice.cell_sixths


def assemble_neumann_operator(lattice: NeumannTriangleLattice, kappa: Coefficient = 1.0) -> Tuple[np.ndarray,
                                                                                                  np.ndarray]:
    """L as (diag[M], off[M, 6]) in the form ``positivity_max_dt`` takes; NOT symmetric (phi L is)."""
    lattice = _check_lattice(lattice)
    off = 6.0 * _coupling(lattice, kappa) / lattice.cell_sixths[:, None]
    return -off.sum(axis=1), off


# ------------------------------------------------------------------
# Heat equation (spec section 4)
# ------------------------------------------------------------------


def neumann_explicit_euler_heat(
    u0: Any, lattice: NeumannTriangleLattice, *, kappa: Coefficient, dt: float, steps: int
) -> np.ndarray:
    """Forward Euler for u_t = L u; dt must respect the positivity bound of the assembled operator."""
    lattice = _check_lattice(lattice)
    u = _check_field(u0, lattice, name="u0").copy()
    dt = _positive_finite(dt, name="dt")
    steps = _int_at_least(steps, name="steps", minimum=0)
    bound = positivity_max_dt(*assemble_neumann_operator(lattice, kappa))
    if dt > bound:
        raise ValueError(f"dt={dt!r} exceeds the positivity bound {bound!r} of this operator")
    coupling = _coupling(lattice, kappa)
    # An overflow is a decided outcome (the check below), not a warning of the caller.
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(steps):
            u = u + dt * (6.0 * _net_flux(coupling, lattice.neighbors, u) / lattice.cell_sixths)
    if not np.all(np.isfinite(u)):
        raise ValueError("L u is not representable in binary64: u0 is too large for this lattice and kappa")
    return u


def neumann_crank_nicolson_heat(
    u0: Any,
    lattice: NeumannTriangleLattice,
    *,
    kappa: Coefficient,
    dt: float,
    steps: int,
    rtol: float = 1e-12,
    maxiter: int | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Crank-Nicolson for u_t = L u, in the symmetric form

        (phi - dt/2 phi L) u^{n+1} = (phi + dt/2 phi L) u^n.

    ``phi L`` is symmetric and negative semidefinite and phi > 0, so the left
    operator is SPD for every dt > 0; CG on ``I - dt/2 L`` itself would not be
    justified. Not positivity preserving. Returns (u, info) as crank_nicolson_heat.
    """
    lattice = _check_lattice(lattice)
    u = _check_field(u0, lattice, name="u0").copy()
    dt = _positive_finite(dt, name="dt")
    steps = _int_at_least(steps, name="steps", minimum=0)
    coupling = _coupling(lattice, kappa)
    phi = lattice.cell_sixths / 6.0
    half = 0.5 * dt
    limit = 10 * lattice.num_nodes + 100 if maxiter is None else maxiter

    def lhs(v: np.ndarray) -> np.ndarray:
        return phi * v - half * _net_flux(coupling, lattice.neighbors, v)

    iterations = 0
    worst = 0.0
    for _ in range(steps):
        rhs = phi * u + half * _net_flux(coupling, lattice.neighbors, u)
        u, info = conjugate_gradient(lhs, rhs, rtol=rtol, maxiter=limit, x0=u)
        iterations += info["iterations"]
        worst = max(worst, info["relative_residual"])
    return u, {"steps": steps, "cg_iterations": iterations, "max_relative_residual": worst}


# ------------------------------------------------------------------
# Exact eigenfunctions (spec section 5)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class NeumannMode:
    """Neumann eigenfunction (m, n, parity) of the unit equilateral triangle, m, n >= 0.

    The sum of cos or sin over the six images of the wavevector, all with sign +
    (LameMode takes the sign of the reflection). -Laplace phi = lambda phi with
    lambda = (16 pi^2 / 9) (m^2 + m n + n^2). (0, 0, "cos") is the constant 6;
    "sin" with m == n vanishes identically and is rejected. (n, m) is (m, n) up to
    the sign of the sine.
    """

    m: int
    n: int
    parity: str = "cos"

    def __post_init__(self) -> None:
        for name in ("m", "n"):
            object.__setattr__(self, name, _int_at_least(getattr(self, name), name=name, minimum=0))
        if self.parity not in ("sin", "cos"):
            raise ValueError(f"parity must be 'sin' or 'cos', got {self.parity!r}")
        if self.parity == "sin" and self.m == self.n:
            raise ValueError("the sin mode with m == n vanishes identically")

    @property
    def key(self) -> str:
        return f"{self.m},{self.n},{self.parity}"

    @property
    def wavevector(self) -> np.ndarray:
        p, q = self.m + self.n, self.n
        return 2.0 * math.pi * np.array([2.0 * p / 3.0 - q / 3.0, q / _SQRT3])

    @property
    def eigenvalue(self) -> float:
        return 16.0 * math.pi**2 / 9.0 * (self.m**2 + self.m * self.n + self.n**2)

    def discrete_eigenvalue(self, h: float) -> float:
        """Eigenvalue of -L for constant kappa = 1 at the nodes: the mode is an exact eigenvector there."""
        return _discrete_eigenvalue(self.wavevector, h)

    def evaluate(self, coords: Any) -> np.ndarray:
        xy = _check_coords(coords)
        func = np.sin if self.parity == "sin" else np.cos
        k = self.wavevector
        return sum(func(xy @ (g @ k)) for g, _ in _GROUP)

    def gradient(self, coords: Any) -> np.ndarray:
        """Closed-form gradient, shape (M, 2); its normal component is 0 on the boundary."""
        xy = _check_coords(coords)
        k = self.wavevector
        grad = np.zeros_like(xy)
        for g, _ in _GROUP:
            gk = g @ k
            arg = xy @ gk
            slope = np.cos(arg) if self.parity == "sin" else -np.sin(arg)
            grad += slope[:, None] * gk
        return grad
