# No-flux heat layer on the hex triangle, v1

**Version:** 1.0
**Status:** PROPOSED — becomes contractual after merge.
**Implementation:** `src/toolkit/hex_neumann_hex_v3.py`
**Verification:** `src/toolkit/test_hex_neumann_hex_v3.py`,
`scripts/oracles/neumann_boundary_shift_oracle.py`,
`results/2026-12-29_neumann-boundary-shift.json`

## 1. Purpose

`spec/PREREGISTRATION_PHASE1_v1.md` (D6) calls its torus test a composite
domain/topology/BC shift and defers a pure boundary-condition test to a v2 on
the same domain and mesh. This layer is the missing instrument: the heat
equation with homogeneous Neumann data (no flux) on the unit triangle of
`triangle_hex_lattice`. It changes no registered rule, no T1 data and no v1
solver output. Whether and how a v2 uses it is an owner decision (section 6).

## 2. Lattice

`neumann_triangle_lattice(n)`, `n >= 3`: all `(n + 1)(n + 2)/2` nodes of the
closed triangle, `i, j >= 0`, `i + j <= n`, spacing `h = 1/n`, slots as in
`spec/HEX_FV_SOLVER_v1.md` section 2. The unknowns of the Dirichlet triangle
are a subset at bitwise the same coordinates (`interior_node_index`, checked).

The Voronoi cells are clipped at the boundary:

| node | cell, in full hexagons (`phi`) | faces |
|---|---|---|
| inside | 1 | six full |
| on a side | 1/2 | two full, two half (along the side) |
| corner | 1/6 | two half |

`cell_sixths` stores `6 phi` as an integer, so no weight is rounded. The cells
add up to the triangle, `sqrt(3)/4`.

**Own type.** The lattice is not a `HexLattice`. There, slot `-1` is a
neighbour with value 0; here it is no neighbour and no face. Every function on
a `HexLattice` refuses this lattice. For the T1 metrics this had to be added on
2026-12-29: `relative_l2` and `relative_max` did not check their lattice, and
would have weighted half and sixth cells as full ones.

**Lattice contract** as in the v1 solver: only a lattice equal to the factory
output is accepted; the computation runs on a private copy.

## 3. Operator

    (L u)_i = w / phi_i * sum_s f_is c_is (u_n(i,s) - u_i),   w = 2 / (3 h^2)

`f` is the face fraction of section 2, `c` the edge conductance: a scalar
`kappa > 0`, or `kappa` at the edge midpoints (`neumann_edge_conductances`,
which asks for no value outside the closed triangle). A conductance array must be positive and
symmetric on every edge and exactly 0 where there is none.

Properties, each tested:
- `phi L` is symmetric, `L` is not.
- `L` of a constant is exactly 0 (the sum is taken over differences).
- `sum_i phi_i (L u)_i = 0`: the integral of `u` is conserved.
- `L` is the P1 finite element operator with lumped mass.
- For constant `kappa` every node has the diagonal `-4 kappa / h^2`; the
  operator is the interior stencil applied to the even mirror image. The
  positivity bound is therefore `h^2 / (4 kappa)`, as for Dirichlet.

## 4. Heat equation

- `neumann_explicit_euler_heat`: `dt` must respect `positivity_max_dt` of the
  assembled operator. There is no option to leave that bound.
- `neumann_crank_nicolson_heat` solves
  `(phi - dt/2 phi L) u^{n+1} = (phi + dt/2 phi L) u^n` with the CG of the v1
  solver. The factor `phi` is what makes the matrix symmetric.
- The integral is conserved by Euler up to rounding. Crank-Nicolson conserves
  it up to the CG tolerance: a step changes it by at most
  `cell area * sqrt(M) * relative residual * |b|`.
- A steady solve is not offered: `L` has the constants as null space.

## 5. Exact solutions

`NeumannMode(m, n, parity)`, `m, n >= 0`, is the sum of `cos` or `sin` over the
six images of the wavevector, with eigenvalue
`(16 pi^2 / 9)(m^2 + m n + n^2)` (Lamé; completeness: McCartin, *Math. Probl.
Eng.* 8 (2002) 517-539). On the nodes these modes are exact eigenvectors of
`L`, with the closed-form `discrete_eigenvalue`. Those with `m + n <= N` are as
many as there are nodes, and orthogonal in the `phi`-weighted product. The
layer is therefore verified against its complete spectrum, not against a few
smooth solutions.

Measured (`results/2026-12-29_neumann-boundary-shift.json`):
- eigenvalues of the assembled matrix, `N = 3 ... 32`: at most `2e-15`
  relative to the largest;
- `u - div(kappa grad u) = f` with a variable `kappa` whose normal derivative
  is not zero: order 2.0 in L2 and in the maximum norm;
- Crank-Nicolson against the semi-discrete solution: order 2.0.

## 6. What a pure boundary-condition test can measure

The input of the Phase 1 model is `u0` at the nodes, and the nodes. The boundary
condition is not part of it (`prepare_gino_batch`). Take the same `u0` on the
same nodes, with zero boundary values (`u_D`) and with no flux (`u_N`). The
model returns one field `p` for both, so per sample

    |p - u_D| + |p - u_N| >= |u_D - u_N| = d.

Hence a model that is exact on Dirichlet has the relative error `d / |u_N|` on
Neumann, and no output has both relative errors below `d / (|u_D| + |u_N|)`.
That value is attained, by a point between the two solutions.

Measured for the T1 field distribution, `N = 32`, 200 synthetic samples; norm:
L2 over the interior nodes (`rel_l2` of T1); mean over the samples:

| `t_final` | exact on Dirichlet: error on Neumann | smallest possible larger one of the two errors |
|---|---|---|
| 0.0025 | 0.181 | 0.095 |
| 0.005 | 0.310 | 0.172 |
| 0.01 (T1) | 0.485 | 0.299 |
| 0.02 | 0.694 | 0.504 |
| 0.04 | 0.888 | 0.776 |

The `u_N` reference is a cosine expansion on `N = 64, 128, 256` with
extrapolation; the last two extrapolated values differ by at most `3e-6`.

Consequences for a v2, all open for the owner:
- With an input that does not name the boundary condition, the score on this
  axis is a property of the two equations. At the T1 time a model that is exact
  on Dirichlet gets 0.485 whatever its architecture, and it can only score
  lower by being wrong on Dirichlet. The score would not be evidence about
  generalisation.
- A test of the model needs the boundary condition in its input, and training
  data with more than one. Otherwise report the score next to the bound.
- The bound needs equal inputs. Initial data drawn from `NeumannMode`, or
  boundary nodes among the inputs, let a model tell the two cases apart; the
  bound does not apply then, and the shift is no longer one of the boundary
  condition alone.

Related: arXiv 2603.01406 (2026) argues that training learns a family of
operators indexed by the boundary conditions seen, not one operator. Only its
abstract was available here; the bound above is not taken from it.

## 7. Claim boundary

Verified: homogeneous Neumann data, the unit triangle with a regular hex mesh,
scalar isotropic `kappa > 0`, smooth solutions. Not covered: Robin or
inhomogeneous flux, other domains, nesting and prolongation (so no refined
baseline curve), speed. No model was trained or scored, and section 6 is a
statement about data, not about GINO.
