# No-flux heat layer on the hex triangle, v1

**Version:** 1.0
**Status:** PROPOSED — becomes contractual after merge.
**Implementation:** `src/toolkit/hex_neumann_hex_v3.py`
**Verification:** `src/toolkit/test_hex_neumann_hex_v3.py`,
`scripts/oracles/neumann_boundary_shift_oracle.py`,
`results/2026-12-29_neumann-boundary-shift_r2.json` (first run, 200 samples:
`results/2026-12-29_neumann-boundary-shift.json`)

## 1. Purpose

`spec/PREREGISTRATION_PHASE1_v1.md` (D6) calls its torus test a composite
domain/topology/BC shift and defers a pure boundary-condition test to a v2 on
the same domain and mesh. This layer is the missing instrument: the heat
equation with homogeneous Neumann data (no flux) on the unit triangle of
`triangle_hex_lattice`. It changes no registered rule, no T1 data and no v1
solver output. Phase 1 v1 does not use it (owner decision 2026-12-29, section 6.4).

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

Measured (`results/2026-12-29_neumann-boundary-shift_r2.json`):
- eigenvalues of the assembled matrix, `N = 3 ... 32`: at most `2e-15`
  relative to the largest;
- `u - div(kappa grad u) = f` with a variable `kappa` whose normal derivative
  is not zero: order 2.0 in L2 and in the maximum norm;
- Crank-Nicolson against the semi-discrete solution: order 2.0.

## 6. What a boundary-condition test can measure

### 6.1 The bound

The input of the Phase 1 model is `u0` at the nodes, and the nodes. The boundary
condition is not part of it (`prepare_gino_batch`; pinned by
`test_the_boundary_condition_is_no_input`). Take one `u0` on one node set and
two equations with the solutions `u_A` and `u_B`. The model returns one field `p`
for both, so per sample

    |p - u_A| + |p - u_B| >= |u_A - u_B| = d.

- A model exact on A has the relative error `d / |u_B|` on B.
- **Per sample**, no output has both relative errors below `d / (|u_A| + |u_B|)`.
  A point between the two solutions attains it.
- **For the means of a test set**, which is what the study scores, the bound is
  lower than the mean of the bounds per sample: a model may be right for A on
  some samples and for B on others. The smallest possible value of the larger
  mean is the solution of a small linear program (`smallest_worst_mean`); the
  oracle returns it with a model that attains it and a dual certificate, equal
  to `1e-12`.

This is the setting in which domain adaptation fails without further
information: the inputs agree and the conditional answer changes, so no model
is good on both (the joint error of Ben-David et al. 2010; Zhao et al.,
arXiv 1901.09453). Related for operators: arXiv 2603.01406 argues that training
learns a family of operators indexed by the boundary conditions seen. Only
abstracts and search excerpts of these were available here; the numbers below do
not rest on them.

Setup of 6.2 and 6.3: `N = 32`, 1000 synthetic samples, relative L2 over the
nodes, means over the samples, standard errors at the T1 time at most 0.004.
Source: `results/2026-12-29_neumann-boundary-shift_r2.json`.

### 6.2 Same triangle, Dirichlet (A) against no flux (B)

T1 fields on the interior nodes.

| `t_final` | exact on Dirichlet: mean error on Neumann | mean of the bounds per sample | bound for the larger of the two means |
|---|---|---|---|
| 0.0025 | 0.178 | 0.093 | 0.092 |
| 0.005 | 0.306 | 0.169 | 0.163 |
| 0.01 (T1) | 0.481 | 0.296 | 0.278 |
| 0.02 | 0.690 | 0.499 | 0.465 |
| 0.04 | 0.886 | 0.772 | 0.735 |

The `u_N` reference is a cosine expansion on `N = 32, 64, 128` with
extrapolation; the last two extrapolated values differ by at most `5e-5`.

### 6.3 The registered torus axis

The same holds for `composite_ood`: the adapter adds no periodic image copies
(`spec/GINO_ADAPTER_PHASE1_v1.md`), so nothing tells the model that the domain
is periodic. The numerical baseline does know it. The same torus fields on the
same nodes were evolved on the rectangle `[0, 1] x [0, sqrt(3)/2]` with zero
boundary values and with no flux, in closed form, and compared with the periodic
truth.

| `t_final` | exact heat flow, zero boundary values: mean error on the torus | exact heat flow, no flux: mean error on the torus | bound for the larger mean, no flux and periodic |
|---|---|---|---|
| 0.0025 | 0.378 | 0.117 | 0.058 |
| 0.005 | 0.451 | 0.194 | 0.093 |
| 0.01 (T1) | 0.543 | 0.341 | 0.153 |
| 0.02 | 0.658 | 0.674 | 0.259 |
| 0.04 | 0.825 | 1.698 | 0.444 |

The first two columns are references, not bounds for a score on the torus alone:
torus fields do not vanish at the edge of the rectangle, so a model could in
principle tell them apart from the training data. It has no training example
that says what to do then.

The Fourier layers of GINO are periodic by construction on their latent grid,
which covers almost the same rectangle, and the adapter requests no padding. That is a
property of the architecture, not information in the input; what weights trained
on the triangle make of it is open, and no value here predicts it.

### 6.4 Consequences

Decided by the owner on 2026-12-29 (preregistration, section 8): the first point is
adopted; v1 has no pure boundary-condition axis.

- **Torus axis:** a mean `rel_l2` near 0.34 to 0.54 there is what exact heat flow
  with an unstated boundary gives. It is no evidence that a model learned the
  equation badly. Report these references next to the score, and state that the
  baseline is given the periodicity and the model is not. This changes no
  registered rule.
- **Pure boundary-condition axis (v2):** without the boundary condition in the
  input, the score is a property of the two equations. A model that is exact on
  Dirichlet gets 0.481 whatever its architecture, and can only score lower by
  being wrong on Dirichlet.
- A test of the model needs the boundary condition in its input, and training
  data with more than one. Learned extensions of the boundary data into the
  domain are one published way (arXiv 2602.04923, excerpt only).
- The bound needs equal inputs. Initial data drawn from `NeumannMode`, or
  boundary nodes among the inputs, let a model tell the cases apart; then the
  shift is no longer one of the boundary condition alone.

**Correction, 2026-12-29.** The first version of this section gave 0.299 as the
smallest possible larger error "in the mean". That is the mean of the bounds per
sample (0.296 with 1000 samples), not a bound for the means, which is 0.278.
The first results file is kept.

## 7. Claim boundary

Verified: homogeneous Neumann data, the unit triangle with a regular hex mesh,
scalar isotropic `kappa > 0`, smooth solutions. Not covered: Robin or
inhomogeneous flux, other domains, nesting and prolongation (so no refined
baseline curve), speed. No model was trained or scored, and section 6 is a
statement about data, not about GINO.
