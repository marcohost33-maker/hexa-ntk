"""Tests for param_ntk_hex_v3 (PARAM_NTK_v1): analytic kernels, real/complex
coordinates, PSD, float32 cross-check and the two fail-closed guards."""
from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

import numpy as np
import torch

import param_ntk_hex_v3 as pn

M, K = 6, 3
RNG = np.random.default_rng(7)
WEIGHTS = RNG.uniform(0.5, 2.0, M)
# W-orthonormal modes: phi^T W phi = I
_raw = RNG.standard_normal((M, K))
_q, _ = np.linalg.qr(np.sqrt(WEIGHTS)[:, None] * _raw)
MODES = _q / np.sqrt(WEIGHTS)[:, None]
PROJ = (WEIGHTS[:, None] * MODES).T  # (K, M)


class Linear(torch.nn.Module):
    """y = A theta: the parameter NTK is exactly A A^T (projected: P A A^T P^T)."""

    def __init__(self, a: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("a", torch.tensor(a))
        self.theta = torch.nn.Parameter(torch.tensor(RNG.standard_normal(a.shape[1])))
        self.eval()  # param_ntk measures eval-mode models only

    def forward(self) -> torch.Tensor:
        return self.a @ self.theta


class ComplexScale(torch.nn.Module):
    """y = Re(c) u + Im(c) u^2 with one complex parameter c: J = [u, u^2] in real coordinates."""

    def __init__(self, u: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("u", torch.tensor(u))
        self.c = torch.nn.Parameter(torch.tensor(0.3 - 0.7j, dtype=torch.complex64))
        self.eval()

    def forward(self) -> torch.Tensor:
        return self.c.real * self.u + self.c.imag * self.u**2


class Detaching(Linear):
    """Uses its parameter through .detach(): autograd sees no dependence, the output does."""

    def forward(self) -> torch.Tensor:
        return self.a @ self.theta.detach() + 0.0 * self.theta.sum()


def _run(model, **kw):
    return pn.param_ntk(model, lambda m: m(), MODES, WEIGHTS, **kw)


class TestParamNTK(unittest.TestCase):
    def test_linear_model_matches_the_analytic_kernel(self) -> None:
        a = RNG.standard_normal((M, 4))
        result = _run(Linear(a))
        expected = PROJ @ a @ a.T @ PROJ.T
        np.testing.assert_allclose(result.kernel, expected, rtol=1e-12, atol=1e-12)
        self.assertEqual(result.n_real_params, 4)
        self.assertLessEqual(result.fd_relative_error, pn.FD_REL_TOL)

    def test_complex_parameter_is_resolved_into_real_coordinates(self) -> None:
        u = RNG.uniform(-1.0, 1.0, M)
        result = _run(ComplexScale(u))
        jac = np.stack([u, u**2], axis=1)  # d y / d (Re c, Im c)
        np.testing.assert_allclose(result.kernel, PROJ @ jac @ jac.T @ PROJ.T, rtol=1e-10, atol=1e-12)
        self.assertEqual(result.n_real_params, 2)

    def test_kernel_is_symmetric_psd_and_float32_close(self) -> None:
        result = _run(Linear(RNG.standard_normal((M, 5))))
        np.testing.assert_array_equal(result.kernel, result.kernel.T)
        self.assertGreaterEqual(result.eigenvalues[0], -1e-12 * result.eigenvalues[-1])
        self.assertIsNotNone(result.float32_relative_deviation)
        self.assertLess(result.float32_relative_deviation, 1e-5)
        self.assertGreater(result.float32_relative_deviation, 0.0)  # it really measured float32

    def test_measurement_never_changes_the_callers_model(self) -> None:
        model = Linear(RNG.standard_normal((M, 3))).float()
        before = model.theta.detach().clone()
        _run(model)
        self.assertEqual(model.theta.dtype, torch.float32)
        self.assertTrue(torch.equal(model.theta.detach(), before))

    def test_partial_parameter_list_is_refused(self) -> None:
        class Two(Linear):
            def __init__(self, a):
                super().__init__(a)
                self.bias = torch.nn.Parameter(torch.zeros(M, dtype=torch.float64))

            def forward(self):
                return super().forward() + self.bias

        model = Two(RNG.standard_normal((M, 3)))
        _run(model, params=list(model.parameters()))  # positive control: the full list
        with self.assertRaisesRegex(pn.ParamNTKError, "sub-model"):
            _run(model, params=[model.theta])

    def test_forward_outside_autograd_is_refused(self) -> None:
        with self.assertRaisesRegex(pn.ParamNTKError, "finite differences"):
            _run(Detaching(RNG.standard_normal((M, 3))))

    def test_float32_mode_assembles_in_float64_and_still_refuses_detach(self) -> None:
        # Backends without float64 (neuraloperator 2.0.0 GINO): float32 model, float64 assembly.
        a = RNG.standard_normal((M, 4))
        result = _run(Linear(a), model_dtype="float32")
        expected = PROJ @ a @ a.T @ PROJ.T
        np.testing.assert_allclose(result.kernel, expected, rtol=1e-5, atol=1e-6)
        self.assertLessEqual(result.fd_relative_error, pn.FD_REL_TOL_FLOAT32)
        with self.assertRaisesRegex(pn.ParamNTKError, "finite differences"):
            _run(Detaching(a), model_dtype="float32")
        with self.assertRaises(ValueError):
            _run(Linear(a), model_dtype="float16")

    def test_fd_check_validates_the_kernel_rows_mode_by_mode(self) -> None:
        """A defect in the rows that build Theta (here: two modes swapped) must be
        refused; the earlier scalar check used its own autograd pass and could not
        see it (PR #71, 007acc2 v6 finding "all K modes per direction")."""
        model = Linear(RNG.standard_normal((M, 4)))
        original = pn._gram_rows

        def swapped(m, f, p):
            rows, params = original(m, f, p)
            return rows[[1, 0, *range(2, rows.shape[0])]], params

        pn._gram_rows = swapped
        try:
            with self.assertRaisesRegex(pn.ParamNTKError, "disagree"):
                _run(model, float32_crosscheck=False)
        finally:
            pn._gram_rows = original

    def test_training_mode_is_refused(self) -> None:
        # Codex P1 on #71: dropout/batch-norm in training mode would make the kernel random.
        model = Linear(RNG.standard_normal((M, 3)))
        _run(model)  # positive control: eval mode
        model.train()
        with self.assertRaisesRegex(pn.ParamNTKError, "training mode"):
            _run(model)
        model.eval()
        model.add_module("drop", torch.nn.Dropout(0.5))  # a submodule left in training mode
        model.drop.train()
        with self.assertRaisesRegex(pn.ParamNTKError, "training mode"):
            _run(model)

    def test_modes_must_be_w_orthonormal(self) -> None:
        # Codex P1 on #71: raw (unnormalized) modes rescale rows and eigenvalues silently.
        model = Linear(RNG.standard_normal((M, 3)))
        with self.assertRaisesRegex(ValueError, "W-orthonormal"):
            pn.param_ntk(model, lambda m: m(), 2.0 * MODES, WEIGHTS)
        with self.assertRaisesRegex(ValueError, "W-orthonormal"):
            pn.param_ntk(model, lambda m: m(), MODES, 2.0 * WEIGHTS)

    def test_shape_and_basis_contract(self) -> None:
        with self.assertRaises(pn.ParamNTKError):
            pn.param_ntk(Linear(RNG.standard_normal((M, 2))), lambda m: m()[:-1], MODES, WEIGHTS)
        with self.assertRaises(ValueError):
            pn.param_ntk(Linear(RNG.standard_normal((M, 2))), lambda m: m(), MODES, -WEIGHTS)


class Constant(torch.nn.Module):
    """Trainable parameter, output independent of it: the parameter NTK is zero."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("y", torch.tensor(RNG.standard_normal(M)))
        self.theta = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.eval()

    def forward(self) -> torch.Tensor:
        return self.y.clone()


class TestCodexFollowup76(unittest.TestCase):
    def test_constant_output_gives_the_zero_kernel(self) -> None:
        result = _run(Constant())
        np.testing.assert_array_equal(result.kernel, np.zeros((K, K)))
        np.testing.assert_array_equal(result.eigenvalues, np.zeros(K))
        self.assertEqual(result.float32_relative_deviation, 0.0)

    def test_tiny_kernel_lost_in_float32_is_not_reported_as_agreement(self) -> None:
        # Entries ~1e-200: the unscaled Frobenius norm underflows; float32 rounds a to 0.
        result = _run(Linear(1e-100 * RNG.standard_normal((M, 4))))
        self.assertGreater(np.abs(result.kernel).max(), 0.0)
        self.assertAlmostEqual(result.float32_relative_deviation, 1.0, places=12)

    def test_the_directions_of_the_difference_check_come_from_seed_zero_unless_asked(self) -> None:
        model = Tanh(RNG.standard_normal((M, 4)))
        default, zero, one = (_run(model, **kw).fd_relative_error for kw in ({}, {"seed": 0}, {"seed": 1}))
        self.assertEqual(default, zero)
        self.assertNotEqual(default, one)

    def test_relative_deviation_contract(self) -> None:
        ref = np.array([[2.0, 1.0], [1.0, 3.0]])
        self.assertEqual(pn._relative_deviation(ref, ref), 0.0)
        self.assertEqual(pn._relative_deviation(np.zeros((2, 2)), np.zeros((2, 2))), 0.0)
        self.assertEqual(pn._relative_deviation(np.zeros((2, 2)), ref), float("inf"))
        self.assertAlmostEqual(pn._relative_deviation(1e-200 * ref, 1.1e-200 * ref), 0.1, places=12)


class Tanh(Linear):
    """y = tanh(A theta) with J = diag(1 - y^2) A: the finite differences have a curvature to get wrong."""

    def forward(self) -> torch.Tensor:
        return torch.tanh(self.a @ self.theta)


class TestOperatorMutantGaps(unittest.TestCase):
    """Gaps found by scripts/operator_mutants.py on 2026-12-23. Every older model was linear in its
    parameters, where a one-sided or misplaced difference step is as exact as a central one."""

    def setUp(self) -> None:
        self.model = Tanh(np.random.default_rng(3).standard_normal((M, 4)))

    def test_nonlinear_model_matches_the_analytic_kernel(self) -> None:
        result = _run(self.model)
        y = self.model().detach().numpy()
        jac = PROJ @ ((1 - y**2)[:, None] * self.model.a.numpy())
        np.testing.assert_allclose(result.kernel, jac @ jac.T, rtol=1e-12, atol=1e-14)
        # central differences: error ~ step^2, far below the 1e-6 of a one-sided step
        self.assertLess(result.fd_relative_error, 1e-8)
        self.assertGreater(result.fd_relative_error, 0.0)

    def test_fd_check_probes_around_the_measured_point_and_returns_there(self) -> None:
        seen = []

        def forward(m: torch.nn.Module) -> torch.Tensor:
            seen.append(m.theta.detach().clone())
            return m()

        twin = pn._cast_copy(self.model, torch.float64, torch.complex128)
        rows, _ = pn._gram_rows(twin, forward, PROJ)
        error = pn._fd_check(twin, forward, PROJ, rows, 0, 1e-6)
        start, plus, minus = seen
        torch.testing.assert_close((plus + minus) / 2, start, rtol=0, atol=1e-15)
        torch.testing.assert_close(twin.theta.detach(), start, rtol=0, atol=1e-15)
        # the step is relative: |shift| = step * |theta|, whatever the length of the random direction
        self.assertAlmostEqual(float((plus - start).norm() / (1e-6 * start.norm())), 1.0, places=6)
        # and so is the error: halving the claimed rows is a deviation of one half
        self.assertLess(error, 1e-8)
        self.assertAlmostEqual(pn._fd_check(twin, forward, PROJ, rows / 2, 0, 1e-6), 0.5, places=6)
        self.assertAlmostEqual(pn._fd_check(twin, lambda m: 1e3 * m(), PROJ, 5e2 * rows, 0, 1e-6), 0.5, places=6)

    def test_zero_parameters_still_get_a_step(self) -> None:
        with torch.no_grad():
            self.model.theta.zero_()
        jac = PROJ @ self.model.a.numpy()
        np.testing.assert_allclose(_run(self.model).kernel, jac @ jac.T, rtol=1e-12, atol=1e-14)

    def test_registered_tolerances(self) -> None:
        # spec/PARAM_NTK_v1.md: 1e-6 / 1e-3 for the difference check, 1e-8 for the mode basis.
        self.assertEqual((pn.FD_REL_TOL, pn.FD_REL_TOL_FLOAT32, pn.MODE_ORTHONORMAL_TOL), (1e-6, 1e-3, 1e-8))
        self.assertEqual(pn._FD_STEP, {torch.float64: 1e-6, torch.float32: 4e-3})

    def test_refusals_name_the_broken_rule(self) -> None:
        no_parameters = torch.nn.Identity().eval()
        nan_weights, negative = WEIGHTS.copy(), WEIGHTS.copy()
        nan_weights[0], negative[0] = np.nan, 0.0
        for call, exc, text in (
            (lambda: pn.param_ntk(no_parameters, lambda m: None, MODES, WEIGHTS), pn.ParamNTKError, "no trainable"),
            (lambda: pn.param_ntk("model", lambda m: None, MODES, WEIGHTS), TypeError, "must be a torch.nn.Module"),
            (lambda: pn._projector(MODES[:, 0], WEIGHTS), ValueError, r"modes must be \(M, K\)"),
            (lambda: pn._projector(MODES, WEIGHTS[:-1]), ValueError, r"weights \(M,\)"),
            (lambda: pn._projector(MODES * np.nan, WEIGHTS), ValueError, "must be finite and weights"),
            (lambda: pn._projector(MODES, nan_weights), ValueError, "must be finite and weights"),
            (lambda: pn._projector(MODES, negative), ValueError, "must be finite and weights"),
            (lambda: pn.param_ntk(self.model, lambda m: m() * np.inf, MODES, WEIGHTS), pn.ParamNTKError,
             "forward output must be finite"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(exc, text):
                call()

    def test_the_exact_parameter_list_is_accepted_and_the_result_frozen(self) -> None:
        result = _run(self.model, params=list(self.model.parameters()))
        np.testing.assert_array_equal(result.kernel, _run(self.model).kernel)
        self.assertEqual(len(pn._check_parameters(self.model, None)), 1)
        self.assertEqual(len(pn._check_parameters(self.model, self.model.parameters())), 1)
        with self.assertRaises(FrozenInstanceError):
            result.policy = "other"


if __name__ == "__main__":
    unittest.main()
