"""
test_benchmark_hex_v3.py
========================
Tests for canonical benchmark metrics.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest import mock

import numpy as np
from pathlib import Path

import torch

import benchmark_hex_v3 as benchmark
from benchmark_hex_v3 import (
    BenchmarkReport,
    MetricSpecV4,
    aggregate_forecast_metric,
    aggregate_over_time,
    compute_divergence_step,
    compute_h1_rmse_per_step,
    compute_h1_nrmse_per_step,
    compute_mean_nrmse_per_step,
    compute_nrmse_per_step,
    compute_rmse_per_step,
    compute_threshold_crossing_step,
    evaluate_rollout,
    evaluate_rollout_v4,
    preserve_legacy_report_without_relabeling,
)

T, N, C = 10, 7, 2


def make_target() -> torch.Tensor:
    torch.manual_seed(42)
    return torch.randn(T, N, C) + 2.0  # offset to avoid near-zero norms


def make_pred_close(target: torch.Tensor) -> torch.Tensor:
    return target + 0.01 * torch.randn_like(target)


def make_pred_diverging(target: torch.Tensor) -> torch.Tensor:
    pred = target.clone()
    # Make later timesteps diverge
    for t in range(T):
        pred[t] += 0.1 * (t ** 1.5) * torch.randn(N, C)
    return pred


def make_hex_neighbors() -> torch.Tensor:
    """Simple 7-node hex neighbor array with boundary padding."""
    # Node 0 is center, nodes 1-6 are neighbors
    neighbors = torch.full((N, 6), -1, dtype=torch.long)
    # Center node has all 6 neighbors
    neighbors[0] = torch.tensor([1, 2, 3, 4, 5, 6])
    # Each boundary node has 2 neighbors + center
    for i in range(1, 7):
        n1 = (i % 6) + 1
        n2 = ((i - 2) % 6) + 1
        neighbors[i, 0] = 0
        neighbors[i, 1] = n1
        neighbors[i, 2] = n2
    return neighbors


class TestRMSE(unittest.TestCase):
    def test_identical_predictions_give_zero(self) -> None:
        target = make_target()
        rmse = compute_rmse_per_step(target, target)
        self.assertEqual(rmse.shape, (T,))
        self.assertTrue(torch.allclose(rmse, torch.zeros(T), atol=1e-7))

    def test_rmse_is_positive_for_different_inputs(self) -> None:
        target = make_target()
        pred = make_pred_close(target)
        rmse = compute_rmse_per_step(pred, target)
        self.assertTrue(torch.all(rmse > 0))

    def test_shape_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            compute_rmse_per_step(torch.randn(T, N, C), torch.randn(T, N + 1, C))


class TestNRMSE(unittest.TestCase):
    def test_identical_predictions_give_zero(self) -> None:
        target = make_target()
        nrmse = compute_nrmse_per_step(target, target)
        self.assertTrue(torch.allclose(nrmse, torch.zeros(T), atol=1e-6))

    def test_nrmse_normalized_to_roughly_one_for_random(self) -> None:
        torch.manual_seed(0)
        target = torch.randn(T, N, C)
        pred = torch.randn(T, N, C)
        nrmse = compute_nrmse_per_step(pred, target)
        # nRMSE for independent random should be ~sqrt(2) ≈ 1.41
        mean_nrmse = nrmse.mean().item()
        self.assertGreater(mean_nrmse, 0.5)
        self.assertLess(mean_nrmse, 3.0)

    def test_close_predictions_give_small_nrmse(self) -> None:
        target = make_target()
        pred = make_pred_close(target)
        nrmse = compute_nrmse_per_step(pred, target)
        self.assertTrue(torch.all(nrmse < 0.1))


class TestH1Metrics(unittest.TestCase):
    def test_h1_rmse_without_neighbors_equals_l2(self) -> None:
        target = make_target()
        pred = make_pred_close(target)
        l2 = compute_rmse_per_step(pred, target)
        h1 = compute_h1_rmse_per_step(pred, target, hex_neighbors=None)
        self.assertTrue(torch.allclose(l2, h1))

    def test_h1_rmse_with_neighbors_geq_l2(self) -> None:
        target = make_target()
        pred = make_pred_close(target)
        neighbors = make_hex_neighbors()
        l2 = compute_rmse_per_step(pred, target)
        h1 = compute_h1_rmse_per_step(pred, target, neighbors, h=1.0)
        # H¹ ≥ L² by definition
        self.assertTrue(torch.all(h1 >= l2 - 1e-6))

    def test_h1_nrmse_is_bounded(self) -> None:
        target = make_target()
        pred = make_pred_close(target)
        neighbors = make_hex_neighbors()
        h1_nrmse = compute_h1_nrmse_per_step(pred, target, neighbors, h=1.0)
        self.assertTrue(torch.all(h1_nrmse >= 0))
        self.assertTrue(torch.all(h1_nrmse < 1.0))  # Close predictions

    def test_h1_constant_offset_has_zero_gradient_error(self) -> None:
        target = make_target()
        pred = target + 3.0
        neighbors = make_hex_neighbors()
        l2 = compute_rmse_per_step(pred, target)
        h1 = compute_h1_rmse_per_step(pred, target, neighbors, h=1.0)
        # A spatially constant error has zero H¹ seminorm contribution.
        self.assertTrue(torch.allclose(h1, l2, atol=1e-6))

    def test_identical_zero_field_has_exact_zero_h1_error(self) -> None:
        target = torch.zeros(T, N, 1)
        neighbors = make_hex_neighbors()

        h1 = compute_h1_rmse_per_step(target, target, neighbors, h=1.0)
        h1_nrmse = compute_h1_nrmse_per_step(
            target,
            target,
            neighbors,
            h=1.0,
        )

        self.assertTrue(torch.equal(h1, torch.zeros_like(h1)))
        self.assertTrue(torch.equal(h1_nrmse, torch.zeros_like(h1_nrmse)))

    def test_h1_opposite_gradient_not_lost_by_magnitude_cancellation(self) -> None:
        neighbors = make_hex_neighbors()
        target = torch.zeros(1, N, 1)
        target[0, 1:, 0] = torch.tensor([1.0, 2.0, 1.0, -1.0, -2.0, -1.0])
        pred = -target

        l2 = compute_rmse_per_step(pred, target)
        h1 = compute_h1_rmse_per_step(pred, target, neighbors, h=1.0)

        # Old implementation compared |grad(pred)| with |grad(target)| and
        # therefore cancelled this case.  H¹ must use grad(pred-target).
        self.assertGreater(h1.item(), l2.item())


def make_star_patch(h: float) -> tuple[list[tuple[float, float]], torch.Tensor]:
    """Regular hex patch: centre with a full six-ring at distance ``h``.

    Ring nodes list ONLY the centre as neighbour. For a linear field
    ``f(x) = g . x`` this makes the discrete gradient proxy an exact oracle
    (derivation in TestH1GradientScaling).
    """
    angles = [k * math.pi / 3.0 for k in range(6)]
    points = [(0.0, 0.0)] + [
        (h * math.cos(a), h * math.sin(a)) for a in angles
    ]
    neighbors = torch.full((7, 6), -1, dtype=torch.long)
    neighbors[0] = torch.tensor([1, 2, 3, 4, 5, 6])
    neighbors[1:, 0] = 0
    return points, neighbors


def linear_field(
    points: list[tuple[float, float]], gx: float, gy: float
) -> torch.Tensor:
    """Field ``g . x`` on ``points`` as a [1, N, 1] float64 rollout."""
    values = [gx * x + gy * y for x, y in points]
    return torch.tensor(values, dtype=torch.float64).reshape(1, len(points), 1)


class TestH1GradientScaling(unittest.TestCase):
    """Exact-magnitude oracle for the hex gradient proxy (PR #30, F30-1).

    For six neighbours at distance h in directions u_k (60 deg apart) and a
    linear field, each difference is h * (g . u_k) and
    sum_k (g . u_k)^2 = 3 |g|^2. The proxy (2 / h^2) * sum / n_valid therefore
    gives exactly |g|^2 at the centre. Each ring node sees only the centre:
    (2 / h^2) * h^2 (g . u_i)^2 = 2 (g . u_i)^2, which sums to 6 |g|^2 over
    the ring. The node-RMS of the gradient over all 7 nodes is thus exactly
    |g| -- independent of h. The pre-PR scaling 2 / (3 h^2) yields |g| / sqrt(3);
    a wrong h power (e.g. 2 / h) yields an h-dependent value. Both must fail.
    """

    GRADIENTS = ((3.0, -4.0), (0.0, 2.5), (-1.25, 0.75))

    def test_centre_gradient_magnitude_is_exact_for_linear_field(self) -> None:
        for h in (0.5, 2.0):
            points, neighbors = make_star_patch(h)
            for gx, gy in self.GRADIENTS:
                with self.subTest(h=h, g=(gx, gy)):
                    field = linear_field(points, gx, gy)[0]
                    grad = benchmark._hex_gradient_magnitude(field, neighbors, h)
                    self.assertAlmostEqual(
                        grad[0, 0].item(), math.hypot(gx, gy), places=12
                    )

    def test_h1_error_uses_exact_gradient_magnitude(self) -> None:
        for h in (0.5, 2.0):
            points, neighbors = make_star_patch(h)
            for gx, gy in self.GRADIENTS:
                with self.subTest(h=h, g=(gx, gy)):
                    target = linear_field(points, 1.0, 2.0) + 0.5
                    error = linear_field(points, gx, gy)
                    pred = target + error
                    l2 = torch.sqrt(torch.mean(error ** 2)).item()
                    expected = math.sqrt(l2 ** 2 + gx ** 2 + gy ** 2)
                    h1 = compute_h1_rmse_per_step(pred, target, neighbors, h=h)
                    self.assertEqual(tuple(h1.shape), (1,))
                    self.assertAlmostEqual(h1.item(), expected, places=12)

    def test_h1_nrmse_uses_exact_gradient_magnitude(self) -> None:
        h = 0.5
        points, neighbors = make_star_patch(h)
        target = linear_field(points, 1.0, 2.0) + 0.5
        error = linear_field(points, 3.0, -4.0)
        pred = target + error
        l2_err = torch.sqrt(torch.mean(error ** 2)).item()
        l2_tgt = torch.sqrt(torch.mean(target ** 2)).item()
        eps = 1e-8
        # |grad target| = |(1, 2)| -> squared 5; |grad error| squared 25.
        expected = math.sqrt(l2_err ** 2 + 25.0) / (
            math.sqrt(l2_tgt ** 2 + 5.0) + eps
        )
        h1n = compute_h1_nrmse_per_step(pred, target, neighbors, h=h, eps=eps)
        self.assertAlmostEqual(h1n.item(), expected, places=12)


class TestDivergenceStep(unittest.TestCase):
    def test_no_divergence_returns_T(self) -> None:
        nrmse = torch.full((T,), 0.1)
        self.assertEqual(compute_divergence_step(nrmse, threshold=1.0), T)

    def test_immediate_divergence_returns_zero(self) -> None:
        nrmse = torch.full((T,), 2.0)
        self.assertEqual(compute_divergence_step(nrmse, threshold=1.0), 0)

    def test_divergence_at_step_5(self) -> None:
        nrmse = torch.cat([
            torch.full((5,), 0.5),
            torch.full((5,), 1.5),
        ])
        self.assertEqual(compute_divergence_step(nrmse, threshold=1.0), 5)


class TestAggregation(unittest.TestCase):
    def test_geometric_mean_of_ones(self) -> None:
        vals = torch.ones(10)
        self.assertAlmostEqual(aggregate_over_time(vals, "geometric_mean"), 1.0, places=5)

    def test_arithmetic_mean(self) -> None:
        vals = torch.tensor([1.0, 2.0, 3.0])
        self.assertAlmostEqual(aggregate_over_time(vals, "arithmetic_mean"), 2.0, places=5)

    def test_max(self) -> None:
        vals = torch.tensor([1.0, 5.0, 3.0])
        self.assertAlmostEqual(aggregate_over_time(vals, "max"), 5.0, places=5)

    def test_geometric_mean_less_than_arithmetic(self) -> None:
        vals = torch.tensor([0.1, 1.0, 10.0])
        geo = aggregate_over_time(vals, "geometric_mean")
        arith = aggregate_over_time(vals, "arithmetic_mean")
        self.assertLess(geo, arith)

    def test_unknown_method_raises(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_over_time(torch.ones(5), "median")


class TestEvaluateRollout(unittest.TestCase):
    def test_basic_rollout_without_hex(self) -> None:
        target = make_target()
        pred = make_pred_close(target)
        result = evaluate_rollout(pred, target)

        self.assertIn("nrmse_per_step", result)
        self.assertIn("rmse_per_step", result)
        self.assertIn("nrmse_mean", result)
        self.assertIn("divergence_step", result)
        self.assertEqual(result["num_steps"], T)
        self.assertEqual(len(result["nrmse_per_step"]), T)
        self.assertNotIn("h1_rmse_per_step", result)

    def test_rollout_with_hex_neighbors(self) -> None:
        target = make_target()
        pred = make_pred_close(target)
        neighbors = make_hex_neighbors()
        result = evaluate_rollout(pred, target, hex_neighbors=neighbors, h=1.0)

        self.assertIn("h1_rmse_per_step", result)
        self.assertIn("h1_nrmse_per_step", result)
        self.assertIn("h1_rmse_mean", result)
        self.assertIn("h1_nrmse_mean", result)
        self.assertEqual(len(result["h1_rmse_per_step"]), T)

    def test_hex_topology_is_prepared_once_per_evaluate_rollout(self) -> None:
        target = make_target()
        pred = make_pred_close(target)
        neighbors = make_hex_neighbors()

        with mock.patch.object(
            benchmark,
            "_prepare_hex_topology",
            wraps=benchmark._prepare_hex_topology,
        ) as prepare:
            evaluate_rollout(pred, target, hex_neighbors=neighbors, h=1.0)

        self.assertEqual(prepare.call_count, 1)

    def test_diverging_rollout_detects_divergence(self) -> None:
        target = make_target()
        pred = make_pred_diverging(target)
        result = evaluate_rollout(pred, target, divergence_threshold=0.5)

        self.assertLess(result["divergence_step"], T)


class TestH1PrecisionAndMemory(unittest.TestCase):
    """PR #30 round 2 (Codex on 44b0e30): fp16 overflow, T-scaling, re-validation."""

    @staticmethod
    def _fp16_case() -> tuple[torch.Tensor, torch.Tensor]:
        # Neighbouring error values +130 / -130: every input and the pointwise
        # squares (16900) are finite in fp16, the stencil difference 260 is
        # too, but 260**2 = 67600 exceeds the fp16 maximum 65504.
        target = torch.ones(2, N, 1, dtype=torch.float16)
        pred = target.clone()
        pred[:, 0, 0] += 130.0
        pred[:, 1, 0] -= 130.0
        return pred, target

    def test_fp16_h1_is_finite_and_matches_float64_reference(self) -> None:
        pred, target = self._fp16_case()
        neighbors = make_hex_neighbors()

        h1_half = compute_h1_rmse_per_step(pred, target, neighbors, h=1.0)
        h1_ref = compute_h1_rmse_per_step(
            pred.double(), target.double(), neighbors, h=1.0
        )
        h1n_half = compute_h1_nrmse_per_step(pred, target, neighbors, h=1.0)
        h1n_ref = compute_h1_nrmse_per_step(
            pred.double(), target.double(), neighbors, h=1.0
        )

        self.assertTrue(torch.isfinite(h1_half).all(), h1_half)
        self.assertEqual(h1_half.dtype, torch.float32)
        # The fp16 inputs are exact integers, so the only difference to the
        # float64 reference is float32 rounding in a handful of operations
        # (float32 eps ~ 1.2e-7); rtol 1e-6 leaves a margin of ~8 ulps.
        torch.testing.assert_close(
            h1_half.double(), h1_ref, rtol=1e-6, atol=0.0
        )
        torch.testing.assert_close(
            h1n_half.double(), h1n_ref, rtol=1e-6, atol=0.0
        )

    def test_fp16_pointwise_metrics_accumulate_in_float32(self) -> None:
        # Error 300: finite in fp16, its square 90000 is not.
        target = torch.ones(2, N, 1, dtype=torch.float16)
        pred = target.clone()
        pred[:, 0, 0] += 300.0
        for fn in (compute_rmse_per_step, compute_nrmse_per_step):
            with self.subTest(metric=fn.__name__):
                half = fn(pred, target)
                ref = fn(pred.double(), target.double())
                self.assertTrue(torch.isfinite(half).all(), half)
                torch.testing.assert_close(
                    half.double(), ref, rtol=1e-6, atol=0.0
                )

    def test_mixed_dtype_repro_f32_pred_f64_target_is_not_zero(self) -> None:
        """Codex on 8b51cda: accumulating in pred's dtype rounded the float64
        target 1 + 1e-10 to the float32 prediction 1 and reported 0 error."""
        pred = torch.ones(1, N, 1, dtype=torch.float32)
        target = torch.full((1, N, 1), 1.0 + 1e-10, dtype=torch.float64)
        rmse = compute_rmse_per_step(pred, target)
        self.assertEqual(rmse.dtype, torch.float64)
        self.assertNotEqual(rmse.item(), 0.0)
        self.assertAlmostEqual(rmse.item(), 1e-10, delta=1e-16)

    def test_mixed_dtypes_accumulate_in_widest_dtype(self) -> None:
        neighbors = make_hex_neighbors()
        pairs = (
            (torch.float32, torch.float64, torch.float64),
            (torch.float64, torch.float32, torch.float64),
            (torch.float16, torch.float64, torch.float64),
            (torch.bfloat16, torch.float32, torch.float32),
            (torch.float16, torch.bfloat16, torch.float32),
            (torch.float16, torch.float16, torch.float32),
            (torch.bfloat16, torch.bfloat16, torch.float32),
        )
        torch.manual_seed(7)
        base_p = torch.randn(3, N, 2)
        base_t = torch.randn(3, N, 2)
        for p_dtype, t_dtype, acc in pairs:
            pred, target = base_p.to(p_dtype), base_t.to(t_dtype)
            # Oracle: both inputs explicitly cast to the expected dtype first.
            ref_p, ref_t = pred.to(acc), target.to(acc)
            cases = {
                "rmse": (compute_rmse_per_step(pred, target),
                         compute_rmse_per_step(ref_p, ref_t)),
                "nrmse": (compute_nrmse_per_step(pred, target),
                          compute_nrmse_per_step(ref_p, ref_t)),
                "h1": (compute_h1_rmse_per_step(pred, target, neighbors),
                       compute_h1_rmse_per_step(ref_p, ref_t, neighbors)),
                "h1n": (compute_h1_nrmse_per_step(pred, target, neighbors),
                        compute_h1_nrmse_per_step(ref_p, ref_t, neighbors)),
            }
            for name, (got, ref) in cases.items():
                with self.subTest(pred=p_dtype, target=t_dtype, metric=name):
                    self.assertEqual(got.dtype, acc)
                    torch.testing.assert_close(got, ref, rtol=0.0, atol=0.0)

    def test_fp16_evaluate_rollout_does_not_raise(self) -> None:
        pred, target = self._fp16_case()
        try:
            result = evaluate_rollout(
                pred, target, hex_neighbors=make_hex_neighbors(), h=1.0
            )
        except ValueError as exc:  # pre-fix: "metric_per_step must be finite"
            self.fail(f"fp16 evaluate_rollout raised on finite input: {exc}")
        for key in ("h1_rmse_per_step", "h1_nrmse_per_step", "nrmse_per_step"):
            with self.subTest(key=key):
                self.assertTrue(all(math.isfinite(v) for v in result[key]))

    def test_unnormalized_h1_skips_unused_target_gradient(self) -> None:
        """H1 RMSE needs one stencil per step; target norm is only for H1 nRMSE."""
        target = make_target()
        pred = make_pred_close(target)
        neighbors = make_hex_neighbors()
        with mock.patch.object(
            benchmark,
            "_hex_gradient_magnitude_prepared",
            wraps=benchmark._hex_gradient_magnitude_prepared,
        ) as kernel:
            compute_h1_rmse_per_step(pred, target, neighbors, h=1.0)
        self.assertEqual(kernel.call_count, T)

    def test_h1_kernel_processes_one_timestep_at_a_time(self) -> None:
        """Peak temporaries must not scale with T (main looped over t).

        Measured quantity: the shape of every field handed to the gradient
        kernel, whose neighbour gather is [prod(batch), N, 6, C]. A vectorised
        call over the whole rollout would pass [T, ...] and gather T times
        more memory.
        """
        neighbors = make_hex_neighbors()
        for shape in ((T, N, C), (T, 3, N, C)):
            with self.subTest(shape=shape):
                torch.manual_seed(0)
                target = torch.randn(*shape)
                pred = target + 0.1 * torch.randn(*shape)
                with mock.patch.object(
                    benchmark,
                    "_hex_gradient_magnitude_prepared",
                    wraps=benchmark._hex_gradient_magnitude_prepared,
                ) as kernel:
                    compute_h1_nrmse_per_step(pred, target, neighbors, h=1.0)
                seen = {tuple(c.args[0].shape) for c in kernel.call_args_list}
                self.assertEqual(seen, {tuple(shape[1:])})
                self.assertEqual(kernel.call_count, 2 * T)

    def test_evaluate_rollout_validates_rollout_once(self) -> None:
        target = make_target()
        pred = make_pred_close(target)
        with mock.patch.object(
            benchmark,
            "_validate_rollout_pair",
            wraps=benchmark._validate_rollout_pair,
        ) as pair, mock.patch.object(
            benchmark,
            "_validate_real_field",
            wraps=benchmark._validate_real_field,
        ) as field:
            evaluate_rollout(pred, target, hex_neighbors=make_hex_neighbors())
        self.assertEqual(pair.call_count, 1)
        self.assertEqual(field.call_count, 0)

    def test_evaluate_rollout_still_rejects_nonfinite(self) -> None:
        target = make_target()
        pred = target.clone()
        pred[3, 2, 1] = float("inf")
        # Must fail at the rollout boundary, not later via a metric vector.
        with self.assertRaisesRegex(
            ValueError, "pred and target must contain only finite values"
        ):
            evaluate_rollout(pred, target, hex_neighbors=make_hex_neighbors())


class TestBenchmarkInputValidation(unittest.TestCase):
    def test_nonfinite_rollout_fails_closed(self) -> None:
        target = make_target()
        pred = target.clone()
        pred[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            compute_nrmse_per_step(pred, target)

    def test_complex_rollout_requires_explicit_metric(self) -> None:
        target = make_target().to(torch.complex64)
        with self.assertRaisesRegex(TypeError, "real floating"):
            compute_rmse_per_step(target, target)

    def test_numpy_real_scalars_are_accepted(self) -> None:
        target = make_target()
        neighbors = make_hex_neighbors()

        compute_nrmse_per_step(target, target, eps=np.float32(1e-6))
        compute_h1_rmse_per_step(
            target,
            target,
            neighbors,
            h=np.float32(1.0),
        )
        step = compute_divergence_step(
            torch.full((T,), 0.1),
            threshold=np.float32(1.0),
        )
        self.assertEqual(step, T)

    def test_nonpositive_h_fails_closed(self) -> None:
        target = make_target()
        neighbors = make_hex_neighbors()
        with self.assertRaisesRegex(ValueError, "h must be finite and > 0"):
            compute_h1_rmse_per_step(target, target, neighbors, h=0.0)

    def test_out_of_range_neighbor_fails_closed(self) -> None:
        target = make_target()
        neighbors = make_hex_neighbors()
        neighbors[0, 0] = N
        with self.assertRaisesRegex(ValueError, "valid node indices"):
            compute_h1_rmse_per_step(target, target, neighbors, h=1.0)

    def test_duplicate_neighbor_fails_closed(self) -> None:
        target = make_target()
        neighbors = make_hex_neighbors()
        neighbors[0, 1] = neighbors[0, 0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compute_h1_rmse_per_step(target, target, neighbors, h=1.0)

    def test_self_neighbor_fails_closed(self) -> None:
        target = make_target()
        neighbors = make_hex_neighbors()
        neighbors[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "self-neighbour"):
            compute_h1_rmse_per_step(target, target, neighbors, h=1.0)

    def test_invalid_geometric_metric_not_silently_clamped(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            aggregate_over_time(torch.tensor([0.1, -0.2, 0.3]), "geometric_mean")
        with self.assertRaisesRegex(ValueError, "finite"):
            aggregate_over_time(
                torch.tensor([0.1, float("nan"), 0.3]),
                "geometric_mean",
            )

    def test_invalid_divergence_threshold_fails_closed(self) -> None:
        nrmse = torch.full((T,), 0.1)
        with self.assertRaisesRegex(ValueError, "finite and >= 0"):
            compute_divergence_step(nrmse, threshold=float("nan"))


class TestBenchmarkReport(unittest.TestCase):
    def test_save_and_load_json(self) -> None:
        target = make_target()
        pred = make_pred_close(target)
        metrics = evaluate_rollout(pred, target)

        report = BenchmarkReport(
            model_name="gino_hex_v3_v2",
            dataset_name="fhn_hex_7node_test",
            metrics=metrics,
            config={"hidden_dim": 64, "lr": 1e-3},
            metadata={"git_hash": "abc123"},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.json"
            report.save_json(path)
            self.assertTrue(path.exists())

            loaded = BenchmarkReport.load_json(path)
            self.assertEqual(loaded.model_name, "gino_hex_v3_v2")
            self.assertEqual(loaded.dataset_name, "fhn_hex_7node_test")
            self.assertEqual(loaded.config["hidden_dim"], 64)
            self.assertAlmostEqual(
                loaded.metrics["nrmse_mean"],
                report.metrics["nrmse_mean"],
                places=6,
            )

    def test_summary_string(self) -> None:
        report = BenchmarkReport(
            model_name="test",
            dataset_name="test_ds",
            metrics={"nrmse_mean": 0.05, "divergence_step": 10},
        )
        s = report.summary()
        self.assertIn("test", s)
        self.assertIn("0.0500", s)


class TestBinary64OverflowContract(unittest.TestCase):
    """Exact Reals beyond binary64 range must fail with the contract ValueError.

    float(Fraction(10**400)) and float(10**400) raise OverflowError, which is
    not a ValueError subclass. Every check captures any exception and asserts
    its exact type, so a regression is an assertion failure, not an error.
    """

    # Smallest integer that float() rounds past binary64 max (half-ulp tie
    # rounds to even, i.e. to 2**1024).
    FIRST_OVERFLOWING_INT = 2**1024 - 2**970
    HUGE_VALUES = (Fraction(10**400), 10**400, 2**1024, FIRST_OVERFLOWING_INT)

    def assert_contract_value_error(self, call, pattern: str) -> None:
        with self.assertRaises(Exception) as ctx:
            call()
        exc = ctx.exception
        self.assertIs(
            type(exc),
            ValueError,
            f"expected contract ValueError, got {type(exc).__name__}: {exc}",
        )
        self.assertRegex(str(exc), pattern)
        self.assertIsInstance(exc.__cause__, OverflowError)

    def test_coerce_real_scalar_and_positive_path(self) -> None:
        target = make_target()
        neighbors = make_hex_neighbors()
        for value in self.HUGE_VALUES:
            with self.subTest(
                value_type=type(value).__name__,
                bits=int(value).bit_length(),
            ):
                self.assert_contract_value_error(
                    lambda: benchmark._coerce_real_scalar(value, name="x"),
                    "^x must be finite$",
                )
                self.assert_contract_value_error(
                    lambda: compute_h1_rmse_per_step(
                        target, target, neighbors, h=value
                    ),
                    "^h must be finite$",
                )
                self.assert_contract_value_error(
                    lambda: compute_nrmse_per_step(target, target, eps=value),
                    "^eps must be finite$",
                )

    def test_nonnegative_path(self) -> None:
        nrmse = torch.full((T,), 0.1)
        for value in self.HUGE_VALUES + (-Fraction(10**400), -(10**400)):
            with self.subTest(
                value_type=type(value).__name__,
                bits=int(value).bit_length(),
                negative=value < 0,
            ):
                self.assert_contract_value_error(
                    lambda: benchmark._validate_nonnegative_finite(
                        value, name="threshold"
                    ),
                    "^threshold must be finite and >= 0$",
                )
                self.assert_contract_value_error(
                    lambda: compute_divergence_step(nrmse, threshold=value),
                    "^threshold must be finite and >= 0$",
                )

    def test_values_at_or_just_below_binary64_max_are_accepted(self) -> None:
        max_float = sys.float_info.max
        nrmse = torch.full((T,), 0.1)
        for value in (
            max_float,
            Fraction(max_float),
            int(max_float),
            self.FIRST_OVERFLOWING_INT - 1,
            Fraction(self.FIRST_OVERFLOWING_INT - 1),
        ):
            with self.subTest(value_type=type(value).__name__):
                for helper in (
                    benchmark._coerce_real_scalar,
                    benchmark._validate_positive_finite,
                    benchmark._validate_nonnegative_finite,
                ):
                    result = helper(value, name="x")
                    self.assertEqual(result, max_float)
                    self.assertIs(type(result), float)
                self.assertEqual(
                    compute_divergence_step(nrmse, threshold=value), T
                )




class TestMetricSpecV4(unittest.TestCase):
    def test_eq31_mean_of_sample_ratios_differs_from_legacy_batch_flattening(self) -> None:
        target = torch.tensor([[[[1.0]], [[100.0]]]], dtype=torch.float64)
        pred = torch.tensor([[[[2.0]], [[110.0]]]], dtype=torch.float64)
        corrected = compute_mean_nrmse_per_step(pred, target)
        legacy = compute_nrmse_per_step(pred, target, eps=1e-12)
        self.assertAlmostEqual(float(corrected[0]), 0.55, places=12)
        self.assertGreater(abs(float(corrected[0] - legacy[0])), 0.4)

    def test_forecast_aggregation_excludes_shared_initial_state(self) -> None:
        values = torch.tensor([0.0, 0.5, 2.0], dtype=torch.float64)
        self.assertAlmostEqual(
            aggregate_forecast_metric(values, exclude_initial_state=True),
            1.0,
            places=12,
        )

    def test_v4_report_is_versioned_and_uses_threshold_crossing_label(self) -> None:
        x = torch.ones((3, 2, 4, 1), dtype=torch.float64)
        result = evaluate_rollout_v4(
            x,
            x,
            spec=MetricSpecV4(zero_reference_policy="zero_if_both_zero"),
        )
        self.assertEqual(result["metric_spec_version"], "4.0")
        self.assertEqual(len(result["metric_spec_digest"]), 64)
        self.assertEqual(result["aggregated_mean_nrmse"], 0.0)
        self.assertIsNone(result["threshold_crossing_step"])
        self.assertNotIn("divergence_step", result)

    def test_threshold_crossing_returns_none_when_no_alarm_occurs(self) -> None:
        values = torch.tensor([0.0, 0.2, 0.9])
        self.assertIsNone(compute_threshold_crossing_step(values, 1.0))
        self.assertEqual(
            compute_threshold_crossing_step(torch.tensor([0.0, 1.1, 0.9]), 1.0),
            1,
        )

    def test_zero_reference_policy_fails_on_nonzero_error(self) -> None:
        target = torch.zeros((2, 1, 2, 1), dtype=torch.float64)
        pred = target.clone()
        pred[1] = 1.0
        with self.assertRaises(ZeroDivisionError):
            compute_mean_nrmse_per_step(
                pred,
                target,
                zero_reference_policy="zero_if_both_zero",
            )

    def test_identity_fields_are_fixed(self) -> None:
        for kwargs in ({"name": "rmse"}, {"version": "99"}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                MetricSpecV4(**kwargs)

    def test_index_zero_dropped_only_for_shared_initial_state(self) -> None:
        target = torch.ones((3, 2, 4, 1), dtype=torch.float64)
        pred = target.clone()
        pred[0] = 5.0  # forecast-only input: index 0 is a prediction
        pred[1:] = 1.5
        with self.assertRaisesRegex(ValueError, "shared initial state"):
            evaluate_rollout_v4(pred, target)
        forecast_only = evaluate_rollout_v4(
            pred, target, spec=MetricSpecV4(exclude_initial_state=False))
        self.assertGreater(forecast_only["aggregated_mean_nrmse"], 0.0)
        self.assertEqual(forecast_only["num_timesteps"], 3)  # the time axis (3), not the batch (2)

    def test_semantics_label_follows_aggregation(self) -> None:
        x = torch.ones((3, 2, 4, 1), dtype=torch.float64)
        labels = {
            agg: evaluate_rollout_v4(x, x, spec=MetricSpecV4(time_aggregation=agg))[
                "metric_semantics"]
            for agg in ("geometric_mean", "arithmetic_mean", "max")
        }
        self.assertIn("; Eq32_geometric_mean_forecast_only", labels["geometric_mean"])
        for agg in ("arithmetic_mean", "max"):
            self.assertIn(f"not_Eq32_{agg}", labels[agg])
            self.assertNotIn("; Eq32", labels[agg])
        all_steps = evaluate_rollout_v4(
            x, x, spec=MetricSpecV4(exclude_initial_state=False))["metric_semantics"]
        self.assertIn("not_Eq32_geometric_mean_all_steps", all_steps)

    def test_legacy_migration_carries_interpretation_parameters(self) -> None:
        migrated = preserve_legacy_report_without_relabeling({"metrics": {
            "nrmse_mean": 0.3, "divergence_step": 10, "num_steps": 10,
            "aggregation_method": "max", "divergence_threshold": 0.5}})
        self.assertEqual(migrated["legacy_num_steps"], 10)
        self.assertEqual(migrated["legacy_aggregation_method"], "max")
        self.assertEqual(migrated["legacy_divergence_threshold"], 0.5)
        self.assertTrue(migrated["legacy_divergence_step_is_no_crossing_sentinel"])

    def test_summary_reads_v4_result(self) -> None:
        x = torch.ones((3, 2, 4, 1), dtype=torch.float64)
        y = x.clone()
        y[1:] = 1.5
        metrics = evaluate_rollout_v4(y, x)
        line = BenchmarkReport(model_name="m", dataset_name="d", metrics=metrics).summary()
        self.assertIn(f"mean_nRMSE_v4.0={metrics['aggregated_mean_nrmse']:.4f}", line)
        self.assertIn("crossing_step=none", line)
        self.assertNotIn("div_step=?", line)

    def test_rank2_single_sample_equals_explicit_batch_of_one(self) -> None:
        torch.manual_seed(0)
        target = torch.rand(5, 7, dtype=torch.float64) + 0.5
        pred = target + 0.1 * torch.rand(5, 7, dtype=torch.float64)
        pred[0] = target[0]
        try:
            two_d = evaluate_rollout_v4(pred, target)
        except (TypeError, ValueError) as exc:  # contract: [T, DOF] is accepted
            self.fail(f"[T, DOF] input rejected: {exc}")
        explicit = evaluate_rollout_v4(pred.unsqueeze(1), target.unsqueeze(1))
        self.assertEqual(two_d, explicit)
        self.assertTrue(torch.equal(compute_mean_nrmse_per_step(pred, target),
                                    compute_mean_nrmse_per_step(pred.unsqueeze(1),
                                                                target.unsqueeze(1))))

    def test_exclude_initial_state_must_be_bool(self) -> None:
        for bad in ("false", "true", 1, 0, None):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                MetricSpecV4(exclude_initial_state=bad)
        self.assertFalse(MetricSpecV4(exclude_initial_state=False).exclude_initial_state)

    def test_legacy_report_is_not_silently_relabelled(self) -> None:
        migrated = preserve_legacy_report_without_relabeling(
            {"metrics": {"nrmse_mean": 0.12, "divergence_step": 7}}
        )
        self.assertEqual(migrated["legacy_nrmse_mean"], 0.12)
        self.assertEqual(migrated["legacy_divergence_step"], 7)
        self.assertIsNone(migrated["corrected_aggregated_mean_nrmse"])
        self.assertIsNone(migrated["threshold_crossing_step"])


def _pure_rms(rows) -> float:
    values = [float(x) for x in rows]
    return math.sqrt(math.fsum(x * x for x in values) / len(values))


class TestOperatorMutantGaps(unittest.TestCase):
    """Gaps shown by scripts/operator_mutants.py on 2026-12-24 (92 survivors).

    The largest one: with ``numerator * denominator`` instead of ``/`` in the
    nRMSE kernel, and the same in the H1 variant of evaluate_rollout, every
    test passed. Expected values here come from a second path (plain Python
    sums), not from the module under test.
    """

    def setUp(self) -> None:
        generator = torch.Generator().manual_seed(7)
        self.target = 3.0 + torch.randn(4, 7, 2, generator=generator, dtype=torch.float64)
        self.pred = self.target + 0.2 * torch.randn(4, 7, 2, generator=generator, dtype=torch.float64)

    def _expected_nrmse(self, eps: float) -> list[float]:
        out = []
        for p, y in zip(self.pred, self.target):
            p_flat, y_flat = p.flatten().tolist(), y.flatten().tolist()
            out.append(_pure_rms(a - b for a, b in zip(p_flat, y_flat)) / (_pure_rms(y_flat) + eps))
        return out

    def _assert_close(self, got, expected) -> None:
        self.assertEqual(len(got), len(expected))
        for a, b in zip(got, expected):
            self.assertLessEqual(abs(a - b), 1e-12 * max(1.0, abs(b)), (a, b))

    # -- values --------------------------------------------------------------

    def test_nrmse_equals_an_independent_calculation(self) -> None:
        for eps in (1e-8, 0.5):
            with self.subTest(eps=eps):
                expected = self._expected_nrmse(eps)
                self._assert_close(compute_nrmse_per_step(self.pred, self.target, eps=eps).tolist(), expected)
                self._assert_close(evaluate_rollout(self.pred, self.target, eps=eps)["nrmse_per_step"], expected)
                # Without a topology the normalised H1 error is the nRMSE.
                self._assert_close(compute_h1_nrmse_per_step(self.pred, self.target, eps=eps).tolist(), expected)

    def test_default_eps_is_the_documented_one(self) -> None:
        # A zero target leaves eps alone in the denominator.
        target = torch.zeros(1, 7, 2, dtype=torch.float64)
        pred = torch.ones_like(target)
        neighbors = make_hex_neighbors()
        for name, value in (
            ("nrmse", compute_nrmse_per_step(pred, target)[0].item()),
            ("h1_nrmse", compute_h1_nrmse_per_step(pred, target, neighbors)[0].item()),
            ("rollout", evaluate_rollout(pred, target)["nrmse_per_step"][0]),
            ("rollout_h1", evaluate_rollout(pred, target, hex_neighbors=neighbors)["h1_nrmse_per_step"][0]),
        ):
            with self.subTest(metric=name):
                self.assertAlmostEqual(value * 1e-8, 1.0, places=9)

    def test_rollout_h1_agrees_with_the_single_metric_functions(self) -> None:
        neighbors = make_hex_neighbors()
        for h, eps in ((1.0, 1e-8), (0.5, 0.25)):
            with self.subTest(h=h, eps=eps):
                out = evaluate_rollout(self.pred, self.target, hex_neighbors=neighbors, h=h, eps=eps)
                h1 = compute_h1_rmse_per_step(self.pred, self.target, neighbors, h=h).tolist()
                norm = compute_h1_rmse_per_step(torch.zeros_like(self.target), self.target, neighbors, h=h)
                self._assert_close(out["h1_rmse_per_step"], h1)
                self._assert_close(out["h1_nrmse_per_step"], [a / (b + eps) for a, b in zip(h1, norm.tolist())])
                self._assert_close(
                    compute_h1_nrmse_per_step(self.pred, self.target, neighbors, h=h, eps=eps).tolist(),
                    out["h1_nrmse_per_step"])

    def test_default_grid_spacing_is_one(self) -> None:
        neighbors = make_hex_neighbors()
        explicit = evaluate_rollout(self.pred, self.target, hex_neighbors=neighbors, h=1.0)
        self.assertEqual(evaluate_rollout(self.pred, self.target, hex_neighbors=neighbors), explicit)
        self.assertEqual(compute_h1_rmse_per_step(self.pred, self.target, neighbors).tolist(),
                         explicit["h1_rmse_per_step"])
        self.assertEqual(compute_h1_nrmse_per_step(self.pred, self.target, neighbors).tolist(),
                         explicit["h1_nrmse_per_step"])

    def test_geometric_mean_floor_is_1e_12(self) -> None:
        self.assertAlmostEqual(
            aggregate_over_time(torch.zeros(3, dtype=torch.float64)) / 1e-12, 1.0, places=9)

    def test_forecast_aggregates_have_the_values_of_their_definition(self) -> None:
        values = torch.tensor([9.0, 1.0, 4.0, 16.0], dtype=torch.float64)
        for method, all_steps, forecast in (
            ("geometric_mean", 576.0 ** 0.25, 4.0),
            ("arithmetic_mean", 7.5, 7.0),
            ("max", 16.0, 16.0),
        ):
            with self.subTest(method=method):
                self.assertAlmostEqual(aggregate_forecast_metric(values, method=method), forecast, places=12)
                self.assertAlmostEqual(
                    aggregate_forecast_metric(values, method=method, exclude_initial_state=False),
                    all_steps, places=12)
        # Zero is a value of the v4 geometric mean, not a floor; one is not zero.
        self.assertEqual(aggregate_forecast_metric(torch.tensor([5.0, 0.0, 2.0])), 0.0)
        with self.assertRaisesRegex(ValueError, "Unknown aggregation method"):
            aggregate_forecast_metric(values, method="median")
        with self.assertRaisesRegex(ValueError, "no forecast timesteps remain"):
            aggregate_forecast_metric(torch.ones(1))

    def test_thresholds_are_strict_and_default_to_one(self) -> None:
        for values, legacy, v4 in (([0.5, 1.0, 1.0], 3, None), ([0.5, 1.0, 1.5], 2, 2)):
            with self.subTest(values=values):
                series = torch.tensor(values)
                self.assertEqual(compute_divergence_step(series), legacy)
                self.assertEqual(compute_threshold_crossing_step(series), v4)
        target = torch.ones(3, 7, 1, dtype=torch.float64)
        factor = torch.tensor([1.0, 1.9, 2.5], dtype=torch.float64).view(3, 1, 1)
        self.assertEqual(evaluate_rollout(target * factor, target)["divergence_step"], 2)
        self.assertEqual(evaluate_rollout(target * factor, target)["divergence_threshold"], 1.0)
        v4_report = evaluate_rollout_v4(target * factor, target)
        self.assertEqual((v4_report["threshold_crossing_step"], v4_report["threshold"]), (2, 1.0))

    def test_zero_reference_policies(self) -> None:
        target = torch.tensor([[[0.0], [0.0]], [[3.0], [4.0]]], dtype=torch.float64)  # [T=2, N=2, C=1]
        pred = torch.tensor([[[0.0], [0.0]], [[3.0], [4.5]]], dtype=torch.float64)
        got = compute_mean_nrmse_per_step(pred, target, zero_reference_policy="zero_if_both_zero")
        self._assert_close(got.tolist(), [0.0, 0.1])
        # "error" refuses the zero reference even without an error, and says where.
        with self.assertRaisesRegex(ZeroDivisionError, r"zero reference norm at \[t,b\]=\[0, 0\]"):
            compute_mean_nrmse_per_step(pred, target)
        # The first offending entry is named, not a later one.
        both = torch.zeros(3, 2, 1, 1, dtype=torch.float64)
        both[0] = 1.0
        with self.assertRaisesRegex(ZeroDivisionError, r"zero reference norm at \[t,b\]=\[1, 0\]"):
            compute_mean_nrmse_per_step(both, both)
        for size in (0.25, 1.0):
            with self.subTest(error=size):
                bad = both.clone()
                bad[1, 1] = size
                with self.assertRaisesRegex(ZeroDivisionError, r"nonzero error .* at \[t,b\]=\[1, 1\]"):
                    compute_mean_nrmse_per_step(bad, both, zero_reference_policy="zero_if_both_zero")
        with self.assertRaisesRegex(ValueError, "unsupported zero_reference_policy"):
            compute_mean_nrmse_per_step(pred, target, zero_reference_policy="ignore")

    # -- refusals ------------------------------------------------------------

    def test_rollout_pair_is_refused_with_its_own_message(self) -> None:
        good = torch.ones(2, 7, 1)
        for name, pred, target, error, message in (
            ("pred not a tensor", [[1.0]], good, TypeError, "torch.Tensor instances"),
            ("target not a tensor", good, [[1.0]], TypeError, "torch.Tensor instances"),
            ("rank 2", good[0], good[0], ValueError, "must have shape"),
            ("empty", torch.ones(2, 0, 1), torch.ones(2, 0, 1), ValueError, "non-empty"),
            ("integer pred", good.long(), good, TypeError, "real floating tensors only"),
            ("integer target", good, good.long(), TypeError, "real floating tensors only"),
            ("other device", good, good.to("meta"), ValueError, "same device"),
        ):
            for call in (compute_rmse_per_step, compute_nrmse_per_step, compute_h1_rmse_per_step,
                         compute_h1_nrmse_per_step, evaluate_rollout):
                with self.subTest(case=name, function=call.__name__):
                    with self.assertRaisesRegex(error, message):
                        call(pred, target)
        for name, pred, target, error, message in (
            ("shape", good, torch.ones(2, 6, 1), ValueError, "Shape mismatch"),
            ("nan", good * math.nan, good, ValueError, "finite values"),
        ):
            with self.subTest(case=name):
                with self.assertRaisesRegex(error, message):
                    compute_mean_nrmse_per_step(pred, target)

    def test_scalars_are_refused_with_their_name(self) -> None:
        pair = (self.pred, self.target)
        neighbors = make_hex_neighbors()
        for value, error in ((True, TypeError), ("1", TypeError), (None, TypeError), (1j, TypeError),
                             (math.nan, ValueError), (math.inf, ValueError), (-1.0, ValueError)):
            for name, call in (
                ("eps", lambda v: compute_nrmse_per_step(*pair, eps=v)),
                ("h", lambda v: compute_h1_rmse_per_step(*pair, neighbors, h=v)),
                ("threshold", lambda v: compute_divergence_step(torch.ones(2), v)),
                ("divergence_threshold", lambda v: evaluate_rollout(*pair, divergence_threshold=v)),
            ):
                with self.subTest(value=value, name=name):
                    with self.assertRaisesRegex(error, rf"^{name} must be"):
                        call(value)
        # Zero is a valid threshold, but neither a valid eps nor a valid h.
        self.assertEqual(compute_divergence_step(torch.tensor([0.0, 0.1]), 0.0), 1)
        for call in (lambda: compute_nrmse_per_step(*pair, eps=0.0),
                     lambda: compute_h1_rmse_per_step(*pair, neighbors, h=0.0)):
            with self.assertRaisesRegex(ValueError, "> 0"):
                call()

    def test_metric_vectors_are_refused_with_their_own_message(self) -> None:
        for name, vector, error, message in (
            ("list", [1.0, 2.0], TypeError, "must be a torch.Tensor"),
            ("rank 0", torch.tensor(1.0), ValueError, "non-empty 1D"),
            ("rank 2", torch.ones(2, 2), ValueError, "non-empty 1D"),
            ("empty", torch.ones(0), ValueError, "non-empty 1D"),
            ("integer", torch.ones(2, dtype=torch.long), TypeError, "floating dtype"),
            ("nan", torch.tensor([1.0, math.nan]), ValueError, "finite values"),
            ("negative", torch.tensor([1.0, -1.0]), ValueError, "non-negative"),
        ):
            for call in (compute_divergence_step, aggregate_over_time,
                         compute_threshold_crossing_step, aggregate_forecast_metric):
                with self.subTest(case=name, function=call.__name__):
                    with self.assertRaisesRegex(error, message):
                        call(vector)
        # One step is a valid series.
        self.assertEqual(compute_divergence_step(torch.tensor([2.0])), 0)

    def test_hex_topology_refusals(self) -> None:
        field = self.target[0]
        good = make_hex_neighbors()
        lonely = good.clone()
        lonely[3] = -1
        prepare = benchmark._prepare_hex_topology
        for name, call, error, message in (
            ("field list", lambda: prepare([1.0], good, 1.0), TypeError, "field must be a torch.Tensor"),
            ("field rank 1", lambda: prepare(torch.ones(7), good, 1.0), TypeError, "node/channel axes"),
            ("field integer", lambda: prepare(field.long(), good, 1.0), TypeError, "node/channel axes"),
            ("field nan", lambda: prepare(field * math.nan, good, 1.0), ValueError, "finite values"),
            ("neighbours list", lambda: prepare(field, good.tolist(), 1.0), TypeError, "must be a torch.Tensor"),
            ("neighbours shape", lambda: prepare(field, good[:, :5], 1.0), ValueError, r"shape \[7, 6\]"),
            ("neighbours float", lambda: prepare(field, good.double(), 1.0), TypeError, "int32 or torch.int64"),
            ("below -1", lambda: prepare(field, torch.where(good < 0, -2, good), 1.0), ValueError, "entries"),
            ("no neighbour", lambda: prepare(field, lonely, 1.0), ValueError, "at least one valid neighbour"),
        ):
            with self.subTest(case=name):
                with self.assertRaisesRegex(error, message):
                    call()
        self.assertEqual(prepare(field, good.int(), 1.0).n_nodes, 7)
        single = torch.full((2, 6), -1)
        single[0, 0], single[1, 0] = 1, 0  # one neighbour each is enough
        self.assertEqual(prepare(torch.ones(2, 1), single, 1.0).n_valid.flatten().tolist(), [1, 1])
        topology = prepare(field, good, 1.0)
        with self.assertRaisesRegex(ValueError, "field has 6 nodes but topology has 7"):
            benchmark._hex_gradient_magnitude_prepared(field[:6], topology)

    # -- MetricSpec v4 and report --------------------------------------------

    def test_metric_spec_refuses_unknown_choices_and_describes_itself(self) -> None:
        for field, value in (("sample_reduction", "ratio_of_means"), ("time_aggregation", "median"),
                             ("zero_reference_policy", "ignore")):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    MetricSpecV4(**{field: value})
        self.assertEqual(MetricSpecV4().to_dict(), {
            "name": "mean_nrmse", "version": "4.0", "sample_reduction": "mean_of_ratios",
            "time_aggregation": "geometric_mean", "exclude_initial_state": True,
            "zero_reference_policy": "error"})
        with self.assertRaises(AttributeError):
            MetricSpecV4().version = "5.0"  # type: ignore[misc]

    def test_metric_spec_digest_is_the_sha256_of_the_canonical_json(self) -> None:
        # Written out by hand: a changed serialisation would silently give
        # every stored report another identity.
        canonical = ('{"exclude_initial_state":true,"name":"mean_nrmse",'
                     '"sample_reduction":"mean_of_ratios","time_aggregation":"geometric_mean",'
                     '"version":"4.0","zero_reference_policy":"error"}')
        self.assertEqual(benchmark.metric_spec_digest(MetricSpecV4()),
                         hashlib.sha256(canonical.encode("utf-8")).hexdigest())

    def test_legacy_report_with_one_missing_parameter_has_no_sentinel_verdict(self) -> None:
        key = "legacy_divergence_step_is_no_crossing_sentinel"
        for metrics, expected in (({"divergence_step": 5}, None), ({"num_steps": 5}, None),
                                  ({"divergence_step": 5, "num_steps": 5}, True),
                                  ({"divergence_step": 2, "num_steps": 5}, False)):
            with self.subTest(metrics=metrics):
                self.assertIs(preserve_legacy_report_without_relabeling({"metrics": metrics})[key], expected)

    def test_report_file_and_summary(self) -> None:
        metrics = evaluate_rollout(self.pred, self.target, hex_neighbors=make_hex_neighbors())
        report = BenchmarkReport(model_name="Modell \u00e4", dataset_name="d", metrics=metrics)
        self.assertIn(f"H1_nRMSE={metrics['h1_nrmse_mean']:.4f}", report.summary())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a" / "b" / "report.json"
            self.assertEqual(report.save_json(path), str(path))
            text = path.read_text(encoding="utf-8")
            self.assertEqual(text, json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            self.assertEqual(BenchmarkReport.load_json(path), report)
            self.assertEqual(report.save_json(path), str(path))  # an existing directory is fine


class TestPublicApiMatchesMetricSpecV4(unittest.TestCase):
    """Issue #59 (P2): every name spec/METRIC_SPEC_v4.md section 0 lists as
    part of the v4 contract is exported in ``__all__`` and exists. Before the
    fix ``metric_semantics_label`` was public in the spec but missing from
    ``__all__`` (Codex round 3 on #58)."""

    _SPEC = Path(__file__).resolve().parents[2] / "spec" / "METRIC_SPEC_v4.md"

    def _spec_public_names(self) -> list:
        text = self._SPEC.read_text(encoding="utf-8")
        section = text.split("## 0. Oeffentliche Namen", 1)
        self.assertEqual(len(section), 2, "spec section 0 is missing")
        body = section[1].split("\n## ", 1)[0]
        names = [line[3:-1] for line in body.splitlines()
                 if line.startswith("- `") and line.endswith("`")]
        self.assertGreaterEqual(len(names), 1)
        return names

    def test_spec_public_names_are_exported(self) -> None:
        names = self._spec_public_names()
        self.assertIn("metric_semantics_label", names)
        for name in names:
            with self.subTest(name=name):
                self.assertIn(name, benchmark.__all__)
                self.assertTrue(callable(getattr(benchmark, name)))

    def test_star_import_provides_metric_semantics_label(self) -> None:
        namespace: dict = {}
        exec("from benchmark_hex_v3 import *", namespace)
        self.assertIs(namespace["metric_semantics_label"], benchmark.metric_semantics_label)

    def test_all_names_resolve(self) -> None:
        self.assertEqual(len(benchmark.__all__), len(set(benchmark.__all__)))
        for name in benchmark.__all__:
            with self.subTest(name=name):
                self.assertTrue(hasattr(benchmark, name))


if __name__ == "__main__":
    unittest.main()
