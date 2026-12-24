"""
test_ema_hex_v3.py
==================
Tests for the EMA wrapper module.
"""
from __future__ import annotations

import math
import unittest
from unittest import mock

import torch
import torch.nn as nn

from ema_hex_v3 import create_ema_model, load_ema_state, save_ema_state


class DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)
        self.bn = nn.BatchNorm1d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.linear(x))


class TestCreateEMA(unittest.TestCase):
    def test_ema_model_created(self) -> None:
        model = DummyModel()
        ema = create_ema_model(model, decay=0.999)
        self.assertIsNotNone(ema)
        self.assertIsInstance(ema, torch.optim.swa_utils.AveragedModel)

    def test_ema_initial_copy(self) -> None:
        model = DummyModel()
        ema = create_ema_model(model, decay=0.999)
        # First update_parameters copies
        ema.update_parameters(model)
        # Weights should match after first update
        for (k1, v1), (k2, v2) in zip(
            model.state_dict().items(), ema.module.state_dict().items()
        ):
            self.assertTrue(torch.equal(v1, v2), msg=f"Mismatch in {k1}")

    def test_ema_diverges_after_training_step(self) -> None:
        model = DummyModel()
        ema = create_ema_model(model, decay=0.999)
        ema.update_parameters(model)

        # Simulate training step
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        x = torch.randn(8, 4)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()

        # EMA not updated yet — should differ from model
        ema_sd = ema.module.state_dict()
        model_sd = model.state_dict()
        any_different = False
        for k in model_sd:
            if not torch.equal(model_sd[k], ema_sd[k]):
                any_different = True
                break
        self.assertTrue(any_different)

        # Now update EMA
        ema.update_parameters(model)
        # EMA should be between old and new (decay=0.999, mostly old)


class MaskedModel(nn.Module):
    """DummyModel plus a mask buffer of the shape of a causal attention mask (-inf above the diagonal)."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)
        self.bn = nn.BatchNorm1d(2)
        self.register_buffer("mask", torch.triu(torch.full((2, 2), -float("inf")), diagonal=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.linear(x))
        return h @ torch.softmax(self.mask, dim=-1)


def _train(model: nn.Module, ema, steps: int, seed: int = 0) -> None:
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    for _ in range(steps):
        x = torch.randn(8, 4, generator=gen)
        opt.zero_grad()
        model(x).pow(2).mean().backward()
        opt.step()
        ema.update_parameters(model)


class TestInfiniteBuffers(unittest.TestCase):
    """use_buffers=True with a -inf buffer: torch's lerp makes it NaN on the second update
    (measured red on fd02452: EMA validation val_loss=nan each epoch, the run finished)."""

    def test_minus_inf_mask_stays_and_the_ema_forward_is_finite(self) -> None:
        torch.manual_seed(0)
        model = MaskedModel()
        ema = create_ema_model(model, decay=0.9)
        _train(model, ema, steps=5)
        self.assertTrue(torch.equal(ema.module.mask, model.mask))
        ema.eval()
        self.assertTrue(bool(torch.isfinite(ema(torch.randn(3, 4))).all()))

    def test_without_the_wrapper_torch_turns_the_mask_nan(self) -> None:
        # negative control: the plain torch construction this module wraps
        torch.manual_seed(0)
        model = MaskedModel()
        ema = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.9), use_buffers=True)
        _train(model, ema, steps=2)
        self.assertTrue(bool(torch.isnan(ema.module.mask[0, 1])))

    def test_finite_values_are_bitwise_the_plain_lerp(self) -> None:
        # the wrapper changes no finite value: parameters, BatchNorm statistics and
        # the finite mask entries equal the plain torch EMA bit for bit
        torch.manual_seed(0)
        model_a, model_b = MaskedModel(), MaskedModel()
        model_b.load_state_dict(model_a.state_dict())
        ema_a = create_ema_model(model_a, decay=0.9)
        ema_b = torch.optim.swa_utils.AveragedModel(
            model_b, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.9), use_buffers=True)
        _train(model_a, ema_a, steps=6)
        _train(model_b, ema_b, steps=6)
        state_b = ema_b.module.state_dict()
        for key, value in ema_a.module.state_dict().items():
            other = state_b[key]
            finite = torch.isfinite(other) if other.is_floating_point() else torch.ones_like(other, dtype=torch.bool)
            self.assertTrue(torch.equal(value[finite], other[finite]), key)
        self.assertTrue(bool(torch.isfinite(ema_a.module.bn.running_var).all()))

    def test_mixed_infinite_entries_get_the_exact_ema(self) -> None:
        # torch's lerp is NaN for several of these (measured: lerp(inf, 1, 0.01),
        # lerp(1, -inf, 0.5)); the exact EMA lets the infinite side win, opposite
        # infinities are NaN, a NaN stays NaN, finite entries are torch's lerp
        inf, nan = float("inf"), float("nan")
        before = [-inf, 0.5, inf, 1.0, inf, nan, -inf, nan]
        after = [-inf, -inf, -inf, 3.0, 1.0, 1.0, nan, -inf]
        for decay in (0.5, 0.99, 0.0001):
            with self.subTest(decay=decay):
                model = nn.Linear(2, 2)
                model.register_buffer("b", torch.tensor(before))
                ema = create_ema_model(model, decay=decay)
                ema.update_parameters(model)  # first call copies
                model.b.copy_(torch.tensor(after))
                ema.update_parameters(model)
                expected = [-inf, -inf, nan, torch.lerp(torch.tensor(1.0), torch.tensor(3.0), 1 - decay).item(),
                            inf, nan, nan, nan]
                for got, want in zip(ema.module.b.tolist(), expected):
                    if math.isnan(want):
                        self.assertTrue(math.isnan(got), (decay, got, want))
                    else:
                        self.assertEqual(got, want, decay)

    def test_decay_one_keeps_and_decay_zero_takes(self) -> None:
        inf = float("inf")
        for decay, want in ((1.0, [inf, 2.0, -inf]), (0.0, [1.0, -inf, -inf])):
            with self.subTest(decay=decay):
                model = nn.Linear(2, 2)
                model.register_buffer("b", torch.tensor([inf, 2.0, -inf]))
                ema = create_ema_model(model, decay=decay)
                ema.update_parameters(model)
                model.b.copy_(torch.tensor([1.0, -inf, -inf]))
                ema.update_parameters(model)
                self.assertEqual(ema.module.b.tolist(), want)

    def test_parameters_are_left_to_torch(self) -> None:
        # contract (cost): only buffers are read; an infinite parameter follows torch's
        # lerp (inf - inf = NaN) -- the runner stops on a non-finite parameter anyway
        model = nn.Linear(2, 2)
        with torch.no_grad():
            model.weight[0, 0] = float("inf")
        ema = create_ema_model(model, decay=0.99)
        ema.update_parameters(model)
        ema.update_parameters(model)
        self.assertTrue(bool(torch.isnan(ema.module.weight[0, 0])))

    def test_buffers_replaced_by_a_move_are_still_recognised(self) -> None:
        # Module._apply (to(), float(), ...) swaps the buffer tensors: the buffer set is read per update
        torch.manual_seed(0)
        model = MaskedModel()
        ema = create_ema_model(model, decay=0.9)
        ema.update_parameters(model)
        ema.module._apply(lambda t: t.clone())
        _train(model, ema, steps=2)
        self.assertTrue(torch.equal(ema.module.mask, model.mask))

    def test_without_use_buffers_the_buffers_are_copied(self) -> None:
        torch.manual_seed(0)
        model = MaskedModel()
        ema = create_ema_model(model, decay=0.9, use_buffers=False)
        _train(model, ema, steps=3)
        self.assertTrue(torch.equal(ema.module.mask, model.mask))
        self.assertTrue(torch.equal(ema.module.bn.running_mean, model.bn.running_mean))


class TestScalarFallback(unittest.TestCase):
    """PyTorch < 2.0 Pfad: get_ema_multi_avg_fn fehlt -> scalar avg_fn Fallback."""

    def test_fallback_used_and_ema_math_correct(self) -> None:
        model = nn.Linear(2, 1, bias=False)
        with mock.patch.object(
            torch.optim.swa_utils,
            "get_ema_multi_avg_fn",
            side_effect=AttributeError("PyTorch < 2.0"),
        ):
            ema = create_ema_model(model, decay=0.5, use_buffers=False)
        self.assertIsInstance(ema, torch.optim.swa_utils.AveragedModel)

        with torch.no_grad():
            model.weight.fill_(1.0)
        ema.update_parameters(model)  # first update copies
        self.assertTrue(torch.allclose(ema.module.weight, torch.ones_like(model.weight)))

        with torch.no_grad():
            model.weight.fill_(3.0)
        ema.update_parameters(model)  # 0.5 * 1.0 + 0.5 * 3.0 = 2.0
        self.assertTrue(
            torch.allclose(ema.module.weight, torch.full_like(model.weight, 2.0))
        )


class TestSaveLoadEMA(unittest.TestCase):
    def test_save_ema_state_contains_keys(self) -> None:
        model = DummyModel()
        ema = create_ema_model(model, decay=0.999)
        ema.update_parameters(model)
        state = save_ema_state(ema)
        self.assertIn("ema_model_state_dict", state)
        self.assertIn("n_averaged", state)
        self.assertIn("ema_full_state_dict", state)

    def test_load_via_ema_model_state_dict_only(self) -> None:
        model = DummyModel()
        ema = create_ema_model(model, decay=0.999)
        ema.update_parameters(model)
        ema.update_parameters(model)
        state = save_ema_state(ema)
        # Nur der Legacy-Teil (ohne ema_full_state_dict) -> zweiter Load-Pfad.
        legacy_state = {
            "ema_model_state_dict": state["ema_model_state_dict"],
            "n_averaged": state["n_averaged"],
        }

        model2 = DummyModel()
        ema2 = create_ema_model(model2, decay=0.999)
        report = load_ema_state(ema2, legacy_state)

        self.assertEqual(report["loaded_via"], "ema_model_state_dict")
        self.assertEqual(report["n_averaged"], state["n_averaged"])
        self.assertEqual(report["missing_keys"], [])
        self.assertEqual(report["unexpected_keys"], [])
        for k in ema.module.state_dict():
            self.assertTrue(
                torch.equal(ema.module.state_dict()[k], ema2.module.state_dict()[k]),
                msg=f"Mismatch in {k}",
            )

    def test_load_legacy_state_without_n_averaged(self) -> None:
        model = DummyModel()
        ema = create_ema_model(model, decay=0.999)
        ema.update_parameters(model)
        state = save_ema_state(ema)
        legacy_state = {"ema_model_state_dict": state["ema_model_state_dict"]}

        model2 = DummyModel()
        ema2 = create_ema_model(model2, decay=0.999)
        report = load_ema_state(ema2, legacy_state)
        self.assertEqual(report["loaded_via"], "ema_model_state_dict")
        # n_averaged bleibt beim Init-Wert der frischen EMA (0).
        self.assertEqual(report["n_averaged"], 0)

    def test_load_without_recognized_keys_raises(self) -> None:
        model = DummyModel()
        ema = create_ema_model(model, decay=0.999)
        with self.assertRaises(ValueError):
            load_ema_state(ema, {"unrelated": 1})

    def test_load_ema_state_roundtrip(self) -> None:
        model = DummyModel()
        ema = create_ema_model(model, decay=0.999)
        ema.update_parameters(model)
        state = save_ema_state(ema)

        # Create fresh EMA
        model2 = DummyModel()
        ema2 = create_ema_model(model2, decay=0.999)
        report = load_ema_state(ema2, state)

        self.assertIn("loaded_via", report)
        # Weights should match
        for k in ema.module.state_dict():
            self.assertTrue(
                torch.equal(
                    ema.module.state_dict()[k],
                    ema2.module.state_dict()[k],
                ),
                msg=f"Mismatch in {k}",
            )



class TestDecayContract(unittest.TestCase):
    def test_out_of_range_or_non_finite_decay_rejected(self) -> None:
        # decay > 1 diverges, < 0 oscillates, NaN poisons every parameter.
        for decay in (-0.1, 1.0001, 2.0, float("nan"), float("inf"), True, "0.9", None):
            with self.subTest(decay=repr(decay)):
                with self.assertRaises(ValueError):
                    create_ema_model(DummyModel(), decay=decay)

    def test_boundary_decays_accepted(self) -> None:
        for decay in (0.0, 1.0, 0.5):
            with self.subTest(decay=decay):
                self.assertIsNotNone(create_ema_model(DummyModel(), decay=decay))

    def test_decay_formula(self) -> None:
        torch.manual_seed(0)
        model = DummyModel()
        ema = create_ema_model(model, decay=0.75)
        ema.update_parameters(model)  # first update copies
        start = ema.module.linear.weight.detach().clone()
        with torch.no_grad():
            model.linear.weight.add_(1.0)
        ema.update_parameters(model)
        expected = 0.75 * start + 0.25 * model.linear.weight.detach()
        self.assertTrue(torch.allclose(ema.module.linear.weight, expected))


class TestLoadEmaStatePaths(unittest.TestCase):
    def _trained_ema(self):
        torch.manual_seed(0)
        model = DummyModel()
        ema = create_ema_model(model, decay=0.9)
        for _ in range(3):
            with torch.no_grad():
                model.linear.weight.add_(0.1)
            ema.update_parameters(model)
        return ema

    def test_full_state_roundtrip_reports_keys(self) -> None:
        ema = self._trained_ema()
        state = save_ema_state(ema)
        target = create_ema_model(DummyModel(), decay=0.9)
        report = load_ema_state(target, state)
        self.assertEqual(report["loaded_via"], "ema_full_state_dict")
        self.assertEqual(report["n_averaged"], 3)
        self.assertEqual((report["missing_keys"], report["unexpected_keys"]), ([], []))

    def test_full_state_honours_strict_false(self) -> None:
        # strict used to be ignored on this path.
        state = save_ema_state(self._trained_ema())
        full = dict(state["ema_full_state_dict"])
        full.pop("module.linear.bias")
        target = create_ema_model(DummyModel(), decay=0.9)
        with self.assertRaises(RuntimeError):
            load_ema_state(target, {"ema_full_state_dict": full})
        report = load_ema_state(target, {"ema_full_state_dict": full}, strict=False)
        self.assertEqual(report["missing_keys"], ["module.linear.bias"])

    def test_module_state_path_sets_counter(self) -> None:
        state = save_ema_state(self._trained_ema())
        target = create_ema_model(DummyModel(), decay=0.9)
        report = load_ema_state(
            target,
            {"ema_model_state_dict": state["ema_model_state_dict"], "n_averaged": 3},
        )
        self.assertEqual(report["loaded_via"], "ema_model_state_dict")
        self.assertEqual(report["n_averaged"], 3)

    def test_unknown_state_raises(self) -> None:
        with self.assertRaises(ValueError):
            load_ema_state(create_ema_model(DummyModel()), {"weights": {}})


class TestOperatorMutantGaps(unittest.TestCase):
    """Gaps found by scripts/operator_mutants.py on 2026-12-23: each test kills a survivor."""

    def test_decay_just_above_one_or_infinite_rejected(self) -> None:
        for bad in (1.0 + 1e-12, 1.5, 2.0, -1e-12):
            with self.subTest(decay=bad), self.assertRaisesRegex(ValueError, "decay must be"):
                create_ema_model(DummyModel(), decay=bad)

    def test_default_decay_is_the_documented_one(self) -> None:
        model = DummyModel()
        ema = create_ema_model(model)
        ema.update_parameters(model)                       # the first update copies
        before = ema.module.linear.weight.detach().clone()
        with torch.no_grad():
            model.linear.weight.add_(1.0)
        ema.update_parameters(model)
        expected = 0.9999 * before + (1.0 - 0.9999) * model.linear.weight.detach()
        torch.testing.assert_close(ema.module.linear.weight.detach(), expected, rtol=0, atol=1e-6)
        self.assertGreater(float((ema.module.linear.weight - before).abs().max()), 5e-5)

    def test_scalar_fallback_formula_with_a_nonzero_average(self) -> None:
        with mock.patch.object(torch.optim.swa_utils, "get_ema_multi_avg_fn", side_effect=AttributeError):
            ema = create_ema_model(DummyModel(), decay=0.75)
        got = ema.avg_fn(torch.tensor([4.0, -2.0]), torch.tensor([8.0, 6.0]), 3)
        torch.testing.assert_close(got, torch.tensor([5.0, 0.0]), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
