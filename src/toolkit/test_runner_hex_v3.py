"""
test_runner_hex_v3.py
=====================
Tests for the HexaNTK training runner components.

Focuses on testable units without requiring GPU or full model:
- TrainingAnomalyDetector
- dump_replay_capsule_safe
- RunnerConfig defaults
- FailureSignature integration
"""
from __future__ import annotations

import collections
import dataclasses
import json
import math
import re
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler

from dataloader_utils_hex_v3 import make_reproducible_dataloader_kwargs
from operator_adapter_hex_v3 import OperatorAdapterV3, OperatorBatchContext
from resume_utils_hex_v3 import EMADecayError, save_resume_checkpoint
import runner_hex_v3
from runner_hex_v3 import (
    ConsecutiveSkipsError,
    HexTrainingRunner,
    NonFiniteOptimizerStateError,
    NonFiniteParameterError,
    RunnerConfig,
    TrainingAnomalyDetector,
    _TRUSTED_OPTIMIZERS,
    dump_replay_capsule_safe,
    _config_digest,
    _norm_running_stats,
)


# ------------------------------------------------------------------
# Test fixtures: tiny model + dict-batch DataLoader
# ------------------------------------------------------------------


class _TinyModel(nn.Module):
    """Minimal linear model; forward(x) -> (B, out_features)."""

    def __init__(self, in_features: int = 4, out_features: int = 2) -> None:
        super().__init__()
        self.lin = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class _NormModel(nn.Module):
    """_TinyModel plus a BatchNorm1d and a -inf mask buffer (the shape of a causal attention mask)."""

    def __init__(self, in_features: int = 4, out_features: int = 2) -> None:
        super().__init__()
        self.lin = nn.Linear(in_features, out_features)
        self.norm = nn.BatchNorm1d(out_features)
        self.register_buffer("mask", torch.full((out_features,), -float("inf")))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.lin(x)) + torch.where(torch.isinf(self.mask), 0.0, self.mask)


class _ContextModel(nn.Module):
    """A graph operator in the adapter's calling convention that remembers what it was given."""

    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        x: torch.Tensor,
        *,
        edge_index: torch.Tensor | None = None,
        sdf: torch.Tensor | None = None,
        boundary_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.last_edge_index = edge_index
        self.last_sdf = sdf
        self.last_boundary_mask = boundary_mask
        return x + self.bias


class _DictDataset(Dataset):
    """Dataset yielding {"input": ..., "target": ...} like the runner expects."""

    def __init__(self, n: int = 4, in_features: int = 4, out_features: int = 2) -> None:
        self.x = torch.randn(n, in_features)
        self.y = torch.randn(n, out_features)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return {"input": self.x[idx], "target": self.y[idx]}


def _make_loaders(
    n: int = 4, batch_size: int = 2, in_features: int = 4, out_features: int = 2
):
    train = DataLoader(
        _DictDataset(n, in_features, out_features), batch_size=batch_size
    )
    val = DataLoader(
        _DictDataset(n, in_features, out_features), batch_size=batch_size
    )
    return train, val


def _make_runner(output_dir: Path, config: RunnerConfig | None = None, **kwargs):
    """Build a CPU HexTrainingRunner with a tiny model over dict batches."""
    torch.manual_seed(0)
    cfg = config or RunnerConfig(output_dir=str(output_dir))
    model = _TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    train_loader, val_loader = _make_loaders()
    return HexTrainingRunner(
        cfg,
        model,
        optimizer,
        train_loader,
        val_loader,
        device="cpu",
        **kwargs,
    )


def _record_learning_rates(runner: HexTrainingRunner) -> list:
    """The learning rate of the first parameter group at every optimizer step."""
    taken: list = []
    runner.optimizer.register_step_pre_hook(
        lambda optimizer, args, kwargs: taken.append(optimizer.param_groups[0]["lr"]))
    return taken


# ------------------------------------------------------------------
# Tests: TrainingAnomalyDetector
# ------------------------------------------------------------------


class TestTrainingAnomalyDetector(unittest.TestCase):
    def test_nan_detected(self) -> None:
        det = TrainingAnomalyDetector()
        is_anomaly, reason = det.check_loss(float("nan"))
        self.assertTrue(is_anomaly)
        self.assertEqual(reason, "NaN_or_Inf_Loss")

    def test_inf_detected(self) -> None:
        det = TrainingAnomalyDetector()
        is_anomaly, reason = det.check_loss(float("inf"))
        self.assertTrue(is_anomaly)
        self.assertEqual(reason, "NaN_or_Inf_Loss")

    def test_neg_inf_detected(self) -> None:
        det = TrainingAnomalyDetector()
        is_anomaly, reason = det.check_loss(float("-inf"))
        self.assertTrue(is_anomaly)

    def test_normal_loss_not_anomaly(self) -> None:
        det = TrainingAnomalyDetector(window_size=10)
        for _ in range(10):
            is_anomaly, _ = det.check_loss(1.0)
        self.assertFalse(is_anomaly)

    def test_spike_detected_after_warmup(self) -> None:
        det = TrainingAnomalyDetector(spike_multiplier=2.0, window_size=10)
        # Fill window with normal values
        for _ in range(10):
            det.check_loss(1.0)
        # Now a spike
        is_anomaly, reason = det.check_loss(5.0)
        self.assertTrue(is_anomaly)
        self.assertIn("Loss_Spike", reason)

    def test_no_spike_during_warmup(self) -> None:
        det = TrainingAnomalyDetector(spike_multiplier=2.0, window_size=20)
        # Only 3 values, below window_size // 2
        for _ in range(3):
            det.check_loss(1.0)
        # Even a large value shouldn't trigger (not enough history)
        is_anomaly, _ = det.check_loss(100.0)
        self.assertFalse(is_anomaly)

    def test_gradual_increase_no_spike(self) -> None:
        det = TrainingAnomalyDetector(spike_multiplier=3.0, window_size=10)
        # Gradually increasing — should not trigger spike
        for i in range(20):
            val = 1.0 + 0.05 * i
            is_anomaly, _ = det.check_loss(val)
        # The last value (1.95) should not be a spike relative to the recent median
        self.assertFalse(is_anomaly)

    def test_invalid_spike_multiplier_raises(self) -> None:
        with self.assertRaises(ValueError):
            TrainingAnomalyDetector(spike_multiplier=0.5)

    def test_median_robustness_to_outliers(self) -> None:
        """Median is robust: a single previous outlier shouldn't prevent spike detection."""
        det = TrainingAnomalyDetector(spike_multiplier=2.0, window_size=10)
        # 9 normal + 1 outlier
        for _ in range(9):
            det.check_loss(1.0)
        det.check_loss(100.0)  # One outlier enters the window
        # Normal value after that
        is_anomaly, _ = det.check_loss(1.0)
        self.assertFalse(is_anomaly)


# ------------------------------------------------------------------
# Tests: Replay capsule
# ------------------------------------------------------------------


class TestReplayCapsule(unittest.TestCase):
    def test_dump_creates_file(self) -> None:
        model = nn.Linear(4, 2)
        batch = {
            "input": torch.randn(2, 4),
            "target": torch.randn(2, 2),
            "metadata": "some_string",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = dump_replay_capsule_safe(
                batch, model, Path(tmpdir), step=42
            )
            self.assertTrue(Path(path).exists())

    def test_capsule_contains_model_and_batch(self) -> None:
        model = nn.Linear(4, 2)
        batch = {"input": torch.randn(2, 4)}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = dump_replay_capsule_safe(
                batch, model, Path(tmpdir), step=0
            )
            loaded = torch.load(path, weights_only=False)
            self.assertIn("batch_data", loaded)
            self.assertIn("model_state_dict", loaded)
            self.assertIn("input", loaded["batch_data"])
            self.assertEqual(loaded["step"], 0)

    def test_capsule_tensors_on_cpu(self) -> None:
        model = nn.Linear(4, 2)
        batch = {"input": torch.randn(2, 4)}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = dump_replay_capsule_safe(
                batch, model, Path(tmpdir), step=1
            )
            loaded = torch.load(path, weights_only=False)
            self.assertEqual(
                loaded["batch_data"]["input"].device, torch.device("cpu")
            )


# ------------------------------------------------------------------
# Tests: RunnerConfig
# ------------------------------------------------------------------


class TestRunnerConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        cfg = RunnerConfig()
        self.assertEqual(cfg.num_epochs, 100)
        self.assertEqual(cfg.grad_clip_max_norm, 1.0)
        self.assertTrue(cfg.use_ema)
        self.assertFalse(cfg.use_amp)
        self.assertTrue(cfg.is_main_process)
        self.assertIsNone(cfg.resume_from)
        self.assertEqual(cfg.warmup_steps, 0)
        self.assertEqual(cfg.warmup_start_factor, 0.01)
        self.assertEqual(cfg.best_metric_name, "val_nrmse")

    def test_custom_values(self) -> None:
        cfg = RunnerConfig(
            num_epochs=50,
            use_amp=True,
            amp_dtype="bfloat16",
            ema_decay=0.999,
            warmup_steps=100,
        )
        self.assertEqual(cfg.num_epochs, 50)
        self.assertTrue(cfg.use_amp)
        self.assertEqual(cfg.amp_dtype, "bfloat16")
        self.assertEqual(cfg.ema_decay, 0.999)
        self.assertEqual(cfg.warmup_steps, 100)


# ------------------------------------------------------------------
# Tests: FailureSignature integration
# ------------------------------------------------------------------


class TestFailureSignatureInRunner(unittest.TestCase):
    def test_failure_signature_from_anomaly(self) -> None:
        from failure_signature_hex_v3 import FailureSignature

        sig = FailureSignature(
            kind="NaN_or_Inf_Loss",
            step=100,
            locus="train_step_loss_check",
            observable="loss=nan",
            replay_capsule="/tmp/capsule.pt",
        )
        d = sig.to_dict()
        self.assertEqual(d["kind"], "NaN_or_Inf_Loss")
        self.assertEqual(d["step"], 100)
        self.assertIn("timestamp", d)


# ------------------------------------------------------------------
# Tests: dump_replay_capsule_safe error paths
# ------------------------------------------------------------------


class TestReplayCapsuleErrorPaths(unittest.TestCase):
    def test_batch_tensor_copy_failure_is_stringified(self) -> None:
        """A tensor whose .detach() raises must be stored as a diagnostic string,
        not crash the capsule dump (partial-failure resilience)."""

        class _Boom:
            def detach(self):
                raise RuntimeError("cannot copy")

        model = nn.Linear(4, 2)
        with tempfile.TemporaryDirectory() as tmpdir:
            # Force the is_tensor branch for our sentinel; real model tensors
            # still copy fine (they are genuine tensors).
            with mock.patch("runner_hex_v3.torch.is_tensor", return_value=True):
                path = dump_replay_capsule_safe(
                    {"bad": _Boom()}, model, Path(tmpdir), step=5
                )
            loaded = torch.load(path, weights_only=False)
            self.assertIsInstance(loaded["batch_data"]["bad"], str)
            self.assertIn("failed to copy", loaded["batch_data"]["bad"])

    def test_model_state_dict_failure_is_stringified(self) -> None:
        """If model.state_dict() raises, the capsule records a failure marker
        instead of propagating (post-mortem must not itself explode)."""

        class _BadStateModel(nn.Module):
            def state_dict(self, *args, **kwargs):
                raise RuntimeError("state export failed")

        batch = {"input": torch.randn(2, 4)}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = dump_replay_capsule_safe(
                batch, _BadStateModel(), Path(tmpdir), step=7
            )
            loaded = torch.load(path, weights_only=False)
            self.assertIsInstance(loaded["model_state_dict"], str)
            self.assertIn("failed", loaded["model_state_dict"])


# ------------------------------------------------------------------
# Tests: HexTrainingRunner construction
# ------------------------------------------------------------------


class TestRunnerConstruction(unittest.TestCase):
    def test_init_creates_output_and_ckpt_manager(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "run"
            runner = _make_runner(out)
            self.assertTrue(out.exists())
            self.assertIsNotNone(runner.ckpt_mgr)
            self.assertIsNotNone(runner.anomaly_detector)
            self.assertEqual(runner.global_step, 0)
            self.assertEqual(runner.start_epoch, 0)

    def test_init_ema_enabled_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir))
            self.assertIsNotNone(runner.ema_model)

    def test_init_ema_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = RunnerConfig(output_dir=str(Path(tmpdir)), use_ema=False)
            runner = _make_runner(Path(tmpdir), config=cfg)
            self.assertIsNone(runner.ema_model)

    def test_init_no_grad_scaler_on_cpu(self) -> None:
        """AMP GradScaler must stay None on CPU even if use_amp is requested
        (GradScaler is CUDA-only)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = RunnerConfig(output_dir=str(Path(tmpdir)), use_amp=True)
            runner = _make_runner(Path(tmpdir), config=cfg)
            self.assertIsNone(runner.grad_scaler)

    def test_a_scheduler_that_needs_a_metric_is_refused_before_the_first_step(self) -> None:
        # Until 2026-12-24 the run trained a whole epoch, then ended with a TypeError and no checkpoint.
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "run"
            optimizer = torch.optim.SGD(_TinyModel().parameters(), lr=0.1)
            with self.assertRaisesRegex(ValueError, "ReduceLROnPlateau needs a metric"):
                _make_runner(out, scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer))
            self.assertFalse(out.exists())

    def test_every_built_in_optimizer_trains_or_is_refused_before_the_first_step(self) -> None:
        # LBFGS and SparseAdam failed at the first update, with a message about a missing
        # argument and about dense gradients.
        refused = {"LBFGS": "LBFGS needs a closure", "SparseAdam": "SparseAdam takes sparse gradients only"}
        for cls in _TRUSTED_OPTIMIZERS:
            with self.subTest(optimizer=cls.__name__), tempfile.TemporaryDirectory() as tmpdir:
                out, model = Path(tmpdir) / "run", _TinyModel()
                args = (RunnerConfig(output_dir=str(out), num_epochs=1), model, cls(model.parameters(), lr=0.01),
                        *_make_loaders())
                if cls.__name__ in refused:
                    with self.assertRaisesRegex(ValueError, refused[cls.__name__]):
                        HexTrainingRunner(*args)
                    self.assertFalse(out.exists())
                    continue
                before = [p.detach().clone() for p in model.parameters()]
                HexTrainingRunner(*args).run()
                self.assertFalse(any(torch.equal(a, b) for a, b in zip(before, model.parameters())))

    def test_a_sparse_gradient_is_refused_with_the_parameter_named(self) -> None:
        # clip_grad_norm_ failed with "Could not run 'aten::linalg_vector_norm' ... 'SparseCPU'", also without clipping.
        class _Embedded(nn.Module):
            def __init__(self, sparse: bool) -> None:
                super().__init__()
                self.lin = nn.Linear(4, 2)
                self.table = nn.Embedding(2, 2, sparse=sparse)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.lin(x) + self.table(torch.zeros(len(x), dtype=torch.long))

        for sparse in (False, True):
            with self.subTest(sparse=sparse), tempfile.TemporaryDirectory() as tmpdir:
                model = _Embedded(sparse)
                cfg = RunnerConfig(output_dir=tmpdir, num_epochs=1, grad_clip_max_norm=math.inf)
                runner = HexTrainingRunner(cfg, model, torch.optim.SGD(model.parameters(), lr=0.1), *_make_loaders())
                before = {k: v.clone() for k, v in model.state_dict().items()}
                if not sparse:
                    runner.run()  # negative control: the same model with dense gradients trains
                    self.assertFalse(torch.equal(before["table.weight"], model.table.weight))
                    continue
                with self.assertRaises(Exception) as caught:
                    runner.run()
                self.assertIs(type(caught.exception), ValueError)
                self.assertIn("'table.weight' has a gradient of layout torch.sparse_coo", str(caught.exception))
                self.assertTrue(all(torch.equal(before[k], v) for k, v in model.state_dict().items()))

    def test_the_ema_averages_buffers_too(self) -> None:
        # Gap found by scripts/operator_mutants.py (2026-12-24): with copied instead of averaged running
        # statistics the EMA model normalises its averaged weights with those of the last batch.
        with tempfile.TemporaryDirectory() as tmpdir:
            model = _NormModel()
            out = Path(tmpdir) / "not" / "there yet"
            runner = HexTrainingRunner(RunnerConfig(output_dir=str(out), ema_decay=0.75), model,
                                       torch.optim.SGD(model.parameters(), lr=0.1), *_make_loaders())
            key = next(name for name in model.state_dict() if name.endswith("running_mean"))
            seen = []
            for batch in runner.train_loader:
                self.assertTrue(runner._train_one_step(batch)[1])
                seen.append(model.state_dict()[key].clone())
            self.assertEqual(len(seen), 2)
            self.assertFalse(torch.equal(*seen))
            torch.testing.assert_close(runner.ema_model.module.state_dict()[key], 0.75 * seen[0] + 0.25 * seen[1])

    def test_the_amp_mode_follows_the_config_and_the_gpu(self) -> None:
        # Gap found by scripts/operator_mutants.py (2026-12-24): CI has no GPU, so no test built this. Only
        # built here: no tensor moves to a GPU, and without one torch disables the GradScaler with a warning.
        for wanted, supported, dtype, scaled in (("bfloat16", True, torch.bfloat16, False),
                                                 ("bfloat16", False, torch.float16, True),
                                                 ("float16", True, torch.float16, True)):
            for use_amp in (True, False):
                with self.subTest(wanted=wanted, supported=supported, use_amp=use_amp), \
                        tempfile.TemporaryDirectory() as tmpdir, warnings.catch_warnings(), \
                        mock.patch.object(torch.cuda, "is_bf16_supported", return_value=supported):
                    warnings.simplefilter("ignore")
                    model = _TinyModel()
                    runner = HexTrainingRunner(
                        RunnerConfig(output_dir=tmpdir, use_amp=use_amp, amp_dtype=wanted, use_ema=False), model,
                        torch.optim.SGD(model.parameters(), lr=0.1), *_make_loaders(), device="cuda")
                    self.assertEqual((runner.amp_dtype, runner.grad_scaler is not None),
                                     (dtype, scaled) if use_amp else (torch.float16, False))
                    self.assertEqual(runner._effective_amp(), f"autocast={use_amp}|dtype={runner.amp_dtype}|"
                                                              f"grad_scaler={runner.grad_scaler is not None}")

    def test_the_generators_of_a_loader_are_found_wherever_they_are_and_once(self) -> None:
        data = _DictDataset(4, 4, 2)

        def generator() -> torch.Generator:
            return torch.Generator().manual_seed(1)

        shared, sampler, batch, val = generator(), generator(), generator(), generator()
        shuffled = DataLoader(data, batch_size=2, shuffle=True, generator=shared)
        sampled = DataLoader(data, batch_size=2, sampler=RandomSampler(data, generator=sampler))
        batched = DataLoader(data, batch_sampler=BatchSampler(RandomSampler(data, generator=batch), 2, False))
        alone = generator()
        own = DataLoader(data, batch_sampler=type("Own", (list,), {"generator": alone})([[0, 1], [2, 3]]))
        inner = BatchSampler(RandomSampler(data, generator=alone), 2, False)
        inner.generator = alone  # held twice: under the name every checkpoint has used for it
        both = DataLoader(data, batch_sampler=inner)
        plain = DataLoader(data, batch_size=2)
        with_own = DataLoader(data, batch_size=2, generator=val)
        for train, val_loader, want in (
                (shuffled, plain, {"train": shared}), (sampled, plain, {"train.sampler": sampler}),
                (batched, plain, {"train.batch_sampler.sampler": batch}),
                (both, plain, {"train.batch_sampler.sampler": alone}),
                (own, plain, {"train.batch_sampler": alone}), (plain, own, {"val.batch_sampler": alone}),
                (shuffled, with_own, {"train": shared, "val": val}), (shuffled, shuffled, {"train": shared}),
                (plain, plain, {}), ([], [], {})):
            with self.subTest(want=sorted(want)), tempfile.TemporaryDirectory() as tmpdir:
                runner = _make_runner(Path(tmpdir))
                runner.train_loader, runner.val_loader = train, val_loader
                found = runner._loader_generators()
                self.assertEqual({name: id(g) for name, g in found.items()}, {name: id(g) for name, g in want.items()})
                payload = runner._loader_generator_payload()
                if want:
                    self.assertEqual(set(payload), {"generator_states"})
                    self.assertEqual({n: v.tolist() for n, v in payload["generator_states"].items()},
                                     {n: g.get_state().tolist() for n, g in want.items()})
                else:
                    self.assertIsNone(payload)


# ------------------------------------------------------------------
# Tests: single training step
# ------------------------------------------------------------------


class TestTrainOneStep(unittest.TestCase):
    def _batch(self):
        return {"input": torch.randn(2, 4), "target": torch.randn(2, 2)}

    def test_healthy_step_updates_and_returns_grad_norm(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir))
            loss_val, is_healthy, grad_norm = runner._train_one_step(self._batch())
            self.assertTrue(is_healthy)
            self.assertIsNotNone(grad_norm)
            self.assertGreaterEqual(grad_norm, 0.0)
            self.assertTrue(torch.isfinite(torch.tensor(loss_val)))

    def test_a_step_trains_in_training_mode_and_leaves_an_unused_branch_alone(self) -> None:
        # Operator mutants 2026-12-24. zero_grad(set_to_none=False) keeps a zero gradient, and momentum then
        # moves (weight decay shrinks) a parameter that no longer takes part in the loss.
        class Branches(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a, self.b, self.use_b = nn.Linear(4, 2), nn.Linear(4, 2), True

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.a(x) + self.b(x) if self.use_b else self.a(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            model = Branches()
            runner = HexTrainingRunner(RunnerConfig(output_dir=tmpdir), model,
                                       torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9), [], [])
            model.eval()
            self.assertTrue(runner._train_one_step(self._batch())[1])
            self.assertTrue(model.training)
            model.use_b = False
            a, b = model.a.weight.detach().clone(), model.b.weight.detach().clone()
            self.assertTrue(runner._train_one_step(self._batch())[1])
            self.assertFalse(torch.equal(model.a.weight, a))
            self.assertTrue(torch.equal(model.b.weight, b))

    def test_an_error_that_is_no_oom_leaves_the_step_as_it_is(self) -> None:
        # Operator mutants 2026-12-24: swallowed, a failed clipping would count as a skipped update.
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir))
            before = [p.detach().clone() for p in runner.raw_model.parameters()]
            with mock.patch.object(torch.nn.utils, "clip_grad_norm_", side_effect=RuntimeError("no clipping")):
                with self.assertRaisesRegex(RuntimeError, "^no clipping$"):
                    runner._train_one_step(self._batch())
            runner.loss_fn = mock.Mock(side_effect=RuntimeError("no loss"))
            with self.assertRaisesRegex(RuntimeError, "^no loss$"):
                runner._train_one_step(self._batch())
            self.assertTrue(all(map(torch.equal, before, runner.raw_model.parameters())))
            self.assertEqual(list(runner.failure_dir.glob("*")), [])  # neither an OOM nor an anomaly

    def test_a_skipped_update_leaves_no_gradient(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for scaled in (False, True):
                runner = _make_runner(Path(tmpdir))
                if scaled:
                    runner.grad_scaler = torch.amp.GradScaler("cpu", init_scale=1.0)
                for p in runner.raw_model.parameters():
                    p.register_hook(lambda grad: grad * math.nan)
                with self.subTest(scaled=scaled):
                    self.assertFalse(runner._train_one_step(self._batch())[1])
                    self.assertEqual([p.grad for p in runner.raw_model.parameters()], [None, None])
                    # a backoff to a scale that is still positive (here 0.5) is AMP's routine and does not count
                    self.assertEqual(runner._consecutive_skips, 0 if scaled else 1)

    def test_the_oom_rescue_frees_memory_first_and_keeps_the_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir))
            batch = self._batch()
            for cuda in (False, True):
                calls = mock.Mock()
                calls.dump.side_effect = runner_hex_v3.dump_replay_capsule_safe
                with self.subTest(cuda=cuda), mock.patch.object(runner_hex_v3.gc, "collect", calls.collect), \
                        mock.patch.object(torch.cuda, "is_available", return_value=cuda), \
                        mock.patch.object(torch.cuda, "empty_cache", calls.empty_cache), \
                        mock.patch.object(runner_hex_v3, "dump_replay_capsule_safe", calls.dump):
                    runner._rescue_oom(batch)
                    self.assertEqual([call[0] for call in calls.mock_calls],
                                     ["collect", *(["empty_cache"] if cuda else []), "dump"])
                    self.assertIs(calls.dump.call_args.args[0], batch)
                    runner._rescue_oom(None)  # the batch itself did not fit
                    self.assertEqual(calls.dump.call_args.args[0], {})

    def test_autocast_only_with_amp_on_a_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            for use_amp in (False, True):
                runner = _make_runner(Path(tmpdir), config=RunnerConfig(output_dir=tmpdir, use_amp=use_amp))
                self.assertEqual(runner.device.type, "cpu")
                with mock.patch.object(torch, "autocast") as autocast:
                    self.assertTrue(runner._train_one_step(self._batch())[1])
                autocast.assert_not_called()

    def test_the_adapter_gets_the_context_of_a_batch_that_has_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = _ContextModel()
            context = OperatorBatchContext(edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
                                           extra={"sdf": torch.randn(3, 1), "boundary_mask": torch.zeros(3, 1)})
            runner = HexTrainingRunner(RunnerConfig(output_dir=tmpdir, use_ema=False), model,
                                       torch.optim.SGD(model.parameters(), lr=0.1), [], [], device="cpu",
                                       adapter=OperatorAdapterV3(model, "graph_operator_v3"))
            batch = {"input": torch.randn(2, 3, 2), "target": torch.randn(2, 3, 2)}
            self.assertTrue(runner._train_one_step({**batch, "context": context})[1])
            self.assertIs(model.last_sdf, context.extra["sdf"])
            self.assertTrue(runner._train_one_step(batch)[1])  # none: the model itself
            self.assertIsNone(model.last_sdf)
            runner.val_loader = [batch]
            self.assertEqual(runner._validate(0)["n_batches"], 1)
            runner.adapter = None  # and without an adapter a context is not looked at
            runner.val_loader = [{**batch, "context": context}]
            self.assertEqual(runner._validate(0)["n_batches"], 1)
            self.assertTrue(runner._train_one_step({**batch, "context": context})[1])
            self.assertIsNone(model.last_sdf)

    def test_nan_loss_skips_update_and_dumps_capsule(self) -> None:
        """NaN loss must NOT backprop/step (protect optimizer) and must dump a
        replay capsule + failure signature."""

        def nan_loss(pred, target):
            return pred.sum() * float("nan")

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner = _make_runner(out, loss_fn=nan_loss)
            loss_val, is_healthy, grad_norm = runner._train_one_step(self._batch())
            self.assertFalse(is_healthy)
            self.assertIsNone(grad_norm)
            self.assertFalse(torch.isfinite(torch.tensor(loss_val)))
            capsules = list((out / "failures").glob("replay_capsule_*.pt"))
            self.assertTrue(capsules, "expected a replay capsule on NaN anomaly")

    def test_loss_spike_dumps_capsule_but_continues_update(self) -> None:
        """A (non-NaN) loss spike is logged + capsuled, but training still
        proceeds with a real optimizer step (spike != corruption)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            cfg = RunnerConfig(
                output_dir=str(out), spike_multiplier=2.0, spike_window_size=10
            )
            runner = _make_runner(out, config=cfg)
            # Prime detector so the rolling median is tiny -> next real MSE spikes.
            runner.anomaly_detector.loss_history.extend([0.001] * 10)
            loss_val, is_healthy, grad_norm = runner._train_one_step(self._batch())
            self.assertTrue(is_healthy)  # non-NaN anomaly still updates
            self.assertIsNotNone(grad_norm)
            capsules = list((out / "failures").glob("replay_capsule_*.pt"))
            self.assertTrue(capsules, "expected a replay capsule on loss spike")

    def test_oom_runtime_error_triggers_rescue_and_reraises(self) -> None:
        """An OOM RuntimeError must dump a capsule then re-raise (fail loud after
        rescue)."""

        class _OOMModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(4, 2)

            def forward(self, x):
                raise RuntimeError("CUDA out of memory. Tried to allocate 8 GiB")

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            torch.manual_seed(0)
            model = _OOMModel()
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            tl, vl = _make_loaders()
            runner = HexTrainingRunner(
                RunnerConfig(output_dir=str(out)),
                model, opt, tl, vl, device="cpu",
            )
            with self.assertRaises(RuntimeError):
                runner._train_one_step(self._batch())
            capsules = list((out / "failures").glob("replay_capsule_*.pt"))
            self.assertTrue(capsules, "OOM rescue should have dumped a capsule")

    def test_non_oom_runtime_error_reraises_without_capsule(self) -> None:
        """A non-OOM RuntimeError propagates unchanged (no false OOM rescue)."""

        class _BrokenModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(4, 2)

            def forward(self, x):
                raise RuntimeError("shape mismatch: not an OOM")

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            model = _BrokenModel()
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            tl, vl = _make_loaders()
            runner = HexTrainingRunner(
                RunnerConfig(output_dir=str(out)),
                model, opt, tl, vl, device="cpu",
            )
            with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
                runner._train_one_step(self._batch())
            self.assertFalse((out / "failures").exists())

    def test_warmup_scales_learning_rate(self) -> None:
        """During warmup (global_step < warmup_steps) the step is taken with the base LR
        times the linear warmup factor; the group itself keeps the base LR."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            cfg = RunnerConfig(
                output_dir=str(out), warmup_steps=10, warmup_start_factor=0.5
            )
            runner = _make_runner(out, config=cfg)
            runner.global_step = 0
            taken = _record_learning_rates(runner)
            runner._train_one_step(self._batch())
            # base lr 0.1, factor at step 0 = 0.5 -> lr == 0.05
            self.assertEqual(taken, [0.05])
            self.assertEqual(runner.optimizer.param_groups[0]["lr"], 0.1)
            self.assertNotIn("_base_lr", runner.optimizer.param_groups[0])


# ------------------------------------------------------------------
# Tests: epoch / validation / full run
# ------------------------------------------------------------------


class TestEpochAndValidation(unittest.TestCase):
    def test_train_one_epoch_reports_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            cfg = RunnerConfig(output_dir=str(out), log_every_n_steps=1)
            runner = _make_runner(out, config=cfg)
            report = runner._train_one_epoch(epoch=0)
            self.assertEqual(report["epoch"], 0)
            self.assertIn("mean_loss", report)
            self.assertIn("mean_grad_norm", report)
            self.assertEqual(report["n_anomalies"], 0)
            self.assertEqual(report["n_batches"], 2)  # 4 samples / batch 2
            self.assertEqual(runner.global_step, 2)

    def test_train_one_epoch_steps_scheduler(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            torch.manual_seed(0)
            model = _TinyModel()
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
            tl, vl = _make_loaders()
            runner = HexTrainingRunner(
                RunnerConfig(output_dir=str(out)),
                model, opt, tl, vl, scheduler=sched, device="cpu",
            )
            runner._train_one_epoch(epoch=0)
            # StepLR with gamma 0.5 after one epoch step -> lr halved
            self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.05, places=6)

    def test_validate_with_ema_returns_val_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir))
            report = runner._validate(epoch=0)
            self.assertIn("val_loss", report)
            # #46 computes a real pooled nRMSE (E1=B).
            self.assertIn("val_nrmse", report)
            self.assertTrue(math.isfinite(report["val_nrmse"]))
            self.assertTrue(report["used_ema"])
            self.assertEqual(report["n_batches"], 2)

    def test_validate_without_ema_uses_base_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            cfg = RunnerConfig(output_dir=str(out), use_ema=False)
            runner = _make_runner(out, config=cfg)
            report = runner._validate(epoch=0)
            self.assertFalse(report["used_ema"])
            self.assertGreaterEqual(report["val_loss"], 0.0)

    def test_validate_empty_loader_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir))
            runner.val_loader = []
            # E1=B: #46 semantics -- an empty
            # validation is no measurement (nan) and is never promoted; see
            # test_empty_validation_never_becomes_best.
            report = runner._validate(epoch=0)
            self.assertEqual(report["n_batches"], 0)
            self.assertTrue(math.isnan(report["val_loss"]))
            self.assertTrue(math.isnan(report["val_nrmse"]))

    def test_validate_uses_canonical_adapter_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            model = _ContextModel()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            x = torch.randn(2, 3, 2)
            target = torch.randn(2, 3, 2)
            edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
            sdf = torch.randn(3, 1)
            boundary_mask = torch.zeros(3, 1)
            ctx = OperatorBatchContext(
                edge_index=edge_index,
                extra={"sdf": sdf, "boundary_mask": boundary_mask},
            )
            runner = HexTrainingRunner(
                RunnerConfig(output_dir=str(out), use_ema=False),
                model,
                optimizer,
                [],
                [{"input": x, "target": target, "context": ctx}],
                adapter=OperatorAdapterV3(model, "graph_operator_v3"),
                device="cpu",
            )
            report = runner._validate(epoch=0)
            self.assertEqual(report["n_batches"], 1)
            self.assertIs(model.last_sdf, sdf)
            self.assertIs(model.last_boundary_mask, boundary_mask)


class TestFullRun(unittest.TestCase):
    def test_the_epoch_report_holds_the_means_over_the_healthy_steps(self) -> None:
        # Operator mutants 2026-12-24: a product instead of the quotient went through every test of the runner.
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir), config=RunnerConfig(output_dir=tmpdir, log_every_n_steps=0))
            runner.train_loader = _make_loaders(n=10, batch_size=2)[0]
            step, healthy = runner._train_one_step, []

            def recording(batch, prepared=None):
                if runner.global_step == 3:
                    batch = {**batch, "target": batch["target"] * math.nan}
                loss, ok, norm = step(batch, prepared)
                if ok:
                    healthy.append((loss, norm))
                return loss, ok, norm

            with mock.patch.object(runner, "_train_one_step", recording):
                report = runner._train_one_epoch(4)
            self.assertEqual(len(healthy), 4)
            losses, norms = zip(*healthy)
            self.assertEqual(report, {"epoch": 4, "mean_loss": sum(losses) / 4, "mean_grad_norm": sum(norms) / 4,
                                      "n_batches": 4, "n_anomalies": 1, "lr": 0.1})

    def test_small_targets_have_a_relative_error_too(self) -> None:
        x = torch.randn(4, 4)
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir), config=RunnerConfig(output_dir=tmpdir, use_ema=False))
            with torch.no_grad():
                pred = runner.raw_model(x)
            target = torch.full_like(pred, 1e-3)  # the sum of its squares is 8e-6
            runner.val_loader = [{"input": x, "target": target}]
            want = (torch.linalg.vector_norm(pred.double() - target) / torch.linalg.vector_norm(target.double())).item()
            self.assertAlmostEqual(runner._validate(0)["val_nrmse"] / want, 1.0, places=12)

    def test_a_run_keeps_its_losses_and_leaves_the_model_in_training_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir), config=RunnerConfig(output_dir=tmpdir, use_ema=False, num_epochs=3))
            with self.assertLogs("runner_hex_v3", level="INFO") as logs:
                history = runner.run()["history"]
            better = [f"epoch {n}" for n, reports in enumerate(history["checkpoints"]) if reports["best"]["saved"]]
            self.assertEqual(better[0], "epoch 0")
            self.assertEqual([re.search("epoch [0-9]+$", line).group() for line in logs.output if "New best" in line],
                             better)
            self.assertEqual(runner.train_losses, [report["mean_loss"] for report in history["train"]])
            self.assertEqual(len(runner.train_losses), 3)
            self.assertTrue(runner.raw_model.training)  # the last thing it did was a validation

    def test_a_step_is_logged_every_n_steps(self) -> None:
        for every, want in ((0, []), (1, [1, 2, 3, 4]), (2, [2, 4]), (3, [3])):
            with self.subTest(every=every), tempfile.TemporaryDirectory() as tmpdir:
                runner = _make_runner(Path(tmpdir), config=RunnerConfig(output_dir=tmpdir, num_epochs=2,
                                                                        log_every_n_steps=every))
                with self.assertLogs("runner_hex_v3", level="INFO") as logs:
                    runner.run()
                found = [re.search(r"epoch=\d+ step=(\d+) loss=", line) for line in logs.output]
                self.assertEqual([int(match.group(1)) for match in found if match], want)

    def test_run_end_to_end_writes_checkpoints_and_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            cfg = RunnerConfig(
                output_dir=str(out), num_epochs=2, log_every_n_steps=1
            )
            runner = _make_runner(out, config=cfg)
            summary = runner.run()
            self.assertEqual(summary["final_epoch"], 1)
            self.assertEqual(len(summary["history"]["train"]), 2)
            self.assertEqual(len(summary["history"]["val"]), 2)
            self.assertEqual(len(summary["history"]["checkpoints"]), 2)
            self.assertIsNone(summary["resume_report"])
            self.assertGreater(summary["global_step"], 0)
            # best/last/resume checkpoints written by _save_checkpoints
            ckpt_dir = out / "checkpoints"
            self.assertTrue((ckpt_dir / "best.pt").exists())
            self.assertTrue((ckpt_dir / "last.pt").exists())
            self.assertTrue((ckpt_dir / "resume_last.pt").exists())


class TestZeroReferenceValidation(unittest.TestCase):
    """Codex PR #58: all-zero targets AND predictions make the relative
    metric 0/0. It must be nan (no best, failure signature), never a perfect
    0.0 that blocks every later real value."""

    def test_zero_over_zero_is_never_best_and_later_value_is(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner = _make_runner(out, config=RunnerConfig(output_dir=str(out), use_ema=False))
            with torch.no_grad():
                for p in runner.model.parameters():
                    p.zero_()
            runner.val_loader = [{"input": torch.zeros(2, 4), "target": torch.zeros(2, 2)}]
            report = runner._validate(epoch=0)
            self.assertEqual(report["val_loss"], 0.0)
            self.assertTrue(math.isnan(report["val_nrmse"]))
            first = runner._save_checkpoints(
                epoch=0, val_report=report, train_report={"mean_loss": 1.0})
            self.assertEqual((first["best"]["saved"], first["best"]["reason"]),
                             (False, "non_finite_metric"))
            self.assertIsNone(runner.ckpt_mgr.best_metric_value)
            sigs = list((out / "failures").glob("*NaN_or_Inf_Metric*.json"))
            self.assertEqual(len(sigs), 1)
            later = runner._save_checkpoints(
                epoch=1,
                val_report={"epoch": 1, "val_loss": 0.3, "val_nrmse": 0.5,
                            "n_batches": 1, "used_ema": False},
                train_report={"mean_loss": 1.0})
            self.assertTrue(later["best"]["saved"])
            self.assertEqual(runner.ckpt_mgr.best_metric_value, 0.5)

    def test_nonzero_error_over_zero_reference_is_inf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner = _make_runner(out, config=RunnerConfig(output_dir=str(out), use_ema=False))
            with torch.no_grad():
                for p in runner.model.parameters():
                    p.fill_(1.0)
            runner.val_loader = [{"input": torch.zeros(2, 4), "target": torch.zeros(2, 2)}]
            self.assertEqual(runner._validate(epoch=0)["val_nrmse"], float("inf"))


class TestLazyEmaCopyForBest(unittest.TestCase):
    """Codex review on #46 (T6): the EMA host copy for best.pt is built only
    when the best policy accepted the metric, not on every epoch."""

    @staticmethod
    def _report(value: float) -> dict:
        return {"epoch": 0, "val_loss": 1.0, "val_nrmse": value, "n_batches": 2,
                "used_ema": True}

    def test_non_improving_epoch_does_not_copy_ema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner = _make_runner(out)
            self.assertIsNotNone(runner.ema_model)
            with mock.patch.object(
                runner, "_ema_state_snapshot", wraps=runner._ema_state_snapshot
            ) as snap:
                first = runner._save_checkpoints(
                    epoch=0, val_report=self._report(0.2), train_report={"mean_loss": 1.0},
                    save_state=False)
                self.assertTrue(first["best"]["saved"])
                self.assertEqual(snap.call_count, 1)
                worse = runner._save_checkpoints(
                    epoch=1, val_report=self._report(0.9), train_report={"mean_loss": 1.0},
                    save_state=False)
                self.assertFalse(worse["best"]["saved"])
                self.assertEqual(snap.call_count, 1)
            payload = torch.load(runner.ckpt_mgr.best_model_path, weights_only=True)
            self.assertIn("ema_model_state_dict", payload)


class TestNonFiniteValidationMetric(unittest.TestCase):
    """A NaN/inf validation metric never becomes the best checkpoint (#37).

    The checkpoint manager rejects it with ValueError; the runner is the
    policy layer and skips the best-model save with a FailureSignature
    instead of aborting the run (last/resume checkpoints are still written).
    """

    @staticmethod
    def _val_report(value: float) -> dict:
        return {
            "epoch": 0,
            "val_loss": 1.0,
            "val_nrmse": value,
            "n_batches": 2,
            "used_ema": True,
        }

    def test_save_checkpoints_skips_best_and_records_failure(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmpdir:
                out = Path(tmpdir)
                runner = _make_runner(out)
                reports = runner._save_checkpoints(
                    epoch=0,
                    val_report=self._val_report(value),
                    train_report={"mean_loss": 1.0},
                )
                self.assertFalse(reports["best"]["saved"])
                self.assertEqual(reports["best"]["reason"], "non_finite_metric")
                self.assertEqual(reports["best"]["checkpoint_semantics"], "best_model")
                self.assertIsNone(runner.ckpt_mgr.best_metric_value)
                self.assertFalse(Path(runner.ckpt_mgr.best_model_path).exists())
                self.assertTrue(reports["last"]["saved"])
                self.assertTrue(reports["resume"]["saved"])
                signatures = sorted((out / "failures").glob("*NaN_or_Inf_Metric*.json"))
                self.assertEqual(len(signatures), 1)
                record = json.loads(signatures[0].read_text(encoding="utf-8"))
                self.assertEqual(record["kind"], "NaN_or_Inf_Metric")
                self.assertEqual(record["locus"], "save_checkpoints_best_metric")
                self.assertEqual(record["extra"], {"epoch": 0, "metric_name": "val_nrmse"})

    def test_unrepresentable_metric_reaches_manager_contract(self) -> None:
        # Only NaN/inf are skipped; a value math.isfinite() cannot judge is
        # not masked as "non-finite" but rejected by the manager's contract.
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner = _make_runner(out)
            with self.assertRaisesRegex(
                ValueError, r"^metric_value must be a finite real number"
            ):
                runner._save_checkpoints(
                    epoch=0,
                    val_report=self._val_report(10**400),
                    train_report={"mean_loss": 1.0},
                )
            self.assertFalse((out / "failures").exists())
            self.assertIsNone(runner.ckpt_mgr.best_metric_value)

    def test_run_continues_past_nan_validation_and_later_saves_best(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            cfg = RunnerConfig(output_dir=str(out), num_epochs=2)
            runner = _make_runner(out, config=cfg)
            reports = iter([self._val_report(float("nan")), self._val_report(0.5)])
            with mock.patch.object(
                runner, "_validate", side_effect=lambda epoch: next(reports)
            ):
                summary = runner.run()
            best_reports = [c["best"] for c in summary["history"]["checkpoints"]]
            self.assertEqual(
                [(r["saved"], r["reason"]) for r in best_reports],
                [(False, "non_finite_metric"), (True, "improved")],
            )
            self.assertEqual(runner.ckpt_mgr.best_metric_value, 0.5)

    def test_missing_configured_metric_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            cfg = RunnerConfig(output_dir=str(out), best_metric_name="missing_metric")
            runner = _make_runner(out, config=cfg)
            with self.assertRaisesRegex(KeyError, "configured best metric 'missing_metric' is absent"):
                runner._save_checkpoints(
                    epoch=0,
                    val_report={
                        "epoch": 0,
                        "val_loss": 0.5,
                        "n_batches": 2,
                        "used_ema": True,
                    },
                    train_report={"mean_loss": 1.0},
                )


# ------------------------------------------------------------------
# Tests: resume
# ------------------------------------------------------------------


class TestResume(unittest.TestCase):
    def test_maybe_resume_returns_none_when_not_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir))
            self.assertIsNone(runner.maybe_resume())

    def test_maybe_resume_nonexistent_path_fails_closed(self) -> None:
        """A configured but missing resume_from must raise, not retrain.

        Formerly this test expected None + start_epoch 0 (pinned by the
        coverage ratchet 65f765b), which legalised a silent full retraining
        on a mistyped resume path.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            missing = out / "does_not_exist.pt"
            cfg = RunnerConfig(output_dir=str(out), resume_from=str(missing))
            runner = _make_runner(out, config=cfg)
            with self.assertRaises(Exception) as ctx:
                runner.maybe_resume()
            self.assertIsInstance(ctx.exception, FileNotFoundError)
            self.assertRegex(str(ctx.exception), "^resume_from is set but the checkpoint .*does_not_exist.pt")
            self.assertEqual(runner.start_epoch, 0)
            self.assertEqual(runner.global_step, 0)

    def test_run_with_missing_resume_from_does_not_train(self) -> None:
        """run() must propagate the error before any epoch is trained."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            cfg = RunnerConfig(
                output_dir=str(out),
                num_epochs=1,
                resume_from=str(out / "typo.pt"),
            )
            runner = _make_runner(out, config=cfg)
            with self.assertRaises(FileNotFoundError):
                runner.run()
            self.assertEqual(runner.train_losses, [])
            self.assertFalse(Path(runner.ckpt_mgr.resume_path).exists())

    def test_maybe_resume_restores_epoch_and_step(self) -> None:
        """End-to-end resume: run, then a fresh runner over the SAME run dir
        resumes from the written resume checkpoint and advances start_epoch past
        the saved epoch. The runner loads exactly resume_from."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            # 1. Produce a resume checkpoint via a real run.
            cfg1 = RunnerConfig(output_dir=str(out), num_epochs=1)
            runner1 = _make_runner(out, config=cfg1)
            runner1.run()
            resume_ckpt = runner1.ckpt_mgr.resume_path
            self.assertTrue(Path(resume_ckpt).exists())

            # 2. Fresh runner over the same run dir resumes from it (trusted:
            #    the resume payload carries Python/NumPy RNG state).
            cfg2 = RunnerConfig(
                output_dir=str(out),
                resume_from=resume_ckpt,
                resume_trusted=True,
            )
            runner2 = _make_runner(out, config=cfg2)
            report = runner2.maybe_resume()
            self.assertIsNotNone(report)
            self.assertEqual(runner2.start_epoch, report["epoch"] + 1)

    def test_maybe_resume_loads_named_foreign_checkpoint(self) -> None:
        """resume_from must not silently load output_dir/checkpoints/resume_last.pt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "run"
            foreign = Path(tmpdir) / "elsewhere" / "resume.pt"

            torch.manual_seed(0)
            src_model = _TinyModel()
            src_optimizer = torch.optim.SGD(src_model.parameters(), lr=0.1)
            save_resume_checkpoint(
                foreign,
                model=src_model,
                optimizer=src_optimizer,
                epoch=7,
                global_step=42,
                include_python_rng=False,
                include_numpy_rng=False,
            )

            cfg = RunnerConfig(output_dir=str(out), resume_from=str(foreign))
            runner = _make_runner(out, config=cfg)
            report = runner.maybe_resume()

            self.assertIsNotNone(report)
            self.assertEqual(report["checkpoint_path"], str(foreign))
            self.assertEqual(runner.start_epoch, 8)
            self.assertEqual(runner.global_step, 42)
            for key, value in src_model.state_dict().items():
                self.assertTrue(
                    torch.equal(value, runner.model.state_dict()[key]),
                    msg=f"Mismatch in {key}",
                )

    def test_maybe_resume_prefers_resume_from_over_own_checkpoint(self) -> None:
        """F31-1: the pre-fix failure mode. output_dir already holds the
        runner's OWN resume checkpoint (different epoch/step/weights) and
        resume_from names a foreign one. The foreign file must be loaded;
        silently loading output_dir/checkpoints/resume_last.pt is the bug."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "run"
            foreign = Path(tmpdir) / "elsewhere" / "resume.pt"

            torch.manual_seed(0)
            src_model = _TinyModel()
            src_optimizer = torch.optim.SGD(src_model.parameters(), lr=0.1)
            save_resume_checkpoint(
                foreign,
                model=src_model,
                optimizer=src_optimizer,
                epoch=7,
                global_step=42,
                include_python_rng=False,
                include_numpy_rng=False,
            )

            cfg = RunnerConfig(output_dir=str(out), resume_from=str(foreign))
            runner = _make_runner(out, config=cfg)

            # Own checkpoint in output_dir with distinct epoch/step/weights.
            torch.manual_seed(123)
            own_model = _TinyModel()
            own_optimizer = torch.optim.SGD(own_model.parameters(), lr=0.1)
            runner.ckpt_mgr.save_resume(
                model=own_model,
                optimizer=own_optimizer,
                epoch=1,
                global_step=5,
                include_python_rng=False,
                include_numpy_rng=False,
            )
            own_path = Path(runner.ckpt_mgr.resume_path)
            self.assertTrue(own_path.exists())
            self.assertNotEqual(own_path.resolve(), foreign.resolve())
            self.assertFalse(
                all(
                    torch.equal(v, own_model.state_dict()[k])
                    for k, v in src_model.state_dict().items()
                ),
                msg="precondition: own and foreign weights must differ",
            )

            report = runner.maybe_resume()

            self.assertIsNotNone(report)
            self.assertEqual(report["checkpoint_path"], str(foreign))
            self.assertEqual(report["epoch"], 7)
            self.assertEqual(runner.start_epoch, 8)
            self.assertEqual(runner.global_step, 42)
            for key, value in src_model.state_dict().items():
                self.assertTrue(
                    torch.equal(value, runner.model.state_dict()[key]),
                    msg=f"Mismatch in {key}",
                )



# ------------------------------------------------------------------
# Review 2026-09-27: config/detector contracts, empty validation,
# best every epoch, final-epoch state, full resume, real nRMSE
# ------------------------------------------------------------------


class _SeededDataset(Dataset):
    def __init__(self, n: int, seed: int) -> None:
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 4, generator=g)
        self.y = torch.randn(n, 2, generator=g)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return {"input": self.x[idx], "target": self.y[idx]}


def _seeded_runner(out: Path, cfg: RunnerConfig, *, val_n: int = 6) -> HexTrainingRunner:
    torch.manual_seed(0)
    model = _TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    return HexTrainingRunner(
        cfg,
        model,
        optimizer,
        DataLoader(_SeededDataset(8, seed=0), batch_size=2),
        DataLoader(_SeededDataset(val_n, seed=1), batch_size=2),
        device="cpu",
    )


class TestResumeRecordParts(unittest.TestCase):
    """What a resume says and restores besides weights (operator mutants, 2026-12-24)."""

    def _resumed(self, out: Path, change=None, **kw) -> tuple:
        path = out / "checkpoints" / "resume_last.pt"
        if not path.exists():
            _make_runner(out, config=RunnerConfig(output_dir=str(out), num_epochs=2, log_every_n_steps=0)).run()
        if change is not None:
            payload = torch.load(path, weights_only=False)
            change(payload)
            path = out / "changed.pt"
            torch.save(payload, path)
        runner = _make_runner(out, config=RunnerConfig(output_dir=str(out), num_epochs=3, log_every_n_steps=0,
                                                       resume_from=str(path), resume_trusted=True, **kw))
        with self.assertLogs("runner_hex_v3", level="INFO") as logs:
            report = runner.maybe_resume()
        return runner, report, " ".join(logs.output)

    def test_a_missing_ema_state_is_said_and_only_then(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            _, report, said = self._resumed(out)
            self.assertTrue(report["ema_restored"])
            self.assertNotIn("carries no EMA state", said)
            self.assertIn("Resumed from epoch 2, step 4", said)

            def without_ema(payload: dict) -> None:
                payload.pop("ema_state_dict")

            self.assertIn("carries no EMA state", self._resumed(out, without_ema)[2])
            self.assertNotIn("carries no EMA state", self._resumed(out, without_ema, use_ema=False)[2])

    def test_the_loss_history_and_the_skip_count_are_replaced_not_extended(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner, report, _ = self._resumed(out)
            history = list(runner.anomaly_detector.loss_history)
            self.assertEqual((len(history), history), (4, report["extra"]["anomaly_history"]))
            runner._consecutive_skips = 5
            runner.maybe_resume()
            self.assertEqual(list(runner.anomaly_detector.loss_history), history)
            self.assertEqual(runner._consecutive_skips, 0)

            def older(payload: dict) -> None:
                del payload["extra"]["consecutive_skips"]

            self.assertEqual(self._resumed(out, older)[0]._consecutive_skips, 0)
            for bad in (True, 1.0, -1, "3"):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "consecutive_skips .* is not an int"):
                    self._resumed(out, lambda payload: payload["extra"].update(consecutive_skips=bad))


class TestDetectorContract(unittest.TestCase):
    def test_small_windows_do_not_crash(self) -> None:
        # window_size=1 called statistics.median([]) on the first loss.
        for window in (1, 2, 3):
            with self.subTest(window=window):
                det = TrainingAnomalyDetector(spike_multiplier=2.0, window_size=window)
                self.assertEqual(det.check_loss(1.0), (False, ""))
                self.assertTrue(det.check_loss(10.0)[0])

    def test_invalid_window_rejected(self) -> None:
        for window in (0, -1, 2.5, True):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    TrainingAnomalyDetector(window_size=window)

    def test_defaults_and_limits(self) -> None:
        # Gaps found by scripts/operator_mutants.py (2026-12-24)
        det = TrainingAnomalyDetector()
        self.assertEqual((det.spike_multiplier, det.window_size, det.min_history, det.loss_history.maxlen,
                          det.spike_continues), (3.0, 50, 25, 50, False))
        with self.assertRaises(ValueError):
            TrainingAnomalyDetector(spike_multiplier=1.0)
        above = math.nextafter(1.0, 2.0)
        self.assertEqual(TrainingAnomalyDetector(spike_multiplier=above, window_size=1).spike_multiplier, above)
        det = TrainingAnomalyDetector(spike_multiplier=2.0, window_size=2)
        det.check_loss(1.0)
        self.assertEqual(det.check_loss(2.0), (False, ""))  # exactly the limit is no spike
        det = TrainingAnomalyDetector(spike_multiplier=2.0, window_size=2)
        det.check_loss(0.0)
        self.assertEqual(det.check_loss(5.0), (False, ""))  # a median of 0 has no multiple
        self.assertEqual(det.check_loss(5.0), (False, ""))  # median 2.5
        self.assertEqual(det.check_loss(float("-inf")), (True, "NaN_or_Inf_Loss"))
        self.assertEqual(det.check_loss(11.0), (True, "Loss_Spike (val=11.000000, median=5.000000)"))

    def test_non_finite_spike_multiplier_rejected(self) -> None:
        for mult in (float("nan"), float("inf")):
            with self.subTest(mult=mult):
                with self.assertRaises(ValueError):
                    TrainingAnomalyDetector(spike_multiplier=mult)


class TestRunnerConfigContract(unittest.TestCase):
    def test_invalid_values_rejected_at_construction(self) -> None:
        for field, value in (
            ("save_every_n_epochs", 0),
            ("num_epochs", -1),
            ("num_epochs", 2.0),
            ("log_every_n_steps", -1),
            ("warmup_steps", -5),
            ("max_replay_capsules", -1),
            ("max_replay_capsules", True),
            ("spike_window_size", 0),
            ("grad_clip_max_norm", float("nan")),
            ("grad_clip_max_norm", 0.0),
            ("warmup_start_factor", 0.0),
            ("warmup_start_factor", 1.5),
            ("ema_decay", 1.5),
            ("ema_decay", float("nan")),
            ("amp_dtype", "fp8"),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    RunnerConfig(**{field: value})

    def test_inf_clip_norm_allowed(self) -> None:
        self.assertEqual(RunnerConfig(grad_clip_max_norm=float("inf")).grad_clip_max_norm, float("inf"))

    # Gaps found by scripts/operator_mutants.py (2026-12-24)

    def test_the_defaults_written_out(self) -> None:
        self.assertEqual(dataclasses.asdict(RunnerConfig()), {
            "output_dir": "./runs/hex_v3", "num_epochs": 100, "grad_clip_max_norm": 1.0, "log_every_n_steps": 10,
            "save_every_n_epochs": 1, "save_every_n_steps": 0, "best_metric_name": "val_nrmse",
            "best_metric_mode": "min", "best_metric_min_delta": 1e-4, "use_ema": True, "ema_decay": 0.9999,
            "use_amp": False, "amp_dtype": "float16", "warmup_steps": 0, "warmup_start_factor": 0.01,
            "spike_multiplier": 3.0, "spike_window_size": 50, "check_finite_params": True,
            "max_consecutive_skips": 50, "max_replay_capsules": 20, "is_main_process": True, "distributed": False,
            "resume_from": None, "resume_trusted": False})

    def test_every_limit_from_both_sides(self) -> None:
        for name, least in (("num_epochs", 0), ("log_every_n_steps", 0), ("save_every_n_epochs", 1),
                            ("save_every_n_steps", 0), ("warmup_steps", 0), ("spike_window_size", 1),
                            ("max_consecutive_skips", 0), ("max_replay_capsules", 0)):
            self.assertEqual(getattr(RunnerConfig(**{name: least}), name), least)
            for value in (least - 1, True, 1.0, None):
                with self.subTest(name=name, value=value), \
                        self.assertRaisesRegex(ValueError, f"{name} must be an int >= {least}, got {value!r}"):
                    RunnerConfig(**{name: value})
        tiny = math.ulp(0.0)
        for name, inside, outside in (
                ("grad_clip_max_norm", (tiny, math.inf), (0.0, -1.0, math.nan)),
                ("warmup_start_factor", (tiny, 1.0), (0.0, math.nextafter(1.0, 2.0), math.nan)),
                ("ema_decay", (0.0, 1.0), (-tiny, math.nextafter(1.0, 2.0), math.nan, math.inf)),
                ("amp_dtype", ("float16", "bfloat16"), ("float32",)),
                ("distributed", (True, False), (1, None)), ("check_finite_params", (True, False), (1, None)),
                ("is_main_process", (True, False), (1, None))):
            for value in inside:
                self.assertEqual(getattr(RunnerConfig(**{name: value}), name), value)
            for value in outside:
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    RunnerConfig(**{name: value})

    def test_the_digest_leaves_out_only_what_may_differ_between_ranks(self) -> None:
        same = {"is_main_process": False, "output_dir": "elsewhere"}
        self.assertEqual(_config_digest(RunnerConfig(**same)), _config_digest(RunnerConfig()))
        self.assertEqual(_config_digest(RunnerConfig(resume_from="a.pt")),
                         _config_digest(RunnerConfig(resume_from="b.pt")))
        other = {"num_epochs": 3, "grad_clip_max_norm": 2.0, "log_every_n_steps": 3, "save_every_n_epochs": 3,
                 "save_every_n_steps": 3, "best_metric_name": "val_loss", "best_metric_mode": "max",
                 "best_metric_min_delta": 0.0, "use_ema": False, "ema_decay": 0.5, "use_amp": True,
                 "amp_dtype": "bfloat16", "warmup_steps": 3, "warmup_start_factor": 0.5, "spike_multiplier": 2.0,
                 "spike_window_size": 3, "check_finite_params": False, "max_consecutive_skips": 3,
                 "max_replay_capsules": 3, "distributed": True, "resume_from": "a.pt", "resume_trusted": True}
        self.assertEqual(set(other) | set(same), {f.name for f in dataclasses.fields(RunnerConfig)})
        digests = {_config_digest(RunnerConfig(**{name: value})) for name, value in other.items()}
        self.assertEqual(len(digests | {_config_digest(RunnerConfig())}), len(other) + 1)


class TestEmptyValidationAndTrainEpoch(unittest.TestCase):
    def test_empty_validation_never_becomes_best(self) -> None:
        # Before: val_loss 0.0 became best and blocked every real value.
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner = _seeded_runner(out, RunnerConfig(output_dir=str(out), num_epochs=1), val_n=0)
            summary = runner.run()
            val = summary["history"]["val"][0]
            self.assertEqual(val["n_batches"], 0)
            self.assertTrue(math.isnan(val["val_loss"]))
            self.assertTrue(math.isnan(val["val_nrmse"]))
            best = summary["history"]["checkpoints"][0]["best"]
            self.assertEqual((best["saved"], best["reason"]), (False, "empty_validation"))
            self.assertIsNone(runner.ckpt_mgr.best_metric_value)
            self.assertFalse(Path(runner.ckpt_mgr.best_model_path).exists())
            sigs = list((out / "failures").glob("*Empty_Validation*.json"))
            self.assertEqual(len(sigs), 1)
            self.assertTrue(summary["history"]["checkpoints"][0]["resume"]["saved"])

    def test_epoch_without_healthy_step_reports_nan_loss(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner = _seeded_runner(out, RunnerConfig(output_dir=str(out), num_epochs=1))
            runner.loss_fn = lambda pred, target: ((pred - target) ** 2).mean() * float("nan")
            report = runner._train_one_epoch(0)
            self.assertEqual(report["n_batches"], 0)
            self.assertEqual(report["n_anomalies"], 4)
            self.assertTrue(math.isnan(report["mean_loss"]))
            self.assertTrue(math.isnan(report["mean_grad_norm"]))


class TestCheckpointSchedule(unittest.TestCase):
    @staticmethod
    def _val(value: float) -> dict:
        return {"epoch": 0, "val_loss": value, "val_nrmse": value, "n_batches": 2, "used_ema": True}

    def _run(self, out: Path, cfg: RunnerConfig, metrics):
        runner = _seeded_runner(out, cfg)
        it = iter([self._val(m) for m in metrics])
        with mock.patch.object(runner, "_validate", side_effect=lambda epoch: next(it)):
            summary = runner.run()
        return runner, summary

    def test_best_is_evaluated_every_epoch(self) -> None:
        # Before: with save_every_n_epochs=2 the best model of epoch 1 was
        # never considered.
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner, summary = self._run(
                out, RunnerConfig(output_dir=str(out), num_epochs=3, save_every_n_epochs=2),
                [0.9, 0.5, 0.7],
            )
            ckpts = summary["history"]["checkpoints"]
            self.assertEqual(len(ckpts), 3)
            self.assertEqual([c["best"]["reason"] for c in ckpts], ["improved", "improved", "not_improved"])
            self.assertEqual(runner.ckpt_mgr.best_metric_value, 0.5)
            best_extra = torch.load(runner.ckpt_mgr.best_model_path, weights_only=True)["extra"]
            self.assertEqual(best_extra["epoch"], 1)
            self.assertEqual([c["last"]["saved"] for c in ckpts], [True, False, True])
            self.assertEqual(ckpts[1]["resume"]["reason"], "not_scheduled")

    def test_final_epoch_state_is_always_saved(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner, summary = self._run(
                out, RunnerConfig(output_dir=str(out), num_epochs=5, save_every_n_epochs=3),
                [0.9, 0.8, 0.7, 0.6, 0.5],
            )
            # Epoch 4 is not on the 3-epoch schedule; it was dropped before.
            saved = [c["resume"]["saved"] for c in summary["history"]["checkpoints"]]
            self.assertEqual(saved, [True, False, False, True, True])
            payload = torch.load(runner.ckpt_mgr.resume_path, weights_only=False)
            self.assertEqual(payload["epoch"], 4)


def _shuffled_runner(out: Path, cfg: RunnerConfig) -> HexTrainingRunner:
    torch.manual_seed(0)
    model = _TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    return HexTrainingRunner(
        cfg,
        model,
        optimizer,
        DataLoader(_SeededDataset(8, seed=0), batch_size=2, shuffle=True,
                   **make_reproducible_dataloader_kwargs(seed=123)),
        DataLoader(_SeededDataset(6, seed=1), batch_size=2),
        device="cpu",
    )


class TestLoaderGeneratorResume(unittest.TestCase):
    """Codex PR #58 round 2: the generator of a reproducible shuffled loader is
    part of the resume state; batch order after resume equals the
    uninterrupted run."""

    def _cfg(self, out: Path, epochs: int, **kw) -> RunnerConfig:
        return RunnerConfig(output_dir=str(out), num_epochs=epochs, ema_decay=0.9,
                            log_every_n_steps=0, **kw)

    def _resume_cfg(self, out: Path, epochs: int) -> RunnerConfig:
        return self._cfg(out, epochs, resume_from=str(out / "checkpoints" / "resume_last.pt"),
                         resume_trusted=True)

    def test_shuffled_loader_resume_equals_uninterrupted_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            full_dir, res_dir = Path(tmpdir) / "full", Path(tmpdir) / "res"
            full = _shuffled_runner(full_dir, self._cfg(full_dir, 4))
            full.run()
            _shuffled_runner(res_dir, self._cfg(res_dir, 2)).run()
            resumed = _shuffled_runner(res_dir, self._resume_cfg(res_dir, 4))
            summary = resumed.run()
            self.assertEqual(summary["resume_report"]["loader_generators_restored"], ["train"])
            self.assertEqual(summary["resume_report"]["loader_generators_missing"], [])
            for name, value in full.model.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.model.state_dict()[name]), msg=name)
            for name, value in full.ema_model.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.ema_model.state_dict()[name]),
                                msg=f"ema {name}")
            # Batch order of the next epoch is identical as well.
            self.assertEqual(list(iter(full.train_loader.sampler)),
                             list(iter(resumed.train_loader.sampler)))

    def test_legacy_checkpoint_without_generator_state_warns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            _shuffled_runner(out, self._cfg(out, 1)).run()
            path = out / "checkpoints" / "resume_last.pt"
            payload = torch.load(path, weights_only=False)
            self.assertIn("generator_states", payload["dataloader_state_dict"])
            del payload["dataloader_state_dict"]
            torch.save(payload, path)
            resumed = _shuffled_runner(out, self._resume_cfg(out, 2))
            with self.assertLogs("runner_hex_v3", level="WARNING") as logs:
                report = resumed.maybe_resume()
            self.assertEqual(report["loader_generators_missing"], ["train"])
            self.assertEqual(report["loader_generators_restored"], [])
            self.assertTrue(any("no generator state" in m for m in logs.output))

    def test_malformed_generator_state_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            _shuffled_runner(out, self._cfg(out, 1)).run()
            path = out / "checkpoints" / "resume_last.pt"
            payload = torch.load(path, weights_only=False)
            payload["dataloader_state_dict"]["generator_states"]["train"] = torch.zeros(3)
            torch.save(payload, path)
            with self.assertRaises(Exception) as ctx:
                _shuffled_runner(out, self._resume_cfg(out, 2)).maybe_resume()
            self.assertIs(type(ctx.exception), ValueError)
            self.assertIn("not a uint8 tensor", str(ctx.exception))


class TestFullResumeEquivalence(unittest.TestCase):
    """Resume must continue the run, not restart parts of it.

    Before: the EMA average restarted from the resumed weights and the best
    value restarted at None (next epoch overwrote a better best.pt).
    """

    def _cfg(self, out: Path, epochs: int, **kw) -> RunnerConfig:
        return RunnerConfig(output_dir=str(out), num_epochs=epochs, ema_decay=0.9,
                            log_every_n_steps=0, **kw)

    def test_interrupted_run_equals_uninterrupted_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            full_dir, res_dir = Path(tmpdir) / "full", Path(tmpdir) / "res"
            full = _seeded_runner(full_dir, self._cfg(full_dir, 4))
            full.run()

            _seeded_runner(res_dir, self._cfg(res_dir, 2)).run()
            resumed = _seeded_runner(res_dir, self._cfg(
                res_dir, 4,
                resume_from=str(res_dir / "checkpoints" / "resume_last.pt"),
                resume_trusted=True,
            ))
            summary = resumed.run()

            self.assertTrue(summary["resume_report"]["ema_restored"])
            self.assertEqual(resumed.global_step, full.global_step)
            for name, value in full.model.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.model.state_dict()[name]), msg=name)
            for name, value in full.ema_model.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.ema_model.state_dict()[name]), msg=f"ema {name}")
            self.assertEqual(resumed.ckpt_mgr.best_metric_value, full.ckpt_mgr.best_metric_value)
            full_best = torch.load(full.ckpt_mgr.best_model_path, weights_only=True)["extra"]
            res_best = torch.load(resumed.ckpt_mgr.best_model_path, weights_only=True)["extra"]
            self.assertEqual(
                (res_best["metric_value"], res_best["epoch"]),
                (full_best["metric_value"], full_best["epoch"]),
            )

    def test_resume_with_other_ema_decay_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            first = _seeded_runner(out, self._cfg(out, 1))
            first.run()
            cfg = RunnerConfig(output_dir=str(out), num_epochs=2, ema_decay=0.5,
                               resume_from=first.ckpt_mgr.resume_path, resume_trusted=True)
            with self.assertRaisesRegex(ValueError, "decay"):
                _seeded_runner(out, cfg).maybe_resume()

    def test_resume_checkpoint_records_config_decay(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            first = _seeded_runner(out, self._cfg(out, 1))
            first.run()
            payload = torch.load(first.ckpt_mgr.resume_path, weights_only=False)
            self.assertIn("ema_state_dict", payload)
            self.assertEqual(payload["ema_decay"], 0.9)

    def test_legacy_resume_without_decay_is_rejected_with_ema(self) -> None:
        # Decision on Codex review #46 (PRRT_kwDOSwvSC86m2eei): a resume
        # checkpoint with EMA state but no recorded decay fails closed while
        # the EMA is on; with use_ema=False the resume still works.
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            first = _seeded_runner(out, self._cfg(out, 1))
            first.run()
            path = first.ckpt_mgr.resume_path
            payload = torch.load(path, weights_only=False)
            del payload["ema_decay"]
            torch.save(payload, path)
            cfg = RunnerConfig(output_dir=str(out), num_epochs=2, ema_decay=0.9,
                               resume_from=path, resume_trusted=True)
            with self.assertRaisesRegex(EMADecayError, "without the decay"):
                _seeded_runner(out, cfg).maybe_resume()
            cfg = RunnerConfig(output_dir=str(out), num_epochs=2, use_ema=False,
                               resume_from=path, resume_trusted=True)
            report = _seeded_runner(out, cfg).maybe_resume()
            self.assertFalse(report["ema_restored"])

    def test_resume_with_other_best_metric_does_not_adopt_foreign_best(self) -> None:
        # Runner half of the Codex-T1 fix on #46 (Equalita H7): the runner must
        # hand its best_metric_name to load_resume. With metric_name=None the
        # val_nrmse best of the first run was adopted into a val_loss run and
        # then blocked every val_loss best.pt (compared across metrics).
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            first = _seeded_runner(out, self._cfg(out, 2, best_metric_name="val_nrmse"))
            first.run()
            self.assertIsNotNone(first.ckpt_mgr.best_metric_value)

            second = _seeded_runner(out, self._cfg(
                out, 3, best_metric_name="val_loss",
                resume_from=first.ckpt_mgr.resume_path, resume_trusted=True))
            report = second.maybe_resume()
            self.assertFalse(report["best_metric_restored"])
            self.assertEqual(report["best_metric_restore_reason"], "metric_name_mismatch")
            self.assertIsNone(second.ckpt_mgr.best_metric_value)

            second.run()
            best_extra = torch.load(second.ckpt_mgr.best_model_path, weights_only=True)["extra"]
            self.assertEqual(best_extra["metric_name"], "val_loss")
            self.assertEqual(best_extra["epoch"], 2)

    def test_resume_report_exposes_best_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            first = _seeded_runner(out, self._cfg(out, 2))
            first.run()
            second = _seeded_runner(out, self._cfg(
                out, 3, resume_from=first.ckpt_mgr.resume_path, resume_trusted=True))
            report = second.maybe_resume()
            self.assertTrue(report["best_metric_restored"])
            self.assertEqual(second.ckpt_mgr.best_metric_value, first.ckpt_mgr.best_metric_value)


class TestValidationNrmse(unittest.TestCase):
    def test_val_nrmse_is_pooled_relative_l2(self) -> None:
        # Before: val_nrmse was a copy of the MSE val_loss ("placeholder").
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner = _seeded_runner(out, RunnerConfig(output_dir=str(out), use_ema=False))
            report = runner._validate(epoch=0)
            ds = runner.val_loader.dataset
            with torch.no_grad():
                pred = runner.model(ds.x).double()
            target = ds.y.double()
            expected = math.sqrt(float(((pred - target) ** 2).sum() / (target ** 2).sum()))
            self.assertAlmostEqual(report["val_nrmse"], expected, places=12)
            expected_mse = float(((pred - target) ** 2).mean())
            self.assertAlmostEqual(report["val_loss"], expected_mse, places=5)
            self.assertNotAlmostEqual(report["val_nrmse"], report["val_loss"], places=3)

    def test_zero_target_gives_undefined_metric(self) -> None:
        # Contract changed with the Codex round on PR #58 (decision 2026-10-05):
        # 0/0 is undefined -> nan (was 0.0, which became an unbeatable best).
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner = _seeded_runner(out, RunnerConfig(output_dir=str(out), use_ema=False))
            ds = runner.val_loader.dataset
            ds.y = torch.zeros_like(ds.y)
            with torch.no_grad():
                runner.model.lin.weight.zero_()
                runner.model.lin.bias.zero_()
            self.assertTrue(math.isnan(runner._validate(epoch=0)["val_nrmse"]))
            with torch.no_grad():
                runner.model.lin.bias.fill_(1.0)
            self.assertEqual(runner._validate(epoch=0)["val_nrmse"], float("inf"))


# ------------------------------------------------------------------
# Tests: non-finite gradient / parameter after the step
# ------------------------------------------------------------------


class _PoisonGrad(torch.autograd.Function):
    """Identity forward; backward multiplies the incoming gradient by ``factor``."""

    @staticmethod
    def forward(ctx, x, factor):  # type: ignore[override]
        ctx.factor = factor
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):  # type: ignore[override]
        return grad * ctx.factor, None


def _poisoned_loss(poison_steps, factor=float("nan")):
    """MSE whose gradient is multiplied by ``factor`` on the listed training steps (0-based).

    The loss value itself stays finite: only the gradient is non-finite, the
    case the loss check before backward cannot see.
    """
    mse = nn.MSELoss()
    calls = {"n": 0}

    def loss_fn(pred, target):
        if pred.requires_grad:
            step = calls["n"]
            calls["n"] += 1
            if step in poison_steps:
                pred = _PoisonGrad.apply(pred, factor)
        return mse(pred, target)

    return loss_fn


def _non_finite_tensors(path: Path):
    """Names of floating tensors in a saved checkpoint that hold NaN/Inf."""
    bad = []

    def walk(obj, where):
        if torch.is_tensor(obj):
            if obj.is_floating_point() and not bool(torch.isfinite(obj).all()):
                bad.append(where)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{where}/{k}")
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                walk(v, f"{where}/{i}")

    walk(torch.load(path, weights_only=False), path.name)
    return bad


class _OverflowingSGD(torch.optim.SGD):
    """SGD whose update overflows the weight (finite gradients, divergent optimizer)."""

    @torch.no_grad()
    def step(self, closure=None):
        out = super().step(closure)
        self.param_groups[0]["params"][0].mul_(float("inf"))
        return out


class _Crash(RuntimeError):
    """Injected interruption of a training forward (a preemption)."""


class TestConsecutiveSkips(unittest.TestCase):
    """HX102-03 (owner decision E1109-06a): RunnerConfig.max_consecutive_skips stops
    a run that skips every step instead of letting it end with untrained weights."""

    def _runner(self, out: Path, loss_fn, *, n: int = 8, scaler=None, **cfg):
        torch.manual_seed(0)
        model = _TinyModel()
        runner = HexTrainingRunner(
            RunnerConfig(output_dir=str(out), **{"num_epochs": 1, **cfg}), model,
            torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9), *_make_loaders(n=n, batch_size=2),
            device="cpu", loss_fn=loss_fn,
        )
        if scaler is not None:
            runner.grad_scaler = scaler
        return runner

    def _assert_stop(self, runner, n_skips: int, step: int) -> None:
        with self.assertRaisesRegex(ConsecutiveSkipsError, f"{n_skips} training steps in a row"):
            runner.run()
        record = json.loads((runner.failure_dir / f"failure_step{step}_Consecutive_Skips_Exceeded.json").read_text())
        self.assertEqual(record["locus"], "train_step_skip_limit")
        self.assertTrue(Path(record["replay_capsule"]).is_file())

    def test_limit_stops_exactly_at_the_nth_skip_in_a_row(self) -> None:
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self._assert_stop(self._runner(Path(a), _poisoned_loss({0, 1, 2}), max_consecutive_skips=3), 3, 2)
            # one more allowed: the same three skips end the epoch normally
            result = self._runner(Path(b), _poisoned_loss({0, 1, 2}), max_consecutive_skips=4).run()
            self.assertEqual(result["history"]["train"][0]["n_anomalies"], 3)

    def test_a_healthy_step_resets_the_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 2 + 2 skips around a healthy step 2, across the epoch boundary: never 3 in a row
            runner = self._runner(Path(tmp), _poisoned_loss({0, 1, 3, 4}), num_epochs=2, max_consecutive_skips=3)
            result = runner.run()
            self.assertEqual([t["n_anomalies"] for t in result["history"]["train"]], [3, 1])

    def test_non_finite_loss_skips_count_too(self) -> None:
        mse = nn.MSELoss()

        def nan_loss(pred, target):
            return mse(pred, target) * float("nan")

        with tempfile.TemporaryDirectory() as tmp:
            self._assert_stop(self._runner(Path(tmp), nan_loss, max_consecutive_skips=2), 2, 1)

    def test_zero_turns_the_limit_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = self._runner(Path(tmp), _poisoned_loss(set(range(8))), num_epochs=2,
                                  max_consecutive_skips=0).run()
            self.assertEqual([t["n_anomalies"] for t in result["history"]["train"]], [4, 4])

    def test_routine_backoff_does_not_count_a_zero_scale_does(self) -> None:
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            # three NaN gradients: three backoffs 1024 -> 128, a positive scale: no stop
            scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
            result = self._runner(Path(a), _poisoned_loss({0, 1, 2}), scaler=scaler, max_consecutive_skips=3).run()
            self.assertEqual(result["history"]["train"][0]["n_anomalies"], 3)
            self.assertEqual(scaler.get_scale(), 128.0)
            # HX102-04: a zero scale skips every step forever; now it stops at the limit
            scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
            scaler._lazy_init_scale_growth_tracker(torch.device("cpu"))
            scaler._scale.fill_(0.0)
            self._assert_stop(self._runner(Path(b), _poisoned_loss(set()), scaler=scaler, max_consecutive_skips=3),
                              3, 2)
        with tempfile.TemporaryDirectory() as c:
            # a backoff that reaches 0 (2**-149 * 0.5 rounds to 0 in float32) counts at once
            scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
            scaler._lazy_init_scale_growth_tracker(torch.device("cpu"))
            scaler._scale.fill_(2.0 ** -149)
            self._assert_stop(self._runner(Path(c), _poisoned_loss({0}), scaler=scaler, max_consecutive_skips=1),
                              1, 0)
            self.assertEqual(scaler.get_scale(), 0.0)

    def test_mid_epoch_resume_carries_the_count(self) -> None:
        # run 1 skips steps 0 and 1, saves after each step and is interrupted in step 2;
        # the resumed run skips its first step: the third in a row, the limit is 3
        poisoned = _poisoned_loss({0, 1})
        calls = {"n": 0}

        def interrupted(pred, target):
            if pred.requires_grad:
                calls["n"] += 1
                if calls["n"] == 3:
                    raise _Crash("preempted (injected)")
            return poisoned(pred, target)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            first = self._runner(out, interrupted, max_consecutive_skips=3, save_every_n_steps=1)
            with self.assertRaises(_Crash):
                first.run()
            resume = out / "checkpoints" / "resume_last.pt"
            payload = torch.load(resume, weights_only=False)
            self.assertEqual(payload["extra"]["mid_epoch"]["batches_done"], 2)
            self.assertEqual(payload["extra"]["consecutive_skips"], 2)
            second = self._runner(out, _poisoned_loss({0}), max_consecutive_skips=3, save_every_n_steps=1,
                                  resume_from=str(resume), resume_trusted=True)
            self._assert_stop(second, 3, 2)

    def test_epoch_boundary_resume_carries_the_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._runner(out, _poisoned_loss({2, 3}), max_consecutive_skips=3).run()  # ends on 2 skips
            resume = out / "checkpoints" / "resume_last.pt"
            self.assertEqual(torch.load(resume, weights_only=False)["extra"]["consecutive_skips"], 2)
            second = self._runner(out, _poisoned_loss({0}), num_epochs=2, max_consecutive_skips=3,
                                  resume_from=str(resume), resume_trusted=True)
            self._assert_stop(second, 3, 4)

    def test_config_and_checkpoint_values_are_checked(self) -> None:
        for bad in (-1, True, 1.5, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "max_consecutive_skips"):
                RunnerConfig(max_consecutive_skips=bad)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._runner(out, _poisoned_loss(set())).run()
            resume = out / "checkpoints" / "resume_last.pt"
            payload = torch.load(resume, weights_only=False)
            payload["extra"]["consecutive_skips"] = -2
            torch.save(payload, resume)
            runner = self._runner(out, _poisoned_loss(set()), num_epochs=2, resume_from=str(resume),
                                  resume_trusted=True)
            with self.assertRaisesRegex(ValueError, "consecutive_skips -2"):
                runner.run()


class TestNonFiniteGradient(unittest.TestCase):
    """A finite loss with a NaN/Inf gradient used to write NaN into every
    parameter (clip_grad_norm_ scales by the NaN norm, then optimizer.step),
    from there into the EMA copy, last.pt and resume_last.pt; the failure was
    reported one step late as a NaN loss. Measured red against cd5f6dc."""

    def _run(self, out: Path, loss_fn, scaler=None, **cfg):
        torch.manual_seed(0)
        model = _TinyModel()
        start = [p.detach().clone() for p in model.parameters()]
        runner = HexTrainingRunner(
            RunnerConfig(output_dir=str(out), num_epochs=1, **cfg), model,
            torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9), *_make_loaders(n=4, batch_size=2),
            device="cpu", loss_fn=loss_fn,
        )
        if scaler is not None:
            # the runner builds a GradScaler only on CUDA; torch >= 2.3 has the
            # same scaler on the CPU, so the AMP skip path is testable here
            runner.grad_scaler = scaler
        return runner, model, start, runner.run()

    def _assert_no_non_finite_checkpoint(self, out: Path) -> None:
        saved = sorted(out.rglob("*.pt"))
        self.assertTrue(saved)
        for path in saved:
            self.assertEqual(_non_finite_tensors(path), [], path.name)

    def test_nan_gradient_skips_step_and_keeps_weights(self) -> None:
        for factor in (float("nan"), float("inf")):
            with self.subTest(factor=factor), tempfile.TemporaryDirectory() as tmpdir:
                out = Path(tmpdir)
                runner, model, start, result = self._run(out, _poisoned_loss({0, 1}, factor))
                for p, p0 in zip(model.parameters(), start):
                    self.assertTrue(torch.equal(p.detach(), p0))  # no step was applied
                for p, p0 in zip(runner.ema_model.module.parameters(), start):
                    self.assertTrue(torch.equal(p.detach(), p0))  # no EMA update either
                train = result["history"]["train"][0]
                self.assertEqual((train["n_batches"], train["n_anomalies"]), (0, 2))
                self.assertTrue(math.isnan(train["mean_grad_norm"]))  # no healthy step: no measurement
                self._assert_no_non_finite_checkpoint(out)
                kinds = sorted(json.loads(f.read_text())["kind"] for f in runner.failure_dir.glob("failure_*.json"))
                self.assertEqual(kinds, ["NaN_or_Inf_Grad", "NaN_or_Inf_Grad"])
                step0 = json.loads((runner.failure_dir / "failure_step0_NaN_or_Inf_Grad.json").read_text())
                self.assertEqual(step0["locus"], "train_step_grad_check")
                capsule = torch.load(step0["replay_capsule"], weights_only=False)
                self.assertTrue(torch.equal(capsule["model_state_dict"]["lin.weight"], start[0]))

    def test_one_bad_step_is_skipped_the_others_train(self) -> None:
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            _, model, start, result = self._run(Path(a), _poisoned_loss({0}))
            train = result["history"]["train"][0]
            self.assertEqual((train["n_batches"], train["n_anomalies"]), (1, 1))
            self.assertTrue(math.isfinite(train["mean_grad_norm"]))
            self.assertFalse(torch.equal(model.lin.weight.detach(), start[0]))  # step 1 trained
            self._assert_no_non_finite_checkpoint(Path(a))
            # healthy reference: the poisoned run differs only by the missing step 0
            _, clean, _, _ = self._run(Path(b), _poisoned_loss(set()))
            self.assertFalse(torch.equal(clean.lin.weight.detach(), model.lin.weight.detach()))

    def test_skip_with_mid_epoch_saves_keeps_the_record_consistent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            _, _, _, result = self._run(out, _poisoned_loss({0}), save_every_n_steps=1)
            self.assertEqual(result["history"]["train"][0]["n_anomalies"], 1)
            self._assert_no_non_finite_checkpoint(out)

    def test_overflowing_norm_of_finite_gradients_is_skipped(self) -> None:
        # every gradient element finite (~1e25 in float32), the fp32 norm overflows
        # to inf: clipping would zero the gradients and the step apply only momentum
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            runner, model, start, result = self._run(out, _poisoned_loss({0}, 1e25))
            train = result["history"]["train"][0]
            self.assertEqual((train["n_batches"], train["n_anomalies"]), (1, 1))
            step0 = json.loads((runner.failure_dir / "failure_step0_NaN_or_Inf_Grad.json").read_text())
            self.assertIn("grad_norm=inf", step0["observable"])
            self._assert_no_non_finite_checkpoint(out)

    def test_grad_scaler_skip_skips_the_ema_and_counts_as_skipped(self) -> None:
        # AMP: the scaler skips optimizer.step on an inf/NaN gradient and halves
        # the scale; the EMA must not move and the step must not count as a
        # healthy one with grad_norm=nan (mean_grad_norm used to become NaN/inf)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
            runner, model, start, result = self._run(out, _poisoned_loss({0}), scaler=scaler)
            train = result["history"]["train"][0]
            self.assertEqual((train["n_batches"], train["n_anomalies"]), (1, 1))
            self.assertTrue(math.isfinite(train["mean_grad_norm"]))
            self.assertEqual(scaler.get_scale(), 512.0)  # one backoff, no growth
            self.assertEqual(int(runner.ema_model.n_averaged), 1)  # only the applied step
            self.assertEqual(sorted(runner.failure_dir.glob("failure_*.json")), [])  # routine, no capsule
            self._assert_no_non_finite_checkpoint(out)

    def test_overflowing_norm_of_finite_gradients_is_skipped_with_a_grad_scaler(self) -> None:
        # HX102-02: every element finite after unscale_ (~1e25), so the scaler finds
        # no inf, steps and keeps its scale; the fp32 norm overflows to inf, clipping
        # zeroes the gradients, and the step counted as healthy with grad_norm=inf
        # (mean_grad_norm=inf). It is no loss-scale backoff: capsule + signature.
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
            runner, model, start, result = self._run(out, _poisoned_loss({0}, 1e25), scaler=scaler)
            train = result["history"]["train"][0]
            self.assertEqual((train["n_batches"], train["n_anomalies"]), (1, 1))
            self.assertTrue(math.isfinite(train["mean_grad_norm"]))
            self.assertEqual(scaler.get_scale(), 1024.0)  # no backoff, no growth (interval 2000)
            self.assertEqual(int(runner.ema_model.n_averaged), 1)  # only the applied step
            step0 = json.loads((runner.failure_dir / "failure_step0_NaN_or_Inf_Grad.json").read_text())
            self.assertIn("grad_norm=inf", step0["observable"])
            capsule = torch.load(step0["replay_capsule"], weights_only=False)
            self.assertTrue(torch.equal(capsule["model_state_dict"]["lin.weight"], start[0]))
            self._assert_no_non_finite_checkpoint(out)

    def test_zero_loss_scale_is_a_skip(self) -> None:
        # HX102-04: at scale 0 the scaled gradients are 0 and unscale_ multiplies them
        # by 1/0 = inf (NaN, found after the check on the inputs); the scale cannot drop
        # below 0, so the backoff test never saw a skip
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
            scaler._lazy_init_scale_growth_tracker(torch.device("cpu"))
            scaler._scale.fill_(0.0)
            runner, model, start, result = self._run(out, _poisoned_loss(set()), scaler=scaler)
            train = result["history"]["train"][0]
            self.assertEqual((train["n_batches"], train["n_anomalies"]), (0, 2))
            self.assertTrue(math.isnan(train["mean_grad_norm"]))  # no healthy step: no measurement
            for p, p0 in zip(model.parameters(), start):
                self.assertTrue(torch.equal(p.detach(), p0))
            self.assertEqual(int(runner.ema_model.n_averaged), 0)
            self._assert_no_non_finite_checkpoint(out)

    def test_disabled_grad_scaler_takes_the_no_scaler_path(self) -> None:
        # GradScaler(enabled=False): scale stays 1.0 and scaler.step never skips, so
        # the scale-backoff test cannot see the NaN; the update must take the
        # no-scaler path (skip + FailureSignature), not stop with NaN weights
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            runner, model, start, result = self._run(out, _poisoned_loss({0}), scaler=scaler)
            train = result["history"]["train"][0]
            self.assertEqual((train["n_batches"], train["n_anomalies"]), (1, 1))
            self.assertTrue((runner.failure_dir / "failure_step0_NaN_or_Inf_Grad.json").is_file())
            self._assert_no_non_finite_checkpoint(out)

    def test_grad_scaler_growth_is_not_a_skip(self) -> None:
        # positive control: a scale that grows after every clean step (growth_interval=1)
        # is no skip, and a power-of-two scale reproduces the unscaled run bitwise
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            scaler = torch.amp.GradScaler("cpu", init_scale=1024.0, growth_interval=1)
            runner, scaled, _, result = self._run(Path(a), _poisoned_loss(set()), scaler=scaler)
            self.assertEqual(result["history"]["train"][0]["n_anomalies"], 0)
            self.assertEqual(scaler.get_scale(), 4096.0)  # grew twice
            self.assertEqual(int(runner.ema_model.n_averaged), 2)
            _, plain, _, _ = self._run(Path(b), _poisoned_loss(set()))
            for p, q in zip(scaled.parameters(), plain.parameters()):
                self.assertTrue(torch.equal(p.detach(), q.detach()))

    def test_parameter_check_is_exact_at_the_edges(self) -> None:
        # max-abs norm: 3e38 (float32) and 1e308 (float64) are finite, no overflow
        # false alarm; an empty parameter is ignored; NaN in a float64 group of a
        # mixed-dtype model is found and named
        class Mixed(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = nn.Parameter(torch.full((3,), 3e38))
                self.b = nn.Parameter(torch.full((2,), 1e308, dtype=torch.float64))
                self.empty = nn.Parameter(torch.zeros(0))

            def forward(self, x):
                return x

        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir))
            runner.raw_model = Mixed()
            runner._check_parameters_finite()  # no false alarm
            with torch.no_grad():
                runner.raw_model.b[1] = float("nan")
            with self.assertRaisesRegex(NonFiniteParameterError, r"\['b'\]"):
                runner._check_parameters_finite()
            with torch.no_grad():
                runner.raw_model.b[1] = 0.0
                runner.raw_model.a[0] = -float("inf")
            with self.assertRaisesRegex(NonFiniteParameterError, r"\['a'\]"):
                runner._check_parameters_finite()

    def test_check_finite_params_opt_out_and_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "check_finite_params must be a bool"):
            RunnerConfig(check_finite_params=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            torch.manual_seed(0)
            model = _TinyModel()
            runner = HexTrainingRunner(
                RunnerConfig(output_dir=str(out), num_epochs=1, check_finite_params=False), model,
                _OverflowingSGD(model.parameters(), lr=0.1), *_make_loaders(n=4, batch_size=2), device="cpu",
            )
            runner.run()  # opted out: no NonFiniteParameterError (the NaN loss of step 1 is skipped)
            self.assertFalse(bool(torch.isfinite(model.lin.weight).all()))

    def test_non_finite_parameter_after_step_stops_before_any_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            torch.manual_seed(0)
            model = _TinyModel()
            runner = HexTrainingRunner(
                RunnerConfig(output_dir=str(out), num_epochs=1), model,
                _OverflowingSGD(model.parameters(), lr=0.1), *_make_loaders(n=4, batch_size=2), device="cpu",
            )
            ema_before = [p.detach().clone() for p in runner.ema_model.module.parameters()]
            with self.assertRaisesRegex(NonFiniteParameterError, r"step 0: \['lin\.weight'"):
                runner.run()
            self.assertEqual(sorted(out.rglob("*.pt")), [])
            for p, p0 in zip(runner.ema_model.module.parameters(), ema_before):
                self.assertTrue(torch.equal(p.detach(), p0))  # EMA not updated with the bad step



class _HalfModel(nn.Module):
    """Two float16 weights; forward ignores the input values (the gradient is set by the loss)."""

    def __init__(self, start=(1.0, 2.0)) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor(start, dtype=torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w.float().expand(x.shape[0], 2)


def _steep_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # batch of 2: d/dw = (9000, 2); the norm 9000 is finite, 9000**2 is inf in float16
    return 4500.0 * pred[:, 0].sum() + pred[:, 1].sum()


class TestOptimizerStateFinite(unittest.TestCase):
    """Issue #133: with float16 parameters the gradient norm (accumulated in
    float32) and the parameters stay finite while a float16 optimizer state
    overflows; Adam's update of that entry is 0 from then on, the weight
    freezes silently. Measured red against c5ff9f9 (no check: the run of
    test_overflowing_adam_state_stops_before_any_checkpoint finishes)."""

    def _runner(self, out: Path, model: nn.Module, optimizer, **cfg) -> HexTrainingRunner:
        return HexTrainingRunner(
            RunnerConfig(output_dir=str(out), num_epochs=1, **cfg), model, optimizer,
            *_make_loaders(n=4, batch_size=2), device="cpu", loss_fn=_steep_loss,
        )

    def _step(self, runner: HexTrainingRunner, grad) -> None:
        (p,) = list(runner.raw_model.parameters())
        p.grad = torch.tensor(grad, dtype=p.dtype)
        runner._apply_update()

    def test_overflowing_adam_state_stops_before_any_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            model = _HalfModel()
            runner = self._runner(out, model, torch.optim.Adam(model.parameters(), lr=1e-3),
                                  grad_clip_max_norm=float("inf"))
            ema_before = [p.detach().clone() for p in runner.ema_model.module.parameters()]
            with self.assertRaisesRegex(NonFiniteOptimizerStateError, r"step 0: \['w\.exp_avg_sq'\]"):
                runner.run()
            # the premise: the norm gate let the step through and the weights are finite
            self.assertTrue(bool(torch.isfinite(model.w).all()))
            self.assertEqual(sorted(out.rglob("*.pt")), [])
            for p, p0 in zip(runner.ema_model.module.parameters(), ema_before):
                self.assertTrue(torch.equal(p.detach(), p0))

    def test_without_the_check_the_weight_freezes_silently(self) -> None:
        # negative control (opt-out): the same run finishes, the state is inf, the
        # weight is finite and no longer moves -- what the check exists for
        with tempfile.TemporaryDirectory() as tmpdir:
            model = _HalfModel()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            runner = self._runner(Path(tmpdir), model, optimizer, grad_clip_max_norm=float("inf"),
                                  check_finite_params=False)
            runner.run()
            self.assertTrue(bool(torch.isinf(optimizer.state[model.w]["exp_avg_sq"][0])))
            self.assertTrue(bool(torch.isfinite(model.w).all()))
            self.assertEqual(float(model.w[0]), 1.0)  # frozen at its start value
            self.assertLess(float(model.w[1]), 2.0)  # the healthy entry trained

    def test_default_clip_does_not_bound_the_state_under_l2_weight_decay(self) -> None:
        # a threshold on grad_clip_max_norm (option A of the issue) would pass this:
        # clip 1.0, but Adam's L2 decay adds wd * p = 10000 to the clipped gradient
        with tempfile.TemporaryDirectory() as tmpdir:
            model = _HalfModel(start=(20000.0, 2.0))
            runner = self._runner(Path(tmpdir), model,
                                  torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.5))
            self.assertEqual(runner.config.grad_clip_max_norm, 1.0)
            with self.assertRaisesRegex(NonFiniteOptimizerStateError, r"w\.exp_avg_sq"):
                self._step(runner, (1.0, 1.0))
            self.assertTrue(bool(torch.isfinite(model.w).all()))

    def test_the_check_is_optimizer_agnostic(self) -> None:
        cases = {
            "square_avg": lambda ps: torch.optim.RMSprop(ps, lr=1e-3, alpha=0.5),
            "max_exp_avg_sq": lambda ps: torch.optim.Adam(ps, lr=1e-3, amsgrad=True),
        }
        for key, make in cases.items():
            with self.subTest(state=key), tempfile.TemporaryDirectory() as tmpdir:
                model = _HalfModel()
                runner = self._runner(Path(tmpdir), model, make(model.parameters()),
                                      grad_clip_max_norm=float("inf"))
                with self.assertRaisesRegex(NonFiniteOptimizerStateError, rf"w\.{key}'"):
                    self._step(runner, (9000.0, 1.0))
                self.assertTrue(bool(torch.isfinite(model.w).all()))

    def test_no_false_alarm_and_exact_at_the_float16_edge(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = _HalfModel()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            runner = self._runner(Path(tmpdir), model, optimizer, grad_clip_max_norm=float("inf"))
            self._step(runner, (300.0, 1.0))  # healthy float16 step: 0.001 * 300**2 = 90
            state = optimizer.state[model.w]
            # the largest float16 in every entry is finite (a 2-norm would overflow),
            # an empty state tensor is ignored, a float32 0-d step counter is read
            state["exp_avg_sq"] = torch.full((2,), 65504.0, dtype=torch.float16)
            state["wide"] = [torch.full((64,), -65504.0, dtype=torch.float16), torch.zeros(0, dtype=torch.float16)]
            runner._check_optimizer_state_finite()
            state["wide"][0][7] = float("nan")
            with self.assertRaisesRegex(NonFiniteOptimizerStateError, r"\['w\.wide'\]"):
                runner._check_optimizer_state_finite()

    def test_names_a_state_of_a_parameter_outside_the_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = _HalfModel()
            extra = nn.Parameter(torch.ones(2, dtype=torch.float16))
            optimizer = torch.optim.Adam([model.w, extra], lr=1e-3)
            runner = self._runner(Path(tmpdir), model, optimizer)
            optimizer.state[extra]["exp_avg_sq"] = torch.tensor([0.0, float("inf")], dtype=torch.float16)
            with self.assertRaisesRegex(NonFiniteOptimizerStateError, r"\['<unnamed>\.exp_avg_sq'\]"):
                runner._check_optimizer_state_finite()

    def test_without_float16_parameters_the_state_is_not_read(self) -> None:
        # the cost contract: float32/float64/bfloat16 runs pay one dtype comparison
        # per parameter tensor, the state walk does not run
        def refuse(_optimizer):
            raise AssertionError("optimizer state was read without a float16 parameter")

        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            with self.subTest(dtype=dtype), tempfile.TemporaryDirectory() as tmpdir:
                runner = _make_runner(Path(tmpdir))
                runner.raw_model.to(dtype)
                with mock.patch.object(runner_hex_v3, "_optimizer_state_tensors", refuse):
                    runner._check_optimizer_state_finite()
        with tempfile.TemporaryDirectory() as tmpdir:  # positive control: float16 does read it
            model = _HalfModel()
            runner = self._runner(Path(tmpdir), model, torch.optim.Adam(model.parameters()))
            with mock.patch.object(runner_hex_v3, "_optimizer_state_tensors", refuse):
                with self.assertRaisesRegex(AssertionError, "without a float16 parameter"):
                    runner._check_optimizer_state_finite()

    def test_state_walk_reaches_nested_tensors(self) -> None:
        a, b = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
        t = [torch.full((1,), float(i)) for i in range(5)]

        class _Fake:
            state = {
                a: {"flat": t[0], "seq": [t[1], (t[2],)], "nest": {"x": t[3]}, "count": 3, "none": None},
                b: {"flat": t[4]},
                "odd": "not a dict",
            }

        got = sorted((key, float(tensor)) for _, key, tensor in runner_hex_v3._optimizer_state_tensors(_Fake()))
        self.assertEqual(got, [("flat", 0.0), ("flat", 4.0), ("nest", 3.0), ("seq", 1.0), ("seq", 2.0)])
        owners = {float(tensor): param for param, _, tensor in runner_hex_v3._optimizer_state_tensors(_Fake())}
        self.assertIs(owners[4.0], b)
        self.assertIs(owners[2.0], a)


class TestResumeStateFinite(unittest.TestCase):
    """A resume checkpoint is checked once, right after loading, for every dtype:
    weights, EMA weights and the optimizer state. Measured red against 523568c:
    a float32 checkpoint whose Adam ``exp_avg_sq`` is inf resumed, the weight
    stayed frozen to the end and the run wrote new checkpoints; a float16 one
    was caught only after the next optimizer step, blamed on that step."""

    def _checkpoint(self, out: Path, edit, *, model_dtype=torch.float32, model_cls=_TinyModel) -> Path:
        torch.manual_seed(0)
        model = model_cls().to(model_dtype)
        runner = HexTrainingRunner(
            RunnerConfig(output_dir=str(out), num_epochs=1), model,
            torch.optim.Adam(model.parameters(), lr=1e-3), *_make_loaders(n=4, batch_size=2), device="cpu",
            loss_fn=lambda pred, target: ((pred.float() - target.float()) ** 2).mean(),
        )
        runner.run()
        path = out / "checkpoints" / "resume_last.pt"
        payload = torch.load(path, weights_only=False)
        edit(payload)
        torch.save(payload, path)
        return path

    def _resume(self, out: Path, path: Path, *, model_dtype=torch.float32, model_cls=_TinyModel,
                **cfg) -> HexTrainingRunner:
        torch.manual_seed(1)
        model = model_cls().to(model_dtype)
        return HexTrainingRunner(
            RunnerConfig(output_dir=str(out), num_epochs=3, resume_from=str(path), resume_trusted=True, **cfg),
            model, torch.optim.Adam(model.parameters(), lr=1e-3), *_make_loaders(n=4, batch_size=2),
            device="cpu", loss_fn=lambda pred, target: ((pred.float() - target.float()) ** 2).mean(),
        )

    @staticmethod
    def _inf_state(payload) -> None:
        for state in payload["optimizer_state_dict"]["state"].values():
            state["exp_avg_sq"].view(-1)[0] = float("inf")

    def test_inf_float32_state_is_refused_before_any_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path = self._checkpoint(root / "a", self._inf_state)
            runner = self._resume(root / "b", path)
            expected = r"resume_last\.pt holds a non-finite optimizer state \['lin\.weight\.exp_avg_sq'"
            with self.assertRaisesRegex(NonFiniteOptimizerStateError, expected):
                runner.maybe_resume()
            self.assertEqual(sorted((root / "b").rglob("*.pt")), [])

    def test_without_the_check_the_resumed_weight_freezes_silently(self) -> None:
        # negative control (opt-out): the run resumes and finishes, the entry with
        # the inf state never moves again
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path = self._checkpoint(root / "a", self._inf_state)
            runner = self._resume(root / "b", path, check_finite_params=False)
            runner.maybe_resume()
            frozen = float(runner.raw_model.lin.weight.view(-1)[0])
            moved = runner.raw_model.lin.weight.view(-1)[1:].detach().clone()
            runner.run()
            self.assertEqual(float(runner.raw_model.lin.weight.view(-1)[0]), frozen)
            self.assertFalse(torch.equal(runner.raw_model.lin.weight.view(-1)[1:].detach(), moved))
            self.assertTrue(sorted((root / "b").rglob("*.pt")))

    def test_float32_state_above_65504_becomes_inf_when_loaded_into_float16(self) -> None:
        # Optimizer.load_state_dict casts the state to the parameter dtype: finite
        # in the file, inf after loading, before any step
        def large(payload) -> None:
            for state in payload["optimizer_state_dict"]["state"].values():
                state["exp_avg_sq"].fill_(1e5)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path = self._checkpoint(root / "a", large)
            payload = torch.load(path, weights_only=False)
            self.assertTrue(all(bool(torch.isfinite(st["exp_avg_sq"]).all())
                                for st in payload["optimizer_state_dict"]["state"].values()))
            with self.assertRaisesRegex(NonFiniteOptimizerStateError, r"exp_avg_sq"):
                self._resume(root / "b", path, model_dtype=torch.float16).maybe_resume()
            self._resume(root / "c", path).maybe_resume()  # positive control: float32 keeps 1e5

    def test_non_finite_weights_and_ema_weights_are_refused(self) -> None:
        def weight(payload) -> None:
            payload["model_state_dict"]["lin.bias"][1] = float("nan")

        def ema(payload) -> None:
            payload["ema_state_dict"]["module.lin.weight"][0, 0] = -float("inf")

        for edit, name in ((weight, r"\['lin\.bias'\]"), (ema, r"\['ema:lin\.weight'\]")):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                path = self._checkpoint(root / "a", edit)
                with self.assertRaisesRegex(NonFiniteParameterError, rf"non-finite weight\(s\) {name}"):
                    self._resume(root / "b", path).maybe_resume()

    def test_non_finite_norm_running_stats_are_refused_but_a_minus_inf_mask_is_not(self) -> None:
        # measured red on fd02452: a NaN running_mean resumed, the run finished
        # (train mode uses the batch statistics), validation logged val_loss=nan
        def stat(key, ema=False):
            def edit(payload) -> None:
                state = payload["ema_state_dict"] if ema else payload["model_state_dict"]
                state[("module." if ema else "") + f"norm.{key}"][1] = float("nan")
            return edit

        cases = ((stat("running_mean"), r"\['norm\.running_mean'\]"),
                 (stat("running_var"), r"\['norm\.running_var'\]"),
                 (stat("running_mean", ema=True), r"\['ema:norm\.running_mean'\]"))
        for edit, name in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmpdir:
                root = Path(tmpdir)
                path = self._checkpoint(root / "a", edit, model_cls=_NormModel)
                with self.assertRaisesRegex(NonFiniteParameterError, rf"non-finite weight\(s\) {name}"):
                    self._resume(root / "b", path, model_cls=_NormModel).maybe_resume()
        with tempfile.TemporaryDirectory() as tmpdir:
            # positive control: the -inf mask buffer resumes and trains
            root = Path(tmpdir)
            path = self._checkpoint(root / "a", lambda payload: None, model_cls=_NormModel)
            runner = self._resume(root / "b", path, model_cls=_NormModel)
            self.assertIsNotNone(runner.maybe_resume())
            self.assertTrue(bool(torch.isinf(runner.raw_model.mask).all()))
            result = runner.run()
            self.assertTrue(bool(torch.isfinite(runner.raw_model.norm.running_mean).all()))
            # the EMA keeps the mask -inf (ema_hex_v3), so the EMA validation is finite
            self.assertTrue(bool(torch.isinf(runner.ema_model.module.mask).all()))
            self.assertTrue(result["history"]["val"] and all(
                math.isfinite(v["val_loss"]) and v["used_ema"] for v in result["history"]["val"]))

    def test_norm_running_stats_selection(self) -> None:
        # untracked statistics, layers without running stats and lazy layers are left out
        model = nn.Sequential(nn.BatchNorm1d(3), nn.BatchNorm1d(3, track_running_stats=False),
                              nn.InstanceNorm1d(3, track_running_stats=True), nn.LayerNorm(3),
                              nn.LazyBatchNorm1d())
        model.register_buffer("mask", torch.full((3,), -float("inf")))
        self.assertEqual([n for n, _ in _norm_running_stats(model, "p:")],
                         ["p:0.running_mean", "p:0.running_var", "p:2.running_mean", "p:2.running_var"])
        self.assertEqual([n for n, _ in _norm_running_stats(nn.BatchNorm2d(2), "")], ["running_mean", "running_var"])

    def test_clean_checkpoint_with_an_empty_parameter_resumes(self) -> None:
        # positive control: a healthy checkpoint passes; an empty parameter (whose
        # inf norm is undefined) is left out instead of raising
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path = self._checkpoint(root / "a", lambda payload: None)
            runner = self._resume(root / "b", path)
            self.assertIsNotNone(runner.maybe_resume())
            self.assertEqual(runner.global_step, 2)
            runner.raw_model.register_parameter("empty", nn.Parameter(torch.zeros(0)))
            runner.ema_model.module.register_parameter("empty", nn.Parameter(torch.zeros(0)))
            runner.optimizer.state[runner.raw_model.lin.bias]["empty"] = torch.zeros(0)
            runner._check_resumed_state_finite(path)



# ------------------------------------------------------------------
# 2026-12-24: warmup, spike baseline, replay capsules, shape of the prediction
# ------------------------------------------------------------------


class TestWarmup(unittest.TestCase):
    """Red on 942e790: the last warm-up value stayed in the optimizer, warmup_steps=1 trained at 1 % for ever."""

    def _rates(self, out: Path, *, epochs: int = 5, scheduler=None, **cfg):
        """(learning rate of every step, the runner after run()); 4 steps per epoch, base 0.05."""
        runner = _seeded_runner(out, RunnerConfig(output_dir=str(out), num_epochs=epochs, log_every_n_steps=0, **cfg))
        if scheduler is not None:
            runner.scheduler = scheduler(runner.optimizer)
        taken = _record_learning_rates(runner)
        summary = runner.run()
        return taken, runner, [report["lr"] for report in summary["history"]["train"]]

    def _same(self, taken: list, expected: list) -> None:
        self.assertEqual(len(taken), len(expected))
        for step, (rate, want) in enumerate(zip(taken, expected)):
            self.assertAlmostEqual(rate, want, delta=1e-15, msg=f"step {step}")

    def test_the_full_rate_is_reached_and_kept(self) -> None:
        for warmup in (1, 2, 4, 7):
            with self.subTest(warmup_steps=warmup), tempfile.TemporaryDirectory() as tmpdir:
                taken, _, reported = self._rates(Path(tmpdir), epochs=3, warmup_steps=warmup, warmup_start_factor=0.2)
                expected = [0.05 * (0.2 + 0.8 * step / warmup) for step in range(warmup)] + [0.05] * (12 - warmup)
                self._same(taken, expected)
                self.assertEqual(reported, [0.05] * 3)

    def test_the_scheduler_computes_on_the_unscaled_rate(self) -> None:
        # chained (recursive) and closed-form schedules, with the warm-up ending
        # inside an epoch (3), at its end (4) and in a later epoch (6)
        schedulers = {
            "cosine": lambda o: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=5, eta_min=0.001),
            "exponential": lambda o: torch.optim.lr_scheduler.ExponentialLR(o, gamma=0.5),
            "lambda": lambda o: torch.optim.lr_scheduler.LambdaLR(o, lambda epoch: 1.0 / (1 + epoch)),
        }
        for name, scheduler in schedulers.items():
            with tempfile.TemporaryDirectory() as tmpdir:
                plain, _, reported = self._rates(Path(tmpdir), scheduler=scheduler)
            self.assertEqual(len(set(plain)), 5)
            for warmup in (3, 4, 6):
                with self.subTest(scheduler=name, warmup_steps=warmup), tempfile.TemporaryDirectory() as tmpdir:
                    taken, _, warm_reported = self._rates(Path(tmpdir), scheduler=scheduler, warmup_steps=warmup)
                    factors = [0.01 + 0.99 * step / warmup for step in range(warmup)] + [1.0] * (20 - warmup)
                    self._same(taken, [rate * factor for rate, factor in zip(plain, factors)])
                    self.assertEqual(warm_reported, reported)

    def test_every_parameter_group_keeps_its_own_rate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir), config=RunnerConfig(output_dir=tmpdir, warmup_steps=2))
            lin = runner.raw_model.lin
            groups = [{"params": [lin.weight], "lr": 0.4}, {"params": [lin.bias], "lr": 0.02}]
            runner.optimizer = torch.optim.SGD(groups)
            seen: list = []
            runner.optimizer.register_step_pre_hook(lambda o, a, k: seen.append([g["lr"] for g in o.param_groups]))
            runner.global_step = 1
            runner._train_one_step({"input": torch.randn(2, 4), "target": torch.randn(2, 2)})
            self.assertEqual(seen, [[0.4 * 0.505, 0.02 * 0.505]])
            self.assertEqual([g["lr"] for g in runner.optimizer.param_groups], [0.4, 0.02])

    def test_a_failing_step_leaves_the_unscaled_rate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir), config=RunnerConfig(output_dir=tmpdir, warmup_steps=5))
            with mock.patch.object(runner.optimizer, "step", side_effect=ValueError("injected")):
                with self.assertRaisesRegex(ValueError, "injected"):
                    runner._train_one_step({"input": torch.randn(2, 4), "target": torch.randn(2, 2)})
            self.assertEqual(runner.optimizer.param_groups[0]["lr"], 0.1)

    def test_the_grad_scaler_steps_at_the_warmup_rate(self) -> None:
        # The config recommends the warm-up for AMP; with a scaler, scaler.step takes the step.
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir), config=RunnerConfig(output_dir=tmpdir, warmup_steps=2))
            runner.grad_scaler = torch.amp.GradScaler("cpu", init_scale=8.0)
            taken = _record_learning_rates(runner)
            for step in range(3):
                runner.global_step = step
                runner._train_one_step({"input": torch.randn(2, 4), "target": torch.randn(2, 2)})
                self.assertEqual(runner.optimizer.param_groups[0]["lr"], 0.1)
            self._same(taken, [0.1 * 0.01, 0.1 * 0.505, 0.1])

    def test_resume_inside_the_warmup_continues_it(self) -> None:
        def scheduler(o):
            return torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            full, whole, _ = self._rates(root / "full", scheduler=scheduler, warmup_steps=6)
            first, _, _ = self._rates(root / "part", epochs=1, scheduler=scheduler, warmup_steps=6)
            rest, resumed, _ = self._rates(root / "rest", scheduler=scheduler, warmup_steps=6,
                                           resume_from=str(root / "part" / "checkpoints" / "resume_last.pt"),
                                           resume_trusted=True)
            self.assertEqual(first + rest, full)
            self.assertTrue(torch.equal(whole.raw_model.lin.weight, resumed.raw_model.lin.weight))

    def test_a_checkpoint_with_a_scaled_rate_is_refused(self) -> None:
        # What the old warm-up wrote: "_base_lr", and an "lr" that may be scaled or, after a
        # closed-form schedule, right again. The file does not say which.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._rates(root / "a", epochs=1)
            path = root / "a" / "checkpoints" / "resume_last.pt"
            payload = torch.load(path, weights_only=False)
            for base, refused in ((0.05, False), (0.5, True)):
                for group in payload["optimizer_state_dict"]["param_groups"]:
                    group["_base_lr"] = base
                torch.save(payload, path)
                runner = _seeded_runner(root / "b", RunnerConfig(output_dir=str(root / "b"), resume_from=str(path),
                                                                 resume_trusted=True))
                with self.subTest(base=base):
                    if refused:
                        with self.assertRaisesRegex(
                                ValueError, r"resume_last\.pt.*warm-up could leave.*lr=0\.05, before the warm-up 0\.5"
                                            r".*does not say if.*after epoch 0"):
                            runner.maybe_resume()
                    else:
                        runner.maybe_resume()
                        self.assertNotIn("_base_lr", runner.optimizer.param_groups[0])


class TestSpikeBaseline(unittest.TestCase):
    """Red on 942e790: spikes never entered the window, so after a lasting rise every step was one."""

    def test_the_baseline_follows_a_lasting_rise(self) -> None:
        det = TrainingAnomalyDetector(spike_multiplier=3.0, window_size=10)
        flags = [det.check_loss(loss)[0] for loss in [1.0] * 10 + [4.0] * 20]
        # the median of 5 x 1.0 and 5 x 4.0 is 2.5: 4.0 is no spike against it
        self.assertEqual(flags, [False] * 10 + [True] * 5 + [False] * 15)

    def test_single_spikes_stay_visible(self) -> None:
        # the median ignores fewer than half of the window
        det = TrainingAnomalyDetector(spike_multiplier=3.0, window_size=10)
        flags = [det.check_loss(9.0 if step % 3 == 2 else 1.0)[0] for step in range(60)]
        self.assertEqual(flags[5:], [step % 3 == 2 for step in range(5, 60)])

    def test_non_finite_losses_stay_out_of_the_window(self) -> None:
        det = TrainingAnomalyDetector(window_size=4)
        for loss in (1.0, float("nan"), float("inf"), -float("inf"), 50.0, 2.0):
            det.check_loss(loss)
        self.assertEqual(list(det.loss_history), [1.0, 50.0, 2.0])

    def test_continues_a_run_of_spikes(self) -> None:
        det = TrainingAnomalyDetector(spike_multiplier=3.0, window_size=10)
        seen = []
        for loss in [1.0] * 10 + [9.0, 9.0, float("nan"), 9.0, 1.0, 9.0]:
            kind = det.check_loss(loss)[1].partition(" ")[0]
            seen.append((kind, det.spike_continues))
        self.assertEqual(seen[9:], [("", False), ("Loss_Spike", False), ("Loss_Spike", True),
                                    ("NaN_or_Inf_Loss", True), ("Loss_Spike", True), ("", False),
                                    ("Loss_Spike", False)])

    def test_one_capsule_per_run_of_spikes_and_the_canonical_kind(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = _make_runner(Path(tmpdir), config=RunnerConfig(output_dir=tmpdir, spike_window_size=10),
                                  loss_fn=lambda pred, target: pred.sum() * 0.0 + levels[runner.global_step])
            levels = [1.0] * 10 + [4.0] * 20
            for _ in levels:
                _, healthy, _ = runner._train_one_step({"input": torch.randn(2, 4), "target": torch.randn(2, 2)})
                self.assertTrue(healthy)
                runner.global_step += 1
            names = sorted(path.name for path in runner.failure_dir.glob("failure_*.json"))
            self.assertEqual(names, [f"failure_step{step}_Loss_Spike.json" for step in range(10, 15)])
            records = [json.loads((runner.failure_dir / name).read_text(encoding="utf-8")) for name in names]
            self.assertEqual({record["kind"] for record in records}, {"Loss_Spike"})
            self.assertEqual(records[0]["observable"], "loss=4.0 Loss_Spike (val=4.000000, median=1.000000)")
            capsules = list(runner.failure_dir.glob("replay_capsule_*.pt"))
            self.assertEqual([str(path) for path in capsules], [records[0]["replay_capsule"]])
            self.assertEqual([record["replay_capsule"] for record in records[1:]], [None] * 4)


class TestReplayCapsuleBudget(unittest.TestCase):
    """Red on 942e790: a data set with NaN samples wrote the whole model on each of them, without a limit."""

    def _run(self, out: Path, steps: int, *, loss=lambda pred, step: pred.sum() * float("nan"), **cfg):
        runner = _make_runner(out, config=RunnerConfig(output_dir=str(out), **cfg),
                              loss_fn=lambda pred, target: loss(pred, runner.global_step))
        for _ in range(steps):
            runner._train_one_step({"input": torch.randn(2, 4), "target": torch.randn(2, 2)})
            runner.global_step += 1
        return runner, len(list(runner.failure_dir.glob("replay_capsule_*.pt")))

    def test_capsules_are_limited_and_records_are_not(self) -> None:
        def every_other(pred, step):
            return pred.sum() * (float("nan") if step % 2 else 1.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertLogs("runner_hex_v3", "WARNING") as logs:
                runner, capsules = self._run(Path(tmpdir), 60, loss=every_other)
            self.assertEqual(capsules, 20)
            records = [json.loads(path.read_text(encoding="utf-8")) for path in
                       runner.failure_dir.glob("failure_*_NaN_or_Inf_Loss.json")]
            self.assertEqual([r["step"] for r in sorted(records, key=lambda r: r["step"]) if r["replay_capsule"]],
                             list(range(1, 40, 2)))
            self.assertEqual(len(records), 30)
            self.assertEqual(sum("max_replay_capsules=20" in line for line in logs.output), 1)

    def test_the_limit_counts_the_files_of_an_earlier_run_and_0_turns_it_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(self._run(Path(tmpdir), 2, max_replay_capsules=3)[1], 2)
            self.assertEqual(self._run(Path(tmpdir), 5, max_replay_capsules=3)[1], 3)
            self.assertEqual(self._run(Path(tmpdir), 22, max_replay_capsules=0)[1], 25)

    def test_the_stop_and_an_oom_always_get_their_capsule(self) -> None:
        def oom(pred, step):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (injected)")

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ConsecutiveSkipsError):
                self._run(Path(tmpdir), 4, max_replay_capsules=1, max_consecutive_skips=4)
            record = json.loads((Path(tmpdir) / "failures" / "failure_step3_Consecutive_Skips_Exceeded.json")
                                .read_text(encoding="utf-8"))
            self.assertTrue(Path(record["replay_capsule"]).is_file())
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                self._run(Path(tmpdir), 1, max_replay_capsules=1, loss=oom)
            self.assertEqual(len(list((Path(tmpdir) / "failures").glob("replay_capsule_*.pt"))), 3)

    def test_the_context_survives_as_data(self) -> None:
        # Red on 942e790: str(context), i.e. printed tensors with "..." in them. The context of
        # an adapter run is the next test; this is what a caller's own batch may hold.
        context = {"pos": torch.arange(3000.0).reshape(1000, 3), "dt": 0.5, "names": ["a", ("b", 2)], "flag": None,
                   "nested": {"mask": torch.ones(4, dtype=torch.bool), 7: 1, (1, 2): 3}, "other": Path("x")}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = dump_replay_capsule_safe({"input": torch.ones(2), "context": context, 3: 4}, _TinyModel(),
                                            Path(tmpdir), step=1)
            saved = torch.load(path, weights_only=True)["batch_data"]
        self.assertTrue(torch.equal(saved["context"]["pos"], context["pos"]))
        self.assertTrue(torch.equal(saved["context"]["nested"]["mask"], context["nested"]["mask"]))
        self.assertEqual(list(saved["context"]["nested"]), ["mask", 7, "(1, 2)"])
        self.assertEqual({k: v for k, v in saved["context"].items() if k not in ("pos", "nested")},
                         {"dt": 0.5, "names": ["a", ("b", 2)], "flag": None, "other": "x"})
        self.assertEqual(saved[3], 4)

    def test_the_context_of_an_adapter_run_survives_as_data(self) -> None:
        # Review 2026-12-24: the first fix knew plain dicts only, and the adapter accepts no dict.
        coords = torch.randn(3000, 2)
        extra = collections.OrderedDict(sdf=torch.ones(3000), size=torch.Size([3, 2]), of=OperatorBatchContext())
        context = OperatorBatchContext(coords=coords, edge_index=torch.randint(0, 3000, (2, 9000)),
                                       dt=torch.tensor(0.1), extra=extra)

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(2, 2)

            def forward(self, x, *args, **kwargs):
                return self.lin(x) * math.nan

        model = Model()
        batch = {"input": torch.randn(1, 3000, 2), "target": torch.randn(1, 3000, 2), "context": context}
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = HexTrainingRunner(
                RunnerConfig(output_dir=tmpdir), model, torch.optim.SGD(model.parameters(), lr=0.1),
                [batch], [batch], device="cpu", adapter=OperatorAdapterV3(model, "graph_operator_v3"))
            self.assertFalse(runner._train_one_step(batch)[1])
            path, = (Path(tmpdir) / "failures").glob("replay_capsule_*.pt")
            saved = torch.load(path, weights_only=True)["batch_data"]["context"]
        self.assertEqual(list(saved), ["coords", "edge_index", "dt", "extra"])
        self.assertTrue(torch.equal(saved["coords"], coords))
        self.assertTrue(torch.equal(saved["edge_index"], context.edge_index))
        self.assertEqual(saved["dt"], context.dt)
        self.assertTrue(torch.equal(saved["extra"]["sdf"], extra["sdf"]))
        self.assertEqual(saved["extra"]["size"], (3, 2))
        self.assertEqual(saved["extra"]["of"], {"coords": None, "edge_index": None, "dt": None, "extra": {}})

    def test_a_view_is_saved_without_the_rest_of_its_storage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(dump_replay_capsule_safe({"input": torch.randn(2000, 1000)[:2]}, _TinyModel(),
                                                 Path(tmpdir), step=1))
            self.assertLess(path.stat().st_size, 100_000)  # the whole tensor has 8 MB


class TestPredictionShape(unittest.TestCase):
    """Red on 942e790: (B, 1) against (B,) broadcast to (B, B); the loss and the nRMSE were wrong without an error."""

    class _Data(Dataset):
        def __len__(self) -> int:
            return 8

        def __getitem__(self, idx: int):
            x = torch.randn(4, generator=torch.Generator().manual_seed(idx))
            return {"input": x, "target": x.sum()}

    def _runner(self, out: Path) -> HexTrainingRunner:
        model = _TinyModel(4, 1)
        loader = DataLoader(self._Data(), batch_size=4)
        return HexTrainingRunner(RunnerConfig(output_dir=str(out), num_epochs=1), model,
                                 torch.optim.SGD(model.parameters(), lr=0.1), loader, loader, device="cpu")

    def test_training_and_validation_refuse_a_broadcast(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = self._runner(Path(tmpdir))
            before = runner.raw_model.lin.weight.detach().clone()
            message = r"prediction has shape \(4, 1\), the target \(4,\)"
            with self.assertRaisesRegex(ValueError, "training step 0: the " + message):
                runner.run()
            self.assertTrue(torch.equal(runner.raw_model.lin.weight, before))
            with self.assertRaisesRegex(ValueError, "validation: the " + message):
                runner._validate(0)


if __name__ == "__main__":
    unittest.main()
