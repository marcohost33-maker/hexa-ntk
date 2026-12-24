"""
test_checkpoint_integration_hex_v3.py
=====================================
Tests for the merged checkpoint integration manager.

Covers:
- BestCheckpointPolicy logic (min_delta, mode)
- AtomicCheckpointWriter (atomic write, crash cleanup)
- CheckpointIntegrationManager:
  - best model save/load roundtrip
  - best model min_delta policy
  - last model save
  - resume save/load roundtrip
  - warmstart does not restore optimizer
  - EMA state roundtrip
  - checkpoint_semantics field
  - is_main_process guard
  - best model loads with weights_only=True
"""
from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import pickle
import shutil
import stat
import tempfile
import threading
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

from checkpoint_integration_hex_v3 import (
    AtomicCheckpointWriter,
    BestCheckpointPolicy,
    CheckpointDurabilityError,
    CheckpointIntegrationManager,
    DEFAULT_MAX_PINNED_CHECKPOINT_BYTES,
    GENERATION_MANIFEST_NAME,
    _parse_generation_manifest,
    _PinnedReadError,
    _read_regular_file_once,
)
from resume_utils_hex_v3 import (
    EMADecayError,
    build_resume_payload,
    load_resume_checkpoint,
    save_resume_checkpoint,
)


# ------------------------------------------------------------------
# Dummy model for testing
# ------------------------------------------------------------------


class DummyModel(nn.Module):
    """Minimal model for checkpoint tests."""

    def __init__(self, in_features: int = 4, out_features: int = 2) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def build_test_model() -> DummyModel:
    return DummyModel(in_features=4, out_features=2)


def build_test_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=1e-3)


def build_test_scheduler(
    optimizer: torch.optim.Optimizer,
) -> torch.optim.lr_scheduler.StepLR:
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)


def run_one_step(model: nn.Module, optimizer: torch.optim.Optimizer) -> float:
    """Run one optimization step and return loss."""
    model.train()
    x = torch.randn(2, 4)
    target = torch.randn(2, 2)
    optimizer.zero_grad()
    pred = model(x)
    loss = torch.mean((pred - target) ** 2)
    loss.backward()
    optimizer.step()
    return float(loss.item())


# ------------------------------------------------------------------
# Tests: BestCheckpointPolicy
# ------------------------------------------------------------------


class TestBestCheckpointPolicy(unittest.TestCase):
    def test_min_mode_first_value_always_improves(self) -> None:
        policy = BestCheckpointPolicy(mode="min", min_delta=0.0)
        self.assertTrue(policy.is_improved(1.0, None))

    def test_min_mode_lower_is_better(self) -> None:
        policy = BestCheckpointPolicy(mode="min", min_delta=0.0)
        self.assertTrue(policy.is_improved(0.5, 1.0))
        self.assertFalse(policy.is_improved(1.0, 0.5))

    def test_min_mode_min_delta_prevents_noise(self) -> None:
        policy = BestCheckpointPolicy(mode="min", min_delta=0.01)
        # 0.999 is NOT enough improvement over 1.0 with min_delta=0.01
        self.assertFalse(policy.is_improved(0.999, 1.0))
        # 0.989 IS enough
        self.assertTrue(policy.is_improved(0.989, 1.0))

    def test_max_mode_higher_is_better(self) -> None:
        policy = BestCheckpointPolicy(mode="max", min_delta=0.0)
        self.assertTrue(policy.is_improved(1.0, 0.5))
        self.assertFalse(policy.is_improved(0.5, 1.0))

    def test_max_mode_min_delta(self) -> None:
        policy = BestCheckpointPolicy(mode="max", min_delta=0.01)
        self.assertFalse(policy.is_improved(1.005, 1.0))
        self.assertTrue(policy.is_improved(1.011, 1.0))

    def test_invalid_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            BestCheckpointPolicy(mode="invalid")

    def test_negative_min_delta_raises(self) -> None:
        with self.assertRaises(ValueError):
            BestCheckpointPolicy(mode="min", min_delta=-0.1)


# ------------------------------------------------------------------
# Tests: AtomicCheckpointWriter
# ------------------------------------------------------------------


class TestAtomicCheckpointWriter(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_save_torch_payload_atomic_creates_file(self) -> None:
        path = Path(self.tmpdir.name) / "test.pt"
        payload = {"key": torch.tensor([1.0, 2.0, 3.0])}

        result = AtomicCheckpointWriter.save_torch_payload_atomic(path, payload)

        self.assertTrue(Path(result).exists())
        loaded = torch.load(result, weights_only=True)
        self.assertTrue(torch.equal(loaded["key"], payload["key"]))

    def test_atomic_write_no_temp_files_on_success(self) -> None:
        path = Path(self.tmpdir.name) / "clean.pt"
        payload = {"x": torch.zeros(3)}

        AtomicCheckpointWriter.save_torch_payload_atomic(path, payload)

        files = list(Path(self.tmpdir.name).glob("*"))
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].name, "clean.pt")

    def test_atomic_write_creates_parent_dirs(self) -> None:
        path = Path(self.tmpdir.name) / "sub" / "dir" / "test.pt"
        payload = {"x": torch.ones(2)}

        AtomicCheckpointWriter.save_torch_payload_atomic(path, payload)

        self.assertTrue(path.exists())

    def test_save_model_state_dict_atomic(self) -> None:
        model = build_test_model()
        path = Path(self.tmpdir.name) / "model.pt"

        AtomicCheckpointWriter.save_model_state_dict_atomic(
            path, model=model, checkpoint_type="best_model"
        )

        loaded = torch.load(path, weights_only=True)
        self.assertEqual(loaded["checkpoint_type"], "best_model")
        self.assertIn("model_state_dict", loaded)
        self.assertEqual(loaded["schema_version"], "1.0")

    def test_save_model_state_dict_with_ema(self) -> None:
        model = build_test_model()
        ema_state = {k: v.clone() for k, v in model.state_dict().items()}
        path = Path(self.tmpdir.name) / "ema.pt"

        AtomicCheckpointWriter.save_model_state_dict_atomic(
            path, model=model, ema_model_state=ema_state
        )

        loaded = torch.load(path, weights_only=True)
        self.assertIn("ema_model_state_dict", loaded)

    def test_durable_write_does_not_raise_on_this_platform(self) -> None:
        """Regression: the fsync durability path must work cross-platform.

        Before the fix, save_torch_payload_atomic() reopened the temp file
        read-only ("rb") to fsync and unconditionally fsync'd the parent
        directory. On Windows the first raised OSError(EBADF, "Bad file
        descriptor") and the second OSError(EACCES); both aborted the save.
        This asserts the full durable path completes and yields a loadable
        file on whatever platform the suite runs on.
        """
        path = Path(self.tmpdir.name) / "durable.pt"
        payload = {"w": torch.arange(64, dtype=torch.float32)}

        # Must NOT raise (the bug surfaced here as OSError).
        result = AtomicCheckpointWriter.save_torch_payload_atomic(path, payload)

        self.assertTrue(Path(result).exists())
        loaded = torch.load(result, weights_only=True)
        self.assertTrue(torch.equal(loaded["w"], payload["w"]))

    def test_durable_write_preserves_large_payload_integrity(self) -> None:
        """Content integrity after the flush+fsync+os.replace durability path.

        Larger tensors are more likely to exercise OS write buffering, so this
        guards against the durability path truncating or corrupting data while
        still being byte-faithful after the atomic rename.
        """
        path = Path(self.tmpdir.name) / "large.pt"
        payload = {
            "big": torch.randn(256, 256),
            "meta": torch.tensor([1, 2, 3, 4, 5]),
        }

        AtomicCheckpointWriter.save_torch_payload_atomic(path, payload)

        loaded = torch.load(path, weights_only=True)
        self.assertTrue(torch.equal(loaded["big"], payload["big"]))
        self.assertTrue(torch.equal(loaded["meta"], payload["meta"]))


# ------------------------------------------------------------------
# Tests: CheckpointIntegrationManager
# ------------------------------------------------------------------


class TestCheckpointIntegrationManager(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name) / "checkpoints"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _make_manager(self, **kwargs: Any) -> CheckpointIntegrationManager:
        return CheckpointIntegrationManager(self.root, **kwargs)

    # --- Best model ---

    def test_save_best_model_first_always_saves(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()

        report = mgr.save_best_model_checkpoint(
            model=model, metric_value=1.0, metric_name="val_loss", epoch=0
        )

        self.assertTrue(report["saved"])
        self.assertEqual(report["reason"], "improved")
        self.assertEqual(report["checkpoint_semantics"], "best_model")
        self.assertTrue(Path(mgr.best_model_path).exists())

    def test_save_best_model_min_delta_blocks_noise(self) -> None:
        mgr = self._make_manager(
            best_policy=BestCheckpointPolicy(mode="min", min_delta=0.01)
        )
        model = build_test_model()

        # First save always succeeds
        mgr.save_best_model_checkpoint(
            model=model, metric_value=1.0, metric_name="val_loss", epoch=0
        )

        # Noise-level improvement blocked
        report = mgr.save_best_model_checkpoint(
            model=model, metric_value=0.999, metric_name="val_loss", epoch=1
        )
        self.assertFalse(report["saved"])
        self.assertEqual(report["reason"], "not_improved")

        # Real improvement saves
        report = mgr.save_best_model_checkpoint(
            model=model, metric_value=0.98, metric_name="val_loss", epoch=2
        )
        self.assertTrue(report["saved"])

    def test_load_best_model_roundtrip(self) -> None:
        mgr = self._make_manager()
        src_model = build_test_model()
        optimizer = build_test_optimizer(src_model)
        run_one_step(src_model, optimizer)

        mgr.save_best_model_checkpoint(
            model=src_model, metric_value=0.5, metric_name="val_loss", epoch=3
        )

        dst_model = build_test_model()
        report = mgr.load_best_model_checkpoint(model=dst_model, strict=True)

        self.assertEqual(report["checkpoint_semantics"], "best_model")
        self.assertEqual(report["load_path_type"], "safe")
        self.assertEqual(len(report["model_load_result"]["missing_keys"]), 0)
        self.assertEqual(len(report["model_load_result"]["unexpected_keys"]), 0)

        # Verify weights match
        for key in src_model.state_dict():
            self.assertTrue(
                torch.equal(src_model.state_dict()[key], dst_model.state_dict()[key]),
                msg=f"Mismatch in {key}",
            )

    def test_load_best_model_with_ema(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        ema_state = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}

        mgr.save_best_model_checkpoint(
            model=model,
            metric_value=0.5,
            metric_name="val_loss",
            epoch=1,
            ema_model_state=ema_state,
        )

        dst_model = build_test_model()
        report = mgr.load_best_model_checkpoint(
            model=dst_model, use_ema_if_available=True
        )

        self.assertTrue(report["used_ema"])
        # EMA state was all zeros
        for key in dst_model.state_dict():
            self.assertTrue(
                torch.all(dst_model.state_dict()[key] == 0),
                msg=f"EMA not loaded for {key}",
            )

    def test_best_model_loads_with_weights_only_true(self) -> None:
        """Best-model must always load via safe path."""
        mgr = self._make_manager()
        model = build_test_model()

        mgr.save_best_model_checkpoint(
            model=model, metric_value=0.5, metric_name="val_loss", epoch=0
        )

        # Verify the file can be loaded with weights_only=True
        payload = torch.load(mgr.best_model_path, weights_only=True)
        self.assertIsInstance(payload, dict)
        self.assertIn("model_state_dict", payload)

    # --- Last model ---

    def test_save_last_model(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()

        report = mgr.save_last_model_checkpoint(model=model, epoch=5, global_step=100)

        self.assertTrue(report["saved"])
        self.assertEqual(report["checkpoint_semantics"], "last_model_only")
        self.assertTrue(Path(mgr.last_model_path).exists())

        # Verify checkpoint_type
        loaded = torch.load(mgr.last_model_path, weights_only=True)
        self.assertEqual(loaded["checkpoint_type"], "last_model_only")

    # --- Resume ---

    def test_save_and_load_resume_roundtrip(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        optimizer = build_test_optimizer(model)
        scheduler = build_test_scheduler(optimizer)
        run_one_step(model, optimizer)
        scheduler.step()

        save_report = mgr.save_resume(
            model=model,
            optimizer=optimizer,
            epoch=3,
            global_step=30,
            scheduler=scheduler,
            include_python_rng=False,
            include_numpy_rng=False,
            include_torch_rng=True,
        )

        self.assertTrue(save_report["saved"])
        self.assertEqual(save_report["checkpoint_semantics"], "resume_full")
        self.assertFalse(save_report["requires_trusted_load"])

        # Load into new model/optimizer/scheduler
        dst_model = build_test_model()
        dst_optimizer = build_test_optimizer(dst_model)
        dst_scheduler = build_test_scheduler(dst_optimizer)

        load_report = mgr.load_resume(
            model=dst_model,
            optimizer=dst_optimizer,
            scheduler=dst_scheduler,
            restore_rng=False,
            trusted=False,
        )

        self.assertEqual(load_report["epoch"], 3)
        self.assertEqual(load_report["global_step"], 30)
        self.assertTrue(load_report["optimizer_restored"])
        self.assertTrue(load_report["scheduler_restored"])

        # Verify model weights match
        for key in model.state_dict():
            self.assertTrue(
                torch.equal(model.state_dict()[key], dst_model.state_dict()[key]),
                msg=f"Mismatch in {key}",
            )

    def test_load_resume_explicit_path_overrides_manager_default(self) -> None:
        """The existence check and actual load must refer to the same file."""
        mgr = self._make_manager()
        model = build_test_model()
        optimizer = build_test_optimizer(model)
        run_one_step(model, optimizer)

        # Manager-owned checkpoint intentionally carries a different epoch.
        mgr.save_resume(
            model=model,
            optimizer=optimizer,
            epoch=1,
            include_python_rng=False,
            include_numpy_rng=False,
        )

        foreign = Path(self.tmpdir.name) / "foreign" / "resume.pt"
        save_resume_checkpoint(
            foreign,
            model=model,
            optimizer=optimizer,
            epoch=9,
            include_python_rng=False,
            include_numpy_rng=False,
        )

        dst_model = build_test_model()
        dst_optimizer = build_test_optimizer(dst_model)
        report = mgr.load_resume(
            model=dst_model,
            optimizer=dst_optimizer,
            path=foreign,
            restore_rng=False,
        )
        self.assertEqual(report["epoch"], 9)
        self.assertEqual(report["checkpoint_path"], str(foreign))

    def test_resume_with_rng_requires_trusted(self) -> None:
        """Resume with Python/NumPy RNG needs trusted=True."""
        mgr = self._make_manager()
        model = build_test_model()
        optimizer = build_test_optimizer(model)

        save_report = mgr.save_resume(
            model=model,
            optimizer=optimizer,
            epoch=1,
            include_python_rng=True,
            include_numpy_rng=True,
        )
        self.assertTrue(save_report["requires_trusted_load"])

        # Safe path should fail
        dst_model = build_test_model()
        dst_optimizer = build_test_optimizer(dst_model)
        with self.assertRaises(Exception):
            mgr.load_resume(
                model=dst_model, optimizer=dst_optimizer, trusted=False
            )

        # Trusted path should succeed
        dst_model2 = build_test_model()
        dst_optimizer2 = build_test_optimizer(dst_model2)
        report = mgr.load_resume(
            model=dst_model2, optimizer=dst_optimizer2, trusted=True
        )
        self.assertTrue(report["trusted"])
        self.assertEqual(report["epoch"], 1)

    # --- Warmstart ---

    def test_warmstart_does_not_restore_optimizer(self) -> None:
        """Warmstart must NEVER touch optimizer state."""
        mgr = self._make_manager()
        model = build_test_model()
        optimizer = build_test_optimizer(model)

        # Train one step to change optimizer state
        run_one_step(model, optimizer)

        # Save best model (only weights)
        mgr.save_best_model_checkpoint(
            model=model, metric_value=0.5, metric_name="val_loss", epoch=1
        )

        # Create fresh model + optimizer
        dst_model = build_test_model()
        dst_optimizer = build_test_optimizer(dst_model)

        # Capture optimizer state BEFORE warmstart
        opt_state_before = {
            k: v for k, v in dst_optimizer.state_dict().items()
        }

        report = mgr.load_warmstart(
            model=dst_model, checkpoint_path=mgr.best_model_path
        )

        self.assertEqual(report["action"], "warmstart")
        self.assertEqual(report["checkpoint_semantics"], "warmstart")

        # Optimizer state should be unchanged
        opt_state_after = dst_optimizer.state_dict()
        self.assertEqual(
            opt_state_before["param_groups"],
            opt_state_after["param_groups"],
        )

    # --- DDP guard ---

    def test_is_main_process_false_skips_saves(self) -> None:
        mgr = self._make_manager(is_main_process=False)
        model = build_test_model()
        optimizer = build_test_optimizer(model)

        best_report = mgr.save_best_model_checkpoint(
            model=model, metric_value=0.5, metric_name="val_loss", epoch=0
        )
        self.assertFalse(best_report["saved"])

        last_report = mgr.save_last_model_checkpoint(model=model, epoch=0)
        self.assertFalse(last_report["saved"])

        resume_report = mgr.save_resume(
            model=model, optimizer=optimizer, epoch=0
        )
        self.assertFalse(resume_report["saved"])

        # No files created
        self.assertFalse(Path(mgr.best_model_path).exists())
        self.assertFalse(Path(mgr.last_model_path).exists())
        self.assertFalse(Path(mgr.resume_path).exists())

    # --- Export state ---

    def test_export_state(self) -> None:
        mgr = self._make_manager()
        state = mgr.export_state()

        self.assertIn("root_dir", state)
        self.assertIn("best_policy", state)
        self.assertIn("paths", state)
        self.assertIn("best_model_path", state["paths"])
        self.assertIn("last_model_path", state["paths"])
        self.assertIn("resume_path", state["paths"])

    # --- Missing checkpoint errors ---

    def test_load_best_model_missing_raises(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()

        with self.assertRaises(FileNotFoundError):
            mgr.load_best_model_checkpoint(model=model)

    def test_load_resume_missing_raises(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        optimizer = build_test_optimizer(model)

        with self.assertRaises(FileNotFoundError):
            mgr.load_resume(model=model, optimizer=optimizer)

    # --- checkpoint_semantics consistency ---

    def test_all_save_reports_contain_checkpoint_semantics(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        optimizer = build_test_optimizer(model)

        best_report = mgr.save_best_model_checkpoint(
            model=model, metric_value=0.5, metric_name="val_loss", epoch=0
        )
        last_report = mgr.save_last_model_checkpoint(model=model, epoch=0)
        resume_report = mgr.save_resume(
            model=model, optimizer=optimizer, epoch=0,
            include_python_rng=False, include_numpy_rng=False,
        )

        self.assertEqual(best_report["checkpoint_semantics"], "best_model")
        self.assertEqual(last_report["checkpoint_semantics"], "last_model_only")
        self.assertEqual(resume_report["checkpoint_semantics"], "resume_full")


# ------------------------------------------------------------------
# Tests: best-metric input contract + state ordering (issue #37)
# ------------------------------------------------------------------


class TestBestMetricContract(unittest.TestCase):
    """save_best_model_checkpoint validates before it changes any state.

    Formerly a NaN metric was saved as the best model (saved=True) and then
    blocked every later improvement (NaN comparisons are always False), and
    best_metric_value was assigned before float()/int() conversion and before
    the write, so a rejected or failed save still moved the best value.
    """

    METRIC_MESSAGE = r"^metric_value must be a finite real number, got "

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name) / "checkpoints"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _make_manager(self, **kwargs: Any) -> CheckpointIntegrationManager:
        return CheckpointIntegrationManager(self.root, **kwargs)

    def _saved_metric(self, mgr: CheckpointIntegrationManager) -> float:
        payload = torch.load(mgr.best_model_path, weights_only=True)
        return payload["extra"]["metric_value"]

    def test_non_finite_metric_is_rejected_before_any_state_change(self) -> None:
        for mode in ("min", "max"):
            for case, metric in enumerate(
                (
                    float("nan"),
                    float("inf"),
                    float("-inf"),
                    torch.tensor(float("nan")),
                )
            ):
                with self.subTest(mode=mode, metric=repr(metric)):
                    mgr = CheckpointIntegrationManager(
                        self.root / f"{mode}_{case}",
                        best_policy=BestCheckpointPolicy(mode=mode),
                    )
                    # Capture any exception and check its exact type, so the
                    # pre-fix saved=True return is an assertion failure.
                    with self.assertRaises(Exception) as ctx:
                        mgr.save_best_model_checkpoint(
                            model=build_test_model(),
                            metric_value=metric,
                            metric_name="val_loss",
                            epoch=0,
                        )
                    exc = ctx.exception
                    self.assertIs(
                        type(exc),
                        ValueError,
                        f"expected ValueError, got {type(exc).__name__}: {exc}",
                    )
                    self.assertRegex(str(exc), self.METRIC_MESSAGE)
                    self.assertIsNone(mgr.best_metric_value)
                    self.assertFalse(Path(mgr.best_model_path).exists())

    def test_nan_first_metric_does_not_block_later_best(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        with self.assertRaises(ValueError):
            mgr.save_best_model_checkpoint(
                model=model, metric_value=float("nan"), metric_name="val_loss", epoch=0
            )
        report = mgr.save_best_model_checkpoint(
            model=model, metric_value=1.0, metric_name="val_loss", epoch=1
        )
        self.assertTrue(report["saved"])
        self.assertEqual(mgr.best_metric_value, 1.0)
        self.assertEqual(self._saved_metric(mgr), 1.0)

    def test_metric_beyond_binary64_leaves_best_unchanged(self) -> None:
        # mode="max": 10**400 compares as an improvement over 0.5, so the
        # pre-fix code assigned it as best before float() overflowed.
        for metric in (10**400, Fraction(10**400)):
            with self.subTest(metric_bits=int(metric).bit_length(), kind=type(metric).__name__):
                mgr = self._make_manager(best_policy=BestCheckpointPolicy(mode="max"))
                model = build_test_model()
                mgr.save_best_model_checkpoint(
                    model=model, metric_value=0.5, metric_name="score", epoch=0
                )
                with self.assertRaises(Exception) as ctx:
                    mgr.save_best_model_checkpoint(
                        model=model, metric_value=metric, metric_name="score", epoch=1
                    )
                exc = ctx.exception
                self.assertIs(
                    type(exc),
                    ValueError,
                    f"expected ValueError, got {type(exc).__name__}: {exc}",
                )
                self.assertRegex(str(exc), self.METRIC_MESSAGE)
                self.assertIsInstance(exc.__cause__, OverflowError)
                self.assertEqual(mgr.best_metric_value, 0.5)
                self.assertEqual(self._saved_metric(mgr), 0.5)

    def test_non_main_process_rejects_non_finite_metric(self) -> None:
        # Every DDP rank must apply the same contract, otherwise rank 0 and
        # the other ranks disagree on the best value.
        mgr = self._make_manager(is_main_process=False)
        with self.assertRaises(ValueError):
            mgr.save_best_model_checkpoint(
                model=build_test_model(),
                metric_value=float("nan"),
                metric_name="val_loss",
                epoch=0,
            )
        self.assertIsNone(mgr.best_metric_value)
        # A valid improvement is still tracked (not saved) on this rank.
        report = mgr.save_best_model_checkpoint(
            model=build_test_model(),
            metric_value=0.5,
            metric_name="val_loss",
            epoch=1,
        )
        self.assertEqual(report["reason"], "not_main_process")
        self.assertEqual(mgr.best_metric_value, 0.5)
        self.assertFalse(Path(mgr.best_model_path).exists())

    def test_invalid_epoch_leaves_best_unchanged(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        mgr.save_best_model_checkpoint(
            model=model, metric_value=1.0, metric_name="val_loss", epoch=0
        )
        with self.assertRaises(TypeError):
            mgr.save_best_model_checkpoint(
                model=model, metric_value=0.5, metric_name="val_loss", epoch=None
            )
        self.assertEqual(mgr.best_metric_value, 1.0)
        self.assertEqual(self._saved_metric(mgr), 1.0)

    def test_failed_write_leaves_best_unchanged(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        mgr.save_best_model_checkpoint(
            model=model, metric_value=1.0, metric_name="val_loss", epoch=0
        )
        with mock.patch.object(
            AtomicCheckpointWriter,
            "save_model_state_dict_atomic",
            side_effect=OSError("disk full"),
        ):
            with self.assertRaises(OSError):
                mgr.save_best_model_checkpoint(
                    model=model, metric_value=0.5, metric_name="val_loss", epoch=1
                )
        self.assertEqual(mgr.best_metric_value, 1.0)
        self.assertEqual(self._saved_metric(mgr), 1.0)
        # The same improvement is accepted once the write succeeds.
        report = mgr.save_best_model_checkpoint(
            model=model, metric_value=0.5, metric_name="val_loss", epoch=2
        )
        self.assertTrue(report["saved"])
        self.assertEqual(mgr.best_metric_value, 0.5)

    def test_valid_metric_types_are_normalized_to_float(self) -> None:
        for metric, expected in (
            (0.25, 0.25),
            (3, 3.0),
            (Fraction(1, 4), 0.25),
            (torch.tensor(0.25), 0.25),
        ):
            with self.subTest(metric=repr(metric)):
                root = self.root / type(metric).__name__
                mgr = CheckpointIntegrationManager(root)
                report = mgr.save_best_model_checkpoint(
                    model=build_test_model(),
                    metric_value=metric,
                    metric_name="val_loss",
                    epoch=0,
                )
                self.assertTrue(report["saved"])
                self.assertIs(type(mgr.best_metric_value), float)
                self.assertEqual(mgr.best_metric_value, expected)
                self.assertEqual(report["best_metric_value"], expected)


# ------------------------------------------------------------------
# Tests: FailureSignature (basic integration)
# ------------------------------------------------------------------


class TestFailureSignatureIntegration(unittest.TestCase):
    """Test that FailureSignature can be imported and used."""

    def test_failure_signature_roundtrip(self) -> None:
        from failure_signature_hex_v3 import FailureSignature

        with tempfile.TemporaryDirectory() as tmpdir:
            sig = FailureSignature(
                kind="NaN_or_Inf_Loss",
                step=42,
                locus="test",
                observable="loss=nan",
            )

            path = sig.register(tmpdir)
            self.assertTrue(os.path.exists(path))

            loaded = FailureSignature.from_json(path)
            self.assertEqual(loaded.kind, "NaN_or_Inf_Loss")
            self.assertEqual(loaded.step, 42)



# ------------------------------------------------------------------
# Issue #40 follow-ups: policy, counters, non-main rank, durability
# ------------------------------------------------------------------


class _TmpRootCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name) / "checkpoints"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _make_manager(self, root: Path | None = None, **kwargs: Any) -> CheckpointIntegrationManager:
        return CheckpointIntegrationManager(root or self.root, **kwargs)

    @staticmethod
    def _disk_metric(mgr: CheckpointIntegrationManager) -> float:
        return torch.load(mgr.best_model_path, weights_only=True)["extra"]["metric_value"]


class TestMinDeltaContract(unittest.TestCase):
    def test_non_finite_min_delta_rejected(self) -> None:
        # NaN passed "< 0" and then blocked every improvement.
        for value in (float("nan"), float("inf"), -float("inf"), -1e-9):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    BestCheckpointPolicy(min_delta=value)

    def test_non_numeric_min_delta_rejected(self) -> None:
        for value in ("0.1", None, True):
            with self.subTest(value=repr(value)):
                with self.assertRaises(ValueError):
                    BestCheckpointPolicy(min_delta=value)

    def test_valid_min_delta_values_accepted(self) -> None:
        for value in (0, 0.0, 1e-4, np.float32(0.5), Fraction(1, 10)):
            with self.subTest(value=repr(value)):
                self.assertTrue(BestCheckpointPolicy(min_delta=value).is_improved(0.0, 1.0))


class TestReadableModelCheckpoints(_TmpRootCase):
    """A best.pt or last.pt that weights_only=True refuses is not written (2026-12-24)."""

    def _files(self) -> dict:
        return {path.name: path.read_bytes() for path in self.root.iterdir()}

    def test_a_min_delta_from_numpy_leaves_best_and_resume_readable(self) -> None:
        # Defect: np.logspace gives float64 scalars, best.pt recorded one and could never be loaded again.
        for delta in (np.logspace(-4, -2, 3)[0], np.float32(1e-4), Fraction(1, 10)):
            policy = BestCheckpointPolicy(min_delta=delta)
            self.assertIs(type(policy.min_delta), float)
            self.assertEqual(policy.min_delta, float(delta))
            mgr, model = CheckpointIntegrationManager(self.root, best_policy=policy), build_test_model()
            with self.subTest(delta=repr(delta)):
                mgr.save_best_model_checkpoint(model=model, metric_value=0.5, metric_name="v", epoch=0)
                mgr.load_best_model_checkpoint(model=model)
                mgr.save_resume(model=model, optimizer=build_test_optimizer(model), epoch=0,
                                include_python_rng=False, include_numpy_rng=False)
                torch.load(mgr.resume_path, weights_only=True)

    def test_what_the_safe_loader_refuses_is_not_written_and_the_good_file_stays(self) -> None:
        class HoldsAFunction(nn.Linear):
            def state_dict(self, *args: object, **kwargs: object) -> dict:  # as the raw neuraloperator GINO
                return {**super().state_dict(*args, **kwargs), "_metadata": {"act": nn.functional.gelu}}

        mgr, model = CheckpointIntegrationManager(self.root), build_test_model()
        mgr.save_best_model_checkpoint(model=model, metric_value=0.5, metric_name="v", epoch=0)
        mgr.save_last_model_checkpoint(model=model, epoch=0)
        before = self._files()
        for name, bad, extra in (("function", HoldsAFunction(4, 2), None), ("numpy", model, {"lr": np.float64(0.1)})):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "best.pt not written: weights_only=True .*(gelu|numpy)"):
                    mgr.save_best_model_checkpoint(model=bad, metric_value=0.1, metric_name="v", epoch=1, extra=extra)
                with self.assertRaisesRegex(ValueError, "last.pt not written: weights_only=True .*(gelu|numpy)"):
                    mgr.save_last_model_checkpoint(model=bad, epoch=1, extra=extra)
                self.assertEqual(self._files(), before)
                self.assertEqual(mgr.best_metric_value, 0.5)


class TestStepCounterContract(_TmpRootCase):
    """int(epoch)/int(global_step) raised raw OverflowError on inf and
    truncated 1.5 silently (issue #40); now a contract error, before any write."""

    BAD_VALUES = (float("inf"), float("nan"), 1.5, -1, 2.5)

    def _save_calls(self, mgr: CheckpointIntegrationManager, model: nn.Module, **kw: Any):
        optimizer = build_test_optimizer(model)
        return {
            "last": lambda: mgr.save_last_model_checkpoint(model=model, **kw),
            "resume": lambda: mgr.save_resume(
                model=model, optimizer=optimizer,
                include_python_rng=False, include_numpy_rng=False, **kw,
            ),
            "best": lambda: mgr.save_best_model_checkpoint(
                model=model, metric_value=0.5, metric_name="v", **kw
            ),
        }

    def test_invalid_epoch_and_step_raise_value_error_without_writing(self) -> None:
        model = build_test_model()
        for field in ("epoch", "global_step"):
            for bad in self.BAD_VALUES:
                kw = {"epoch": 0, "global_step": 0}
                kw[field] = bad
                mgr = self._make_manager()
                for name, call in self._save_calls(mgr, model, **kw).items():
                    with self.subTest(field=field, value=bad, save=name):
                        with self.assertRaises(Exception) as ctx:
                            call()
                        self.assertIs(type(ctx.exception), ValueError)
                        self.assertIn(f"{field} must be a non-negative integer", str(ctx.exception))
                self.assertEqual(sorted(p.name for p in self.root.iterdir()), [])
                self.assertIsNone(mgr.best_metric_value)

    def test_bool_and_non_numeric_counters_raise_type_error(self) -> None:
        model = build_test_model()
        mgr = self._make_manager()
        for bad in (True, "3", None):
            with self.subTest(value=repr(bad)):
                with self.assertRaises(TypeError):
                    mgr.save_last_model_checkpoint(model=model, epoch=bad)

    def test_integral_counters_are_normalised_to_int(self) -> None:
        model = build_test_model()
        mgr = self._make_manager()
        for epoch, step in ((2.0, 5.0), (np.int64(2), np.int32(5)), (torch.tensor(2), Fraction(10, 2))):
            with self.subTest(epoch=repr(epoch)):
                report = mgr.save_last_model_checkpoint(model=model, epoch=epoch, global_step=step)
                self.assertEqual((report["epoch"], report["global_step"]), (2, 5))
                self.assertIs(type(report["epoch"]), int)
                extra = torch.load(mgr.last_model_path, weights_only=True)["extra"]
                self.assertEqual((extra["epoch"], extra["global_step"]), (2, 5))

    def test_non_main_rank_validates_counters_too(self) -> None:
        # All DDP ranks must accept/reject the same inputs.
        mgr = self._make_manager(is_main_process=False)
        with self.assertRaises(ValueError):
            mgr.save_last_model_checkpoint(model=build_test_model(), epoch=1.5)


class TestNonMainRankStoresValidatedFloat(_TmpRootCase):
    def test_non_main_rank_best_value_is_the_validated_float(self) -> None:
        # P3-2: all 37 checkpoint tests stayed green when non-main ranks
        # stored the raw metric object; pin the converted value and type.
        for raw in (torch.tensor(0.5), np.float32(0.5), Fraction(1, 2), 1):
            with self.subTest(raw=repr(raw)):
                mgr = self._make_manager(is_main_process=False)
                mgr.save_best_model_checkpoint(
                    model=build_test_model(), metric_value=raw, metric_name="v", epoch=0
                )
                self.assertIs(type(mgr.best_metric_value), float)
                self.assertEqual(mgr.best_metric_value, float(raw))


def _fail_directory_fsync(real_fsync):
    def fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(5, "simulated directory fsync failure")
        real_fsync(fd)
    return fsync


@unittest.skipUnless(os.name == "posix", "directory fsync is POSIX-only")
class TestDurabilityErrorAfterReplace(_TmpRootCase):
    """P3-3: an exception after os.replace left best.pt newer than memory."""

    def test_writer_reports_replaced_file(self) -> None:
        target = self.root / "x.pt"
        with mock.patch("os.fsync", _fail_directory_fsync(os.fsync)):
            with self.assertRaises(CheckpointDurabilityError) as ctx:
                AtomicCheckpointWriter.save_torch_payload_atomic(target, {"a": torch.ones(1)})
        self.assertIsInstance(ctx.exception, OSError)
        self.assertTrue(ctx.exception.replaced)
        self.assertEqual(ctx.exception.path, str(target))
        self.assertIsInstance(ctx.exception.__cause__, OSError)
        self.assertTrue(torch.equal(torch.load(target, weights_only=True)["a"], torch.ones(1)))
        self.assertEqual([p.name for p in self.root.iterdir()], ["x.pt"])

    def test_best_value_matches_file_after_directory_fsync_failure(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        mgr.save_best_model_checkpoint(model=model, metric_value=1.0, metric_name="v", epoch=0)
        with mock.patch("os.fsync", _fail_directory_fsync(os.fsync)):
            with self.assertRaises(CheckpointDurabilityError):
                mgr.save_best_model_checkpoint(model=model, metric_value=0.5, metric_name="v", epoch=1)
        self.assertEqual(self._disk_metric(mgr), 0.5)
        self.assertEqual(mgr.best_metric_value, 0.5)
        # A caller that catches the error and continues must not overwrite
        # the better model with a worse one.
        report = mgr.save_best_model_checkpoint(model=model, metric_value=0.7, metric_name="v", epoch=2)
        self.assertFalse(report["saved"])
        self.assertEqual(self._disk_metric(mgr), 0.5)

    def test_failure_before_replace_is_not_a_durability_error(self) -> None:
        mgr = self._make_manager()
        with mock.patch("torch.save", side_effect=RuntimeError("disk full")):
            with self.assertRaises(RuntimeError) as ctx:
                mgr.save_best_model_checkpoint(
                    model=build_test_model(), metric_value=0.5, metric_name="v", epoch=0
                )
        self.assertNotIsInstance(ctx.exception, CheckpointDurabilityError)
        self.assertIsNone(mgr.best_metric_value)


# ------------------------------------------------------------------
# Resume restores best metric (issue #40) and EMA state
# ------------------------------------------------------------------


class TestResumeRestoresBestMetric(_TmpRootCase):
    def _run_with_best(self, mgr: CheckpointIntegrationManager, *metrics: float):
        model = build_test_model()
        optimizer = build_test_optimizer(model)
        for epoch, metric in enumerate(metrics):
            mgr.save_best_model_checkpoint(model=model, metric_value=metric, metric_name="v", epoch=epoch)
        mgr.save_resume(model=model, optimizer=optimizer, epoch=len(metrics) - 1,
                        include_python_rng=False, include_numpy_rng=False)
        return model

    def _resume(self, mgr: CheckpointIntegrationManager, path: Any = None) -> dict:
        model = build_test_model()
        return mgr.load_resume(model=model, optimizer=build_test_optimizer(model), path=path)

    def test_best_value_restored_and_protects_best_file(self) -> None:
        self._run_with_best(self._make_manager(), 1.0, 0.4, 0.6)
        fresh = self._make_manager()
        report = self._resume(fresh)
        self.assertTrue(report["best_metric_restored"])
        self.assertEqual(report["best_metric_restore_reason"], "restored")
        self.assertEqual(fresh.best_metric_value, 0.4)
        # Before the fix best was None after resume, so 0.6 replaced 0.4.
        after = fresh.save_best_model_checkpoint(
            model=build_test_model(), metric_value=0.6, metric_name="v", epoch=3
        )
        self.assertFalse(after["saved"])
        self.assertEqual(self._disk_metric(fresh), 0.4)

    def test_not_restored_when_best_file_missing(self) -> None:
        mgr = self._make_manager()
        self._run_with_best(mgr, 0.4)
        os.remove(mgr.best_model_path)
        fresh = self._make_manager()
        report = self._resume(fresh)
        self.assertFalse(report["best_metric_restored"])
        self.assertEqual(report["best_metric_restore_reason"], "best_checkpoint_missing")
        self.assertIsNone(fresh.best_metric_value)

    def test_not_restored_when_same_run_best_file_is_worse(self) -> None:
        mgr = self._make_manager()
        self._run_with_best(mgr, 0.4)
        # NR-03: the worse best.pt is published by a writer of the same run in
        # this root (a pinned generation), so the semantic check decides; a
        # file swapped in without republishing is TestBestGenerationPin's case.
        same_run = self._make_manager(run_id=mgr.run_id)
        same_run.save_best_model_checkpoint(
            model=build_test_model(), metric_value=0.9, metric_name="v", epoch=0
        )
        report = self._resume(self._make_manager())
        self.assertEqual(report["best_metric_restore_reason"], "best_checkpoint_mismatch")

    def test_better_best_file_of_another_run_is_not_adopted(self) -> None:
        # Codex review on #46: a numerically better best.pt of ANOTHER run in
        # the directory must not become the best value (it would block every
        # later save and leave best.pt pointing at unrelated weights).
        mgr = self._make_manager()
        self._run_with_best(mgr, 0.4)
        foreign = self._make_manager()  # NR-03: another run writing into this root
        foreign.save_best_model_checkpoint(
            model=build_test_model(), metric_value=0.01, metric_name="v", epoch=0
        )
        fresh = self._make_manager()
        report = self._resume(fresh)
        self.assertFalse(report["best_metric_restored"])
        self.assertEqual(report["best_metric_restore_reason"], "run_id_mismatch")
        self.assertIsNone(fresh.best_metric_value)
        saved = fresh.save_best_model_checkpoint(
            model=build_test_model(), metric_value=0.5, metric_name="v", epoch=1
        )
        self.assertTrue(saved["saved"])

    def test_rejected_restore_clears_stale_best_of_used_manager(self) -> None:
        # Codex review on #46 (T5): an already-used manager whose restore is
        # rejected must not keep comparing against its previous best value.
        mgr = self._make_manager()
        self._run_with_best(mgr, 0.4)
        foreign = self._make_manager()  # NR-03: another run writing into this root
        foreign.save_best_model_checkpoint(
            model=build_test_model(), metric_value=0.01, metric_name="v", epoch=0
        )
        report = self._resume(mgr)
        self.assertFalse(report["best_metric_restored"])
        self.assertEqual(report["best_metric_restore_reason"], "run_id_mismatch")
        self.assertIsNone(mgr.best_metric_value)
        self.assertIsNone(mgr.best_metric_name)
        saved = mgr.save_best_model_checkpoint(
            model=build_test_model(), metric_value=0.5, metric_name="v", epoch=1
        )
        self.assertTrue(saved["saved"])

    def test_best_file_of_other_metric_is_not_adopted(self) -> None:
        mgr = self._make_manager()
        self._run_with_best(mgr, 0.4)
        same_run = self._make_manager(run_id=mgr.run_id)  # NR-03: published in this root
        same_run.save_best_model_checkpoint(
            model=build_test_model(), metric_value=0.1, metric_name="other_metric", epoch=2
        )
        report = self._resume(self._make_manager())
        self.assertEqual(report["best_metric_restore_reason"], "metric_name_mismatch")

    def test_resume_with_new_selection_metric_starts_fresh_best(self) -> None:
        self._run_with_best(self._make_manager(), 0.4)
        fresh = self._make_manager()
        model = build_test_model()
        report = fresh.load_resume(
            model=model, optimizer=build_test_optimizer(model), metric_name="val_h1"
        )
        self.assertEqual(report["best_metric_restore_reason"], "metric_name_mismatch")
        self.assertIsNone(fresh.best_metric_value)

    def test_resume_adopts_run_id(self) -> None:
        mgr = self._make_manager()
        self._run_with_best(mgr, 0.4)
        fresh = self._make_manager()
        self.assertNotEqual(fresh.run_id, mgr.run_id)
        self._resume(fresh)
        self.assertEqual(fresh.run_id, mgr.run_id)
        self.assertEqual(fresh.best_metric_name, "v")

    def test_newer_better_best_from_same_run_is_adopted(self) -> None:
        # best.pt is written every epoch, resume only periodically: a later
        # epoch may have improved best.pt after the last resume save.
        mgr = self._make_manager()
        model = self._run_with_best(mgr, 1.0, 0.5)
        mgr.save_best_model_checkpoint(model=model, metric_value=0.3, metric_name="v", epoch=2)
        fresh = self._make_manager()
        report = self._resume(fresh)
        self.assertTrue(report["best_metric_restored"])
        self.assertEqual(report["best_metric_restore_reason"], "restored_from_newer_best")
        self.assertEqual(fresh.best_metric_value, 0.3)
        again = fresh.save_best_model_checkpoint(
            model=build_test_model(), metric_value=0.4, metric_name="v", epoch=3
        )
        self.assertFalse(again["saved"])
        self.assertEqual(self._disk_metric(fresh), 0.3)

    def test_newer_best_rule_respects_max_mode(self) -> None:
        policy = BestCheckpointPolicy(mode="max")
        mgr = self._make_manager(best_policy=policy)
        model = self._run_with_best(mgr, 0.2, 0.6)
        mgr.save_best_model_checkpoint(model=model, metric_value=0.8, metric_name="v", epoch=2)
        fresh = self._make_manager(best_policy=BestCheckpointPolicy(mode="max"))
        self.assertEqual(self._resume(fresh)["best_metric_restore_reason"], "restored_from_newer_best")
        self.assertEqual(fresh.best_metric_value, 0.8)

    def test_not_restored_on_policy_mode_mismatch(self) -> None:
        self._run_with_best(self._make_manager(), 0.4)
        fresh = self._make_manager(best_policy=BestCheckpointPolicy(mode="max"))
        report = self._resume(fresh)
        self.assertEqual(report["best_metric_restore_reason"], "policy_mode_mismatch")
        self.assertIsNone(fresh.best_metric_value)

    def test_foreign_resume_into_fresh_dir_does_not_block_first_best(self) -> None:
        self._run_with_best(self._make_manager(), 0.1)
        foreign = self.root / "resume_last.pt"
        fresh = self._make_manager(Path(self.tmpdir.name) / "new_run")
        report = self._resume(fresh, path=foreign)
        self.assertEqual(report["best_metric_restore_reason"], "best_checkpoint_missing")
        saved = fresh.save_best_model_checkpoint(
            model=build_test_model(), metric_value=0.5, metric_name="v", epoch=1
        )
        self.assertTrue(saved["saved"])

    def test_legacy_resume_without_record(self) -> None:
        model = build_test_model()
        save_resume_checkpoint(self.root / "resume_last.pt", model=model,
                               optimizer=build_test_optimizer(model), epoch=0,
                               include_python_rng=False, include_numpy_rng=False)
        report = self._resume(self._make_manager())
        self.assertEqual(report["best_metric_restore_reason"], "absent")
        self.assertFalse(report["best_metric_restored"])

    def test_resume_without_any_best_yet(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        mgr.save_resume(model=model, optimizer=build_test_optimizer(model), epoch=0,
                        include_python_rng=False, include_numpy_rng=False)
        report = self._resume(self._make_manager())
        self.assertEqual(report["best_metric_restore_reason"], "no_best_recorded")

    def test_resume_payload_stays_weights_only_loadable(self) -> None:
        self._run_with_best(self._make_manager(), 0.4)
        mgr = self._make_manager()
        payload = torch.load(self.root / "resume_last.pt", weights_only=True)
        state = payload["checkpoint_manager_state"]
        self.assertEqual(
            {k: state[k] for k in ("best_metric_value", "best_metric_name", "best_policy_mode")},
            {"best_metric_value": 0.4, "best_metric_name": "v", "best_policy_mode": "min"},
        )
        self.assertIsInstance(state["run_id"], str)
        self.assertNotEqual(state["run_id"], mgr.run_id)


class TestResumeEmaState(_TmpRootCase):
    @staticmethod
    def _ema(model: nn.Module) -> torch.optim.swa_utils.AveragedModel:
        return torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.9), use_buffers=True
        )

    def test_ema_state_roundtrip_through_resume(self) -> None:
        torch.manual_seed(0)
        model = build_test_model()
        optimizer = build_test_optimizer(model)
        ema = self._ema(model)
        for _ in range(3):
            run_one_step(model, optimizer)
            ema.update_parameters(model)
        mgr = self._make_manager()
        report = mgr.save_resume(model=model, optimizer=optimizer, epoch=0,
                                 ema_state_dict=ema.state_dict(), ema_decay=0.9,
                                 include_python_rng=False, include_numpy_rng=False)
        self.assertTrue(report["has_ema_state"])

        torch.manual_seed(1)
        model2 = build_test_model()
        ema2 = self._ema(model2)
        loaded = mgr.load_resume(model=model2, optimizer=build_test_optimizer(model2),
                                 ema_model=ema2, ema_decay=0.9)
        self.assertTrue(loaded["ema_restored"])
        self.assertEqual(loaded["ema_decay"], 0.9)
        self.assertEqual(int(ema2.n_averaged.item()), 3)
        for key, value in ema.state_dict().items():
            self.assertTrue(torch.equal(value, ema2.state_dict()[key]), msg=key)

    def test_ema_decay_mismatch_fails_before_restore(self) -> None:
        # Codex review on #46: a different decay would silently continue a
        # hybrid average.
        torch.manual_seed(0)
        model = build_test_model()
        ema = self._ema(model)
        ema.update_parameters(model)
        mgr = self._make_manager()
        mgr.save_resume(model=model, optimizer=build_test_optimizer(model), epoch=0,
                        ema_state_dict=ema.state_dict(), ema_decay=0.9,
                        include_python_rng=False, include_numpy_rng=False)
        torch.manual_seed(1)
        target = build_test_model()
        before = {k: v.clone() for k, v in target.state_dict().items()}
        with self.assertRaisesRegex(ValueError, "decay 0.9"):
            mgr.load_resume(model=target, optimizer=build_test_optimizer(target),
                            ema_model=self._ema(target), ema_decay=0.999)
        for k, v in before.items():
            self.assertTrue(torch.equal(v, target.state_dict()[k]), msg=k)
        report = mgr.load_resume(model=target, optimizer=build_test_optimizer(target),
                                 ema_model=self._ema(target), ema_decay=0.9)
        self.assertTrue(report["ema_restored"])
        self.assertEqual(report["ema_decay"], 0.9)

    def test_missing_ema_state_is_reported(self) -> None:
        model = build_test_model()
        mgr = self._make_manager()
        mgr.save_resume(model=model, optimizer=build_test_optimizer(model), epoch=0,
                        include_python_rng=False, include_numpy_rng=False)
        loaded = mgr.load_resume(model=model, optimizer=build_test_optimizer(model),
                                 ema_model=self._ema(model))
        self.assertFalse(loaded["has_ema_state"])
        self.assertFalse(loaded["ema_restored"])

    # --- Decay contract (Codex review #46, PRRT_kwDOSwvSC86m2eei) ---

    def test_save_resume_requires_decay_with_ema_state(self) -> None:
        # Without the decay a later resume cannot detect a different one:
        # save_resume must refuse, write nothing, and fail on every rank.
        model = build_test_model()
        ema = self._ema(model)
        ema.update_parameters(model)
        for main in (True, False):
            with self.subTest(is_main_process=main):
                mgr = self._make_manager(is_main_process=main)
                with self.assertRaisesRegex(EMADecayError, "without ema_decay"):
                    mgr.save_resume(model=model, optimizer=build_test_optimizer(model),
                                    epoch=0, ema_state_dict=ema.state_dict(),
                                    include_python_rng=False, include_numpy_rng=False)
                self.assertFalse(Path(mgr.resume_path).exists())

    def test_load_resume_requires_current_decay(self) -> None:
        torch.manual_seed(0)
        model = build_test_model()
        ema = self._ema(model)
        ema.update_parameters(model)
        mgr = self._make_manager()
        mgr.save_resume(model=model, optimizer=build_test_optimizer(model), epoch=0,
                        ema_state_dict=ema.state_dict(), ema_decay=0.9,
                        include_python_rng=False, include_numpy_rng=False)
        torch.manual_seed(1)
        target = build_test_model()
        target_ema = self._ema(target)
        before = {k: v.clone() for k, v in target.state_dict().items()}
        ema_before = {k: v.clone() for k, v in target_ema.state_dict().items()}
        with self.assertRaisesRegex(EMADecayError, "ema_decay was not given"):
            mgr.load_resume(model=target, optimizer=build_test_optimizer(target),
                            ema_model=target_ema)
        for k, v in before.items():
            self.assertTrue(torch.equal(v, target.state_dict()[k]), msg=k)
        for k, v in ema_before.items():
            self.assertTrue(torch.equal(v, target_ema.state_dict()[k]), msg=k)

    def test_legacy_resume_without_decay_metadata_fails_closed(self) -> None:
        # A checkpoint written before the decay became mandatory carries EMA
        # state but no ema_decay. Its decay is unknown, so continuing it with
        # an EMA is refused; resuming without ema_model still works.
        torch.manual_seed(0)
        model = build_test_model()
        ema = self._ema(model)
        ema.update_parameters(model)
        mgr = self._make_manager()
        mgr.save_resume(model=model, optimizer=build_test_optimizer(model), epoch=3,
                        ema_state_dict=ema.state_dict(), ema_decay=0.9,
                        include_python_rng=False, include_numpy_rng=False)
        payload = torch.load(mgr.resume_path, weights_only=True)
        del payload["ema_decay"]
        torch.save(payload, mgr.resume_path)

        torch.manual_seed(1)
        target = build_test_model()
        before = {k: v.clone() for k, v in target.state_dict().items()}
        with self.assertRaisesRegex(EMADecayError, "without the decay"):
            mgr.load_resume(model=target, optimizer=build_test_optimizer(target),
                            ema_model=self._ema(target), ema_decay=0.9)
        for k, v in before.items():
            self.assertTrue(torch.equal(v, target.state_dict()[k]), msg=k)
        report = mgr.load_resume(model=target, optimizer=build_test_optimizer(target))
        self.assertEqual(report["epoch"], 3)
        self.assertFalse(report["ema_restored"])
        self.assertIsNone(report["ema_decay"])



class TestBestGenerationPin(_TmpRootCase):
    """NR-03 / NR-R8-03: best.pt is a second trust boundary.

    _restore_best_metric may interpret best.pt only from bytes read once
    through one descriptor and matched against the generation manifest
    (sha256 + size + run_id) published by this manager's own writes.
    """

    def _run(self, mgr: CheckpointIntegrationManager, *metrics: float) -> nn.Module:
        model = build_test_model()
        for epoch, metric in enumerate(metrics):
            mgr.save_best_model_checkpoint(model=model, metric_value=metric, metric_name="v", epoch=epoch)
        mgr.save_resume(model=model, optimizer=build_test_optimizer(model), epoch=len(metrics) - 1,
                        include_python_rng=False, include_numpy_rng=False)
        return model

    def _resume(self, mgr: CheckpointIntegrationManager) -> dict:
        model = build_test_model()
        return mgr.load_resume(model=model, optimizer=build_test_optimizer(model))

    def _manifest_path(self) -> Path:
        return self.root / GENERATION_MANIFEST_NAME

    def _manifest(self) -> dict:
        return json.loads(self._manifest_path().read_text(encoding="utf-8"))

    def _put_manifest(self, doc: Any) -> None:
        raw = doc if isinstance(doc, str) else json.dumps(doc)
        self._manifest_path().write_text(raw, encoding="utf-8")

    @staticmethod
    def _pin(path: Path) -> dict:
        data = path.read_bytes()
        return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}

    def _assert_rejected(self, report: dict, mgr: CheckpointIntegrationManager, reason: str) -> None:
        self.assertEqual(report["best_metric_restore_reason"], reason)
        self.assertFalse(report["best_metric_restored"])
        self.assertIsNone(mgr.best_metric_value)

    # -- positive control ------------------------------------------------

    def test_valid_generation_is_restored(self) -> None:
        mgr = self._make_manager()
        self._run(mgr, 1.0, 0.4)
        doc = self._manifest()
        self.assertEqual(set(doc), {"format", "version", "generation_id", "run_id", "files"})
        self.assertEqual(doc["run_id"], mgr.run_id)
        self.assertEqual(doc["files"]["best.pt"], self._pin(self.root / "best.pt"))
        self.assertEqual(doc["files"]["resume_last.pt"], self._pin(self.root / "resume_last.pt"))
        fresh = self._make_manager()
        report = self._resume(fresh)
        self.assertEqual(report["best_metric_restore_reason"], "restored")
        self.assertEqual(fresh.best_metric_value, 0.4)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()),
                         sorted(["best.pt", "resume_last.pt", GENERATION_MANIFEST_NAME]))

    # -- negative control: a legitimately newer, better best.pt --------------

    def test_newer_better_best_republishes_pin_and_is_adopted(self) -> None:
        mgr = self._make_manager()
        model = self._run(mgr, 1.0, 0.5)
        resume_pin = self._manifest()["files"]["resume_last.pt"]
        mgr.save_best_model_checkpoint(model=model, metric_value=0.3, metric_name="v", epoch=2)
        doc = self._manifest()
        self.assertEqual(doc["files"]["resume_last.pt"], resume_pin)
        self.assertEqual(doc["files"]["best.pt"], self._pin(self.root / "best.pt"))
        fresh = self._make_manager()
        report = self._resume(fresh)
        self.assertEqual(report["best_metric_restore_reason"], "restored_from_newer_best")
        self.assertEqual(fresh.best_metric_value, 0.3)

    # -- negative cases ----------------------------------------------------

    def test_swapped_best_of_same_length_is_rejected(self) -> None:
        # Strongest forger: same run_id, better metric, identical length. The
        # semantic checks alone would adopt it as "restored_from_newer_best".
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        forger = self._make_manager(Path(self.tmpdir.name) / "forger", run_id=mgr.run_id)
        forger.save_best_model_checkpoint(model=build_test_model(), metric_value=0.01,
                                          metric_name="v", epoch=0)
        self.assertEqual(os.path.getsize(forger.best_model_path), os.path.getsize(mgr.best_model_path))
        os.replace(forger.best_model_path, mgr.best_model_path)
        fresh = self._make_manager()
        self._assert_rejected(self._resume(fresh), fresh, "best_checkpoint_digest_mismatch")

    def test_manifest_of_other_run_is_rejected(self) -> None:
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        doc = self._manifest()
        doc["run_id"] = "another-run"
        self._put_manifest(doc)
        fresh = self._make_manager()
        self._assert_rejected(self._resume(fresh), fresh, "run_id_mismatch")

    def test_correctly_pinned_foreign_best_is_rejected_by_payload(self) -> None:
        # NR-R8-02: SHA identity is not semantics. A manifest that pins the
        # exact bytes of another run's best.pt under this run's id is refused.
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        foreign = self._make_manager(Path(self.tmpdir.name) / "foreign")
        foreign.save_best_model_checkpoint(model=build_test_model(), metric_value=0.01,
                                           metric_name="v", epoch=0)
        os.replace(foreign.best_model_path, mgr.best_model_path)
        doc = self._manifest()
        doc["files"]["best.pt"] = self._pin(self.root / "best.pt")
        self._put_manifest(doc)
        fresh = self._make_manager()
        self._assert_rejected(self._resume(fresh), fresh, "run_id_mismatch")

    def test_unpinned_best_entry_is_rejected(self) -> None:
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        doc = self._manifest()
        doc["files"]["best.pt"] = None
        self._put_manifest(doc)
        fresh = self._make_manager()
        self._assert_rejected(self._resume(fresh), fresh, "best_checkpoint_unpinned")

    def test_legacy_directory_without_manifest_is_controlled(self) -> None:
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        os.remove(self._manifest_path())
        fresh = self._make_manager()
        self._assert_rejected(self._resume(fresh), fresh, "best_checkpoint_unpinned")
        saved = fresh.save_best_model_checkpoint(model=build_test_model(), metric_value=0.5,
                                                 metric_name="v", epoch=1)
        self.assertTrue(saved["saved"])
        self.assertEqual(self._manifest()["files"]["best.pt"], self._pin(self.root / "best.pt"))

    def test_manifest_with_extra_or_duplicate_fields_is_rejected(self) -> None:
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        good = self._manifest()
        top = dict(good, note="x")
        entry = json.loads(json.dumps(good))
        entry["files"]["best.pt"]["mtime"] = 0
        dup = json.dumps(good)[:-1] + ', "run_id": ' + json.dumps(good["run_id"]) + "}"
        for name, doc in (("top_level_extra", top), ("entry_extra", entry), ("duplicate_key", dup)):
            with self.subTest(case=name):
                self._put_manifest(doc)
                fresh = self._make_manager()
                self._assert_rejected(self._resume(fresh), fresh, "generation_manifest_invalid")

    def test_symlinked_best_is_rejected_even_with_matching_bytes(self) -> None:
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        target = Path(self.tmpdir.name) / "elsewhere.pt"
        shutil.copyfile(mgr.best_model_path, target)
        os.remove(mgr.best_model_path)
        try:
            os.symlink(target, mgr.best_model_path)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"cannot create symlinks here: {exc}")
        fresh = self._make_manager()
        self._assert_rejected(self._resume(fresh), fresh, "best_checkpoint_not_regular")

    def test_oversized_best_is_rejected(self) -> None:
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        fresh = self._make_manager(max_pinned_checkpoint_bytes=16)
        self._assert_rejected(self._resume(fresh), fresh, "best_checkpoint_too_large")

    def test_io_error_while_reading_best_is_a_controlled_refusal(self) -> None:
        # Codex P2 on #96 (39e377b): EIO from the pinned read of best.pt must
        # become a refusal reason; a raw OSError aborted load_resume after the
        # model/optimizer state had already been restored.
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        best = Path(mgr.best_model_path)
        real_read, real_fstat = os.read, os.fstat

        def eio_read(fd: int, n: int) -> bytes:
            if os.path.samestat(real_fstat(fd), os.stat(best)):
                raise OSError(errno.EIO, "injected EIO")
            return real_read(fd, n)

        def eio_fstat(fd: int) -> os.stat_result:
            st = real_fstat(fd)
            if os.path.samestat(st, os.stat(best)):
                raise OSError(errno.EIO, "injected EIO")
            return st

        for name, target, fake in (("read", "os.read", eio_read), ("fstat", "os.fstat", eio_fstat)):
            with self.subTest(call=name):
                fresh = self._make_manager()
                with mock.patch(f"checkpoint_integration_hex_v3.{target}", side_effect=fake):
                    try:
                        report = self._resume(fresh)
                    except Exception as exc:  # classify: an escape is a contract failure
                        self.fail(f"load_resume raised {type(exc).__name__} instead of refusing: {exc}")
                self._assert_rejected(report, fresh, "best_checkpoint_unreadable")

    def test_deeply_nested_manifest_is_a_controlled_refusal(self) -> None:
        # Codex P2 on #96: nesting below the byte budget raises RecursionError in
        # json.loads; it must become a refusal, not abort load_resume.
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        self._put_manifest("[" * 15000 + "]" * 15000)
        fresh = self._make_manager()
        try:
            report = self._resume(fresh)
        except RecursionError as exc:
            self.fail(f"load_resume raised RecursionError instead of refusing: {exc}")
        self._assert_rejected(report, fresh, "generation_manifest_invalid")

    def test_pinned_read_opens_nonblocking(self) -> None:
        # Portable half of the FIFO case below: the flag is requested even on a
        # platform without FIFOs, where the real swap cannot be staged.
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        real_open = os.open
        seen: list[int] = []
        fake_flag = 0o4000

        def spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            seen.append(flags)
            return real_open(path, flags & ~fake_flag, *args, **kwargs)

        with mock.patch.object(os, "O_NONBLOCK", fake_flag, create=True), \
                mock.patch("checkpoint_integration_hex_v3.os.open", side_effect=spy_open):
            _read_regular_file_once(Path(mgr.best_model_path), max_bytes=1 << 30)
        self.assertEqual(len(seen), 1)
        self.assertTrue(seen[0] & fake_flag, "pinned read must open with O_NONBLOCK")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs POSIX FIFOs")
    def test_fifo_swapped_in_after_lstat_is_refused_without_blocking(self) -> None:
        # Codex P2 on #96: O_NOFOLLOW does not stop a FIFO; a blocking open would
        # hang resume. The watchdog releases a hung open so red is red, not a hang.
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        best = str(mgr.best_model_path)
        real_lstat = os.lstat
        swapped: list[bool] = []
        hung: list[bool] = []

        def swapping_lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
            st = real_lstat(path, *args, **kwargs)
            if not swapped and str(path) == best:
                swapped.append(True)
                os.remove(best)
                os.mkfifo(best)
            return st

        def release_hung_open() -> None:
            try:
                fd = os.open(best, os.O_WRONLY | os.O_NONBLOCK)
            except OSError:  # ENXIO: nobody is blocked on the read side
                return
            hung.append(True)
            os.close(fd)

        watchdog = threading.Timer(15.0, release_hung_open)
        watchdog.daemon = True
        fresh = self._make_manager()
        watchdog.start()
        try:
            with mock.patch("checkpoint_integration_hex_v3.os.lstat", side_effect=swapping_lstat):
                report = self._resume(fresh)
        finally:
            watchdog.cancel()
        self.assertEqual(swapped, [True], "the swap was not staged")
        self.assertEqual(hung, [], "the pinned read blocked on the FIFO")
        self._assert_rejected(report, fresh, "best_checkpoint_not_regular")

    def test_interrupted_publish_after_best_replace_is_rejected(self) -> None:
        # Crash window: best.pt already replaced, manifest not yet published.
        mgr = self._make_manager()
        model = self._run(mgr, 0.4)
        with mock.patch.object(CheckpointIntegrationManager, "_publish_generation",
                               side_effect=OSError("simulated crash before manifest publish")):
            with self.assertRaises(OSError):
                mgr.save_best_model_checkpoint(model=model, metric_value=0.2, metric_name="v", epoch=1)
        self.assertEqual(self._disk_metric(mgr), 0.2)
        fresh = self._make_manager()
        self._assert_rejected(self._resume(fresh), fresh, "best_checkpoint_digest_mismatch")

    def test_interrupted_best_write_keeps_previous_generation(self) -> None:
        mgr = self._make_manager()
        model = self._run(mgr, 0.4)
        before = self._manifest()
        with mock.patch("checkpoint_integration_hex_v3.torch.save",
                        side_effect=OSError("simulated crash during write")):
            with self.assertRaises(OSError):
                mgr.save_best_model_checkpoint(model=model, metric_value=0.2, metric_name="v", epoch=1)
        self.assertEqual(self._manifest(), before)
        fresh = self._make_manager()
        report = self._resume(fresh)
        self.assertEqual(report["best_metric_restore_reason"], "restored")
        self.assertEqual(fresh.best_metric_value, 0.4)

    def test_restore_loads_best_only_from_verified_bytes(self) -> None:
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        real_load = torch.load
        sources = []

        def spy(f, *args, **kwargs):
            sources.append(f)
            return real_load(f, *args, **kwargs)

        state = torch.load(mgr.resume_path, weights_only=True)["checkpoint_manager_state"]
        fresh = self._make_manager()
        with mock.patch("checkpoint_integration_hex_v3.torch.load", side_effect=spy):
            restored, reason = fresh._restore_best_metric(state)
        self.assertEqual((restored, reason), (True, "restored"))
        self.assertTrue(sources)
        for src in sources:
            self.assertIsInstance(src, io.BytesIO)

    def test_foreign_writer_in_same_root_drops_the_resume_pin(self) -> None:
        mgr = self._make_manager()
        self._run(mgr, 0.4)
        foreign = self._make_manager()
        foreign.save_best_model_checkpoint(model=build_test_model(), metric_value=0.9,
                                           metric_name="v", epoch=0)
        doc = self._manifest()
        self.assertEqual(doc["run_id"], foreign.run_id)
        self.assertIsNone(doc["files"]["resume_last.pt"])
        fresh = self._make_manager()
        self._assert_rejected(self._resume(fresh), fresh, "run_id_mismatch")


class TestOperatorMutantGaps(_TmpRootCase):
    """Gaps shown by scripts/operator_mutants.py on 2026-12-24 (99 survivors)."""

    def _saved_run(self, mgr: CheckpointIntegrationManager, metric: float = 0.4) -> nn.Module:
        model = build_test_model()
        mgr.save_best_model_checkpoint(model=model, metric_value=metric, metric_name="v", epoch=0)
        mgr.save_resume(model=model, optimizer=build_test_optimizer(model), epoch=0,
                        include_python_rng=False, include_numpy_rng=False)
        return model

    def _state(self, mgr: CheckpointIntegrationManager) -> dict:
        return torch.load(mgr.resume_path, weights_only=True)["checkpoint_manager_state"]

    def _manifest(self) -> dict:
        return json.loads((self.root / GENERATION_MANIFEST_NAME).read_text(encoding="utf-8"))

    # -- policy --------------------------------------------------------------

    def test_an_improvement_of_exactly_min_delta_does_not_count(self) -> None:
        for mode, current, better in (("min", 0.5, 0.25), ("max", 1.5, 1.75)):
            with self.subTest(mode=mode):
                policy = BestCheckpointPolicy(mode=mode, min_delta=0.5)
                self.assertFalse(policy.is_improved(current, 1.0))
                self.assertTrue(policy.is_improved(better, 1.0))

    # -- pinned read: every refusal and the closed descriptor -------------------

    def _refusal(self, path: Path, max_bytes: int = 1 << 20) -> str:
        with self.assertRaises(_PinnedReadError) as ctx:
            _read_regular_file_once(path, max_bytes=max_bytes)
        return ctx.exception.reason

    def test_pinned_read_returns_the_bytes_up_to_exactly_the_limit(self) -> None:
        self.root.mkdir(parents=True)
        path = self.root / "f"
        data = bytes(range(256)) * 5000  # more than one 1 MiB chunk
        path.write_bytes(data)
        self.assertEqual(_read_regular_file_once(path, max_bytes=len(data)), data)
        self.assertEqual(self._refusal(path, len(data) - 1), "too_large")
        path.write_bytes(b"")
        self.assertEqual(_read_regular_file_once(path, max_bytes=0), b"")

    def test_pinned_read_refusals_have_controlled_reasons(self) -> None:
        self.root.mkdir(parents=True)
        path = self.root / "f"
        path.write_bytes(b"abc")
        other = self.root / "other"
        other.write_bytes(b"abc")
        real_open, real_lstat = os.open, os.lstat
        self.assertEqual(self._refusal(self.root / "absent"), "missing")
        self.assertEqual(self._refusal(self.root), "not_regular")
        module = "checkpoint_integration_hex_v3.os"
        with mock.patch(f"{module}.lstat", side_effect=OSError(errno.EIO, "injected")):
            self.assertEqual(self._refusal(path), "unreadable")
        with mock.patch(f"{module}.open", side_effect=FileNotFoundError(errno.ENOENT, "vanished")):
            self.assertEqual(self._refusal(path), "missing")
        with mock.patch(f"{module}.open", side_effect=OSError(errno.ELOOP, "symlink")):
            self.assertEqual(self._refusal(path), "not_regular")
        # Another regular file swapped in between lstat and open.
        with mock.patch(f"{module}.open", side_effect=lambda _p, flags: real_open(other, flags)):
            self.assertEqual(self._refusal(path), "not_regular")
        # A file that grew after the lstat is bounded by the read itself.
        small = real_lstat(path)

        def lstat_before_growth(_path: Any) -> os.stat_result:
            path.write_bytes(b"x" * 100)
            return small

        with mock.patch(f"{module}.lstat", side_effect=lstat_before_growth):
            self.assertEqual(self._refusal(path, 10), "too_large")

    def test_unsuitable_entries_are_refused_before_they_are_opened(self) -> None:
        # Opening a FIFO or a device can already have an effect.
        self.root.mkdir(parents=True)
        path = self.root / "f"
        path.write_bytes(b"abc")
        with mock.patch("checkpoint_integration_hex_v3.os.open") as opened:
            self.assertEqual(self._refusal(self.root), "not_regular")
            self.assertEqual(self._refusal(path, 2), "too_large")
            try:
                os.symlink(path, self.root / "link")
            except (OSError, NotImplementedError):
                pass  # no symlinks here; the other two cases still hold
            else:
                self.assertEqual(self._refusal(self.root / "link"), "not_regular")
        opened.assert_not_called()

    def test_limits_and_messages(self) -> None:
        self.assertEqual(DEFAULT_MAX_PINNED_CHECKPOINT_BYTES, 4_294_967_296)
        self.assertEqual((str(_PinnedReadError("reason")), str(_PinnedReadError("reason", "detail"))),
                         ("reason", "detail"))
        self.assertEqual(str(CheckpointDurabilityError("message", path="p")), "message")

    def test_unusable_manifest_file_is_a_controlled_refusal(self) -> None:
        mgr = self._make_manager()
        model = self._saved_run(mgr)
        state, path = self._state(mgr), self.root / GENERATION_MANIFEST_NAME
        good = path.read_bytes()
        path.write_bytes(good + b" " * (65_536 - len(good)))  # exactly the limit
        self.assertEqual(self._make_manager()._restore_best_metric(state), (True, "restored"))
        path.write_bytes(good + b" " * (65_537 - len(good)))
        self.assertEqual(self._make_manager()._restore_best_metric(state),
                         (False, "generation_manifest_invalid"))
        # The next save replaces the unusable manifest and pins only its own file.
        mgr.save_best_model_checkpoint(model=model, metric_value=0.1, metric_name="v", epoch=1)
        self.assertIsNone(self._manifest()["files"]["resume_last.pt"])
        path.unlink()
        path.mkdir()
        self.assertEqual(self._make_manager()._restore_best_metric(state),
                         (False, "generation_manifest_invalid"))

    def test_pinned_read_closes_its_descriptor(self) -> None:
        self.root.mkdir(parents=True)
        path = self.root / "f"
        path.write_bytes(b"abc")
        opened: list[int] = []
        real_open = os.open

        def spy(target: Any, flags: int) -> int:
            opened.append(real_open(target, flags))
            return opened[-1]

        with mock.patch("checkpoint_integration_hex_v3.os.open", side_effect=spy):
            _read_regular_file_once(path, max_bytes=3)
            with mock.patch("checkpoint_integration_hex_v3.os.read", side_effect=OSError(errno.EIO, "x")):
                self.assertEqual(self._refusal(path), "unreadable")
        self.assertEqual(len(opened), 2)
        for fd in opened:
            with self.assertRaises(OSError):
                os.fstat(fd)

    # -- manifest: each field on its own ------------------------------------------

    def test_every_manifest_field_is_checked_on_its_own(self) -> None:
        self._saved_run(self._make_manager())
        good = self._manifest()
        parse = _parse_generation_manifest
        self.assertEqual(parse(json.dumps(good).encode()), good)
        digest = good["files"]["best.pt"]["sha256"]

        def best(entry: Any) -> dict:
            return dict(good, files=dict(good["files"], **{"best.pt": entry}))

        def without(key: str) -> dict:
            return {k: v for k, v in good.items() if k != key}

        cases: list[tuple[str, Any, str]] = [
            ("not an object", [good], "top-level keys"),
            ("missing key", without("run_id"), "top-level keys"),
            ("format", dict(good, format="x"), "format/version"),
            ("version", dict(good, version=2), "format/version"),
            ("version true", dict(good, version=True), "format/version"),
            ("id not text", dict(good, generation_id=5), "generation_id"),
            ("id short", dict(good, generation_id="a" * 31), "generation_id"),
            ("id long", dict(good, generation_id="a" * 33), "generation_id"),
            ("id not hex", dict(good, generation_id="g" * 32), "generation_id"),
            ("run id not text", dict(good, run_id=5), "run_id"),
            ("run id empty", dict(good, run_id=""), "run_id"),
            ("files not an object", dict(good, files=["best.pt", "resume_last.pt"]), "files keys"),
            ("files incomplete", dict(good, files={"best.pt": None}), "files keys"),
            ("entry not an object", best("x"), "best.pt"),
            ("entry without digest", best({"size": 1}), "best.pt"),
            ("digest short", best({"sha256": digest[:-1], "size": 1}), "best.pt"),
            ("digest upper case", best({"sha256": "A" * 64, "size": 1}), "best.pt"),
            ("size text", best({"sha256": digest, "size": "1"}), "best.pt"),
            ("size true", best({"sha256": digest, "size": True}), "best.pt"),
            ("size negative", best({"sha256": digest, "size": -1}), "best.pt"),
        ]
        for name, doc, detail in cases:
            with self.subTest(case=name):
                with self.assertRaisesRegex(_PinnedReadError, detail) as ctx:
                    parse(json.dumps(doc).encode())
                self.assertEqual(ctx.exception.reason, "generation_manifest_invalid")
        for name, raw in (("not JSON", b"{"), ("not UTF-8", b"\xff\xfe")):
            with self.subTest(case=name):
                with self.assertRaises(_PinnedReadError) as ctx:
                    parse(raw)
                self.assertEqual(ctx.exception.reason, "generation_manifest_invalid")
        self.assertIsNone(parse(json.dumps(best(None)).encode())["files"]["best.pt"])
        empty = {"sha256": digest, "size": 0}
        self.assertEqual(parse(json.dumps(best(empty)).encode())["files"]["best.pt"], empty)

    # -- writer ----------------------------------------------------------------

    def test_failed_write_removes_its_temp_file_and_reraises(self) -> None:
        target = self.root / "x.pt"
        AtomicCheckpointWriter.save_torch_payload_atomic(target, {"a": 1})
        before = target.read_bytes()
        with mock.patch("checkpoint_integration_hex_v3.os.replace", side_effect=OSError(errno.EIO, "x")):
            with self.assertRaises(OSError) as ctx:
                AtomicCheckpointWriter.save_torch_payload_atomic(target, {"a": 2})
        self.assertNotIsInstance(ctx.exception, CheckpointDurabilityError)
        self.assertEqual([p.name for p in self.root.iterdir()], ["x.pt"])
        self.assertEqual(target.read_bytes(), before)

    def test_pin_describes_the_written_file_and_nothing_else(self) -> None:
        pin: dict[str, Any] = {"stale": 1}
        path = AtomicCheckpointWriter.save_torch_payload_atomic(
            self.root / "x.pt", {"a": torch.zeros(400_000)}, pin=pin)  # > 1 MiB
        data = Path(path).read_bytes()
        self.assertGreater(len(data), 1 << 20)
        self.assertEqual(pin, {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})

    @unittest.skipUnless(os.name == "posix", "directory fsync is POSIX-only")
    def test_replaced_file_is_pinned_although_its_durability_error_is_raised(self) -> None:
        # Without the republished pin the manifest still names the OLD bytes,
        # and a resume refuses the valid new best.pt.
        mgr = self._make_manager()
        model = self._saved_run(mgr, 0.4)
        real = AtomicCheckpointWriter.save_torch_payload_atomic

        def replaced_but_not_durable(path: Any, payload: Any, **options: Any) -> str:
            written = real(path, payload, **options)
            raise CheckpointDurabilityError("injected", path=written)

        optimizer = build_test_optimizer(model)
        for name, save in (
            ("best.pt", lambda: mgr.save_best_model_checkpoint(
                model=model, metric_value=0.3, metric_name="v", epoch=1)),
            ("resume_last.pt", lambda: mgr.save_resume(
                model=model, optimizer=optimizer, epoch=1, include_python_rng=False,
                include_numpy_rng=False)),
        ):
            with self.subTest(file=name):
                old = self._manifest()["files"][name]
                with mock.patch.object(AtomicCheckpointWriter, "save_torch_payload_atomic",
                                       side_effect=replaced_but_not_durable):
                    with self.assertRaises(CheckpointDurabilityError):
                        save()
                data = (self.root / name).read_bytes()
                pin = self._manifest()["files"][name]
                self.assertEqual(pin, {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})
                self.assertNotEqual(pin, old)
        self.assertEqual(mgr.best_metric_name, "v")
        fresh = self._make_manager()
        self.assertEqual(fresh._restore_best_metric(self._state(mgr)), (True, "restored"))

    @unittest.skipUnless(os.name == "posix", "directory fsync is POSIX-only")
    def test_content_is_synced_before_the_rename_and_the_directory_after_it(self) -> None:
        events: list[str] = []
        real_fsync, real_replace = os.fsync, os.replace

        def fsync(fd: int) -> None:
            mode = os.fstat(fd)
            events.append("sync directory" if stat.S_ISDIR(mode.st_mode) else f"sync {mode.st_size} bytes")
            real_fsync(fd)

        def replace(source: Any, target: Any) -> None:
            events.append("rename")
            real_replace(source, target)

        with mock.patch("os.fsync", fsync), mock.patch("os.replace", replace):
            AtomicCheckpointWriter.write_bytes_atomic(self.root / "f.json", b"12345", suffix=".json")
        self.assertEqual(events, ["sync 5 bytes", "rename", "sync directory"])

    def test_writer_leaves_no_descriptor_open(self) -> None:
        opened: list[int] = []
        real_open, real_mkstemp = os.open, tempfile.mkstemp

        def spy_open(*args: Any, **kwargs: Any) -> int:
            opened.append(real_open(*args, **kwargs))
            return opened[-1]

        def spy_mkstemp(*args: Any, **kwargs: Any) -> tuple[int, str]:
            fd, name = real_mkstemp(*args, **kwargs)
            opened.append(fd)
            return fd, name

        with mock.patch("checkpoint_integration_hex_v3.os.open", spy_open), \
                mock.patch("checkpoint_integration_hex_v3.tempfile.mkstemp", spy_mkstemp):
            AtomicCheckpointWriter.save_torch_payload_atomic(self.root / "x.pt", {"a": 1})
        self.assertTrue(opened)
        for fd in opened:
            with self.assertRaises(OSError):
                os.fstat(fd)

    # -- payloads and reports --------------------------------------------------------

    def test_user_extra_and_ema_flag_are_recorded(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        ema = {k: v + 1 for k, v in model.state_dict().items()}
        for metric, extra, ema_state in ((1.0, None, None), (0.5, {"note": "x"}, ema)):
            with self.subTest(extra=extra):
                report = mgr.save_best_model_checkpoint(
                    model=model, metric_value=metric, metric_name="v", epoch=0,
                    extra=extra, ema_model_state=ema_state)
                self.assertIs(report["has_ema"], ema_state is not None)
                mgr.save_last_model_checkpoint(model=model, epoch=0, extra=extra)
                for path in (mgr.best_model_path, mgr.last_model_path):
                    stored = torch.load(path, weights_only=True)["extra"]
                    self.assertEqual(stored.get("user_extra"), extra)
                    self.assertEqual("user_extra" in stored, extra is not None)

    def test_resume_records_all_rng_states_by_default_and_says_so(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        optimizer = build_test_optimizer(model)
        with mock.patch("checkpoint_integration_hex_v3.build_resume_payload",
                        wraps=build_resume_payload) as build:
            report = mgr.save_resume(model=model, optimizer=optimizer, epoch=0)
        for name in ("include_python_rng", "include_numpy_rng", "include_torch_rng"):
            self.assertIs(build.call_args.kwargs[name], True, name)
        self.assertIs(report["requires_trusted_load"], True)
        for python_rng, numpy_rng in ((True, False), (False, True), (False, False)):
            with self.subTest(python=python_rng, numpy=numpy_rng):
                report = mgr.save_resume(model=model, optimizer=optimizer, epoch=0,
                                         include_python_rng=python_rng, include_numpy_rng=numpy_rng)
                self.assertIs(report["requires_trusted_load"], python_rng or numpy_rng)

    # -- load_best_model_checkpoint -------------------------------------------------------

    def test_best_weights_are_loaded_unless_ema_is_asked_for(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        ema = {k: v + 1 for k, v in model.state_dict().items()}
        mgr.save_best_model_checkpoint(model=model, metric_value=1.0, metric_name="v", epoch=0,
                                       ema_model_state=ema)
        for kwargs, expected, used in (({}, model.state_dict(), False),
                                       ({"use_ema_if_available": True}, ema, True)):
            with self.subTest(kwargs=kwargs):
                target = build_test_model()
                with self.assertNoLogs("checkpoint_integration_hex_v3", "WARNING"):
                    report = mgr.load_best_model_checkpoint(model=target, **kwargs)
                self.assertIs(report["used_ema"], used)
                self.assertIs(report["strict"], True)
                self.assertIs(report["has_extra"], True)
                for key, value in target.state_dict().items():
                    self.assertTrue(torch.equal(value, expected[key]), key)

    def test_best_load_is_strict_by_default_and_reports_the_difference(self) -> None:
        mgr = self._make_manager()
        AtomicCheckpointWriter.save_torch_payload_atomic(
            mgr.best_model_path, {"checkpoint_type": "best_model",
                                  "model_state_dict": {"linear.weight": torch.ones(2, 4), "x": torch.ones(1)}})
        with self.assertRaisesRegex(RuntimeError, "linear.bias"):
            mgr.load_best_model_checkpoint(model=build_test_model())
        report = mgr.load_best_model_checkpoint(model=build_test_model(), strict=False,
                                                use_ema_if_available=True)
        self.assertEqual(report["model_load_result"],
                         {"missing_keys": ["linear.bias"], "unexpected_keys": ["x"]})
        # Asked for, but the file has no EMA weights: the report must not claim them.
        self.assertIs(report["used_ema"], False)
        self.assertIs(report["has_extra"], False)

    def test_best_load_never_unpickles_objects(self) -> None:
        # test_best_model_loads_with_weights_only_true reads the file itself;
        # with weights_only=False in the manager it stayed green.
        mgr = self._make_manager()
        model = build_test_model()
        torch.save({"checkpoint_type": "best_model", "model_state_dict": model.state_dict(),
                    "extra": {"note": Fraction(1, 3)}}, mgr.best_model_path)
        with self.assertRaisesRegex(pickle.UnpicklingError, "(?i)weights.only"):
            mgr.load_best_model_checkpoint(model=model)

    def test_best_load_handles_foreign_files_as_documented(self) -> None:
        mgr = self._make_manager()
        model = build_test_model()
        with self.assertRaisesRegex(FileNotFoundError, "Best-model checkpoint not found"):
            mgr.load_best_model_checkpoint(model=model)
        torch.save([1, 2], mgr.best_model_path)
        with self.assertRaisesRegex(TypeError, "must be a dict"):
            mgr.load_best_model_checkpoint(model=model)
        torch.save({"checkpoint_type": "last_model_only", "model_state_dict": model.state_dict()},
                   mgr.best_model_path)
        with self.assertLogs("checkpoint_integration_hex_v3", "WARNING") as logs:
            mgr.load_best_model_checkpoint(model=build_test_model())
        self.assertIn("last_model_only", logs.output[0])
        torch.save(model.state_dict(), mgr.best_model_path)  # flat state dict
        target = build_test_model()
        with self.assertNoLogs("checkpoint_integration_hex_v3", "WARNING"):
            mgr.load_best_model_checkpoint(model=target)
        self.assertTrue(torch.equal(target.linear.weight, model.linear.weight))

    # -- resume: defaults, warning, restore verdicts ------------------------------------------

    def test_load_resume_defaults_reach_the_loader(self) -> None:
        mgr = self._make_manager()
        self._saved_run(mgr)
        model = build_test_model()
        with mock.patch("checkpoint_integration_hex_v3.load_resume_checkpoint",
                        wraps=load_resume_checkpoint) as load:
            mgr.load_resume(model=model, optimizer=build_test_optimizer(model))
        kwargs = load.call_args.kwargs
        self.assertEqual({k: kwargs[k] for k in ("restore_rng", "strict", "trusted")},
                         {"restore_rng": True, "strict": True, "trusted": False})

    def test_only_a_refused_best_metric_is_warned_about(self) -> None:
        def resume(root: Path) -> dict:
            model = build_test_model()
            return self._make_manager(root).load_resume(
                model=model, optimizer=build_test_optimizer(model),
                path=self.root / "resume_last.pt")

        logger_name = "checkpoint_integration_hex_v3"
        mgr = self._make_manager()
        model = build_test_model()
        mgr.save_resume(model=model, optimizer=build_test_optimizer(model), epoch=0,
                        include_python_rng=False, include_numpy_rng=False)
        with self.assertNoLogs(logger_name, "WARNING"):
            self.assertEqual(resume(self.root)["best_metric_restore_reason"], "no_best_recorded")
        self._saved_run(mgr)
        with self.assertNoLogs(logger_name, "WARNING"):
            self.assertIs(resume(self.root)["best_metric_restored"], True)
        with self.assertLogs(logger_name, "WARNING") as logs:
            report = resume(Path(self.tmpdir.name) / "empty")
        self.assertIs(report["best_metric_restored"], False)
        self.assertIn("best_checkpoint_missing", logs.output[0])

    def test_every_refused_restore_says_false_and_adopts_nothing(self) -> None:
        # The older cases compared the reason; in ten branches the verdict next
        # to it could be True without a failing test.
        mgr = self._make_manager()
        self._saved_run(mgr, 0.4)
        state = self._state(mgr)
        manifest = self._manifest()

        def pinned(payload: Any, **manifest_changes: Any) -> None:
            torch.save(payload, mgr.best_model_path)
            data = Path(mgr.best_model_path).read_bytes()
            pin = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            doc = dict(manifest, files=dict(manifest["files"], **{"best.pt": pin}), **manifest_changes)
            (self.root / GENERATION_MANIFEST_NAME).write_text(json.dumps(doc), encoding="utf-8")

        good = torch.load(mgr.best_model_path, weights_only=True)

        def extra(**changes: Any) -> dict:
            return dict(good, extra=dict(good["extra"], **changes))

        def without(key: str) -> dict:
            return dict(good, extra={k: v for k, v in good["extra"].items() if k != key})

        def verdict(record: Any, **kwargs: Any) -> tuple[bool, str]:
            fresh = self._make_manager(**kwargs)
            result = fresh._restore_best_metric(record)
            if not result[0]:
                self.assertIsNone(fresh.best_metric_value)
                self.assertIsNone(fresh.best_metric_name)
            return result

        for name, record, reason in (
            ("no record", None, "absent"),
            ("no best", dict(state, best_metric_value=None), "no_best_recorded"),
            ("mode", dict(state, best_policy_mode="max"), "policy_mode_mismatch"),
            ("nan", dict(state, best_metric_value=float("nan")), "invalid_record"),
            ("text", dict(state, best_metric_value="x"), "invalid_record"),
            ("other run", dict(state, run_id="other"), "run_id_mismatch"),
            ("other metric", dict(state, best_metric_name="w"), "metric_name_mismatch"),
            ("record better than file", dict(state, best_metric_value=0.3), "best_checkpoint_mismatch"),
        ):
            with self.subTest(record=name):
                self.assertEqual(verdict(record), (False, reason))
        self.assertEqual(self._make_manager()._restore_best_metric(state, metric_name="w"),
                         (False, "metric_name_mismatch"))
        for name, payload, reason in (
            ("other type", dict(good, checkpoint_type="last_model_only"), "best_checkpoint_mismatch"),
            ("no extra", {"checkpoint_type": "best_model"}, "best_checkpoint_unreadable"),
            ("nan metric", extra(metric_value=float("nan")), "best_checkpoint_unreadable"),
            ("no run id", without("run_id"), "run_id_mismatch"),
            ("other run id", extra(run_id="other"), "run_id_mismatch"),
            ("other metric name", extra(metric_name="w"), "metric_name_mismatch"),
            ("other mode", extra(best_policy={"mode": "max"}), "policy_mode_mismatch"),
            ("worse", extra(metric_value=0.5), "best_checkpoint_mismatch"),
        ):
            with self.subTest(payload=name):
                pinned(payload)
                self.assertEqual(verdict(state), (False, reason))
        # A record without a run id matches no file, not even one without an id.
        pinned(without("run_id"))
        self.assertEqual(verdict(dict(state, run_id=None)), (False, "run_id_mismatch"))
        # Control: the same path accepts the good payload, also without the
        # policy field that older files lack, up to exactly the size limit.
        pinned(without("best_policy"))
        size = os.path.getsize(mgr.best_model_path)
        self.assertEqual(verdict(state), (True, "restored"))
        self.assertEqual(verdict(state, max_pinned_checkpoint_bytes=size), (True, "restored"))
        self.assertEqual(verdict(state, max_pinned_checkpoint_bytes=size - 1),
                         (False, "best_checkpoint_too_large"))
        # Longer or shorter than pinned is a digest mismatch, not "too large".
        data = Path(mgr.best_model_path).read_bytes()
        for changed in (data + b"x", data[:-1]):
            Path(mgr.best_model_path).write_bytes(changed)
            self.assertEqual(verdict(state, max_pinned_checkpoint_bytes=size),
                             (False, "best_checkpoint_digest_mismatch"))

    def test_equal_best_is_restored_in_max_mode_too(self) -> None:
        policy = BestCheckpointPolicy(mode="max")
        mgr = self._make_manager(best_policy=policy)
        self._saved_run(mgr, 0.4)
        self.assertEqual(self._make_manager(best_policy=policy)._restore_best_metric(self._state(mgr)),
                         (True, "restored"))

    def test_correctly_pinned_best_is_still_loaded_weights_only(self) -> None:
        # The pin proves who wrote the bytes, not that unpickling them is safe.
        mgr = self._make_manager()
        self._saved_run(mgr)
        with mock.patch("checkpoint_integration_hex_v3.torch.load", wraps=torch.load) as load:
            self.assertEqual(self._make_manager()._restore_best_metric(self._state(mgr)),
                             (True, "restored"))
        modes = [c.kwargs["weights_only"] for c in load.call_args_list]
        self.assertEqual(set(modes), {True})

    def test_warmstart_defaults_reach_the_loader(self) -> None:
        mgr = self._make_manager()
        with mock.patch("checkpoint_integration_hex_v3.load_partial_checkpoint",
                        return_value={"ok": 1}) as load:
            self.assertEqual(mgr.load_warmstart(model=build_test_model(), checkpoint_path="p"), {"ok": 1})
        kwargs = load.call_args.kwargs
        self.assertEqual(
            {k: kwargs[k] for k in ("allow_dtype_mismatch", "strict", "skip_shape_mismatch")},
            {"allow_dtype_mismatch": True, "strict": False, "skip_shape_mismatch": False})


if __name__ == "__main__":
    unittest.main()
