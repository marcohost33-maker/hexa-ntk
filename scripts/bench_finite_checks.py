#!/usr/bin/env python3
"""Cost of the runner's finiteness checks against a full training step (CPU).

Measures, for float32 and float16 weights of an MLP (50 x Linear(458, 458),
10.5M parameters, the reference model of spec/DDP_RUNNER_v1.md section 3.7):

* one training step (forward, backward, Adam step) at batch 64,
* ``_check_parameters_finite`` (every applied step),
* ``_check_optimizer_state_finite`` (every applied step; reads the state only
  with float16 parameters, issue #133),
* ``_check_resumed_state_finite`` (once per resume, every dtype),
* two alternative formulations of the same exact test, to justify the chosen
  one: per tensor ``torch.isfinite(t).all()`` and ``torch.isfinite(torch.cat)``.
* one EMA update (``ema_hex_v3.create_ema_model``, use_buffers=True, with the
  exact handling of infinite buffer entries) against the plain torch
  ``AveragedModel`` + ``get_ema_multi_avg_fn``; the model carries one causal
  -inf mask buffer (458 x 458) so the wrapper has an infinite buffer to treat.

Prints one JSON object: medians and interquartile ranges in milliseconds over
``--reps`` timed calls after ``--warmup`` untimed ones, and each check as a
share of the median step. Timings are machine dependent; the JSON carries the
torch version, thread count and platform. No accuracy claim is made.

Usage: python scripts/bench_finite_checks.py [--reps 30] [--warmup 3] [--threads 4]
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "toolkit"))
from ema_hex_v3 import create_ema_model  # noqa: E402
from runner_hex_v3 import HexTrainingRunner, RunnerConfig  # noqa: E402

WIDTH, DEPTH, BATCH = 458, 50, 64


class _Zeros(Dataset):
    def __len__(self) -> int:
        return 2

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return {"input": torch.zeros(WIDTH), "target": torch.zeros(WIDTH)}


def _timed(fn: Callable[[], object], reps: int, warmup: int) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    samples: List[float] = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e3)
    q1, _, q3 = statistics.quantiles(samples, n=4)
    return {"median_ms": round(statistics.median(samples), 4), "iqr_ms": round(q3 - q1, 4)}


def _measure(dtype: torch.dtype, reps: int, warmup: int) -> Dict[str, object]:
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Linear(WIDTH, WIDTH) for _ in range(DEPTH)])
    with torch.no_grad():  # gain ~1 per layer: activations stay O(1) through all 50 layers
        for layer in model:
            layer.weight.normal_(0.0, WIDTH ** -0.5)
            layer.bias.zero_()
    model.register_buffer("mask", torch.triu(torch.full((WIDTH, WIDTH), -float("inf")), diagonal=1))
    model.to(dtype)
    # eps 1e-4: Adam's default 1e-8 rounds to 0 in float16 and a zero gradient
    # entry gives 0/0 = NaN (measured, spec section 3.7)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-4)
    x = torch.randn(BATCH, WIDTH, dtype=dtype)
    with tempfile.TemporaryDirectory() as tmp:
        runner = HexTrainingRunner(
            RunnerConfig(output_dir=tmp, num_epochs=1, use_ema=False, log_every_n_steps=0),
            model, optimizer, DataLoader(_Zeros()), DataLoader(_Zeros()), device="cpu",
        )

        def step() -> None:
            optimizer.zero_grad(set_to_none=True)
            model(x).float().square().mean().backward()
            optimizer.step()

        step()  # creates the optimizer state
        # sanity: a benchmark on a dead or overflowing network times the wrong arithmetic
        # (a first version scaled the weights by 0.05: activations underflowed, float32 ran
        # on denormals at 8x the step time, float16 on exact zeros)
        out = model(x).float()
        grads = [p.grad for p in model.parameters()]
        sanity = {
            "output_rms": float(out.square().mean().sqrt()),
            "grads_finite": all(bool(torch.isfinite(g).all()) for g in grads),
            "grads_nonzero": all(bool(g.ne(0).any()) for g in grads),
        }
        if not (sanity["grads_finite"] and sanity["grads_nonzero"] and 1e-3 < sanity["output_rms"] < 1e3):
            raise RuntimeError(f"benchmark network is degenerate for {dtype}: {sanity}")
        params = [p.detach() for p in model.parameters()]
        ema = create_ema_model(model, decay=0.999)
        ema_torch = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999), use_buffers=True)
        ema.update_parameters(model)  # the first update only copies
        ema_torch.update_parameters(model)
        states = [t for _, _, t in runner._optimizer_state_entries()]
        timings = {
            "train_step": _timed(step, reps, warmup),
            "check_parameters": _timed(runner._check_parameters_finite, reps, warmup),
            "check_optimizer_state": _timed(runner._check_optimizer_state_finite, reps, warmup),
            "check_resumed_state": _timed(lambda: runner._check_resumed_state_finite(Path(tmp)), reps, warmup),
            "alt_state_isfinite_per_tensor": _timed(
                lambda: all(bool(torch.isfinite(t).all()) for t in states), reps, warmup),
            "alt_state_isfinite_cat": _timed(
                lambda: bool(torch.isfinite(torch.cat([t.reshape(-1) for t in states])).all()), reps, warmup),
            "ema_update": _timed(lambda: ema.update_parameters(model), reps, warmup),
            "ema_update_torch_plain": _timed(lambda: ema_torch.update_parameters(model), reps, warmup),
        }
        sanity["ema_mask_kept"] = bool(torch.equal(ema.module.mask, model.mask))
        sanity["ema_torch_mask_nan"] = bool(torch.isnan(ema_torch.module.mask).any())
    base = timings["train_step"]["median_ms"]
    return {
        "dtype": str(dtype).replace("torch.", ""),
        "sanity": sanity,
        "parameters": sum(p.numel() for p in params),
        "state_tensors": len(states),
        "state_elements": sum(t.numel() for t in states),
        "timings": timings,
        "share_of_step": {k: round(v["median_ms"] / base, 4) for k, v in timings.items() if k != "train_step"},
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.reps < 4 or args.warmup < 0 or args.threads < 1:
        parser.error("--reps must be >= 4, --warmup >= 0, --threads >= 1")
    logging.disable(logging.CRITICAL)
    torch.set_num_threads(args.threads)
    flush = torch.set_flush_denormal(True)  # denormals would time the FPU's slow path, not the checks
    report = {
        "schema": "hexantk/bench-finite-checks/v2",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "flush_denormal": flush,
        "reps": args.reps,
        "warmup": args.warmup,
        "model": f"{DEPTH} x Linear({WIDTH}, {WIDTH}), Adam, batch {BATCH}, CPU",
        "results": [_measure(dtype, args.reps, args.warmup) for dtype in (torch.float32, torch.float16)],
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
