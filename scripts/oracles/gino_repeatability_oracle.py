#!/usr/bin/env python3
"""Does the pinned GINO compute the same bits twice on this machine, and if not, which operation differs?

    python scripts/oracles/gino_repeatability_oracle.py [--output FILE.json]

Synthetic standard-normal tensors only. Every variant is a fresh process (MKL and OpenMP read their
environment once). In it, each probe computes the same thing ``--repeats`` times (the training probe
three times) from the same input values, freshly allocated each time, and labels the results: "AAAAAA"
is the same bits every time, "ABBBBB" a first call that differs, "ABACBA" no pattern:

- single operations of GINO (FFT, complex and real matrix products, GELU, sums over neighbours,
  the gradient of indexing);
- one forward pass, and the gradients of one step, of a registered configuration;
- the weights after five Adam steps.

The oracle measures; it has no pass or fail (exit 0). ``spec/PHASE1_RUN_v1.md``
section 6a says what follows from it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
VARIANTS = {
    "4 threads": {"threads": 4},
    "4 threads, deterministic (as the Phase 1 program trains)": {"threads": 4, "deterministic": 1},
    "4 threads, MKL_CBWR=COMPATIBLE": {"threads": 4, "MKL_CBWR": "COMPATIBLE"},
    "1 thread": {"threads": 1},
}


def _child(threads: int, repeats: int, deterministic: bool) -> dict:
    sys.path.insert(0, str(_ROOT / "src" / "toolkit"))
    import torch

    import phase1_run_hex_v3 as run
    from gino_training_hex_v3 import GinoRunnerModule
    from hex_fv_solver_hex_v3 import triangle_hex_lattice

    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)
    padding = []  # moves later allocations, as a training run does

    def digest(tensors) -> str:
        h = hashlib.sha256()
        for t in tensors:
            t = t.detach().contiguous()
            h.update((torch.view_as_real(t) if t.is_complex() else t).numpy().tobytes())
        return h.hexdigest()

    def distinct(compute, times: int = repeats) -> str:
        seen: dict = {}
        labels = ""
        for i in range(times):
            padding.append(torch.empty(1 + 37 * i))
            labels += seen.setdefault(digest(compute()), chr(ord("A") + len(seen)))
        return labels

    def normal(*shape, seed=0, dtype=torch.float32):
        return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)

    grid, spectrum = (10, 32, 24, 24), (10, 32, 9, 5)
    index = torch.randint(0, 465, (6000,), generator=torch.Generator().manual_seed(1))
    def gathered():
        x = torch.zeros(465, 64, requires_grad=True)
        (x[index] * normal(6000, 64)).sum().backward()
        return [x.grad]

    out = {
        "gradient of indexing": distinct(gathered),
        "rfft2": distinct(lambda: [torch.fft.rfftn(normal(*grid), dim=(-2, -1), norm="forward")]),
        "irfft2": distinct(lambda: [torch.fft.irfftn(torch.fft.rfftn(normal(*grid), dim=(-2, -1)), dim=(-2, -1))]),
        "complex einsum": distinct(lambda: [torch.einsum(
            "bixy,ioxy->boxy", normal(*spectrum, dtype=torch.complex64),
            normal(32, 32, 9, 5, seed=1, dtype=torch.complex64))]),
        "matmul": distinct(lambda: [normal(6000, 64) @ normal(64, 64, seed=1)]),
        "conv1d": distinct(lambda: [torch.nn.functional.conv1d(normal(10, 32, 576), normal(32, 32, 1, seed=1))]),
        "gelu": distinct(lambda: [torch.nn.functional.gelu(normal(10, 32, 576))]),
        "sin": distinct(lambda: [torch.sin(normal(6000, 64))]),
        "index_add": distinct(lambda: [torch.zeros(465, 64).index_add(0, index, normal(6000, 64))]),
        "sum": distinct(lambda: [normal(10, 32, 576).sum(dim=-1)]),
    }
    lattice = triangle_hex_lattice(32)
    config = run.REGISTERED_GRID[0].gino_config()

    def build():
        torch.manual_seed(0)
        return GinoRunnerModule(config, lattice)

    model = build()

    def gradients():
        model.zero_grad(set_to_none=True)
        model(normal(10, lattice.num_nodes)).square().mean().backward()
        return [p.grad for p in model.parameters() if p.grad is not None]

    def train():
        fresh = build()
        optimizer = torch.optim.Adam(fresh.parameters(), lr=1e-3)
        for step in range(5):
            optimizer.zero_grad(set_to_none=True)
            (fresh(normal(10, lattice.num_nodes, seed=step)) - normal(10, lattice.num_nodes, seed=100 + step)
             ).square().mean().backward()
            optimizer.step()
        return list(fresh.state_dict().values())

    out["GINO forward"] = distinct(lambda: [model(normal(10, lattice.num_nodes))])
    out["GINO gradients"] = distinct(gradients)
    out["GINO weights after 5 steps"] = distinct(train, 3)
    out["_process"] = {"torch": torch.__version__, "mkl": torch.backends.mkl.is_available(),
                       "mkldnn": torch.backends.mkldnn.is_available(), "cpu_capability":
                       torch.backends.cpu.get_cpu_capability()}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--child", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--deterministic", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.child:
        print(json.dumps(_child(args.child, args.repeats, args.deterministic)))
        return 0
    results = {}
    for name, settings in VARIANTS.items():
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MKL_", "OMP_"))}
        env.update({k: str(settings["threads"]) for k in _THREADS})
        env.update({k: v for k, v in settings.items() if k not in ("threads", "deterministic")})
        command = [sys.executable, __file__, "--child", str(settings["threads"]), "--repeats", str(args.repeats)]
        command += ["--deterministic"] * settings.get("deterministic", 0)
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
        if done.returncode:
            raise RuntimeError(f"{name}: {done.stderr[-2000:]}")
        results[name] = json.loads(done.stdout.splitlines()[-1])
        print(name, json.dumps(results[name]), flush=True)
    body = {"schema": "hexantk_gino_repeatability_v1", "platform": platform.platform(),
            "cpu": platform.processor(), "cpu_count": os.cpu_count(), "python": platform.python_version(),
            "repeats": args.repeats, "results": results}
    if args.output:
        args.output.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
