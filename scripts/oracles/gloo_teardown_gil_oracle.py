#!/usr/bin/env python3
"""Does ending a gloo group hang? torch's destroy_process_group() against close_process_group().

Contract: spec/DDP_RUNNER_v1.md section 9.

Cause: a gloo worker frees the tensors of a finished collective and needs the GIL for a tensor that Python has
dropped; the destructor of the group waits for the worker. If the last reference to the group is dropped with the
GIL held, neither goes on, and no timeout applies.

One process, one gloo group of world size 1 per cycle: open, broadcast a tensor that nothing keeps, close. To make
the rare order likely, the process stays on one CPU, the gloo threads run at nice 19 and Python does not hand the
GIL over by itself. The rates therefore say nothing about a normal run; only "hangs" against "does not" counts.

  torch            destroy_process_group()
  torch_outlived   the same, a DistributedDataParallel model outlives the group
  closed           close_process_group()
  closed_outlived  the same, a DistributedDataParallel model outlives the group

PASS: no "closed" case hangs and "torch_outlived" does (else the run shows nothing). Linux only.
Usage: python scripts/oracles/gloo_teardown_gil_oracle.py [--seconds 25] [--out JSON]
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TOOLKIT = Path(__file__).resolve().parents[2] / "src" / "toolkit"
CASES = ("torch", "torch_outlived", "closed", "closed_outlived")
STALL_S = 8.0  # a cycle takes about 0.02 s


def cycles(case: str, seconds: float, cpu: int) -> None:
    sys.path.insert(0, str(TOOLKIT))
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    import ddp_hex_v3 as ddp

    torch.set_num_threads(1)
    sys.setswitchinterval(1000.0)
    os.sched_setaffinity(0, {cpu})

    def cycle(rendezvous: Path) -> None:
        ddp._CLOSED_BACKENDS.clear()  # of the cycle before, or the threads pile up
        dist.init_process_group("gloo", init_method=rendezvous.as_uri(), rank=0, world_size=1)
        for thread in os.listdir("/proc/self/task"):
            if int(thread) != os.getpid():
                os.setpriority(os.PRIO_PROCESS, int(thread), 19)
        model = DistributedDataParallel(torch.nn.Linear(4, 4)) if case.endswith("outlived") else None
        dist.broadcast(torch.ones(4), 0)
        (ddp.close_process_group if case.startswith("closed") else dist.destroy_process_group)()
        del model

    end, done = time.monotonic() + seconds, 0
    with tempfile.TemporaryDirectory() as tmp:
        while time.monotonic() < end:
            faulthandler.dump_traceback_later(STALL_S, exit=True)
            cycle(Path(tmp, f"r{done}"))
            done += 1
            print(done, flush=True)
    faulthandler.cancel_dump_traceback_later()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=25.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--cpu", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        cycles(args.case, args.seconds, args.cpu)
        return 0
    if not sys.platform.startswith("linux"):
        print("[GLOO-TEARDOWN] Linux only")
        return 2
    cpus = sorted(os.sched_getaffinity(0))
    jobs = {case: subprocess.Popen(
        [sys.executable, __file__, "--case", case, "--seconds", str(args.seconds), "--cpu", str(cpus[i % len(cpus)])],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for i, case in enumerate(CASES)}
    rows = {}
    for case, job in jobs.items():
        out, err = job.communicate()
        hangs = job.returncode != 0 and "Timeout (" in err
        if job.returncode != 0 and not hangs:
            print(err, file=sys.stderr)
        rows[case] = {"cycles_completed": len(out.split()), "hangs": hangs, "exit_code": job.returncode}
    import torch

    ok = (all(rows[c]["exit_code"] == 0 and rows[c]["cycles_completed"] > 0 for c in ("closed", "closed_outlived"))
          and rows["torch_outlived"]["hangs"])
    report = {"schema": "hexantk_gloo_teardown_v1", "torch": torch.__version__, "python": platform.python_version(),
              "machine": platform.machine(), "seconds": args.seconds, "cases": rows, "passed": ok}
    text = json.dumps(report, indent=1) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    print(f"[GLOO-TEARDOWN] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
