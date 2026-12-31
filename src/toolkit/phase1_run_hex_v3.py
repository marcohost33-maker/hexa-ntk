"""
phase1_run_hex_v3.py
====================
Runs Phase 1 from the data to the decision records, in the order the
preregistration fixes. Contract: ``spec/PHASE1_RUN_v1.md``.

Every part existed on its own (training: ``gino_training_hex_v3``; timing,
curves, rules, manifest: ``phase1_protocol_hex_v3``; metrics:
``heat_operator_task_hex_v3``; audit: ``spectral_audit_hex_v3``). Nothing
connected them, so the order, the "exactly once" of the test sets, the budget
and the resume after a crash were left to whoever runs it by hand.

Two modes:

- ``"registered"``: the plan of ``spec/PREREGISTRATION_PHASE1_v1.md`` and
  nothing else. ``preflight`` refuses it while the text is a DRAFT, on another
  machine or library version, with a dirty work tree, with other thread counts
  or with a radius graph that flips between float32 and float64;
- ``"rehearsal"``: the same code on synthetic standard-normal tensors
  (preregistration lines 14-15). No model sees T1 data. Every file it writes is
  marked, and no verdict is written: a rehearsal must not be mistaken for a result.

State lives in one run directory: ``plan.json`` (frozen), ``ledger.jsonl``
(append-only, what started when), ``steps/*.json`` (one write-once file per
finished step), ``work/`` (checkpoints), ``weights/``. A second start continues
after the last finished step; a finished step is never computed again.
"""
from __future__ import annotations

__all__ = [
    "BudgetExhausted",
    "GridEntry",
    "Phase1Plan",
    "Phase1Run",
    "Phase1RunError",
    "REGISTERED_GRID",
    "REGISTERED_MACHINE",
    "SyntheticData",
    "T1Data",
    "TORUS_REFERENCES",
    "environment_record",
    "power_source",
    "preflight",
    "registered_plan",
    "rehearsal_plan",
    "run_status",
    "stored_step_names",
]

import contextlib
import ctypes
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

import phase1_protocol_hex_v3 as pp
from checkpoint_integration_hex_v3 import retry_sharing_violation
from dataset_split_hex_v3 import split_dataset_by_trajectory
from gino_adapter_hex_v3 import GinoPhase1Config
from gino_training_hex_v3 import (
    GinoRunnerModule,
    Phase1TrainingRecipe,
    RunnerPairDataset,
    build_phase1_runner,
    mean_rel_l2,
    phase1_config_digest,
)
from heat_operator_task_hex_v3 import (
    HeatOperatorDataset,
    HeatOperatorTaskConfig,
    evaluate_predictions,
    generate_dataset,
    mechanistic_baseline,
    verify_dataset,
)
from hex_fv_solver_hex_v3 import HexLattice, torus_hex_lattice, triangle_hex_lattice
from linear_baseline_hex_v3 import PODRidgeBaseline
from runner_hex_v3 import ConsecutiveSkipsError, NonFiniteParameterError
from spectral_audit_hex_v3 import heat_mode_matrix, input_jacobian_spectrum, semigroup_response

_ROOT = Path(__file__).resolve().parents[2]
_STEP_SCHEMA = "hexantk_phase1_step_v1"
_PLAN_SCHEMA = "hexantk_phase1_plan_v1"
_TRAIN_N = 32
_DATASET_SEED = 1
_SPLIT_SEED = 0
_VAL_FRACTION = 0.1
# Test predictions use small batches: a batch of 100 at N = 128 needs about 3 GiB.
_EVAL_BATCH = 10
_DRIFT_SAMPLES = 10
# A registered run writes well under 1 GB (weights of 7 MB, a few checkpoints for each of 13 trainings).
_MIN_FREE_BYTES = 5 * 10 ** 9
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
# Ids outside every registered range: solver-only input of a rehearsal's exact-start curve.
_PILOT_FIRST_ID = 900_000


class Phase1RunError(RuntimeError):
    """The run must not start or continue; nothing was computed after the check that failed."""


class BudgetExhausted(RuntimeError):
    """The wall-clock budget of a phase ran out: the run stops and is reported as incomplete."""


class _NonFiniteLoss(ArithmeticError):
    """A training or validation loss was NaN or infinite."""


# ------------------------------------------------------------------
# Plan
# ------------------------------------------------------------------


@dataclass(frozen=True)
class GridEntry:
    name: str
    width: int
    latent: int
    n_modes: int
    learning_rate: float
    n_layers: int = 4
    radius_factor: float = 1.5

    def gino_config(self) -> GinoPhase1Config:
        return GinoPhase1Config(latent_resolution=self.latent, n_modes=self.n_modes, hidden_channels=self.width,
                                n_layers=self.n_layers, radius_factor=self.radius_factor)


#: Preregistration section 8, D4 grid G1-G8 (candidate of 2026-10-29, accepted 2026-12-29).
REGISTERED_GRID: Tuple[GridEntry, ...] = tuple(
    GridEntry(f"G{i}", width, latent, {16: 6, 24: 9}[latent], lr)
    for i, (width, latent, lr) in enumerate(
        ((w, r, lr) for w in (32, 64) for r in (16, 24) for lr in (1e-3, 3e-4)), 1)
)

#: Preregistration section 8, D5 machine table: what this process can read about itself.
REGISTERED_MACHINE: Mapping[str, Any] = {
    "cpu": "Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz",
    "cpu_count": 8,
    "os": "Windows 10.0.26200",
    "python": "3.12.10",
    "torch": "2.6.0+cpu",
    "neuraloperator": "2.0.0",
    "numpy": "2.5.3",
    "threads": 4,
    "cuda": False,
}

#: Preregistration section 2: mean rel_l2 of exact heat flow with another boundary on the torus test
#: distribution. Reported next to the torus result; references, no thresholds.
TORUS_REFERENCES: Mapping[str, float] = {"zero_boundary_values": 0.543, "no_flux": 0.341}

_REGISTERED_PAIRS: Tuple[Tuple[str, int], ...] = tuple(
    (name, n) for name, (_, lattices, _) in pp.PREREGISTERED_TEST_SETS.items() for n in lattices)


@dataclass(frozen=True)
class Phase1Plan:
    """Everything that decides what is computed. ``mode="registered"`` admits one plan only."""

    mode: str
    grid: Tuple[GridEntry, ...] = REGISTERED_GRID
    epochs: int = 50
    batch_size: int = 10
    selection_seed: int = 0
    final_seeds: Tuple[int, ...] = pp.PREREGISTERED_TRAINING_SEEDS
    train_pool: int = 2000
    pairs: Tuple[Tuple[str, int], ...] = _REGISTERED_PAIRS
    test_samples: int = pp.PREREGISTERED_TEST_SAMPLES
    timed_samples: int = pp.PREREGISTERED_TIMED_SAMPLES
    steps_grid: Tuple[int, ...] = pp._DEFAULT_STEPS_GRID
    throughput_batch: int = 100
    audit_samples: int = 8
    threads: int = 4
    training_budget_s: float = 72.0 * 3600.0
    measurement_budget_s: float = 24.0 * 3600.0

    def __post_init__(self) -> None:
        # type: a subclass of str can answer every comparison below as it likes.
        if type(self.mode) is not str or self.mode not in ("registered", "rehearsal"):
            raise ValueError("mode must be 'registered' or 'rehearsal'")
        # The defaults are the preregistration; a registered plan has no other value anywhere.
        changed = [f.name for f in dataclasses.fields(self) if f.name != "mode" and getattr(self, f.name) != f.default]
        if self.mode == "registered" and changed:
            raise ValueError(f"a registered plan may not differ from the preregistration, changed: {changed}")
        if len({g.name for g in self.grid}) != len(self.grid) or not self.grid:
            raise ValueError("grid needs entries with distinct names")
        if not self.final_seeds or len(set(self.final_seeds)) != len(self.final_seeds):
            raise ValueError("final_seeds needs distinct seeds")
        if not self.pairs or len(set(self.pairs)) != len(self.pairs) or not set(self.pairs) <= set(_REGISTERED_PAIRS):
            raise ValueError(f"pairs must be distinct members of {_REGISTERED_PAIRS}")
        if not 1 <= self.timed_samples <= self.test_samples <= pp.PREREGISTERED_TEST_SAMPLES:
            raise ValueError("1 <= timed_samples <= test_samples <= 500 is required")
        if not 1 <= self.throughput_batch or not 0 <= self.audit_samples <= self.test_samples:
            raise ValueError("throughput_batch must be >= 1 and audit_samples within the test samples")
        if not 10 <= self.train_pool <= 2000:
            raise ValueError("train_pool must be in 10..2000")

    def recipe(self, entry: GridEntry, seed: int) -> Phase1TrainingRecipe:
        return Phase1TrainingRecipe(epochs=self.epochs, learning_rate=entry.learning_rate,
                                    batch_size=self.batch_size, seed=seed)

    def step_names(self) -> List[str]:
        """Every step of a complete run, in the order of ``Phase1Run._stages``."""
        keys = [f"{t}_n{n}" for t, n in self.pairs]
        seeds = [f"seed{s}" for s in self.final_seeds]
        return (["data", *(f"train/{g.name}" for g in self.grid), "selection", *(f"train/final_{s}" for s in seeds),
                 *(f"test/{k}_{s}" for k in keys for s in seeds),
                 *(f"{kind}/{k}" for k in keys for kind in ("latency", "baseline", "comparator", "latency_after")),
                 "manifest", *(f"decision/{k}" for k in keys),
                 *(["ood_loss"] if ("id", _TRAIN_N) in self.pairs and len(self.pairs) > 1 else []),
                 *(name for k in keys for name in (f"throughput/{k}", f"audit_baseline/{k}",
                                                   *(f"audit/{k}_{s}" for s in seeds))),
                 *(f"upper_bound/{k}" for k in keys), "finished"])

    def test_ids(self, test_set: str) -> List[int]:
        return list(pp.PREREGISTERED_TEST_SETS[test_set][2])[:self.test_samples]

    @property
    def decision_shaped(self) -> bool:
        """Whether the evidence has the shapes ``decide_preregistered`` accepts."""
        return (self.test_samples == pp.PREREGISTERED_TEST_SAMPLES and self.steps_grid == pp._DEFAULT_STEPS_GRID
                and self.timed_samples == pp.PREREGISTERED_TIMED_SAMPLES
                and self.final_seeds == pp.PREREGISTERED_TRAINING_SEEDS)

    def canonical(self) -> Dict[str, Any]:
        out = json.loads(json.dumps(dataclasses.asdict(self), allow_nan=False))
        for entry, row in zip(self.grid, out["grid"]):
            row["gino_config_sha256"] = entry.gino_config().digest()
        return out


def registered_plan() -> Phase1Plan:
    """The one plan of the preregistration (sections 2-5 and the decisions of 2026-12-29)."""
    return Phase1Plan(mode="registered")


def rehearsal_plan(scale: str = "tiny", *, max_n: int = 128) -> Phase1Plan:
    """A plan for synthetic data. ``tiny``: every stage on few samples, minutes at ``max_n = 32``.
    ``full``: the registered shapes of the measurement stage (its cost on this machine), training cut
    to one epoch on 100 samples."""
    pairs = tuple(p for p in _REGISTERED_PAIRS if p[1] <= max_n)
    if scale == "tiny":
        small = tuple(dataclasses.replace(g, width=8, n_layers=1) for g in REGISTERED_GRID[:4:3])
        return Phase1Plan(mode="rehearsal", grid=small, epochs=2, train_pool=40, final_seeds=(0, 1),
                          pairs=pairs, test_samples=6, timed_samples=2,
                          steps_grid=(1, 2, 4), throughput_batch=3, audit_samples=1)
    if scale == "full":
        return Phase1Plan(mode="rehearsal", grid=REGISTERED_GRID, epochs=1, train_pool=100, pairs=pairs)
    raise ValueError("scale must be 'tiny' or 'full'")


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------


def _domain(test_set: str) -> str:
    return pp._LATTICE_DOMAIN[pp.PREREGISTERED_TEST_SETS[test_set][0]]


def _lattice(domain: str, n: int) -> HexLattice:
    return triangle_hex_lattice(n) if domain == "triangle_dirichlet" else torus_hex_lattice(n)


class T1Data:
    """The registered data. ``fields`` makes them under an approved text only, whoever asks and in whatever
    mode; ``verify`` refuses a set that ``verify_dataset`` does not confirm."""

    kind = "t1"

    def fields(self, domain: str, n: int, sample_ids: List[int]) -> Dict[str, Any]:
        problems = _approval_problems()
        if problems:
            raise Phase1RunError("T1 data are refused:\n- " + "\n- ".join(problems))
        config = HeatOperatorTaskConfig(domain=domain)
        return generate_dataset(config, n=n, sample_ids=sample_ids, dataset_seed=_DATASET_SEED)

    def verify(self, data: Dict[str, Any]) -> Dict[str, Any]:
        report = verify_dataset(data["manifest"], data)
        if report["integrity"] is not True or report["reproducible"] is not True:
            raise Phase1RunError(f"verify_dataset does not confirm the data (preregistration section 2): {report}")
        return {k: report[k] for k in ("integrity", "reproducible", "bitwise_identical")}

    def digest(self, data: Dict[str, Any]) -> str:
        return data["manifest"]["dataset_sha256"]


class SyntheticData:
    """Standard-normal inputs and independent standard-normal targets: nothing of T1 to learn."""

    kind = "synthetic-standard-normal"

    def fields(self, domain: str, n: int, sample_ids: List[int]) -> Dict[str, Any]:
        lattice = _lattice(domain, n)
        rows = [np.random.default_rng([20261230, len(domain), n, sid]).standard_normal((2, lattice.num_nodes))
                for sid in sample_ids]
        return {"lattice": lattice, "sample_ids": np.asarray(sample_ids, dtype=np.int64),
                "u0": np.stack([r[0] for r in rows]), "uT": np.stack([r[1] for r in rows]), "coefficients": None}

    def verify(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {"synthetic": True}

    def digest(self, data: Dict[str, Any]) -> str:
        h = hashlib.sha256(b"hexantk phase1 rehearsal, synthetic standard-normal\n")
        for part in (data["sample_ids"].astype("<i8"), data["u0"].astype("<f8"), data["uT"].astype("<f8")):
            h.update(repr(part.shape).encode("ascii") + part.tobytes())
        return h.hexdigest()


# ------------------------------------------------------------------
# Environment and preflight
# ------------------------------------------------------------------


def _cpu_name() -> str:
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return " ".join(str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).split())
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return " ".join(line.split(":", 1)[1].split())
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment_record() -> Dict[str, Any]:
    """Machine, versions and thread settings of this process, as the run records them."""
    try:
        backend = importlib.metadata.version("neuraloperator")
    except importlib.metadata.PackageNotFoundError:
        backend = "absent"
    return {
        "cpu": _cpu_name(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
        "os": f"{platform.system()} {platform.version()}",
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__),
        "neuraloperator": backend, "cuda": bool(torch.cuda.is_available()), "threads": torch.get_num_threads(),
        # torch.set_num_threads does not reach NumPy's OpenBLAS (measured 2026-12-30), and the
        # baseline is NumPy: the two follow one thread policy only through these variables.
        "thread_env": {name: os.environ.get(name) for name in _THREAD_VARIABLES},
    }


def power_source() -> str:
    """``"ac"``, ``"battery"`` or ``"unknown"`` (a desktop, a container, a machine that does not say)."""
    if sys.platform == "win32":
        status = (ctypes.c_ubyte * 12)()  # SYSTEM_POWER_STATUS; the first byte is ACLineStatus
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return "unknown"
        return {0: "battery", 1: "ac"}.get(status[0], "unknown")
    online = []
    for supply in Path("/sys/class/power_supply").glob("*"):
        try:
            if (supply / "type").read_text().strip() == "Mains":
                online.append((supply / "online").read_text().strip())
        except OSError:
            continue
    return "unknown" if not online else "ac" if "1" in online else "battery"


@contextlib.contextmanager
def _keep_awake() -> Iterator[bool]:
    """Windows: no idle sleep while the run works. Yields whether that is in force.

    The budget is calendar time, so a laptop that falls asleep loses it. A closed lid, the power
    button and an update restart are the user's settings and are not covered.
    """
    if sys.platform != "win32":
        yield False
        return
    call = ctypes.windll.kernel32.SetThreadExecutionState
    call.argtypes, call.restype = [ctypes.c_uint], ctypes.c_uint
    active = call(0x80000001) != 0  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    try:
        yield active
    finally:
        call(0x80000000)  # ES_CONTINUOUS alone clears the request


def _sources_pin(path: Path) -> Optional[str]:
    """The 16-hex prefix in the last SOURCES.md row of ``path``; None without a row."""
    pin = None
    for line in (_ROOT / "SOURCES.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"[0-9A-F]{16}", cells[0]) and cells[2] == "spec" \
                and re.search(rf"(^|[ /\\]){re.escape(path.name)}(\s*\(.*\))?$", cells[3]):
            pin = cells[0].lower()
    return pin


def _approval_problems() -> List[str]:
    """Why the preregistration is not approved (empty: it is): its status line and its SOURCES.md pin."""
    problems = []
    try:
        status = pp.preregistration_status()
    except pp.DecisionProvenanceError as exc:
        status = f"unreadable ({exc})"
    if not pp.is_approved(status):
        problems.append(f"the preregistration is not approved: status {status}")
    pin = _sources_pin(pp._PREREGISTRATION_FILE)
    if pin is None or not pp.file_sha256(pp._PREREGISTRATION_FILE).startswith(pin):
        problems.append(f"SOURCES.md does not pin this version of {pp._PREREGISTRATION_FILE.name}")
    return problems


def preflight(
    plan: Phase1Plan,
    environment: Mapping[str, Any],
    revision: Mapping[str, Any],
    radius_flips: Optional[Callable[[GinoPhase1Config, str, int], int]],
) -> List[str]:
    """Every reason why this run must not start (empty: it may). Reads only; changes nothing.

    A rehearsal has no conditions on the machine. ``radius_flips(config, domain, n)`` counts the
    edges in which the backend's float32 and float64 neighbour graphs differ.
    """
    if plan.mode == "rehearsal":
        return []
    problems = _approval_problems()
    if revision["worktree_dirty"]:
        problems.append("the git work tree is dirty: git_sha would not name the code that runs")
    for key, expected in REGISTERED_MACHINE.items():
        if environment.get(key) != expected:
            problems.append(f"D5 {key}: registered {expected!r}, here {environment.get(key)!r}")
    if environment.get("power") == "battery":
        problems.append("the machine runs on battery: its clock rate, and with it every latency, differs")
    if environment.get("disk_free_bytes", _MIN_FREE_BYTES) < _MIN_FREE_BYTES:
        problems.append(f"only {environment['disk_free_bytes'] / 1e9:.1f} GB are free on the disk of the run "
                        f"directory, {_MIN_FREE_BYTES / 1e9:.0f} GB are required")
    for name, value in environment["thread_env"].items():
        if value != str(plan.threads):
            problems.append(f"{name} must be {plan.threads} before NumPy is imported, is {value!r}")
    if radius_flips is None:
        problems.append("no radius survey was given (0 flips are required before the first fit)")
    else:
        for config in {g.gino_config().latent_resolution: g.gino_config() for g in plan.grid}.values():
            for test_set, n in plan.pairs:
                flips = radius_flips(config, _domain(test_set), n)
                if flips != 0:
                    problems.append(f"radius graph: {flips} flips for latent {config.latent_resolution} on "
                                    f"{test_set} N={n}")
    return problems


# ------------------------------------------------------------------
# Run directory: frozen plan, ledger, write-once steps
# ------------------------------------------------------------------


def _publish(path: Path, data: bytes) -> None:
    """Write-once: complete bytes under a temporary name, then the final name. Never replaces a file."""
    if path.exists():
        raise Phase1RunError(f"{path} exists; a finished step is not written twice")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    retry_sharing_violation(lambda: os.replace(tmp, path))


def _json_bytes(body: Any) -> bytes:
    return (json.dumps(body, sort_keys=True, indent=1, allow_nan=False) + "\n").encode("utf-8")


@contextlib.contextmanager
def _exclusive(path: Path) -> Iterator[None]:
    """One process per run directory; the operating system releases the lock when the process ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as handle:
        try:
            if sys.platform == "win32":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Phase1RunError(f"another process works in {path.parent}") from exc
        try:
            yield
        finally:
            if sys.platform == "win32":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def _state_sha256(state: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        h.update(f"{name}|{tensor.dtype}|{tuple(tensor.shape)}\n".encode("utf-8"))
        h.update(torch.view_as_real(tensor).numpy().tobytes() if tensor.is_complex() else tensor.numpy().tobytes())
    return h.hexdigest()


@contextlib.contextmanager
def _repeatable_training() -> Iterator[None]:
    """Gradients that repeat bit for bit; the previous settings come back afterwards.

    GINO gathers neighbours by indexing. The backward pass of that adds float32 values from several
    threads in the order they arrive (torch 2.6.0, IndexKernel.cpp), so two runs, or a run and
    its continuation, drift apart. Measured on Windows 2026-12-30 (spec section 6a).
    """
    deterministic, warn_only = torch.are_deterministic_algorithms_enabled(), \
        torch.is_deterministic_algorithms_warn_only_enabled()
    fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False  # costs time and changes no result here
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.utils.deterministic.fill_uninitialized_memory = fill


class _GuardedLoss(nn.Module):
    """The recipe's loss; stops the run on a non-finite value and when the budget is over.

    ``HexTrainingRunner`` skips a step with a non-finite loss and goes on. The
    preregistration counts such a run as failed, so it must not go on here.
    """

    def __init__(self, inner: nn.Module, check: Callable[[], None]) -> None:
        super().__init__()
        self.inner = inner
        self.check = check

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.check()
        loss = self.inner(pred, target)
        if not bool(torch.isfinite(loss)):
            raise _NonFiniteLoss(f"loss is {float(loss.detach())}")
        return loss


class Phase1Run:
    """One run directory. ``execute()`` computes what is missing, in the preregistered order."""

    def __init__(
        self,
        directory: Any,
        plan: Phase1Plan,
        *,
        radius_flips: Optional[Callable[[GinoPhase1Config, str, int], int]] = None,
        clock: Callable[[], float] = time.time,
        progress: Callable[[str], None] = lambda line: None,
        deviation: Optional[str] = None,
    ) -> None:
        self.dir = Path(directory).resolve()
        self.plan = plan
        self.data = T1Data() if plan.mode == "registered" else SyntheticData()
        self.radius_flips = radius_flips
        self.clock = clock
        self.progress = progress
        self.deviation = deviation
        self.git_sha = ""
        self.plan_sha256 = ""
        self._sets: Dict[Any, Dict[str, Any]] = {}

    # -- files ---------------------------------------------------------

    def log(self, event: str, **details: Any) -> None:
        line = json.dumps({"time": self.clock(), "event": event, **details}, sort_keys=True, allow_nan=False)
        path = self.dir / "ledger.jsonl"
        torn = path.exists() and not path.read_bytes().endswith(b"\n") and path.stat().st_size > 0
        with retry_sharing_violation(lambda: open(path, "a", encoding="utf-8")) as handle:
            handle.write(("\n" if torn else "") + line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.progress(f"{event} {' '.join(f'{k}={v}' for k, v in details.items())}")

    def events(self, event: str) -> List[Dict[str, Any]]:
        path = self.dir / "ledger.jsonl"
        if not path.exists():
            return []
        found = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a line cut off by a crash; ``log`` starts a new one after it
            if row.get("event") == event:
                found.append(row)
        return found

    def _step_path(self, name: str) -> Path:
        return self.dir / "steps" / f"{name}.json"

    def has(self, name: str) -> bool:
        return self._step_path(name).exists()

    def load(self, name: str) -> Any:
        body = json.loads(self._step_path(name).read_text(encoding="utf-8"))
        if (body.get("schema"), body.get("step"), body.get("plan_sha256")) != (_STEP_SCHEMA, name, self.plan_sha256):
            raise Phase1RunError(f"step {name} belongs to another plan or was edited")
        if body.get("result_sha256") != hashlib.sha256(_json_bytes(body.get("result"))).hexdigest():
            raise Phase1RunError(f"step {name} was edited after it was written")
        return body["result"]

    def step(self, name: str, compute: Callable[[], Any], budget: Optional[str] = None) -> Any:
        """The stored result of ``name``, or ``compute()`` stored once."""
        if self.has(name):
            return self.load(name)
        if budget is not None:
            self.check_budget(budget)
        self.log("step_started", step=name)
        # The JSON round trip first: the caller gets the same value now and after a restart.
        result = json.loads(_json_bytes(compute()))
        _publish(self._step_path(name), _json_bytes({
            "schema": _STEP_SCHEMA, "mode": self.plan.mode, "data": self.data.kind, "step": name,
            "plan_sha256": self.plan_sha256, "git_sha": self.git_sha, "result": result,
            "result_sha256": hashlib.sha256(_json_bytes(result)).hexdigest()}))
        self.log("step_finished", step=name)
        return result

    # -- budget ----------------------------------------------------------

    def check_budget(self, phase: str) -> None:
        """Calendar wall clock since the phase first started, downtime included (spec section 5)."""
        if self.events(f"{phase}_budget_exhausted"):
            raise BudgetExhausted(f"the {phase} budget was exhausted in an earlier start; it is not extended")
        started = self._phase_start.get(phase)
        if started is None:
            rows = self.events(f"{phase}_started")
            if not rows:
                self.log(f"{phase}_started")
                rows = self.events(f"{phase}_started")
            started = self._phase_start[phase] = float(rows[0]["time"])
        elapsed = self.clock() - started
        if elapsed < 0:
            raise Phase1RunError("the system clock is before the start of the phase; the budget cannot be read")
        if elapsed > getattr(self.plan, f"{phase}_budget_s"):
            self.log(f"{phase}_budget_exhausted", elapsed_s=elapsed)
            raise BudgetExhausted(f"{phase} budget exhausted after {elapsed:.0f} s")

    # -- start -------------------------------------------------------------

    def _open(self) -> None:
        self._phase_start: Dict[str, float] = {}
        torch.set_num_threads(self.plan.threads)
        environment, revision = environment_record(), pp.source_revision(_ROOT)
        # The power source may change between two starts, so it is checked and logged, not frozen.
        self.power = power_source()
        now = {"power": self.power, "disk_free_bytes": shutil.disk_usage(self.dir).free}
        problems = preflight(self.plan, {**environment, **now}, revision, self.radius_flips)
        if problems:
            raise Phase1RunError("the run is refused:\n- " + "\n- ".join(problems))
        record = {
            "schema": _PLAN_SCHEMA, "plan": self.plan.canonical(), "data": self.data.kind, **revision,
            "environment": environment,
            "preregistration": {"version": pp._PREREGISTRATION_FILE.name,
                                "sha256": pp.file_sha256(pp._PREREGISTRATION_FILE),
                                "status": pp.preregistration_status()},
        }
        path = self.dir / "plan.json"
        if not path.exists():
            if self.dir.exists() and any(p.name not in ("run.lock", "plan.json.tmp") for p in self.dir.iterdir()):
                raise Phase1RunError(f"{self.dir} holds files but no plan.json; start in an empty directory")
            _publish(path, _json_bytes(record))
        frozen = json.loads(path.read_text(encoding="utf-8"))
        # The code may change under a run only as a recorded deviation (spec section 5a).
        earlier = [row["git_sha"] for row in self.events("deviation")]
        expected = {**frozen, "git_sha": ([frozen["git_sha"]] + earlier)[-1]}
        now = json.loads(_json_bytes(record))
        differing = sorted(k for k in set(expected) | set(now) if expected.get(k) != now.get(k))
        if differing == ["git_sha"] and self.deviation and self.deviation.strip():
            self.log("deviation", reason=self.deviation.strip(), previous_git_sha=expected["git_sha"],
                     git_sha=now["git_sha"], steps_done=self._steps_done())
        elif differing:
            raise Phase1RunError(f"this start differs from the frozen plan.json in {differing}; a run is continued "
                                 "with the same plan and machine, and with other code only as a deviation with a "
                                 "stated reason")
        self.record, self.git_sha = frozen, now["git_sha"]
        self.plan_sha256 = hashlib.sha256(_json_bytes(frozen)).hexdigest()

    # -- data --------------------------------------------------------------

    def _set(self, test_set: str, n: int) -> Dict[str, Any]:
        """Test fields of one pair, checked against the digest frozen before training."""
        key = (test_set, n)
        if key not in self._sets:
            data = self.data.fields(_domain(test_set), n, self.plan.test_ids(test_set))
            if self.data.digest(data) != self.load("data")["datasets"][f"{test_set}/n={n}"]:
                raise Phase1RunError(f"{test_set} N={n} is not the data whose digest was frozen before training")
            self._sets = {key: data}  # one set in memory at a time
        return self._sets[key]

    def _train_data(self) -> Tuple[RunnerPairDataset, RunnerPairDataset, Dict[str, Any]]:
        started = time.perf_counter()
        pool = self.data.fields("triangle_dirichlet", _TRAIN_N, list(range(self.plan.train_pool)))
        seconds = time.perf_counter() - started
        train, val = split_dataset_by_trajectory(HeatOperatorDataset(pool), val_fraction=_VAL_FRACTION,
                                                 seed=_SPLIT_SEED)
        nodes = pool["lattice"].num_nodes
        pairs = RunnerPairDataset(train, nodes), RunnerPairDataset(val, nodes)
        return (*pairs, {"pool": pool, "seconds": seconds,
                         "train": [int(s["trajectory_id"]) for s in train],
                         "val": [int(s["trajectory_id"]) for s in val]})

    def _data_step(self, info: Dict[str, Any]) -> Dict[str, Any]:
        datasets = {"train_pool": self.data.digest(info["pool"])}
        checks = {"train_pool": self.data.verify(info["pool"])}
        for test_set, n in self.plan.pairs:
            data = self.data.fields(_domain(test_set), n, self.plan.test_ids(test_set))
            key = f"{test_set}/n={n}"
            datasets[key], checks[key] = self.data.digest(data), self.data.verify(data)
        # The decision asks for one digest under the name of the test set; the resolution axis has
        # one dataset per lattice (spec section 4): a set's digest is the hash of its members'.
        for test_set in dict.fromkeys(name for name, _ in self.plan.pairs):
            members = {k: v for k, v in datasets.items() if k.startswith(f"{test_set}/")}
            datasets[test_set] = hashlib.sha256(pp._canonical_json(members)).hexdigest()
        return {"datasets": datasets, "checks": checks, "generation_s": info["seconds"],
                "split_ids": {"train": info["train"], "val": info["val"]}}

    # -- training ------------------------------------------------------------

    def _train(self, name: str, entry: GridEntry, seed: int, train: RunnerPairDataset, val: RunnerPairDataset
               ) -> Dict[str, Any]:
        def compute() -> Dict[str, Any]:
            out = self.dir / "work" / name
            resume = out / "checkpoints" / "resume_last.pt"
            earlier = [a["time"] for a in self.events("attempt_started") if a["run"] == name]
            # Seconds of attempts that a crash cut off, up to their last checkpoint. A repeated
            # attempt without any checkpoint kept nothing and counts nothing.
            carried = sum(a["seconds"] for a in self.events("attempt_resumed") if a["run"] == name)
            if resume.exists() and earlier:
                cut = max(0.0, resume.stat().st_mtime - earlier[-1])
                self.log("attempt_resumed", run=name, seconds=cut)
                carried += cut
            self.log("attempt_started", run=name)
            started = time.perf_counter()
            recipe, config = self.plan.recipe(entry, seed), entry.gino_config()
            base = {"grid_entry": entry.name, "seed": seed, "recipe_sha256": recipe.digest(),
                    "gino_config_sha256": config.digest(), "attempts": len(earlier) + 1}
            try:
                runner, module = build_phase1_runner(
                    recipe, config, train, val, output_dir=str(out),
                    resume_from=str(resume) if resume.exists() else None, resume_trusted=resume.exists())
                runner.loss_fn = _GuardedLoss(runner.loss_fn, lambda: self.check_budget("training"))
                with _repeatable_training():
                    summary = runner.run()
                seconds = carried + time.perf_counter() - started
                val_error = mean_rel_l2(module, val)
                if not math.isfinite(val_error):
                    raise _NonFiniteLoss(f"validation rel_l2 is {val_error}")
            except (_NonFiniteLoss, NonFiniteParameterError, ConsecutiveSkipsError) as exc:
                return {**base, "status": "failed", "reason": f"{type(exc).__name__}: {exc}",
                        "training_s": carried + time.perf_counter() - started}
            state = module.state_dict()
            path = self.dir / "weights" / f"{name.replace('/', '_')}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, path)  # may repeat after a crash; the step file binds the digest
            failures = out / "failures"
            return {**base, "status": "finished", "val_mean_rel_l2": val_error, "training_s": seconds,
                    "optimizer_steps": int(summary["global_step"]), "weights": path.name,
                    "weights_sha256": _state_sha256(state),
                    "failure_signatures": len(list(failures.glob("*.json"))) if failures.exists() else 0}

        return self.step(f"train/{name}", compute, budget="training")

    def _selection(self, runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        finished = [r for r in runs if r["status"] == "finished"]
        # min keeps the first of equal values: the grid order breaks a tie (spec section 3).
        best = min(finished, key=lambda r: r["val_mean_rel_l2"])["grid_entry"] if finished else None
        return {"rule": "lowest mean validation rel_l2 after the last epoch, seed 0; ties by grid order",
                "candidates": [{k: r.get(k) for k in ("grid_entry", "status", "val_mean_rel_l2", "reason")}
                               for r in runs], "selected": best}

    def _model(self, seed: int, lattice: HexLattice) -> GinoRunnerModule:
        entry = self._selected
        result = self.load(f"train/final_seed{seed}")
        state = torch.load(self.dir / "weights" / result["weights"], map_location="cpu", weights_only=True)
        if _state_sha256(state) != result["weights_sha256"]:
            raise Phase1RunError(f"the weights of seed {seed} are not the ones training wrote")
        module = GinoRunnerModule(entry.gino_config(), lattice)
        module.load_state_dict(state, strict=True)
        return module.eval()

    # -- measurements ------------------------------------------------------------

    @staticmethod
    def _call(module: GinoRunnerModule, u0: np.ndarray) -> np.ndarray:
        """u0 (float64, NumPy) in, u(T) (NumPy) out: the interface the baseline is timed with."""
        with torch.no_grad():
            return module(torch.from_numpy(np.atleast_2d(u0).astype(np.float32))).numpy()

    def _test(self, test_set: str, n: int, seed: int) -> Dict[str, Any]:
        data = self._set(test_set, n)
        started = [e for e in self.events("step_started") if e["step"] == f"test/{test_set}_n{n}_seed{seed}"]
        module = self._model(seed, data["lattice"])
        pred = np.concatenate([self._call(module, data["u0"][i:i + _EVAL_BATCH])
                               for i in range(0, len(data["u0"]), _EVAL_BATCH)])
        base = {"test_set": test_set, "n": n, "seed": seed, "sample_ids": data["sample_ids"].tolist(),
                # A start that a crash ended wrote no number, so nothing was seen; it is still recorded.
                "evaluation_starts": len(started)}
        bad = int(np.sum(~np.all(np.isfinite(pred), axis=1)))
        if bad:
            return {**base, "status": "failed", "reason": f"{bad} predictions are not finite"}
        return {**base, "status": "finished", **evaluate_predictions(pred, data["uT"], data["lattice"])}

    def _steps_done(self) -> List[str]:
        return sorted(p.relative_to(self.dir / "steps").with_suffix("").as_posix()
                      for p in (self.dir / "steps").rglob("*.json"))

    def _latency_after(self, test_set: str, n: int, seed: int) -> Dict[str, Any]:
        """GINO's first timed inputs once more, after the baseline: did the machine change in between?

        The baseline curve takes minutes to hours after GINO's latency; a laptop that throttles or
        gets busy meanwhile favours one side. Read by no rule.
        """
        data, before = self._set(test_set, n), self.load(f"latency/{test_set}_n{n}")["times_s"]
        module = self._model(seed, data["lattice"])
        times = [list(pp.measure_latency(lambda u=data["u0"][i]: self._call(module, u)).times_s)
                 for i in range(min(_DRIFT_SAMPLES, len(before)))]
        ratios = [float(np.median(b) / np.median(a)) for a, b in zip(before, times)]
        return {"times_s": times, "ratio_per_sample": ratios, "after_over_before": float(np.median(ratios))}

    def _latency(self, test_set: str, n: int, seed: int) -> Dict[str, Any]:
        data = self._set(test_set, n)
        module = self._model(seed, data["lattice"])
        protocol = pp.TimingProtocol()

        def rows(call: Callable[[np.ndarray], Any]) -> List[List[float]]:
            return [list(pp.measure_latency(lambda u=data["u0"][i]: call(u), protocol).times_s)
                    for i in range(self.plan.timed_samples)]

        return {"test_set": test_set, "n": n, "timed_model_seed": seed, "batch_size": 1,
                "sample_ids": data["sample_ids"][:self.plan.timed_samples].tolist(),
                "times_s": rows(lambda u: self._call(module, u)),
                # Context, read by no rule: the same weights through the checking adapter call.
                "predict_gino_median_s": float(np.median(rows(lambda u: module.predict(data["lattice"], u).numpy())))}

    def _throughput(self, test_set: str, n: int, seed: int) -> Dict[str, Any]:
        data, block = self._set(test_set, n), self.plan.throughput_batch
        module, count = self._model(seed, data["lattice"]), len(data["u0"])

        def all_blocks() -> None:
            for i in range(0, count, block):
                self._call(module, data["u0"][i:i + block])

        measured = pp.measure_latency(all_blocks)
        return {"samples": count, "batch_size": block, "seconds": measured.to_dict(),
                "median_s_per_sample": measured.median_s / count}

    def _curve(self, test_set: str, n: int) -> List[Dict[str, Any]]:
        data, config = self._set(test_set, n), HeatOperatorTaskConfig(domain=_domain(test_set))
        if self.plan.decision_shaped:
            points = pp.registered_baseline_curve(config, data["u0"], data["uT"], data["lattice"])
        else:
            points = pp.baseline_cost_accuracy_curve(
                config, data["u0"], data["uT"], data["lattice"], steps_grid=self.plan.steps_grid,
                timed_samples=self.plan.timed_samples, refinements=pp._REGISTERED_REFINEMENTS)
        return [p.to_dict() for p in points]

    def _comparators(self, test_set: str, n: int, info: Dict[str, Any]) -> Dict[str, Any]:
        data, config = self._set(test_set, n), HeatOperatorTaskConfig(domain=_domain(test_set))
        common = dict(timed_samples=self.plan.timed_samples)
        out: Dict[str, Any] = {"exact_linear_map": pp.linear_comparator_point(
            config, data["u0"], data["uT"], data["lattice"], **common).to_dict()}
        if data["lattice"].domain != "triangle_dirichlet" or n != _TRAIN_N:
            out["pod_ridge"] = None
            out["pod_ridge_reason"] = "a map between the nodes of the training lattice; it has no value on another one"
            return out
        pool, ids = info["pool"], set(info["train"])
        rows = np.array([int(s) in ids for s in pool["sample_ids"]])
        weights = np.full(data["lattice"].num_nodes, float(data["lattice"].cell_area))
        fitted = PODRidgeBaseline(weights).fit(pool["u0"][rows], pool["uT"][rows], pool["sample_ids"][rows].tolist())
        out["pod_ridge"] = pp.linear_comparator_point(
            config, data["u0"], data["uT"], data["lattice"], comparator=fitted,
            sample_ids=data["sample_ids"].tolist(), **common).to_dict()
        return out

    def _upper_bound(self, test_set: str, n: int) -> List[Dict[str, Any]]:
        config, data = HeatOperatorTaskConfig(domain=_domain(test_set)), self._set(test_set, n)
        if data["coefficients"] is None:
            # The exact start needs mode coefficients, which random fields do not have. Solver
            # only, on pilot ids outside every registered range; no model sees these fields.
            data = generate_dataset(config, n=n, dataset_seed=_DATASET_SEED,
                                    sample_ids=range(_PILOT_FIRST_ID, _PILOT_FIRST_ID + self.plan.test_samples))
        return [p.to_dict() for p in pp.baseline_cost_accuracy_curve(
            config, data["u0"], data["uT"], data["lattice"], steps_grid=self.plan.steps_grid,
            timed_samples=self.plan.timed_samples, refinements=pp._REGISTERED_REFINEMENTS, prolongation="exact",
            coefficients=data["coefficients"], richardson=True)]

    def _audit(self, test_set: str, n: int, seed: Optional[int]) -> List[Dict[str, Any]]:
        """GINO seed (or, for None, the baseline per step count) on the task modes, against ``exp(-kappa lambda T)``."""
        data, config = self._set(test_set, n), HeatOperatorTaskConfig(domain=_domain(test_set))
        basis = heat_mode_matrix(config, data["lattice"])
        oracle = semigroup_response(basis.eigenvalues, kappa=config.kappa, t=config.t_final)
        rows = []

        def add(label: Dict[str, Any], operator: Any, base: Optional[np.ndarray], **kwargs: Any) -> None:
            r = input_jacobian_spectrum(operator, basis.modes, basis.weights, base_point=base, oracle=oracle, **kwargs)
            rows.append({**label, "diagonal": r.diagonal.tolist(), "diag_rel_error": r.diag_rel_error.tolist(),
                         "coupling_fraction": r.coupling_fraction, "out_of_span": r.out_of_span.tolist()})

        if seed is None:
            for steps in self.plan.steps_grid:
                add({"steps": steps, "base_point": "zero"},
                    lambda u, s=steps: mechanistic_baseline(config, u, data["lattice"], steps=s)[0], None,
                    backend="numpy")
            return rows
        module = self._model(seed, data["lattice"])
        points = [("zero", None)] + [(int(data["sample_ids"][i]), data["u0"][i])
                                     for i in range(self.plan.audit_samples)]
        for name, base in points:
            add({"seed": seed, "base_point": name}, lambda u: module(u[None])[0], base,
                backend="torch", torch_dtype=torch.float32)
        return rows

    # -- decision ------------------------------------------------------------------

    def _manifest(self, primary: List[str]) -> Dict[str, Any]:
        env, data = self.record["environment"], self.load("data")
        recipes = [self.plan.recipe(self._selected, s) for s in self.plan.final_seeds]
        return pp.build_run_manifest({
            "git_sha": self.git_sha, "worktree_dirty": self.record["worktree_dirty"],
            "preregistration": {k: self.record["preregistration"][k] for k in ("version", "sha256")},
            "datasets": data["datasets"], "split_ids": data["split_ids"],
            "backend": {k: env[k] for k in ("python", "torch", "numpy", "neuraloperator")},
            "config_digest": phase1_config_digest(recipes, self._selected.gino_config()),
            "seeds": list(self.plan.final_seeds),
            "hardware": {"machine": env["cpu"], "platform": env["platform"], "threads": env["threads"],
                         "thread_env": {k: v or "unset" for k, v in env["thread_env"].items()},
                         "dtype": "float32", "amp": False, "cuda": env["cuda"]},
            "reference_spec_ids": ["hex-heat-tri/v1", "hex-heat-torus/v1"],
            "metric_spec_sha256": pp.file_sha256(_ROOT / "spec" / "HEAT_OPERATOR_TASK_v1.md"),
            "result_digests": {name: hashlib.sha256(self._step_path(name).read_bytes()).hexdigest()
                               for name in primary},
            "extra": {"mode": self.plan.mode, "data": self.data.kind, "plan_sha256": self.plan_sha256,
                      "selected": self._selected.name, "deterministic_training": True,
                      "deviations": self.events("deviation")},
        })

    def _decision(self, test_set: str, n: int, manifest: Dict[str, Any], generation_s: float) -> Dict[str, Any]:
        key = f"{test_set}_n{n}"
        tests = [self.load(f"test/{key}_seed{s}") for s in self.plan.final_seeds]
        errors = np.array([t["rel_l2"] for t in tests])
        times = np.array(self.load(f"latency/{key}")["times_s"])
        curve = tuple(pp.CostAccuracyPoint(**{**p, "wall_time_ci_s": tuple(p["wall_time_ci_s"])})
                      for p in self.load(f"baseline/{key}"))
        if self.plan.decision_shaped:
            raw = dict(test_set=test_set, n=n, errors=errors, sample_ids=tests[0]["sample_ids"],
                       seeds=list(self.plan.final_seeds), run_manifest=manifest, gino_latency_times_s=times,
                       baseline_curve=curve)
            decision = pp.decide_preregistered(**raw)
            record = decision.to_dict()
            pp.verify_preregistered_decision(json.loads(json.dumps(record)), **raw)
            sensitivity = pp.refinement_sensitivity(**raw).to_dict()
            upper, latency, rules = decision.gino.high, decision.gino_latency_s, decision.rules
        else:
            summary = pp.paired_bootstrap_iqm(errors, sample_ids=tests[0]["sample_ids"])[""]
            upper, latency, sensitivity = summary.high, float(np.median(times)), None
            # Too small for either decision function (both insist on 5 seeds and 500 samples): rules only.
            rules = pp._rules(upper, latency, np.array([p.median_wall_time_s for p in curve]),
                              np.array([p.mean_rel_l2 for p in curve]))[:2]
            record = None
        runs = [self.load(f"train/final_seed{s}")["training_s"] for s in self.plan.final_seeds]
        grid = [self.load(f"train/{g.name}")["training_s"] for g in self.plan.grid]
        curve_xy = ([p.median_wall_time_s for p in curve], [p.mean_rel_l2 for p in curve])
        break_even = {label: pp.break_even_at_equal_accuracy(seconds, generation_s, upper, latency, *curve_xy)
                      for label, seconds in (("one_training_run", float(np.median(runs))),
                                             ("selection_and_all_seeds", math.fsum(runs + grid)))}
        points = self.load(f"comparator/{key}")
        standing = {kind: None if points[kind] is None else {
            "gino_more_accurate": upper < points[kind]["mean_rel_l2"],
            "gino_faster": latency < points[kind]["median_wall_time_s"]} for kind in ("exact_linear_map", "pod_ridge")}
        drift = self.load(f"latency_after/{key}")["after_over_before"]
        # The same rules with GINO's latency as the machine gave it after the baseline.
        again = pp._rules(upper, latency * drift, np.array(curve_xy[0]), np.array(curve_xy[1]))
        # The registered bound resamples five seeds and is too low when they spread (protocol section 4b).
        by_seed = None
        if len(errors) == pp.PREREGISTERED_SEEDS and np.all(errors.mean(axis=1) > 0.0):
            t_upper = pp.seed_t_upper(errors)
            strict = pp._rules(t_upper, latency, np.array(curve_xy[0]), np.array(curve_xy[1]))
            by_seed = {"seed_mean_rel_l2": errors.mean(axis=1).tolist(), "seed_t_upper": t_upper,
                       "claims_with_seed_t_upper": {r.rule: r.claim for r in strict[:2]},
                       "rules_with_seed_t_upper": [r.to_dict() for r in strict[:2]]}
        # A claim of False and a break-even of None each have two sources: compared and lost, or not evaluable.
        # The whole rule beside them says which (spec section 7d).
        body = {"record": record, "refinement_sensitivity": sensitivity, "break_even_queries": break_even,
                "break_even_rule": rules[1].to_dict(),
                "seed_sensitivity": by_seed,
                "standing_against_linear_maps": standing,
                "latency_drift": {"after_over_before": drift,
                                  "claims_with_latency_after": {r.rule: r.claim for r in again[:2]},
                                  "rules_with_latency_after": [r.to_dict() for r in again[:2]]}}
        if test_set == "composite_ood":
            body["reference_errors"] = dict(TORUS_REFERENCES)
        return self._hidden_in_rehearsal(body, {
            "grade": "rehearsal", "test_set": test_set, "n": n,
            "exercised": "decide_preregistered" if self.plan.decision_shaped else "rules_only"})

    def _hidden_in_rehearsal(self, body: Dict[str, Any], label: Dict[str, Any]) -> Dict[str, Any]:
        """``body``, or in a rehearsal only ``label``: what the path says about random numbers is not kept.

        A rehearsal still builds the bytes a registered run would write, so a value that cannot
        be stored shows up here and not after three days of training.
        """
        stored = _json_bytes(body)
        if self.plan.mode == "registered":
            return body
        return {**label, "note": "synthetic data: no verdict is reported", "bytes_not_kept": len(stored)}

    def _ood_loss(self) -> Dict[str, Any]:
        """Secondary question of section 1: accuracy lost against the ID test, per shifted lattice."""
        def table(test_set: str, n: int) -> Tuple[np.ndarray, List[int]]:
            rows = [self.load(f"test/{test_set}_n{n}_seed{s}") for s in self.plan.final_seeds]
            return np.array([r["rel_l2"] for r in rows]), rows[0]["sample_ids"]

        reference, ids = table("id", _TRAIN_N)
        body = {}
        for test_set, n in self.plan.pairs:
            if test_set != "id":
                shifted, shifted_ids = table(test_set, n)
                body[f"{test_set}_n{n}"] = pp.ood_loss(reference, shifted, reference_ids=ids, shifted_ids=shifted_ids)
        return self._hidden_in_rehearsal(body, {"grade": "rehearsal", "exercised": sorted(body)})

    # -- the run -------------------------------------------------------------------

    def execute(self) -> Dict[str, Any]:
        """Run or continue; returns the report, also written as ``report_<k>.json``."""
        with _exclusive(self.dir / "run.lock"), _keep_awake() as awake:
            self._open()
            self.log("start", git_sha=self.git_sha, power=self.power, idle_sleep_blocked=awake)
            status, reason = "complete", None
            try:
                self._stages()
            except BudgetExhausted as exc:
                status, reason = "incomplete", str(exc)
            except _NoDecision as exc:
                status, reason = "no_decision", str(exc)
            report = self._report(status, reason)
            number = len(list(self.dir.glob("report_*.json"))) + 1
            _publish(self.dir / f"report_{number}.json", _json_bytes(report))
            self.log("stop", status=status)
            return report

    def _stages(self) -> None:
        plan = self.plan
        train, val, info = self._train_data()
        data = self.step("data", lambda: self._data_step(info))
        if self.data.digest(info["pool"]) != data["datasets"]["train_pool"]:
            raise Phase1RunError("the train pool is not the data whose digest was frozen before training")

        grid = [self._train(g.name, g, plan.selection_seed, train, val) for g in plan.grid]
        selection = self.step("selection", lambda: self._selection(grid))
        if selection["selected"] is None:
            raise _NoDecision("every grid configuration failed")
        self._selected = next(g for g in plan.grid if g.name == selection["selected"])
        final = {s: self._train(f"final_seed{s}", self._selected, s, train, val) for s in plan.final_seeds}

        # Section 3 of the preregistration: test sets only after selection and training. What the
        # decision needs comes first, so an exhausted budget costs the secondary numbers.
        alive = [s for s in plan.final_seeds if final[s]["status"] == "finished"]
        names = [f"{t}_n{n}" for t, n in plan.pairs]
        for (test_set, n), key in zip(plan.pairs, names):
            for s in alive:
                self.step(f"test/{key}_seed{s}", lambda: self._test(test_set, n, s), "measurement")
        if len(alive) < len(plan.final_seeds):
            raise _NoDecision(f"final seeds {sorted(set(plan.final_seeds) - set(alive))} failed; the rules need all")
        broken = [f"{key}_seed{s}" for key in names for s in alive
                  if self.load(f"test/{key}_seed{s}")["status"] != "finished"]
        if broken:
            raise _NoDecision(f"non-finite test predictions: {broken}")
        for (test_set, n), key in zip(plan.pairs, names):
            self.step(f"latency/{key}", lambda: self._latency(test_set, n, alive[0]), "measurement")
            self.step(f"baseline/{key}", lambda: self._curve(test_set, n), "measurement")
            self.step(f"comparator/{key}", lambda: self._comparators(test_set, n, info), "measurement")
            self.step(f"latency_after/{key}", lambda: self._latency_after(test_set, n, alive[0]), "measurement")

        primary = ["data", "selection", *(f"train/{g.name}" for g in plan.grid),
                   *(f"train/final_seed{s}" for s in alive),
                   *(f"test/{key}_seed{s}" for key in names for s in alive),
                   *(f"{kind}/{key}" for kind in ("latency", "baseline", "comparator", "latency_after")
                     for key in names)]
        manifest = self.step("manifest", lambda: self._manifest(primary))
        for (test_set, n), key in zip(plan.pairs, names):
            self.step(f"decision/{key}", lambda: self._decision(test_set, n, manifest, data["generation_s"]))

        if ("id", _TRAIN_N) in plan.pairs and len(plan.pairs) > 1:
            self.step("ood_loss", self._ood_loss)

        for (test_set, n), key in zip(plan.pairs, names):
            self.step(f"throughput/{key}", lambda: self._throughput(test_set, n, alive[0]), "measurement")
            self.step(f"audit_baseline/{key}", lambda: self._audit(test_set, n, None), "measurement")
            for s in alive:
                self.step(f"audit/{key}_seed{s}", lambda: self._audit(test_set, n, s), "measurement")
        for (test_set, n), key in zip(plan.pairs, names):
            self.step(f"upper_bound/{key}", lambda: self._upper_bound(test_set, n), "measurement")
        # Written once: a later start of a finished run is not measured against the clock again.
        self.step("finished", lambda: {"all_steps": True}, "measurement")

    def _coverage(self, steps: Mapping[str, Any], reason: Optional[str]) -> Dict[str, Any]:
        """What the rules could compare, per test set: an H0 without a comparison is no measured H0 (section 7d)."""
        out: Dict[str, Any] = {}
        for test_set, n in self.plan.pairs:
            key = f"{test_set}_n{n}"
            decision = steps.get(f"decision/{key}")
            if decision is None:
                out[key] = {"basis": "no_decision", "reason": reason}
            elif decision.get("grade") == "rehearsal":
                out[key] = {"basis": "rehearsal", "reason": decision["note"]}
            else:
                rules = decision["record"]["rules"]
                out[key] = {"basis": "compared" if any(r["evaluable"] for r in rules) else "not_evaluable",
                            "verdict": decision["record"]["verdict"],
                            "rules": {r["rule"]: {k: r[k] for k in ("evaluable", "claim", "reason")} for r in rules}}
        return out

    def _report(self, status: str, reason: Optional[str]) -> Dict[str, Any]:
        """What is there, good or bad, from the step files alone."""
        done = self._steps_done()
        steps = {name: self.load(name) for name in done}
        runs = {name: r for name, r in steps.items() if name.startswith("train/")}
        seed = self.plan.selection_seed
        twin = runs.get(f"train/final_seed{seed}", {}).get("weights_sha256")
        first = runs.get(f"train/{steps['selection']['selected']}", {}) if "selection" in steps else {}
        tests = {}
        for name, r in steps.items():
            if name.startswith("test/"):
                tests[name] = {k: r[k] for k in ("status", "evaluation_starts")}
                for metric in ("rel_l2", "rel_h1", "rel_max"):
                    if metric in r:
                        tests[name][metric] = {"mean": float(np.mean(r[metric])), "median": float(np.median(r[metric]))}
        seconds: Dict[str, float] = {}
        # The last start of a step counts: the time between a crash and the next start is no work.
        starts = {row["step"]: row["time"] for row in self.events("step_started")}
        for row in self.events("step_finished"):
            name = row["step"]
            kind = f"total/{name.split('/')[0]}"
            seconds[name] = row["time"] - starts[name]
            seconds[kind] = seconds.get(kind, 0.0) + seconds[name]
        return {
            "schema": "hexantk_phase1_report_v1", "mode": self.plan.mode, "data": self.data.kind,
            "status": status, "reason": reason, "plan_sha256": self.plan_sha256,
            "preregistration": self.record["preregistration"], "environment": self.record["environment"],
            "starts": len(self.events("start")), "deviations": self.events("deviation"),
            "power_at_starts": [row["power"] for row in self.events("start")],
            "selection": steps.get("selection"), "training": runs,
            "failed_runs": sorted(name for name, r in runs.items() if r["status"] != "finished"),
            # The selected configuration is trained twice with the selection seed (section 3 of the
            # preregistration): a free test whether training repeats bit for bit on this machine.
            "selection_seed_repeats_bitwise": None if twin is None or "weights_sha256" not in first
            else twin == first["weights_sha256"],
            "test_errors": tests,
            "coverage": self._coverage(steps, reason),
            "ood_loss": steps.get("ood_loss"),
            "decisions": {n: r for n, r in steps.items() if n.startswith("decision/")},
            "comparators": {n: r for n, r in steps.items() if n.startswith("comparator/")},
            "step_seconds": seconds, "steps_done": done,
        }


class _NoDecision(RuntimeError):
    """The rules cannot be applied (failed runs); the report says why."""


def stored_step_names(raw: Mapping[str, Any]) -> List[str]:
    """``Phase1Plan.step_names`` of the plan stored in a ``plan.json``."""
    grid = tuple(GridEntry(**{f.name: g[f.name] for f in dataclasses.fields(GridEntry)}) for g in raw["grid"])
    return Phase1Plan(mode="rehearsal", grid=grid, final_seeds=tuple(raw["final_seeds"]),
                      pairs=tuple((t, n) for t, n in raw["pairs"])).step_names()


def run_status(directory: Any, *, now: Optional[float] = None) -> Dict[str, Any]:
    """How far a run is, from ``plan.json``, the ledger and file dates. Takes no lock and changes nothing."""
    root = Path(directory).resolve()
    if not (root / "plan.json").exists():
        raise Phase1RunError(f"{root} holds no plan.json")
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    raw = plan["plan"]
    names = stored_step_names(raw)
    reader = Phase1Run(root, rehearsal_plan())  # for ``events`` alone
    now = time.time() if now is None else now
    done = [name for name in names if reader.has(name)]
    begun = [row for row in reader.events("step_started") if not reader.has(row["step"])]
    current = begun[-1] if begun else None
    signs = [root / "ledger.jsonl"]
    if current:
        signs += (root / "work" / current["step"].removeprefix("train/")).rglob("*.pt")
    phases = {}
    for phase in ("training", "measurement"):
        rows = reader.events(f"{phase}_started")
        if rows:
            budget = float(raw[f"{phase}_budget_s"])
            phases[phase] = {"budget_h": budget / 3600.0, "left_h": (budget - (now - rows[0]["time"])) / 3600.0,
                             "exhausted": bool(reader.events(f"{phase}_budget_exhausted"))}
    starts = {row["step"]: row["time"] for row in reader.events("step_started")}
    stops = reader.events("stop")
    return {"mode": raw["mode"], "steps_done": len(done), "steps_total": len(names),
            "current_step": current["step"] if current else None,
            "current_step_h": (now - current["time"]) / 3600.0 if current else None,
            "last_sign_of_life_min": (now - max(p.stat().st_mtime for p in signs if p.exists())) / 60.0,
            "starts": len(reader.events("start")), "last_stop": stops[-1]["status"] if stops else None,
            "phases": phases,
            "training_h": {row["step"]: (row["time"] - starts[row["step"]]) / 3600.0
                           for row in reader.events("step_finished") if row["step"].startswith("train/")}}
