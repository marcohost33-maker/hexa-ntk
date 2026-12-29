"""
ddp_hex_v3.py
=============
Rank coordination for the HexaNTK training runner under DistributedDataParallel
(contract: spec/DDP_RUNNER_v1.md).

DDP synchronises gradients, nothing else. Every decision the runner takes
outside the gradient all-reduce -- skip a step, call a validation empty, accept
a checkpoint, resume from a file -- must come out the same on every rank, or
one rank enters a collective its peers never reach and the job hangs (or, worse,
the ranks silently disagree about the best model). This module holds the few
primitives the runner needs for that:

- ExactDistributedEvalSampler: every sample on exactly one rank. The stock
  DistributedSampler pads with repeated indices when ``len(dataset)`` is not a
  multiple of the world size (n=5, world 2 -> [[0, 2, 4], [1, 3, 0]]), so a
  pooled metric would count sample 0 twice.
- DistributedRunContext: tensor-only collectives (no pickled objects) for
  float64 sums, integer agreement, an "any rank" flag, a rank-0 broadcast, an
  exact-partition check and run_agreed(), which turns a local exception into an
  error on every rank instead of a hang. An agreed failure names the failing
  ranks on every rank and is logged on the failing one (raise_agreed_failure);
  if the agreement itself fails, the local exception still reaches the caller
  (keeping).
- refuse_data_parallel: a model that marks itself (or a submodule) with
  DATA_PARALLEL_REFUSAL_ATTR is refused with DataParallelRefusedError before
  any DDP collective; the pinned GINO does (owner decision 2026-11-27).
- close_process_group: destroy_process_group() without torch's GIL deadlock on
  gloo (spec section 9).

Pooled metrics are reduced as sufficient statistics (sum of squared errors, sum
of squared references, counts), never as a mean of per-rank ratios: for
(sq_err, sq_ref) = (9, 4) and (1, 96) the mean of the rank nRMSEs is 0.801, the
pooled value sqrt(10 / 100) = 0.316.

References:
- PyTorch DistributedSampler (padding, drop_last, set_epoch):
  torch/utils/data/distributed.py
- PyTorch distributed: all_reduce/broadcast on tensors; the *_object
  collectives unpickle peer data and are not used here.
"""
from __future__ import annotations

__all__ = [
    "DATA_PARALLEL_REFUSAL_ATTR",
    "DataParallelRefusedError",
    "DistributedContractError",
    "PeerRankError",
    "refuse_data_parallel",
    "close_process_group",
    "ExactDistributedEvalSampler",
    "DistributedRunContext",
    "rng_state_tensors",
    "restore_rng_state_tensors",
]

import atexit
import contextlib
import hashlib
import logging
import random
import struct
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, TypeVar, Union

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler

T = TypeVar("T")

logger = logging.getLogger(__name__)


class DistributedContractError(RuntimeError):
    """A distributed precondition failed; raised identically on every rank."""


class PeerRankError(RuntimeError):
    """This rank's part succeeded, a peer rank's part failed."""


# A module (or a submodule) that sets this attribute, to any value, is never
# trained data-parallel; the value names the reason (a spec section). The pinned
# GINO sets it (spec/GINO_TRAINING_PHASE1_v1.md section 8a, owner 2026-11-27).
DATA_PARALLEL_REFUSAL_ATTR = "hexantk_data_parallel_refusal"
_UNSET = object()


class DataParallelRefusedError(DistributedContractError):
    """A model that is never trained data-parallel met DistributedDataParallel.

    ``code`` is stable; the message names the refusing module and its reason.
    """

    code = "HEXANTK-DDP-REFUSED"


def refuse_data_parallel(model: Any, *, what: str) -> None:
    """Raise DataParallelRefusedError if ``model`` or a submodule refuses data parallelism.

    Purely local (no collective). The toolkit never builds DistributedDataParallel
    itself; a caller that does can call this first and get this error instead of
    the backend's (for GINO on gloo: ``RuntimeError: Invalid scalar type``).
    A ``DistributedDataParallel`` wrapper is searched through to its module.
    """
    if not isinstance(model, torch.nn.Module):
        return
    for name, module in model.named_modules():
        reason = getattr(module, DATA_PARALLEL_REFUSAL_ATTR, _UNSET)
        if reason is _UNSET:
            continue
        where = f"submodule {name!r}" if name else "the model"
        raise DataParallelRefusedError(
            f"{DataParallelRefusedError.code}: {what}: {where} ({type(module).__name__}) is never "
            f"trained data-parallel ({reason}); train it in one process (RunnerConfig(distributed=False), "
            f"no DistributedDataParallel)"
        )


def _require_initialized() -> None:
    if not (dist.is_available() and dist.is_initialized()):
        raise DistributedContractError(
            "torch.distributed is not initialized; call "
            "torch.distributed.init_process_group() before building the runner"
        )


# Backends of the groups that close_process_group ended, kept until the interpreter exits.
_CLOSED_BACKENDS: List[Any] = []
atexit.register(_CLOSED_BACKENDS.clear)


def close_process_group() -> None:
    """``destroy_process_group()`` of the default group, safe right after a collective.

    A gloo worker thread frees the tensors of a finished collective and needs the GIL
    for a tensor that Python has already dropped; the group's destructor waits for the
    worker. If the last reference to the group goes with the GIL held, the process
    hangs for good, no timeout applies. Before torch 2.8 ``destroy_process_group``
    itself does that (pytorch/pytorch#154976); where a DistributedDataParallel model
    outlives the group its reducer does, measured with torch 2.6.0 and 2.12.1.
    A Python reference to a backend is dropped without the GIL, so one is kept here
    until the interpreter exits; the cost is the group's idle threads.

    Subgroups made with ``new_group`` are ended by torch as before, without this care.
    """
    _require_initialized()
    group = dist.group.WORLD
    _CLOSED_BACKENDS.extend(group._get_backend(device) for device in group._device_types)
    del group  # this frame must not hold the group itself
    dist.destroy_process_group()


def _as_rank_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _float_bits(value: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(value)))[0]


def _bits_float(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<q", int(bits)))[0]


def rng_state_tensors() -> Dict[str, torch.Tensor]:
    """This process's torch-CPU, Python and NumPy (legacy) RNG states as tensors.

    Fixed-length tensors, so ranks can all_gather them without pickling:
    torch as its uint8 state; Python as int64 [version, 625 state words,
    has_gauss, gauss bits]; NumPy as int64 [624 key words, pos, has_gauss,
    cached_gaussian bits]. Floats travel as their IEEE-754 bits (exact).
    """
    version, internal, gauss = random.getstate()
    py = [version, *internal, 0 if gauss is None else 1, _float_bits(0.0 if gauss is None else gauss)]
    name, keys, pos, has_gauss, cached = np.random.get_state(legacy=True)
    if name != "MT19937":
        raise DistributedContractError(f"unsupported numpy bit generator {name!r}")
    npy = [*(int(k) for k in keys), int(pos), int(has_gauss), _float_bits(cached)]
    return {
        "torch": torch.random.get_rng_state().clone(),
        "python": torch.tensor(py, dtype=torch.int64),
        "numpy": torch.tensor(npy, dtype=torch.int64),
    }


def restore_rng_state_tensors(states: Dict[str, torch.Tensor]) -> None:
    """Inverse of rng_state_tensors() (exact)."""
    py = [int(v) for v in states["python"].tolist()]
    gauss = _bits_float(py[-1]) if py[-2] else None
    random.setstate((py[0], tuple(py[1:-2]), gauss))
    npy = [int(v) for v in states["numpy"].tolist()]
    np.random.set_state(
        ("MT19937", np.array(npy[:-3], dtype=np.uint32), npy[-3], npy[-2], _bits_float(npy[-1]))
    )
    torch.random.set_rng_state(states["torch"].to(torch.uint8).cpu())


class ExactDistributedEvalSampler(Sampler[int]):
    """Strided, padding-free partition of ``range(n)`` for evaluation.

    Rank r gets indices r, r + W, r + 2W, ... (W = world size). The ranks'
    lists are disjoint and their union is ``range(n)``; ranks may differ by
    one sample. Order is fixed (no shuffle): evaluation needs coverage, not
    randomness. Use it only where no collective runs per batch (the runner's
    validation loop runs on the unwrapped module, see spec section 3).
    """

    def __init__(
        self,
        data_source: Any,
        *,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
    ) -> None:
        if isinstance(data_source, bool):
            raise TypeError("data_source must be a sized dataset or an int length")
        n = data_source if isinstance(data_source, int) else len(data_source)
        if n < 0:
            raise ValueError(f"dataset length must be >= 0, got {n}")
        if num_replicas is None or rank is None:
            _require_initialized()
        num_replicas = dist.get_world_size() if num_replicas is None else num_replicas
        rank = dist.get_rank() if rank is None else rank
        num_replicas = _as_rank_count(num_replicas, "num_replicas")
        rank = _as_rank_count(rank, "rank")
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")
        self.dataset_len = n
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, self.dataset_len, self.num_replicas))

    def __len__(self) -> int:
        return len(range(self.rank, self.dataset_len, self.num_replicas))


class DistributedRunContext:
    """Collectives the runner uses to keep its ranks in agreement.

    All payloads are tensors: float64 for sums, int64 for counts, flags and
    bytes. On the NCCL backend the tensors live on ``device`` if it is a CUDA
    device (the runner passes its training device), else on the current CUDA
    device -- call ``torch.cuda.set_device(local_rank)`` before; elsewhere on
    the CPU. Every method is a collective: all ranks must call it in the same
    order. Only the default process group is used.
    """

    def __init__(self, device: Optional[Union[str, torch.device]] = None) -> None:
        _require_initialized()
        self.rank: int = dist.get_rank()
        self.world_size: int = dist.get_world_size()
        self.backend: str = str(dist.get_backend())
        if self.backend == "nccl":
            requested = torch.device(device) if device is not None else None
            if requested is not None and requested.type == "cuda" and requested.index is not None:
                self.device = requested
            else:
                self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = torch.device("cpu")

    # -- primitives ------------------------------------------------------

    def all_reduce_sum(self, values: Sequence[float]) -> List[float]:
        """Element-wise float64 sum over ranks (NaN/inf propagate)."""
        t = torch.tensor([float(v) for v in values], dtype=torch.float64, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return [float(v) for v in t.cpu().tolist()]

    def all_reduce_sum_rank0(self, values: Sequence[float]) -> List[float]:
        """all_reduce_sum, then rank 0's result broadcast to every rank.

        For values a decision depends on (best checkpoint, empty validation):
        NCCL and gloo describe all-reduce results as identical on every rank,
        but no backend documents that bit for bit for every algorithm; the
        broadcast makes every rank decide on the same bytes by construction.
        """
        t = torch.tensor([float(v) for v in values], dtype=torch.float64, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        dist.broadcast(t, src=0)
        return [float(v) for v in t.cpu().tolist()]

    def _all_reduce_int(self, values: Sequence[int], op: Any) -> List[int]:
        t = torch.tensor([int(v) for v in values], dtype=torch.int64, device=self.device)
        dist.all_reduce(t, op=op)
        return [int(v) for v in t.cpu().tolist()]

    def sum_ints(self, values: Sequence[int]) -> List[int]:
        """Element-wise int64 sum over ranks (e.g. how many ranks failed / ran dry)."""
        return self._all_reduce_int(values, dist.ReduceOp.SUM)

    def max_int(self, value: int) -> int:
        """The largest ``value`` over all ranks (a status code: 0 ok, higher worse)."""
        return self._all_reduce_int([value], dist.ReduceOp.MAX)[0]

    def any_true(self, flag: bool) -> bool:
        """True on every rank iff ``flag`` is true on at least one rank."""
        return self.max_int(1 if flag else 0) == 1

    def broadcast_bytes(self, data: Optional[bytes], length: int) -> bytes:
        """Rank 0's ``data`` (exactly ``length`` bytes) on every rank."""
        t = torch.zeros(length, dtype=torch.uint8, device=self.device)
        bad = False
        if self.rank == 0:
            if not isinstance(data, (bytes, bytearray)) or len(data) != length:
                bad = True
            else:
                t.copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))
        if self.any_true(bad):
            raise DistributedContractError(
                f"rank 0 has no {length}-byte payload to broadcast"
            )
        dist.broadcast(t, src=0)
        return bytes(t.cpu().tolist())

    def all_gather_tensor(self, tensor: torch.Tensor, *, what: str) -> List[torch.Tensor]:
        """Every rank's 1-D ``tensor`` (same length and dtype on all ranks), on the CPU."""
        self.require_equal_int(tensor.numel(), what=f"{what}: length")
        local = tensor.reshape(-1).to(self.device)
        parts = [torch.empty_like(local) for _ in range(self.world_size)]
        dist.all_gather(parts, local)
        return [part.cpu() for part in parts]

    def require_same_names(self, names: Sequence[str], *, what: str) -> None:
        """The ordered ``names`` must be identical on every rank (SHA-256 vs rank 0).

        Run before a sequence of per-name collectives: a rank with one name
        more would issue one collective more and hang its peers.
        """
        mine = hashlib.sha256("\n".join(names).encode("utf-8")).digest()
        ref = self.broadcast_bytes(mine if self.rank == 0 else None, 32)
        if self.any_true(ref != mine):
            raise DistributedContractError(f"{what} differ between ranks")

    def sync_buffers_from_rank0(self, module: torch.nn.Module, *, what: str) -> None:
        """Overwrite every buffer of ``module`` with rank 0's (in place).

        DDP broadcasts rank 0's buffers at the start of each forward, but a
        training forward then updates them with the local batch (BatchNorm
        running statistics), and an EMA copy averages those local buffers.
        Before validation and a checkpoint save every rank must hold the model
        rank 0 writes, or the pooled metric belongs to no single model.
        """
        buffers = list(module.named_buffers())
        # Name, dtype and shape: a broadcast of buffers whose sizes differ
        # between ranks is not an exception but an abort (gloo EnforceNotMet,
        # SIGABRT), e.g. a non-persistent cache that follows the last batch
        # under broadcast_buffers=False (review round 2).
        self.require_same_names(
            [f"{n}|{b.dtype}|{tuple(b.shape)}" for n, b in buffers],
            what=f"{what} buffer names, dtypes or shapes",
        )
        for _, buf in buffers:
            dist.broadcast(buf.data, src=0)

    # -- agreement -------------------------------------------------------

    def failed_ranks(self, failed_here: bool) -> List[int]:
        """The ranks whose ``failed_here`` is true, the same list on every rank.

        One int64 all-reduce of ``world_size`` one-hot entries. Called only on
        the error path, after an agreement found a failure (so every rank
        calls it): the per-step agreements stay one short all-reduce.
        """
        flags = [0] * self.world_size
        flags[self.rank] = 1 if failed_here else 0
        return [r for r, f in enumerate(self.sum_ints(flags)) if f]

    def raise_agreed_failure(
        self, error: Optional[BaseException], failed_somewhere: bool, what: str
    ) -> None:
        """After an agreement: return if no rank failed, else raise on every rank.

        The failing rank logs its exception with traceback first (so "see
        their logs" holds even if what follows fails). Then every rank learns
        which ranks failed (failed_ranks, under ``keeping``: a peer lost during
        this diagnostic all-reduce must not replace the root cause, Codex P2 on
        #97). The failing rank adds a note naming the ranks and re-raises its
        exception; the others raise PeerRankError naming them.
        ``failed_somewhere`` must be the agreed value.
        """
        if not failed_somewhere:
            return
        if error is not None:
            logger.error("rank %d: %s failed (agreed with every rank; every rank raises)",
                         self.rank, what, exc_info=error)
        with self.keeping(error):
            ranks = self.failed_ranks(error is not None)
        if error is not None:
            error.add_note(f"[rank {self.rank}] {what}: agreed failure on rank(s) {ranks}; every rank raises")
            raise error
        raise PeerRankError(f"{what} failed on rank(s) {ranks} (see their logs)")

    @contextlib.contextmanager
    def keeping(self, error: Optional[BaseException]) -> Iterator[None]:
        """Wrap the agreement collective of a rank that may hold ``error``.

        If the collective itself fails (a peer process died, the process-group
        timeout), the caller still gets this rank's own exception -- the root
        cause -- with a note naming the failed agreement, not only the
        transport error (which stays attached as ``__context__``).
        """
        try:
            yield
        except Exception as exc:
            if error is None or exc is error:
                raise
            error.add_note(
                f"[rank {self.rank}] the agreement on this error failed too "
                f"({type(exc).__name__}: {exc}); the peers may not have been told"
            )
            raise error

    def run_agreed(self, fn: Callable[[], T], *, what: str) -> T:
        """Run ``fn`` on every rank; if it raised anywhere, raise everywhere.

        The rank that failed re-raises its own exception; the others raise
        PeerRankError naming the failing ranks (raise_agreed_failure). The
        closing all-reduce is also the barrier: no rank
        leaves before every rank finished ``fn`` (e.g. rank 0's checkpoint
        write is complete before any rank continues).
        """
        result: Any = None
        error: Optional[BaseException] = None
        try:
            result = fn()
        except Exception as exc:  # re-raised below, after the peers know
            error = exc
        with self.keeping(error):
            failed_somewhere = self.any_true(error is not None)
        self.raise_agreed_failure(error, failed_somewhere, what)
        return result

    def require_equal_int(self, value: int, *, what: str) -> int:
        """``value`` must be the same on every rank (min == max)."""
        lo, neg_hi = self._all_reduce_int([value, -value], dist.ReduceOp.MIN)
        hi = -neg_hi
        if lo != hi:
            raise DistributedContractError(
                f"{what} differs between ranks (min {lo}, max {hi})"
            )
        return value

    def require_rank0_agreement(self, values: Sequence[float], *, what: str) -> None:
        """Every rank's float64 ``values`` must equal rank 0's, bit for bit.

        Bitwise, so NaN == NaN and 0.0 != -0.0 (None is passed as NaN by
        callers). Mismatch raises DistributedContractError on every rank.
        """
        mine = torch.tensor([float(v) for v in values], dtype=torch.float64)
        ref = mine.clone().to(self.device)
        dist.broadcast(ref, src=0)
        mismatch = not torch.equal(
            mine.view(torch.int64), ref.cpu().view(torch.int64)
        )
        if self.any_true(mismatch):
            raise DistributedContractError(f"{what} differs from rank 0 on at least one rank")

    def check_exact_partition(
        self, indices: Sequence[int], dataset_len: int, *, what: str
    ) -> None:
        """The ranks' ``indices`` must cover ``range(dataset_len)`` exactly once.

        Counts every index over all ranks (one int64 all-reduce of length
        ``dataset_len``). Duplicates (DistributedSampler padding), gaps
        (drop_last, a non-distributed sampler on some ranks) and foreign
        indices raise DistributedContractError on every rank.
        """
        self.require_equal_int(dataset_len, what=f"{what}: dataset length")
        idx = torch.as_tensor(list(indices), dtype=torch.int64)
        out_of_range = bool(idx.numel()) and bool(((idx < 0) | (idx >= dataset_len)).any())
        if self.any_true(out_of_range):
            raise DistributedContractError(
                f"{what}: an index outside [0, {dataset_len}) on at least one rank"
            )
        if dataset_len == 0:
            return  # nothing to cover; any index was out of range above
        counts = torch.bincount(idx, minlength=dataset_len).to(torch.int64).to(self.device)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        counts = counts.cpu()
        duplicated = int((counts > 1).sum())
        missing = int((counts == 0).sum())
        if duplicated or missing:
            raise DistributedContractError(
                f"{what} is not an exact partition over {self.world_size} ranks: "
                f"{duplicated} sample(s) on more than one rank or batch, "
                f"{missing} of {dataset_len} sample(s) on none. Use "
                f"ExactDistributedEvalSampler (DistributedSampler pads with repeated "
                f"samples when the length is not a multiple of the world size)."
            )
