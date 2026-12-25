"""
runner_hex_v3.py
================
Canonical training runner for HexaNTK PDE operator pipeline.

Integrates:
- Anomaly detection (NaN/Inf/Loss-Spike via robust moving median)
- Replay capsule dumping for post-mortem debugging
- EMA model updates (via torch.optim.swa_utils.AveragedModel)
- Checkpoint orchestration (best/last/resume via CheckpointIntegrationManager)
- Mixed precision (AMP with GradScaler, bf16 preferred)
- Gradient clipping (clip_grad_norm_ before optimizer step)
- OOM rescue (gc.collect + cuda.empty_cache with safe variable cleanup)
- Operator adapter validation (OperatorAdapterV3)
- FailureSignature registration
- DistributedDataParallel (config.distributed, spec/DDP_RUNNER_v1.md): sampler
  set_epoch, equal step counts, one agreed skip decision per step, exact
  validation partition, metrics reduced as sufficient statistics, checkpoint
  writes and resume agreed across ranks

Best practices applied:
- GradScaler.unscale_ BEFORE clip_grad_norm_ (PyTorch AMP requirement)
- torch.isfinite check on loss BEFORE backward (skip update on NaN)
- non-finite total gradient norm skips the optimizer step and the EMA update;
  with a GradScaler its own skip (inf/NaN found by unscale_, seen as a scale
  backoff) skips the EMA update too and counts as a skipped step; a parameter
  that is non-finite after the step stops the run before any checkpoint
- NaN/Inf validation metric never becomes the best checkpoint (skip + record)
- Empty validation never becomes the best checkpoint (no measurement != 0.0)
- Best checkpoint is evaluated every epoch; last/resume every
  save_every_n_epochs AND after the final epoch
- Resume restores the EMA average and the best-metric state (full state)
- val_nrmse is the pooled relative L2 error sqrt(sum|e|^2 / sum|y|^2)
- set_to_none=True in zero_grad for memory efficiency
- Moving median for spike detection (robust vs regime changes: it follows a lasting rise)
- Warm-up scales the LR of the step only; the scheduler and every checkpoint see the unscaled one
- Replay capsule includes model state_dict (not just batch)
- OOM handler: del pred/loss → gc.collect → cuda.empty_cache → then rescue

References:
- PyTorch AMP best practices (7 rules to avoid NaN)
- PyTorch Lightning terminate_on_nan pattern
- APEBench rollout evaluation methodology
"""
from __future__ import annotations

__all__ = [
    "NonFiniteParameterError",
    "NonFiniteOptimizerStateError",
    "TrainingAnomalyDetector",
    "RunnerConfig",
    "HexTrainingRunner",
]

import collections
import contextlib
import dataclasses
import functools
import gc
import hashlib
import inspect
import json
import logging
import math
import statistics
import types
import typing
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
import torch._dynamo.eval_frame as _dynamo_eval_frame  # the B rule (torch.compile) needs its wrapper code
import torch.nn as nn
import torch.optim.sgd as _sgd_impl
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, IterableDataset

from checkpoint_integration_hex_v3 import (
    BestCheckpointPolicy,
    CheckpointIntegrationManager,
)
from ddp_hex_v3 import (
    DistributedContractError,
    DistributedRunContext,
    refuse_data_parallel,
    restore_rng_state_tensors,
    rng_state_tensors,
)
from ema_hex_v3 import create_ema_model
from failure_signature_hex_v3 import FailureSignature
from operator_adapter_hex_v3 import OperatorAdapterV3

logger = logging.getLogger(__name__)


class ConsecutiveSkipsError(RuntimeError):
    """``RunnerConfig.max_consecutive_skips`` skipped training steps in a row.

    Every skip protects the weights, but a run that skips every step trains
    nothing and would end with untrained weights as if it had succeeded (a NaN
    that does not go away, a GradScaler scale of 0). Raised at the N-th skip in
    a row, after a replay capsule and a FailureSignature of kind
    ``Consecutive_Skips_Exceeded``; distributed it is a held step error
    (spec/DDP_RUNNER_v1.md sections 3.6, 3.7) and every rank raises.
    """


class NonFiniteParameterError(RuntimeError):
    """A parameter is NaN/Inf right after the optimizer step (or in a resume checkpoint).

    The step has already written it: there is no rollback. The run stops here,
    before the EMA update and before any checkpoint, so no saved state carries
    the corrupted weights. Raised on the rank that sees it; distributed it is a
    held step error (spec/DDP_RUNNER_v1.md section 3.6) and every rank raises.
    Also raised by ``maybe_resume`` for a checkpoint whose weights, EMA
    weights or normalisation running statistics are NaN/Inf, before any
    training step (section 6).
    """


class NonFiniteOptimizerStateError(RuntimeError):
    """An optimizer state tensor is NaN/Inf right after the optimizer step (issue #133).

    Seen with float16 parameters only: the gradient norm is accumulated in
    float32 and stays finite, the parameters stay finite, but a float16 state
    overflows (Adam/RMSprop: the squared-gradient average above 65504). The
    update of that entry is then ``m / (sqrt(inf) + eps) = 0`` for the rest of
    the run: the weight freezes silently, and neither the norm gate nor
    NonFiniteParameterError sees it. Like a non-finite parameter there is no
    rollback: the run stops before the EMA update and before any checkpoint;
    distributed it is a held step error (spec/DDP_RUNNER_v1.md section 3.6).
    Also raised by ``maybe_resume``, for every dtype, when the loaded state is
    NaN/Inf (a checkpoint written before this check, a corrupted file, or a
    finite float32 state above 65504 that ``Optimizer.load_state_dict`` casts
    to float16 parameters), before any training step (section 6).
    """


def _all_finite(tensors: List[torch.Tensor]) -> bool:
    """True iff every element of every (non-empty, floating or complex) tensor is finite.

    Exact and overflow-free: the max-abs norm (ord=inf) of a tensor is finite
    iff every element is (no squaring, so 3e38 in float32 and 65504 in float16
    stay finite; NaN and +-inf propagate). One ``torch._foreach_norm`` per
    (device, dtype) group, as in ``clip_grad_norm_``: a single fused kernel per
    group on CUDA.
    """
    groups: Dict[Tuple[torch.device, torch.dtype], List[torch.Tensor]] = {}
    for t in tensors:
        groups.setdefault((t.device, t.dtype), []).append(t)
    finite = [torch.isfinite(torch.stack(torch._foreach_norm(ts, float("inf")))).all()
              for ts in groups.values()]
    return all(bool(f.item()) for f in finite)


def _norm_running_stats(module: nn.Module, prefix: str) -> List[Tuple[str, torch.Tensor]]:
    """``running_mean``/``running_var`` of every normalisation layer that tracks them.

    BatchNorm*/SyncBatchNorm/InstanceNorm* (``_NormBase``); without
    ``track_running_stats`` the buffers are None and nothing is listed, a lazy
    layer not yet materialised is skipped. These buffers must be finite,
    unlike buffers in general (an attention mask may hold -inf on purpose).
    """
    found = []
    for name, sub in module.named_modules():
        if isinstance(sub, nn.modules.batchnorm._NormBase):
            for key in ("running_mean", "running_var"):
                t = getattr(sub, key, None)
                if isinstance(t, torch.Tensor) and not nn.parameter.is_lazy(t):
                    found.append((f"{prefix}{name}.{key}" if name else f"{prefix}{key}", t))
    return found


def _optimizer_state_tensors(optimizer: torch.optim.Optimizer) -> Iterator[Tuple[Any, Any, torch.Tensor]]:
    """Yield (parameter, state key, tensor) for every tensor in ``optimizer.state``.

    Lists, tuples and nested dicts are walked (LBFGS keeps lists of tensors);
    the key is the outermost one.
    """
    for param, state in optimizer.state.items():
        if not isinstance(state, dict):
            continue
        for key, value in state.items():
            stack = [value]
            while stack:
                item = stack.pop()
                if torch.is_tensor(item):
                    yield param, key, item
                elif isinstance(item, dict):
                    stack.extend(item.values())
                elif isinstance(item, (list, tuple)):
                    stack.extend(item)


def _is_non_finite_metric(value: Any) -> bool:
    """True for a NaN/+-inf metric.

    Values math.isfinite() cannot judge (10**400, non-numeric, multi-element
    tensors) return False, so the checkpoint manager's contract rejects them.
    """
    try:
        return not math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


def _update_tensor_digest(h: Any, tensor: torch.Tensor) -> None:
    """Feed dtype, shape and bytes of a tensor into ``h``; the device does not count.

    Sparse layouts (COO, CSR, CSC, BSR, BSC) count by their value: coalesced COO
    indices and values, so an uncoalesced tensor equals its coalesced form and a
    CSR tensor equals the COO tensor of the same value (``.contiguous()`` refuses
    every non-strided layout).
    """
    t = tensor.detach()
    if t.layout != torch.strided:
        s = (t.cpu() if t.layout == torch.sparse_coo else t.cpu().to_sparse_coo()).coalesce()
        h.update(f"S|{s.dtype}|{tuple(s.shape)}|{s.sparse_dim()}|".encode("utf-8"))
        _update_tensor_digest(h, s.indices())
        _update_tensor_digest(h, s.values())
        return
    t = t.cpu().contiguous()
    h.update(f"T|{t.dtype}|{tuple(t.shape)}|".encode("utf-8"))
    h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())


def _module_digest(module: nn.Module, skip: frozenset = frozenset()) -> bytes:
    """SHA-256 over the names, dtypes, shapes and bytes of a module's state.

    A non-tensor entry (a module's ``get_extra_state()``) is digested like any
    other state value and refused if opaque (R8); before, it was skipped, so
    ranks with other extra state agreed. ``skip``: state names left out (the
    rank-local buffers at a mid-epoch save, v1.5); every name skipped is
    digested as a skipped name, so the key set still has to agree.
    """
    h = hashlib.sha256(_DIGEST_SCHEMA)
    for name, value in module.state_dict(keep_vars=False).items():
        if name in skip:
            h.update(f"{name}|skipped|".encode("utf-8"))
            continue
        h.update(f"{name}|".encode("utf-8"))
        if torch.is_tensor(value):
            _update_tensor_digest(h, value)
        else:
            _update_state_digest(h, value)
    return h.digest()


# The value types a state digest admits, held as objects and matched by identity
# (spec/DDP_RUNNER_v1.md section 6, R8). Before, any other object contributed only
# its type name: two classes of one name, or one class with other hidden
# attributes, digested alike (cross-family GPT-6 A7-R2 "opaque fallback"). And
# isinstance() would admit subclasses whose hex(), __format__ or items() write
# other bytes. collections.Counter: MultiStepLR keeps its milestones in one.
_DIGESTIBLE_TYPES: Tuple[type, ...] = (
    type(None), bool, int, float, complex, str, bytes, bytearray,
    set, frozenset, dict, collections.Counter, list, tuple,
    torch.Tensor, nn.Parameter, np.ndarray,
    *{t for t in np.sctypeDict.values() if isinstance(t, type) and issubclass(t, np.generic)},
)
# id() of a live, held object is unique: identity without calling a metaclass __eq__
_DIGESTIBLE_TYPE_IDS = frozenset(id(t) for t in _DIGESTIBLE_TYPES)

# Version of the encoding below, fed first into every shared-state digest. The
# digests are compared between ranks at run time only (never persisted), so a new
# version needs no migration; ranks running different encodings disagree, which is
# a refusal, never a false agreement (007acc2 R11: "Schema-ID erhoehen").
# v2 (R12 phase 2): NumPy dtypes encoded by their full schema (_dtype_token).
_DIGEST_SCHEMA = b"hexantk/shared-state-digest/v2\n"


def _dtype_token(dtype: np.dtype) -> str:
    """A canonical, typed encoding of a NumPy dtype: equal tokens mean equal meaning of equal bytes.

    ``dtype.str`` is not that: every structured dtype of one itemsize is ``|V<n>``,
    so ``[('x', i4), ('y', i4)]`` and ``[('u', i4), ('v', i4)]`` -- or two fields
    in another order, at other offsets, of other types -- digested alike with the
    same bytes (007acc2 R11, HX-R11-NUMPY; reproduced on 4e6bcf0). Encoded here:
    byte order, kind and size (``dtype.str``, which also carries datetime units);
    for a structured dtype its itemsize, alignment flag and every field in order
    with name, title, offset and (recursively) dtype; for a subarray its shape and
    base. A dtype with ``metadata`` is refused (TypeError): metadata is arbitrary
    Python state outside the bytes, not part of a canonical encoding.
    """
    if dtype.metadata:
        raise TypeError(
            f"state value with NumPy dtype metadata ({dtype!r}) cannot be compared between ranks "
            "(metadata is not part of the bytes)"
        )
    if dtype.names is not None:
        fields = []
        for name in dtype.names:
            sub, offset, *title = dtype.fields[name]
            if title and type(title[0]) is not str:
                # NumPy admits any object as a field title; its repr() is not canonical
                # (a frozenset's order follows the process's PYTHONHASHSEED), so equal
                # states would digest differently on two ranks (Codex P2 on aac364f)
                raise TypeError(
                    f"state value with a NumPy field title of type {type(title[0]).__qualname__} "
                    f"(field {name!r}) cannot be compared between ranks (only str titles are encoded)"
                )
            label = repr(title[0]) if title else ""
            fields.append(f"{len(name)}:{name}|{label}|@{offset}|{_dtype_token(sub)}")
        aligned = "a" if dtype.isalignedstruct else ""
        return f"R{dtype.itemsize}{aligned}{{{';'.join(fields)}}}"
    if dtype.subdtype is not None:
        base, shape = dtype.subdtype
        return f"U{shape}{_dtype_token(base)}"
    return dtype.str


def _update_state_digest(h: Any, value: Any) -> None:
    """Feed a canonical, rank-independent encoding of a ``state_dict`` value into ``h``.

    Exact for what optimizer, scheduler and GradScaler states hold: tensors and
    NumPy arrays (dtype schema, shape, bytes), NumPy scalars (dtype schema, bytes), floats
    (``float.hex``, so -0.0, NaN and every ulp count), complex numbers, ints,
    bools, strings, bytes, None, and dicts/lists/tuples/sets of them (dict keys
    and set elements sorted by their encoding). Every value is typed: 1, 1.0,
    True and np.int64(1) differ. Any other object -- including a subclass of an
    admitted type -- raises TypeError: its bytes are not known, and neither its
    ``repr`` (a memory address) nor its type name (forgeable, not unique) says
    whether two ranks hold the same state.
    """
    if id(type(value)) not in _DIGESTIBLE_TYPE_IDS:
        cls = type(value)
        raise TypeError(
            f"state value of type {cls.__module__}.{cls.__qualname__} cannot be compared "
            "between ranks (only tensors, NumPy values and plain Python scalars and "
            "containers are digested; other objects are refused, not named)"
        )
    if torch.is_tensor(value):
        _update_tensor_digest(h, value)
    elif isinstance(value, np.ndarray):
        if value.dtype.hasobject:  # object arrays: their elements, not pointers
            h.update(f"A|{_dtype_token(value.dtype)}|{value.shape}|".encode("utf-8"))
            _update_state_digest(h, value.reshape(-1).tolist())
        else:
            a = np.ascontiguousarray(value)
            h.update(f"A|{_dtype_token(a.dtype)}|{a.shape}|".encode("utf-8"))
            h.update(a.tobytes())
    elif isinstance(value, np.generic):
        a = np.asarray(value)
        if a.dtype.hasobject:
            h.update(f"g|{_dtype_token(a.dtype)}|".encode("utf-8"))
            _update_state_digest(h, value.item())
        else:
            h.update(f"g|{_dtype_token(a.dtype)}|".encode("utf-8"))
            h.update(a.tobytes())
    elif isinstance(value, bool) or value is None:
        h.update(f"{value!r};".encode("utf-8"))
    elif isinstance(value, int):
        h.update(f"i{value};".encode("utf-8"))
    elif isinstance(value, float):
        h.update(f"f{value.hex()};".encode("utf-8"))
    elif isinstance(value, complex):
        h.update(f"c{value.real.hex()},{value.imag.hex()};".encode("utf-8"))
    elif isinstance(value, str):
        h.update(f"s{len(value)}:{value};".encode("utf-8"))
    elif isinstance(value, (bytes, bytearray)):
        h.update(f"b{len(value)}:".encode("utf-8"))
        h.update(bytes(value))
    elif isinstance(value, (set, frozenset)):
        elements = []
        for element in value:
            e = hashlib.sha256()
            _update_state_digest(e, element)
            elements.append(e.digest())
        h.update(f"S{len(elements)}{{".encode("utf-8"))
        for element_digest in sorted(elements):
            h.update(element_digest)
        h.update(b"}")
    elif isinstance(value, dict):
        items = []
        for key, item in value.items():
            k = hashlib.sha256()
            _update_state_digest(k, key)
            items.append((k.digest(), item))
        h.update(f"d{len(items)}{{".encode("utf-8"))
        for key_digest, item in sorted(items, key=lambda pair: pair[0]):
            h.update(key_digest)
            _update_state_digest(h, item)
        h.update(b"}")
    else:  # list or tuple: the last admitted types
        h.update(f"l{len(value)}[".encode("utf-8"))
        for item in value:
            _update_state_digest(h, item)
        h.update(b"]")


def _state_digest(state: Any) -> bytes:
    """SHA-256 of a ``state_dict`` (see ``_update_state_digest``); pass None for an absent component."""
    h = hashlib.sha256(_DIGEST_SCHEMA)
    _update_state_digest(h, state)
    return h.digest()


# Equal state_dict() bytes mean equal future training only for classes whose
# state_dict() carries everything step() reads (spec/DDP_RUNNER_v1.md section 6,
# R8). The built-in classes measured to have that property (torch 2.6.0: load the
# state into an instance built with other arguments, step on, same learning rates /
# parameters) are held here as objects at import and matched by identity: a
# class's __module__ and __qualname__ are writable, so a foreign class can carry
# the names "torch.optim.lr_scheduler" and "StepLR" (cross-family GPT-6 R8-01).
# Not admitted: LambdaLR and MultiplicativeLR (a plain function or lambda is not in
# their state: other functions on two ranks gave 0.0531 vs 0.0262 after 3 steps)
# and CyclicLR (a custom scale_fn is not in its state either).
_lrs = torch.optim.lr_scheduler
_TRUSTED_SCHEDULERS: Tuple[type, ...] = (
    _lrs.StepLR, _lrs.MultiStepLR, _lrs.ConstantLR, _lrs.LinearLR, _lrs.ExponentialLR,
    _lrs.PolynomialLR, _lrs.CosineAnnealingLR, _lrs.CosineAnnealingWarmRestarts,
    _lrs.ReduceLROnPlateau, _lrs.OneCycleLR, _lrs.SequentialLR, _lrs.ChainedScheduler,
)
# their inner schedulers drive the learning rate and must pass the same check
_COMPOSITE_SCHEDULERS: Tuple[type, ...] = (_lrs.SequentialLR, _lrs.ChainedScheduler)
_TRUSTED_OPTIMIZERS: Tuple[type, ...] = tuple(
    cls for cls in (
        getattr(torch.optim, name, None)
        for name in ("Adadelta", "Adafactor", "Adagrad", "Adam", "Adamax", "AdamW", "ASGD",
                     "LBFGS", "NAdam", "RAdam", "RMSprop", "Rprop", "SGD", "SparseAdam")
    )
    if isinstance(cls, type)
)
_TRUSTED_GRAD_SCALERS: Tuple[type, ...] = (torch.amp.GradScaler,)
# Instance-level step: torch's own LR schedulers wrap optimizer.step on the
# instance (lr_scheduler.patch_track_step_called). Tolerated only as exactly that
# wrapper around the class's held step (_instance_step_admitted, R12).
_OPTIMIZER_INSTANCE_OVERRIDES_TOLERATED = frozenset({"step"})
# Hooks that rewrite an optimizer's exported or loaded state
# (Optimizer.register_state_dict_*_hook, register_load_state_dict_*_hook).
_OPTIMIZER_EXPORT_HOOKS = (
    "_optimizer_state_dict_pre_hooks", "_optimizer_state_dict_post_hooks",
    "_optimizer_load_state_dict_pre_hooks", "_optimizer_load_state_dict_post_hooks",
)
# Identity of the class alone does not pin its behaviour: a method can be replaced
# on the class process-wide (``torch.optim.SGD.step = ...``) and still pass
# ``type(obj) is SGD`` (Quella F2-A, 2026-11-11). Identity of the methods does not
# pin it either (007acc2 R10.1/R11, R12): a function keeps its identity while its
# ``__code__``, defaults, globals or closure cells change in place; a method calls
# helpers nobody listed (``SGD._init_group``, ``GradScaler._maybe_opt_step``) and
# module functions (``torch.optim.sgd._single_tensor_sgd``); torch's own step
# wrapper can be rebuilt around the held function with foreign ``__globals__``.
#
# The behaviour is therefore held at import as a graph and compared by identity
# at every leaf (_HELD, _behaviour_changed):
#
# - every callable or descriptor in the ``__dict__`` of every class of the MRO
#   (except ``object``) of each trusted class, plus the MRO and the metaclass; an
#   added or removed entry is a change, also on a base class (``super()`` calls
#   reach base methods an override shadows);
# - for every function reached: code object, globals dict, defaults, kwdefaults,
#   the value of every name its code (and nested code) may load as a global
#   (``co_names``, a superset; also names absent at import, so a module global
#   added later that shadows a builtin is a change), and every closure cell;
#   functions found there are followed without a depth limit (cycles once);
# - the lazy dynamo cache ``fn.__dynamo_disable`` (torch._disable_dynamo calls
#   it instead of ``fn``) must be torch's disable wrapper around ``fn``;
# - carriers (WP3, v1.6): an object that calls a function it carries is held by
#   identity AND by what it carries, because the carried parts change in place
#   while the carrier keeps its identity: ``functools.partial`` (``__setstate__``
#   replaces func/args/keywords; the keywords dict is mutable),
#   ``functools.partialmethod`` (plain attributes), an ``lru_cache`` wrapper
#   (``__wrapped__``) and torch._dynamo's ``DisableContext`` (its ``callback``; the
#   closure of a wrapper reaches it when torch.compile ran before this import, v1.12).
#   Exactly these types; they are queued like functions, so a partial that carries
#   itself ends (no recursion);
# - torch._dynamo's ``_stance`` (torch.compiler.set_stance rebinds it, and its
#   attributes can be assigned) is held by what it does to a function under
#   ``disable`` (_stance_effect), not by identity;
# - every other behaviour-carrying object reached must be of a kind that is
#   opaque by design (_opaque: classes, C functions and descriptors, typing
#   aliases, the descriptors of _DESCRIPTORS whose functions are followed). A
#   callable instance or descriptor of any other type cannot be held (its type's
#   ``__call__``/``__get__`` and its attributes decide what runs): it is listed
#   in ``_GRAPH.unheld`` and every admission is refused (_PINS_MISSING). torch
#   2.6.0: none.
#
# A function that differs from the held one is admitted only as one of torch's
# own wrappers around it (_WRAPPER_RULES): same code object AND same globals dict
# as torch's wrapper (both taken from torch's source code objects, not built), no
# defaults, and the wrapped cell holding the held function (or another admitted
# wrapper of it). Rule 1: Optimizer.profile_hook_step, installed by torch on the
# first instance (Optimizer._patch_step_function). Rule 2: torch._dynamo's
# DisableContext wrapper, installed by torch.compile (TorchPatcher.patch:
# ``_init_group`` of every optimizer, ``torch.optim.<opt>._fused_<opt>``) with a
# DisableContext whose callback is None. torch sets it with setattr on every
# optimizer class, so a class that only inherits the method gets an entry of its own
# (torch 2.12.1: AdamW from Adam; torch 2.6.0: none). Such an added entry is admitted
# if it wraps the method the class ran at that place at import (_wraps_inherited).
#
# Not covered (named limits): a change before this module is imported; C/ATen
# kernels and builtins (only module globals that shadow them); attributes reached
# through a module or class object that is not held (``torch.foo``); mutable data
# (class constants, list defaults changed in place) is state, not behaviour; and
# this is a same-process predicate, no isolation against hostile code in the rank.
_MISSING = object()
_EMPTY_CELL = object()
_DESCRIPTORS = (staticmethod, classmethod, property, types.MethodType)
_CARRIER = object()  # second field of a carrier node (a function node has its code object there)
_LRU_WRAPPER = type(functools.lru_cache(maxsize=None)(len))
_DYNAMO_STANCE = getattr(_dynamo_eval_frame, "DynamoStance", None)
# Stances under which torch's _callback_from_stance(None) is None: a function under
# ``disable`` runs in plain Python, whatever torch.compile may do elsewhere.
# "eager_on_recompile" is not one of them (it lets cached compiled code run).
_STANCES_OFF = frozenset({
    "default", "force_eager", "fail_on_recompile", "eager_then_compile", "aot_eager_then_compile",
})
_OPAQUE_TYPES = (
    types.BuiltinFunctionType, types.MethodDescriptorType, types.WrapperDescriptorType,
    types.MethodWrapperType, types.ClassMethodDescriptorType, types.GetSetDescriptorType,
    types.MemberDescriptorType, types.GenericAlias,
    *(t for t in (getattr(typing, n, None) for n in ("_BaseGenericAlias", "_SpecialForm")) if isinstance(t, type)),
)


def _cell_value(cell: Any) -> Any:
    try:
        return cell.cell_contents
    except ValueError:  # an empty cell
        return _EMPTY_CELL


def _global_names(code: types.CodeType) -> Tuple[str, ...]:
    """Every name ``code`` or code nested in it may load as a global (``co_names`` is a superset)."""
    names: set = set()
    stack = [code]
    while stack:
        current = stack.pop()
        names.update(current.co_names)
        stack.extend(c for c in current.co_consts if isinstance(c, types.CodeType))
    return tuple(sorted(names))


def _nested_code(code: Optional[types.CodeType], path: Tuple[str, ...]) -> Optional[types.CodeType]:
    """The code object of the definition nested in ``code`` along ``path``; None unless unique."""
    for name in path:
        found = [c for c in (code.co_consts if code is not None else ())
                 if isinstance(c, types.CodeType) and c.co_name == name]
        if len(found) != 1:
            return None
        code = found[0]
    return code


def _is_behaviour(value: Any) -> bool:
    return callable(value) or hasattr(type(value), "__get__")


def _carried(value: Any) -> Optional[Tuple[Any, Any, Any]]:
    """``(func, args, keywords)`` as a carrier holds them now; None if ``value`` is no carrier.

    Exact types only: a subclass may override ``__call__``/``__get__`` and is no
    known carrier (it is listed as unheld). ``partial`` exposes its parts through
    read-only members of the type; ``partialmethod`` and the ``lru_cache`` wrapper
    keep them in the instance ``__dict__`` (read there, not through ``getattr``).
    """
    kind = type(value)
    if kind is functools.partial:
        return (value.func, value.args, value.keywords)
    if kind is _dynamo_eval_frame.DisableContext:
        attrs = vars(value)
        return (dict.get(attrs, "callback", _MISSING) if type(attrs) is dict else _MISSING, (), None)
    if kind is functools.partialmethod or kind is _LRU_WRAPPER:
        attrs = vars(value)
        if type(attrs) is not dict:
            return (_MISSING, _MISSING, _MISSING)
        if kind is _LRU_WRAPPER:
            return (dict.get(attrs, "__wrapped__", _MISSING), (), None)
        return tuple(dict.get(attrs, name, _MISSING) for name in ("func", "args", "keywords"))
    return None


def _stance_effect(value: Any) -> Optional[Tuple[str, bool]]:
    """What the dynamo stance ``value`` does to a function under ``disable``; None if it is no stance."""
    if _DYNAMO_STANCE is None or type(value) is not _DYNAMO_STANCE:
        return None
    name, skip = (dict.get(vars(value), key) for key in ("stance", "skip_guard_eval_unsafe"))
    if type(name) is not str or type(skip) is not bool:
        return None
    return ("off" if name in _STANCES_OFF else name, skip)


def _opaque(value: Any) -> bool:
    """A behaviour-carrying leaf that is held by identity alone, by design (named limit:
    what a class, a C function or a typing alias does is not followed)."""
    return (value is _MISSING or value is _EMPTY_CELL or isinstance(value, type)
            or any(type(value) is d for d in _DESCRIPTORS) or isinstance(value, _OPAQUE_TYPES))


def _class_items(cls: type) -> Dict[Tuple[type, str], Any]:
    owners = [owner for owner in cls.__mro__ if owner is not object]
    return {(owner, name): value for owner in owners for name, value in vars(owner).items()
            if _is_behaviour(value)}


class _Graph:
    """Held functions (by id) and, per root, the ids reachable from it in snapshot order."""

    def __init__(self) -> None:
        self.nodes: Dict[int, Tuple[Any, ...]] = {}
        # behaviour-carrying leaves of a kind that can neither be followed nor is opaque by design
        self.unheld: List[Any] = []

    @staticmethod
    def _inner(value: Any) -> List[Any]:
        """Functions a descriptor carries (their attributes are read-only, the functions are held)."""
        if not isinstance(value, _DESCRIPTORS):
            return []
        return [i for i in (getattr(value, a, None) for a in ("__func__", "fget", "fset", "fdel")) if i is not None]

    def _edge(self, value: Any, pending: List[Any]) -> Tuple[str, Any]:
        if isinstance(value, types.FunctionType):
            if id(value) not in self.nodes:
                self.nodes[id(value)] = ()  # reserved: each function is recorded once (cycles)
                pending.append(value)
            return ("fn", value)
        if _carried(value) is not None:
            if id(value) not in self.nodes:
                self.nodes[id(value)] = ()  # reserved like a function (a carrier may carry itself)
                pending.append(value)
            return ("leaf", value)
        effect = _stance_effect(value)
        if effect is not None:
            return ("stance", effect)
        for inner in self._inner(value):
            self._edge(inner, pending)
        if _is_behaviour(value) and not _opaque(value) and not any(value is u for u in self.unheld):
            self.unheld.append(value)
        return ("leaf", value)

    def _reachable(self, edges: List[Tuple[str, Any]]) -> List[int]:
        """Ids of every held function reachable from ``edges`` (also through nodes held for other roots)."""
        seen: Dict[int, None] = {}
        stack = [value for _, value in edges]
        while stack:
            value = stack.pop()
            stack.extend(self._inner(value))
            node = self.nodes.get(id(value))
            if node is None or node[0] is not value or id(value) in seen:
                continue
            seen[id(value)] = None
            if node[1] is _CARRIER:
                _, _, func, _, args, _, kws = node
                stack.append(func[1])
                stack.extend(v for _, v in args)
                stack.extend(e[1] for _, e in kws)
                continue
            _, _, _, _, defaults, _, kws, refs, cells = node
            stack.extend(v for _, v in defaults)
            stack.extend(e[1] for _, e in kws)
            stack.extend(e[1] for _, e in refs)
            stack.extend(v for _, v in cells)
        return list(seen)

    def hold(self, roots: List[Any]) -> Tuple[List[Tuple[str, Any]], List[int]]:
        pending: List[Any] = []
        edges = [self._edge(root, pending) for root in roots]
        while pending:
            fn = pending.pop()
            parts = _carried(fn)
            if parts is not None:
                func, args, kwd = parts
                self.nodes[id(fn)] = (
                    fn, _CARRIER, self._edge(func, pending),
                    args, tuple(self._edge(a, pending) for a in (args if type(args) is tuple else ())),
                    kwd, tuple((k, self._edge(v, pending)) for k, v in
                               (sorted(kwd.items(), key=lambda kv: repr(kv[0])) if type(kwd) is dict else ())),
                )
                continue
            glb = fn.__globals__
            kwd = fn.__kwdefaults__
            self.nodes[id(fn)] = (
                fn, fn.__code__, glb, fn.__defaults__,
                tuple(self._edge(d, pending) for d in fn.__defaults__ or ()),
                kwd, tuple((k, self._edge(v, pending)) for k, v in sorted((kwd or {}).items())),
                tuple((n, self._edge(dict.get(glb, n, _MISSING), pending)) for n in _global_names(fn.__code__)),
                tuple(self._edge(_cell_value(c), pending) for c in fn.__closure__ or ()),
            )
        return edges, self._reachable(edges)


_GRAPH = _Graph()


def _rule_env(code: Optional[types.CodeType], owner: types.FunctionType) -> Optional[Tuple[Any, ...]]:
    """A wrapper code object nested in ``owner`` with the names it loads from ``owner``'s
    globals, held like a function's, and ``owner``'s builtins.

    The builtins are part of what a wrapper runs with: a function made from the same
    code in the same globals while ``__builtins__`` pointed elsewhere resolves
    ``isinstance``/``len``/... through that other mapping (WP2, v1.5). A function's
    ``__builtins__`` is fixed at creation and read-only, so identity suffices.
    """
    if code is None:
        return None
    glb = owner.__globals__
    names = _global_names(code)
    edges, reach = _GRAPH.hold([dict.get(glb, n, _MISSING) for n in names])
    return (code, glb, tuple(zip(names, edges)), reach, owner.__builtins__)


_PROFILE_HOOK_STEP = inspect.getattr_static(torch.optim.Optimizer, "profile_hook_step").__func__
_DISABLE_CALL = _dynamo_eval_frame.DisableContext.__call__
_SCHEDULER_INIT = torch.optim.lr_scheduler.LRScheduler.__init__
_PROFILE_ENV = _rule_env(_nested_code(_PROFILE_HOOK_STEP.__code__, ("wrapper",)), _PROFILE_HOOK_STEP)
_DISABLE_ENV = _rule_env(_nested_code(_DISABLE_CALL.__code__, ("_fn",)), _DISABLE_CALL)
_SCHED_STEP_ENV = _rule_env(
    _nested_code(_SCHEDULER_INIT.__code__, ("patch_track_step_called", "wrap_step", "wrapper")),
    _SCHEDULER_INIT,
)


def _disable_context_admitted(cells: Dict[str, Any]) -> bool:
    ctx = cells.get("self", _MISSING)
    return (type(ctx) is _dynamo_eval_frame.DisableContext and type(vars(ctx)) is dict
            and dict.get(vars(ctx), "callback", _MISSING) is None)


# (env, name of the cell holding the wrapped function, check of the other cells)
_WRAPPER_RULES = tuple(
    (env, inner, admit) for env, inner, admit in (
        (_PROFILE_ENV, "func", lambda cells: True),
        (_DISABLE_ENV, "fn", _disable_context_admitted),
    ) if env is not None
)


def _wrapper_cells(fn: Any, env: Optional[Tuple[Any, ...]]) -> Optional[Dict[str, Any]]:
    """The closure of ``fn`` by name if ``fn`` is a function made from ``env``'s code in
    ``env``'s globals with ``env``'s builtins."""
    if env is None or type(fn) is not types.FunctionType:
        return None
    code = env[0]
    if fn.__code__ is not code or fn.__globals__ is not env[1] or fn.__builtins__ is not env[4]:
        return None
    if fn.__defaults__ is not None or fn.__kwdefaults__ is not None:
        return None
    return dict(zip(code.co_freevars, (_cell_value(c) for c in fn.__closure__ or ())))


def _dynamo_cache(fn: types.FunctionType) -> Any:
    """``fn.__dynamo_disable``, which torch._disable_dynamo calls instead of ``fn`` (_MISSING: none)."""
    attrs = vars(fn)
    return dict.get(attrs, "__dynamo_disable", _MISSING) if type(attrs) is dict else _EMPTY_CELL


def _wraps(current: Any, held: Any) -> bool:
    """``current`` is ``held`` or a chain of torch's own wrappers (_WRAPPER_RULES) around it.

    The dynamo cache of every wrapper on the way must lead to ``held`` too:
    ``functools.wraps`` copies the genuine one, a foreign one would run instead of
    the wrapper (v1.12).
    """
    pending, done = [current], set()
    while pending:
        current = pending.pop()
        seen: set = set()
        while current is not held and id(current) not in done:
            if id(current) in seen:
                return False
            seen.add(id(current))
            for env, inner, admit in _WRAPPER_RULES:
                cells = _wrapper_cells(current, env)
                if cells is not None and admit(cells):
                    cache = _dynamo_cache(current)
                    if cache is not _MISSING:
                        pending.append(cache)
                    current = cells.get(inner, _MISSING)
                    break
            else:
                return False
        done |= seen
    return True


def _edge_intact(edge: Tuple[str, Any], current: Any) -> bool:
    kind, held = edge
    return (current is held or (kind == "fn" and _wraps(current, held))
            or (kind == "stance" and _stance_effect(current) == held))


def _changed_ref(glb: Dict[str, Any], refs: Tuple[Tuple[str, Tuple[str, Any]], ...]) -> Optional[str]:
    return next((name for name, edge in refs if not _edge_intact(edge, dict.get(glb, name, _MISSING))), None)


def _refs_intact(glb: Dict[str, Any], refs: Tuple[Tuple[str, Tuple[str, Any]], ...]) -> bool:
    return _changed_ref(glb, refs) is None


def _carrier_problem(node: Tuple[Any, ...]) -> Optional[str]:
    """What of a held carrier changed (None: nothing): its function, its positional
    arguments (a tuple, compared by identity) or its keywords (the dict by identity
    and every entry, since the dict changes in place)."""
    obj, _, func_edge, args, _, kwd, kw_edges = node
    parts = _carried(obj)
    if parts is None:
        return "type"
    func, now_args, now_kwd = parts
    if not _edge_intact(func_edge, func):
        return "func"
    if now_args is not args:
        return "args"
    if now_kwd is not kwd or (type(kwd) is dict and (
            len(kwd) != len(kw_edges) or not all(_edge_intact(e, dict.get(kwd, k, _MISSING)) for k, e in kw_edges))):
        return "keywords"
    return None


def _node_problem(node: Tuple[Any, ...]) -> Optional[str]:
    """What of a held function or carrier changed (None: nothing)."""
    if node[1] is _CARRIER:
        return _carrier_problem(node)
    fn, code, glb, defaults, default_edges, kwd, kw_edges, refs, cells = node
    if fn.__code__ is not code:
        return "__code__"
    if fn.__globals__ is not glb:
        return "__globals__"
    if fn.__defaults__ is not defaults or not all(_edge_intact(e, d) for e, d in zip(default_edges, defaults or ())):
        return "__defaults__"
    if fn.__kwdefaults__ is not kwd or (kwd is not None and (
            len(kwd) != len(kw_edges) or not all(_edge_intact(e, dict.get(kwd, k, _MISSING)) for k, e in kw_edges))):
        return "__kwdefaults__"
    name = _changed_ref(glb, refs)
    if name is not None:
        return f"global {name}"
    closure = fn.__closure__ or ()
    if len(closure) != len(cells) or not all(_edge_intact(e, _cell_value(c)) for e, c in zip(cells, closure)):
        return "closure cell"
    # torch._disable_dynamo calls fn.__dynamo_disable (a lazy cache it sets on the first call)
    cache = _dynamo_cache(fn)
    if cache is not _MISSING and (cache is fn or not _wraps(cache, fn)):
        return "__dynamo_disable"
    return None


def _node_intact(node: Tuple[Any, ...]) -> bool:
    return _node_problem(node) is None


def _snapshot(cls: type) -> Tuple[Any, ...]:
    items = _class_items(cls)
    edges, reach = _GRAPH.hold(list(items.values()))
    return (cls.__mro__, type(cls), dict(zip(items, edges)), reach)


# the wrappers read ``self.callback`` and ``_stance.stance`` through these classes
_DYNAMO_CLASSES: Tuple[type, ...] = tuple(
    cls for cls in (_dynamo_eval_frame.DisableContext, _DYNAMO_STANCE) if cls is not None
)
_HELD: Dict[type, Tuple[Any, ...]] = {
    cls: _snapshot(cls)
    for cls in (*_TRUSTED_SCHEDULERS, *_TRUSTED_OPTIMIZERS, *_TRUSTED_GRAD_SCALERS, *_DYNAMO_CLASSES)
}
# 007acc2 R11 named these; the graph must hold them, else every admission is refused.
_REQUIRED_PINS: Tuple[Tuple[type, Any, str], ...] = (
    (torch.optim.SGD, torch.optim.SGD, "_init_group"),
    (torch.optim.SGD, torch.optim.Optimizer, "_optimizer_step_code"),
    (torch.optim.SGD, torch.optim.Optimizer, "profile_hook_step"),
    (torch.amp.GradScaler, torch.amp.GradScaler, "_maybe_opt_step"),
    *((torch.optim.SGD, _sgd_impl, name) for name in ("sgd", "_single_tensor_sgd", "_multi_tensor_sgd", "_fused_sgd")),
)


def _missing_pins() -> List[str]:
    missing = []
    for root, owner, name in _REQUIRED_PINS:
        _, _, items, reach = _HELD[root]
        if isinstance(owner, type):
            held = (owner, name) in items
        else:
            value = vars(owner).get(name, _MISSING)
            held = isinstance(value, types.FunctionType) and id(value) in reach
        if not held:
            missing.append(f"<not held: {getattr(owner, '__name__', owner)}.{name}>")
    for label, env in (("profile_hook_step", _PROFILE_ENV), ("DisableContext", _DISABLE_ENV),
                       ("LRScheduler step", _SCHED_STEP_ENV)):
        if env is None:
            missing.append(f"<no {label} wrapper code in this torch>")
    for value in _GRAPH.unheld:
        kind = type(value)
        missing.append(f"<unheld carrier: {kind.__module__}.{kind.__qualname__}>")
    return missing


_PINS_MISSING = _missing_pins()


def _label(owner: Any, name: str) -> str:
    return f"{getattr(owner, '__qualname__', owner)}.{name}"


def _behaviour_changed(cls: type) -> List[str]:
    """What of ``cls``'s held behaviour differs now; empty if nothing does.

    DisableContext and DynamoStance are checked with every class: the B rule admits
    the wrappers of the first, and ``_fn`` reads ``self.callback`` and
    ``_stance.stance`` through them (a class-level property added later would
    override the instance's value).
    """
    if cls not in _HELD:
        return ["<no snapshot>"]
    out = list(_PINS_MISSING) + _class_drift(cls)
    for helper in _DYNAMO_CLASSES:
        if cls is not helper:
            out += _class_drift(helper)
    nodes = _GRAPH.nodes
    for label, env in (("profile_hook_step wrapper", _PROFILE_ENV), ("DisableContext wrapper", _DISABLE_ENV)):
        if env is not None and not (_refs_intact(env[1], env[2])
                                    and all(_node_intact(nodes[i]) for i in env[3])):
            out.append(f"<{label} globals>")
    return out


def _wraps_inherited(
    items: Dict[Tuple[type, str], Tuple[str, Any]], mro: Tuple[type, ...], owner: type, name: str, added: Any
) -> bool:
    """``added``, a new entry on ``owner``, behaves as the method found behind ``owner`` in the held MRO of the
    checked class (not in ``owner``'s own MRO: with two bases the class may run another method)."""
    behind = mro[mro.index(owner) + 1:]
    inherited = next((items[(base, name)] for base in behind if (base, name) in items), None)
    return inherited is not None and _edge_intact(inherited, added)


def _class_drift(cls: type) -> List[str]:
    mro, meta, items, reach = _HELD[cls]
    out: List[str] = []
    if len(cls.__mro__) != len(mro) or any(a is not b for a, b in zip(cls.__mro__, mro)):
        out.append("<mro>")
    if type(cls) is not meta:
        out.append("<metaclass>")
    current = _class_items(cls)
    for key in sorted(set(current) | set(items), key=lambda k: _label(*k)):
        if key not in items:
            if key[0] not in mro or not _wraps_inherited(items, mro, *key, current[key]):
                out.append(_label(*key) + " (added)")
        elif key not in current:
            out.append(_label(*key) + " (removed)")
        elif not _edge_intact(items[key], current[key]):
            out.append(_label(*key))
    nodes = _GRAPH.nodes
    for i in reach:
        problem = _node_problem(nodes[i])
        if problem is not None:
            fn = nodes[i][0]
            name = getattr(fn, "__qualname__", None) or type(fn).__qualname__
            out.append(f"{getattr(fn, '__module__', '?')}.{name} {problem} (changed in place)")
    return out


def _instance_step_admitted(obj: Any, cls: type) -> bool:
    """An instance-level ``step`` is admitted only as torch's LR-scheduler wrapper of this object's class step."""
    step = dict.get(vars(obj), "step", _MISSING)
    cells = _wrapper_cells(step, _SCHED_STEP_ENV)
    if cells is None or not (_refs_intact(_SCHED_STEP_ENV[1], _SCHED_STEP_ENV[2])
                             and all(_node_intact(_GRAPH.nodes[i]) for i in _SCHED_STEP_ENV[3])):
        return False
    ref = cells.get("opt_ref", _MISSING)
    if type(ref) is not weakref.ReferenceType or ref() is not obj:
        return False
    owner = next((o for o in cls.__mro__ if (o, "step") in _HELD[cls][2]), None)
    return owner is not None and _edge_intact(_HELD[cls][2][(owner, "step")], cells.get("func", _MISSING))


# Optimizer step hooks change the update without changing its state_dict
# (007acc2 HX-R10-02): a registered hook, global or on the instance, is refused.
_GLOBAL_STEP_HOOKS = ("_global_optimizer_pre_hooks", "_global_optimizer_post_hooks")
_INSTANCE_STEP_HOOKS = ("_optimizer_step_pre_hooks", "_optimizer_step_post_hooks")


def _step_hooks(obj: Any) -> List[str]:
    """The registered step hooks the wrapper would call; a registry that is not an empty OrderedDict counts."""
    found = []
    for scope, names in ((_PROFILE_HOOK_STEP.__globals__, _GLOBAL_STEP_HOOKS), (vars(obj), _INSTANCE_STEP_HOOKS)):
        for key in names:
            registry = dict.get(scope, key, _MISSING)
            if type(registry) is not collections.OrderedDict or len(registry):
                found.append(key)
    return found


def _foreign_containers(opt: Any) -> List[str]:
    """Which of ``param_groups`` and ``state`` are not kept in the containers torch builds.

    ``step`` reads the learning rate and the moments through them: a subclass (or
    another ``default_factory``) can hand the step other values than ``state_dict()``
    exports. An ``OrderedDict`` as a group is what a user may pass and is admitted.
    """
    attrs, out = vars(opt), []
    groups, state = dict.get(attrs, "param_groups"), dict.get(attrs, "state")
    if type(groups) is not list or not all(
        (type(g) is dict or type(g) is collections.OrderedDict) and type(dict.get(g, "params")) is list for g in groups
    ):
        out.append("param_groups")
    if type(state) is not collections.defaultdict or state.default_factory is not dict or not all(
        type(entry) is dict for entry in state.values()
    ):
        out.append("state")
    return out


def _is_method(attr: Any) -> bool:
    """A class attribute an instance attribute of the same name would replace as behaviour."""
    return callable(attr) or isinstance(attr, classmethod)


def _comparable_state(
    obj: Any, trusted: Tuple[type, ...], what: str, *, tolerated: frozenset = frozenset()
) -> Any:
    """``obj.state_dict()`` if equal states mean equal behaviour on every rank; None for None.

    Refused with DistributedContractError before ``state_dict()`` runs, by
    ``_admit_behaviour`` (also called immediately before every optimizer step).
    """
    if obj is None:
        return None
    _admit_behaviour(obj, trusted, what, tolerated=tolerated)
    return obj.state_dict()


def _admit_behaviour(
    obj: Any, trusted: Tuple[type, ...], what: str, *, tolerated: frozenset = frozenset()
) -> None:
    """DistributedContractError unless ``obj`` behaves as the built-in class held at import.

    Refused:

    - a class that is not exactly one of ``trusted`` (identity, not names, not
      isinstance: a subclass or look-alike may read hidden attributes, and a
      metaclass ``__eq__`` or a ``__class__`` property can fake equality);
    - a class whose held behaviour changed since import (``_behaviour_changed``):
      a method replaced, added or removed on any class of the MRO, a function
      reached from them changed in place (code, globals, defaults, closure cells)
      or a module global it loads rebound (``torch.optim.sgd._single_tensor_sgd``),
      except torch's own wrappers around the held function (_WRAPPER_RULES);
    - an instance attribute that shadows a method of the class (an instance-level
      ``state_dict``, ``step`` or ``get_lr``: the state then says nothing about the
      behaviour), an instance ``__dict__`` that is not a dict; the instance-level
      ``step`` only as torch's LR-scheduler wrapper of the held class step;
    - an optimizer with a registered step pre/post hook, global or on the
      instance (they change the update, not the state);
    - an optimizer with a state_dict or load_state_dict pre/post hook;
    - an optimizer whose ``param_groups`` or ``state`` is kept in other containers
      than torch's own (_foreign_containers);
    - a SequentialLR/ChainedScheduler whose inner schedulers fail any of this.

    Not covered: the named limits above ``_MISSING`` (before import, C kernels,
    same-process code).
    """
    cls = type(obj)
    name = f"{cls.__module__}.{cls.__qualname__}"
    if not any(cls is allowed for allowed in trusted):
        raise DistributedContractError(
            f"{what}: {name} is not one of the built-in classes whose state_dict() determines "
            "its future behaviour, so equal states on the ranks would not mean equal training "
            "(subclasses and classes that only carry a built-in name are refused; LambdaLR, "
            "MultiplicativeLR and CyclicLR keep functions outside their state)"
        )
    patched = _behaviour_changed(cls)
    if patched:
        raise DistributedContractError(
            f"{what}: {name} has behaviour replaced since import or changed in place "
            f"({', '.join(patched)}); its state_dict() would not describe its behaviour"
        )
    if type(vars(obj)) is not dict:
        raise DistributedContractError(f"{what}: this {name} instance has a __dict__ that is not a dict")
    if "step" in tolerated and dict.__contains__(vars(obj), "step") and not _instance_step_admitted(obj, cls):
        raise DistributedContractError(
            f"{what}: this {name} instance overrides step with something other than torch's "
            "LR-scheduler wrapper around the held class step"
        )
    is_optimizer = any(cls is c for c in _TRUSTED_OPTIMIZERS)
    hooks = _step_hooks(obj) if is_optimizer else []
    if hooks:
        raise DistributedContractError(
            f"{what}: step hooks are registered ({', '.join(hooks)}); they change the update "
            "and are not part of its state_dict()"
        )
    shadowing = sorted(
        attr for attr in vars(obj)
        if isinstance(attr, str) and attr not in tolerated and _is_method(inspect.getattr_static(cls, attr, None))
    )
    if shadowing:
        raise DistributedContractError(
            f"{what}: this {name} instance overrides {', '.join(shadowing)}; its state_dict() "
            "would not describe its behaviour"
        )
    hooked = [attr for attr in _OPTIMIZER_EXPORT_HOOKS if getattr(obj, attr, None)]
    if hooked:
        raise DistributedContractError(
            f"{what}: this {name} has state_dict hooks ({', '.join(hooked)}) that rewrite its state"
        )
    foreign = _foreign_containers(obj) if is_optimizer else []
    if foreign:
        raise DistributedContractError(
            f"{what}: this {name} keeps {' and '.join(foreign)} in containers of another type than "
            "torch's own; its step could read other values than its state_dict() exports"
        )
    if any(cls is composite for composite in _COMPOSITE_SCHEDULERS):
        inner = vars(obj).get("_schedulers")
        if type(inner) is not list and type(inner) is not tuple:
            raise DistributedContractError(f"{what}: {name} holds its schedulers in an unknown container")
        for child in inner:
            _admit_behaviour(child, trusted, f"{what} (inside {cls.__qualname__})", tolerated=tolerated)


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _config_digest(config: "RunnerConfig") -> bytes:
    """SHA-256 of the fields every rank must share (spec/DDP_RUNNER_v1.md section 2).

    Excluded: is_main_process (differs by design), output_dir and the
    resume_from path (mount points may differ between hosts); whether
    resume_from is set is included.
    """
    fields = dataclasses.asdict(config)
    for key in ("is_main_process", "output_dir"):
        fields.pop(key)
    fields["resume_from"] = fields["resume_from"] is not None
    payload = json.dumps(fields, sort_keys=True, default=repr).encode("utf-8")
    return hashlib.sha256(payload).digest()


def _require_target_shape(pred: torch.Tensor, target: torch.Tensor, where: str) -> None:
    """Refuse a prediction that would be broadcast against the target.

    (B, 1) against (B,) becomes (B, B): the loss and the nRMSE are then numbers about
    every pair of samples, and nothing fails (PyTorch's own losses only warn).
    """
    if pred.shape != target.shape:
        raise ValueError(f"{where}: the prediction has shape {tuple(pred.shape)}, the target {tuple(target.shape)}; "
                         "the runner compares them entry by entry and does not broadcast")


def _float_list(values: Any, name: str) -> List[float]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a list of floats")
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name} must be a list of floats, got an item {v!r}")
        out.append(float(v))
    return out


_MID_EPOCH_VERSION = 1


def _refuse_persistent_workers(loader: Any, why: str) -> None:
    """Mid-epoch resume needs a fresh training iterator per epoch.

    A persistent-worker iterator is created once per run and draws its worker
    base seed only then; later epochs reuse it. The resumed run's new iterator
    draws that seed again from the restored epoch-start state, so the sampler
    permutation (and the worker RNG) differs from the uninterrupted run's --
    with or without an explicit loader generator (spec/MID_EPOCH_RESUME_v1.md
    section 4).
    """
    if getattr(loader, "persistent_workers", False):
        raise ValueError(
            f"{why}, but the training loader has persistent_workers=True: a resumed run "
            "would not reproduce the sample order (create the loader with "
            "persistent_workers=False, or set save_every_n_steps=0 and resume from an "
            "epoch-boundary checkpoint)"
        )


def _loader_shape(loader: Any) -> List[int]:
    """[batches per epoch, batch size, dataset length] of a loader; -1 where undefined."""

    def size(obj: Any) -> int:
        try:
            return len(obj)
        except TypeError:
            return -1

    batch_size = getattr(loader, "batch_size", None)
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        batch_size = -1
    dataset = getattr(loader, "dataset", None)
    return [size(loader), batch_size, -1 if dataset is None else size(dataset)]


def _check_mid_epoch_record(
    record: Any, *, epoch: int, path: Path, loader_shape: List[int], rank: int = 0, world_size: int = 1
) -> Dict[str, Any]:
    """Validate a mid-epoch record and return this rank's part (spec/MID_EPOCH_RESUME_v1.md).

    Per-rank fields are lists indexed by rank. A record written with another
    world size or for another train loader shape (``loader_shape``, see
    _loader_shape) is refused: the ranks' sample partitions, and with them the
    batches already done, would not correspond.
    """
    def bad(why: str) -> ValueError:
        return ValueError(f"Resume checkpoint {path}: mid-epoch record {why}")

    if not isinstance(record, dict) or record.get("version") != _MID_EPOCH_VERSION:
        raise bad(f"is not a version-{_MID_EPOCH_VERSION} record")
    if record.get("epoch") != epoch:
        raise bad(f"names epoch {record.get('epoch')!r}, the checkpoint epoch {epoch}")
    if record.get("world_size") != world_size:
        raise bad(
            f"was written by {record.get('world_size')!r} rank(s), this run has {world_size}; "
            "a mid-epoch position cannot move to another world size (resume from an "
            "epoch-boundary checkpoint instead)"
        )
    done = record.get("batches_done")
    if isinstance(done, bool) or not isinstance(done, int) or done < 0:
        raise bad(f"has batches_done {done!r}")
    n_anomalies = record.get("n_anomalies")
    if isinstance(n_anomalies, bool) or not isinstance(n_anomalies, int) or not 0 <= n_anomalies <= done:
        raise bad(f"has n_anomalies {n_anomalies!r}")
    try:
        losses = _float_list(record["losses"][rank], "losses")
        grad_norms = _float_list(record["grad_norms"][rank], "grad_norms")
        start = record["epoch_start"]
        torch_rng = start["torch_rng"][rank]
        generators = {name: states[rank] for name, states in start["loader_generators"].items()}
        shape = list(record["train_loader"][rank])
        rank_buffers = record.get("rank_buffers")
        buffers = None if rank_buffers is None else {n: parts[rank] for n, parts in rank_buffers.items()}
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise bad(f"is incomplete ({exc!r})") from None
    if shape != list(loader_shape):
        raise bad(
            f"was written for a train loader with [batches per epoch, batch size, dataset length] "
            f"= {shape}, this run's is {list(loader_shape)}; the batches already done would not "
            "correspond (resume from an epoch-boundary checkpoint instead)"
        )
    if len(losses) + n_anomalies != done or len(grad_norms) > len(losses):
        raise bad("does not add up (healthy losses + skipped steps != batches done)")
    for name, state in [("torch_rng", torch_rng), *generators.items()]:
        if not (torch.is_tensor(state) and state.dtype == torch.uint8):
            raise bad(f"carries no uint8 RNG state for {name!r}")
    if buffers is not None and not all(torch.is_tensor(b) for b in buffers.values()):
        raise bad("carries a rank buffer that is not a tensor")
    return {
        "epoch": epoch,
        "batches_done": done,
        "n_anomalies": n_anomalies,
        "losses": losses,
        "grad_norms": grad_norms,
        "epoch_start": {"torch_rng": torch_rng, "loader_generators": generators},
        "buffers": buffers,
    }


# ------------------------------------------------------------------
# Anomaly detection
# ------------------------------------------------------------------


class TrainingAnomalyDetector:
    """
    Robust anomaly detector for training loops.

    Uses moving median for spike detection (more robust than mean
    against legitimate regime changes like curriculum switches).

    Detects:
    - NaN / Inf loss values
    - Loss spikes exceeding spike_multiplier * rolling median

    Every finite loss enters the window, a spike too: the median ignores fewer
    than half of the window, and after a lasting rise of the level it follows
    within about half a window. (Until 2026-12-24 a spike stayed out, so after
    such a rise every further step was reported, for ever.)
    """

    def __init__(
        self,
        spike_multiplier: float = 3.0,
        window_size: int = 50,
    ) -> None:
        # "nan <= 1.0" is False, so NaN used to pass and disable detection.
        if not (math.isfinite(spike_multiplier) and spike_multiplier > 1.0):
            raise ValueError("spike_multiplier must be a finite number > 1.0")
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ValueError("window_size must be an int >= 1")
        self.spike_multiplier = spike_multiplier
        self.window_size = window_size
        # At least one value before a median exists: window_size=1 used to
        # call statistics.median([]) on the first loss (StatisticsError).
        self.min_history = max(1, window_size // 2)
        self.loss_history: collections.deque = collections.deque(maxlen=window_size)
        # The last finite loss was a spike / the spike just reported follows one
        # directly. Not in the resume record: a resume inside a run of spikes
        # costs one more replay capsule, nothing else.
        self._last_was_spike = False
        self.spike_continues = False

    def check_loss(self, loss_val: float) -> Tuple[bool, str]:
        """
        Check a loss value for anomalies.

        Returns (is_anomaly, reason): "" if healthy, else the FailureSignature
        kind, for a spike followed by a space and the numbers.
        """
        if not torch.isfinite(torch.tensor(loss_val)):
            return True, "NaN_or_Inf_Loss"

        reason = ""
        if len(self.loss_history) >= self.min_history:
            median_loss = statistics.median(self.loss_history)
            if median_loss > 0 and loss_val > median_loss * self.spike_multiplier:
                reason = f"Loss_Spike (val={loss_val:.6f}, median={median_loss:.6f})"
        self.loss_history.append(loss_val)
        spike = bool(reason)
        self.spike_continues = spike and self._last_was_spike
        self._last_was_spike = spike
        return spike, reason


# ------------------------------------------------------------------
# Replay capsule
# ------------------------------------------------------------------


def _capsule_value(value: Any) -> Any:
    """``value`` as torch.save can write and ``weights_only=True`` can read it: tensors on
    the CPU, containers entry by entry, a dataclass (OperatorBatchContext) as the dict of its
    fields, plain values as they are, everything else as text."""
    if torch.is_tensor(value):
        try:
            return value.detach().cpu().clone()  # a view would be written with its whole storage
        except Exception:
            return f"<failed to copy: {type(value)}>"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _capsule_value(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {k if type(k) in (str, int) else str(k): _capsule_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        entries = [_capsule_value(v) for v in value]
        return entries if isinstance(value, list) else tuple(entries)
    return value if value is None or type(value) in (bool, int, float, str) else str(value)


def dump_replay_capsule_safe(
    batch_data: Dict[str, Any],
    model: nn.Module,
    output_dir: Path,
    step: int,
) -> str:
    """
    Save batch inputs AND model weights for deterministic failure reproduction.

    Saves to CPU to avoid OOM during rescue operations. The operator context
    (an OperatorBatchContext) is saved as the dict of its fields; until
    2026-12-24 it was its printed text, which leaves out most of a large tensor. No RNG state: a
    forward that draws random numbers (dropout) draws others in a replay.
    """
    capsule_id = uuid.uuid4().hex[:8]
    capsule_path = output_dir / f"replay_capsule_step{step}_{capsule_id}.pt"
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "step": step,
        "batch_data": {k: _capsule_value(v) for k, v in batch_data.items()},
        "model_state_dict": {},
    }

    # Save model state (CPU copies)
    try:
        payload["model_state_dict"] = {
            k: v.detach().cpu() for k, v in model.state_dict().items()
        }
    except Exception as exc:
        payload["model_state_dict"] = f"<failed: {exc}>"

    torch.save(payload, capsule_path)
    return str(capsule_path)


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------


@dataclass
class RunnerConfig:
    """Training runner configuration."""

    # Paths
    output_dir: str = "./runs/hex_v3"

    # Training
    num_epochs: int = 100
    grad_clip_max_norm: float = 1.0
    log_every_n_steps: int = 10

    # Checkpointing
    save_every_n_epochs: int = 1
    # Mid-epoch resume (0 = off): every n global steps the resume checkpoint is
    # rewritten with the position inside the epoch (spec/MID_EPOCH_RESUME_v1.md).
    save_every_n_steps: int = 0
    # Model selection uses the pooled relative L2 error computed in _validate
    # (E1=B, 2026-10-05). A configured metric missing from the validation
    # report raises KeyError instead of silently falling back to val_loss.
    best_metric_name: str = "val_nrmse"
    best_metric_mode: str = "min"
    best_metric_min_delta: float = 1e-4

    # EMA
    use_ema: bool = True
    ema_decay: float = 0.9999

    # AMP
    use_amp: bool = False
    amp_dtype: str = "float16"  # "float16" or "bfloat16"

    # Learning rate warmup
    # Step k < warmup_steps is taken with the group's LR times a factor that rises
    # linearly from warmup_start_factor (k = 0) and would be 1 at k = warmup_steps.
    # The group itself keeps the unscaled LR (_warmup_rates): the scheduler, the
    # epoch report and every checkpoint see that one.
    warmup_steps: int = 0  # 0 = disabled; set to ~5% of total steps for AMP
    warmup_start_factor: float = 0.01

    # Anomaly detection
    spike_multiplier: float = 3.0
    spike_window_size: int = 50
    # After every applied optimizer step, every parameter must be finite, else
    # NonFiniteParameterError before the EMA update and any checkpoint
    # (spec/DDP_RUNNER_v1.md 3.7). With float16 parameters every optimizer
    # state tensor is checked too (NonFiniteOptimizerStateError, issue #133). Costs one read of all weights per step
    # (measured on CPU: ~20% of a small-batch step of a 10.5M-parameter MLP;
    # one fused kernel per device/dtype on CUDA). False skips the check: a
    # non-finite weight is then only seen as a NaN loss on the next step.
    check_finite_params: bool = True
    # Stop with ConsecutiveSkipsError at the N-th skipped training step in a row
    # (non-finite loss, non-finite gradient norm, a GradScaler skip without a
    # backoff to a positive scale); a healthy step resets the count, a routine
    # loss-scale backoff leaves it unchanged, resume carries it
    # (spec/DDP_RUNNER_v1.md 3.7). 0 turns the limit off (skips never stop).
    max_consecutive_skips: int = 50
    # Replay capsules (each holds the whole model) of skipped steps and loss
    # spikes: none is written once the failure directory holds this many, the
    # FailureSignature still is. The capsule of the stop above and of an OOM is
    # always written. 0 turns the limit off.
    max_replay_capsules: int = 20

    # DDP. distributed=True requires an initialized process group and a
    # DistributedDataParallel model; is_main_process must then be rank == 0.
    is_main_process: bool = True
    distributed: bool = False

    # Resume
    resume_from: Optional[str] = None
    resume_trusted: bool = False

    def __post_init__(self) -> None:
        """Reject values that would only fail (or silently misbehave) later.

        save_every_n_epochs=0 raised ZeroDivisionError after the first
        epoch; ema_decay > 1 diverges; NaN clip norms disable clipping.
        """

        def _int_at_least(name: str, minimum: int) -> None:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")

        _int_at_least("num_epochs", 0)
        _int_at_least("log_every_n_steps", 0)
        _int_at_least("save_every_n_epochs", 1)
        _int_at_least("save_every_n_steps", 0)
        _int_at_least("warmup_steps", 0)
        _int_at_least("spike_window_size", 1)
        _int_at_least("max_consecutive_skips", 0)
        _int_at_least("max_replay_capsules", 0)
        if math.isnan(self.grad_clip_max_norm) or self.grad_clip_max_norm <= 0:
            raise ValueError(
                f"grad_clip_max_norm must be > 0 (inf disables clipping), "
                f"got {self.grad_clip_max_norm!r}"
            )
        if not (0.0 < self.warmup_start_factor <= 1.0):
            raise ValueError(
                f"warmup_start_factor must be in (0, 1], got {self.warmup_start_factor!r}"
            )
        if not (math.isfinite(self.ema_decay) and 0.0 <= self.ema_decay <= 1.0):
            raise ValueError(f"ema_decay must be in [0, 1], got {self.ema_decay!r}")
        if not isinstance(self.distributed, bool):
            raise ValueError(f"distributed must be a bool, got {self.distributed!r}")
        if not isinstance(self.check_finite_params, bool):
            raise ValueError(f"check_finite_params must be a bool, got {self.check_finite_params!r}")
        if not isinstance(self.is_main_process, bool):
            raise ValueError(f"is_main_process must be a bool, got {self.is_main_process!r}")
        if self.amp_dtype not in ("float16", "bfloat16"):
            raise ValueError(
                f"amp_dtype must be 'float16' or 'bfloat16', got {self.amp_dtype!r}"
            )


# ------------------------------------------------------------------
# Training runner
# ------------------------------------------------------------------


class HexTrainingRunner:
    """
    Canonical training runner for HexaNTK operator learning.

    Orchestrates:
    - Training loop with gradient clipping + AMP
    - Anomaly detection + replay capsule dumping
    - EMA model updates
    - Checkpoint management (best/last/resume)
    - Validation with operator adapter
    """

    def __init__(
        self,
        config: RunnerConfig,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        *,
        loss_fn: Optional[Callable] = None,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        adapter: Optional[OperatorAdapterV3] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.config = config
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn or nn.MSELoss()
        self.scheduler = scheduler
        self.adapter = adapter
        self.device = torch.device(device)
        # Checkpoints, EMA, validation and replay capsules use the unwrapped
        # module: no "module." key prefix, no DDP collective in validation.
        self.raw_model: nn.Module = (
            model.module if isinstance(model, DistributedDataParallel) else model
        )
        # Rank coordination (None = single process). A DDP model without it
        # would train in sync but validate, select the best model and skip
        # steps rank-locally, so that combination is refused.
        self.dist: Optional[DistributedRunContext] = None
        if not config.distributed:
            if isinstance(model, DistributedDataParallel):
                refuse_data_parallel(model, what="HexTrainingRunner with a DistributedDataParallel model")
                raise ValueError(
                    "model is DistributedDataParallel but config.distributed is False: "
                    "validation, best-model selection and step skipping would be rank-local"
                )
            self._build()
            return
        # A model that is never trained data-parallel (GINO, spec/GINO_TRAINING_PHASE1_v1.md
        # section 8a) is refused first. Without a process group no peer waits in a
        # collective, so the refusal is raised here instead of the missing group; with
        # one, _check_distributed_setup raises it inside run_agreed, on every rank.
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            refuse_data_parallel(model, what="HexTrainingRunner(config.distributed=True)")
        self.dist = DistributedRunContext(device=self.device)
        # Every check and every local construction step (directories, the EMA
        # copy) runs before the first collective; a failure on one rank fails
        # all of them instead of leaving the others in the run_id broadcast.
        self.dist.run_agreed(self._build, what="runner construction")
        # The same run on every rank: a different num_epochs or save cadence
        # issues a different sequence of collectives (hang), a different best
        # policy or EMA silently selects differently, and resume_from on one
        # rank only leaves the others in the first training collective.
        mine = hashlib.sha256(_config_digest(config) + self._effective_amp().encode("utf-8")).digest()
        ref = self.dist.broadcast_bytes(mine if self.dist.rank == 0 else None, 32)
        if self.dist.any_true(ref != mine):
            raise DistributedContractError(
                "RunnerConfig or the effective AMP mode differs between ranks (all config fields "
                "except is_main_process, output_dir and the resume_from path must be equal, "
                "resume_from must be set on all ranks or on none, and every rank must resolve "
                "use_amp to the same autocast dtype and GradScaler: bfloat16 falls back to "
                "float16 + GradScaler on a GPU without bf16 support)"
            )
        # The same config does not make the same state: an optimizer built with
        # another learning rate or momentum on one rank, another scheduler, a
        # pre-loaded optimizer state or GradScaler scale on one rank all pass the
        # config digest and diverge the ranks silently from the first step
        # (DDP averages gradients and assumes every rank applies them alike).
        self._agree_shared_state("initial")
        # One run identity: best.pt and the resume record carry rank 0's.
        self.ckpt_mgr.run_id = self.dist.broadcast_bytes(
            bytes.fromhex(self.ckpt_mgr.run_id) if self.dist.rank == 0 else None, 16
        ).hex()

    def _effective_amp(self) -> str:
        """The AMP mode this host actually runs (it depends on the GPU, not only the config)."""
        active = self.config.use_amp and self.device.type == "cuda"
        return f"autocast={active}|dtype={self.amp_dtype}|grad_scaler={self.grad_scaler is not None}"

    def _check_distributed_setup(self) -> None:
        refuse_data_parallel(self.model, what="HexTrainingRunner(config.distributed=True)")
        if not isinstance(self.model, DistributedDataParallel):
            raise ValueError(
                "config.distributed=True needs a DistributedDataParallel model; "
                "an unwrapped model would train independently on every rank"
            )
        if self.config.is_main_process != (self.dist.rank == 0):
            raise ValueError(
                f"config.is_main_process={self.config.is_main_process} on rank "
                f"{self.dist.rank}; with distributed=True it must be rank == 0"
            )
        # The adapter runs the training forward. Around the unwrapped module it
        # would bypass DDP: no gradient all-reduce, silently diverging ranks.
        if self.adapter is not None and self.adapter.model is not self.model:
            raise ValueError(
                "with distributed=True the adapter must wrap the DistributedDataParallel "
                "model itself (adapter.model is model); around the inner module the "
                "training forward bypasses DDP and gradients are never synchronised"
            )

    def _build(self) -> None:
        """Local construction: directories, checkpoint manager, EMA, AMP, state."""
        config = self.config
        if self.dist is not None:
            self._check_distributed_setup()
        if config.save_every_n_steps > 0:
            _refuse_persistent_workers(self.train_loader, "save_every_n_steps > 0")
        if isinstance(self.scheduler, _lrs.ReduceLROnPlateau):  # failed after a whole epoch, before any checkpoint
            raise ValueError(
                f"scheduler {type(self.scheduler).__name__} needs a metric: the runner calls scheduler.step() "
                "without one, at the end of every epoch and before its validation"
            )
        # Both failed at the first update, with a message that names neither the runner nor the way out.
        if isinstance(self.optimizer, torch.optim.LBFGS):
            raise ValueError(
                "optimizer LBFGS needs a closure that recomputes the loss: the runner calls optimizer.step() "
                "without one, after a single forward and backward pass per batch"
            )
        if isinstance(self.optimizer, torch.optim.SparseAdam):
            raise ValueError("optimizer SparseAdam takes sparse gradients only, which the runner refuses "
                             "(it clips by the total gradient norm); use Adam with dense gradients")

        # Output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Checkpoint manager
        self.ckpt_mgr = CheckpointIntegrationManager(
            self.output_dir / "checkpoints",
            best_policy=BestCheckpointPolicy(
                mode=config.best_metric_mode,
                min_delta=config.best_metric_min_delta,
            ),
            is_main_process=config.is_main_process,
        )
        # Per-rank failure records: FailureSignature names its file by step and
        # kind, so two ranks on a shared file system would overwrite each other.
        self.failure_dir = self.output_dir / "failures"
        if self.dist is not None:
            self.failure_dir = self.failure_dir / f"rank{self.dist.rank}"

        # Anomaly detector
        self.anomaly_detector = TrainingAnomalyDetector(
            spike_multiplier=config.spike_multiplier,
            window_size=config.spike_window_size,
        )

        # EMA
        self.ema_model: Optional[torch.optim.swa_utils.AveragedModel] = None
        if config.use_ema:
            # One EMA construction path for the toolkit (validation + the
            # scalar fallback for PyTorch < 2.0 live in ema_hex_v3).
            self.ema_model = create_ema_model(
                self.raw_model, decay=config.ema_decay, use_buffers=True
            )

        # AMP
        self.grad_scaler: Optional[torch.amp.GradScaler] = None
        self.amp_dtype = torch.float16
        if config.use_amp and self.device.type == "cuda":
            if config.amp_dtype == "bfloat16" and torch.cuda.is_bf16_supported():
                self.amp_dtype = torch.bfloat16
                # bf16 doesn't need GradScaler
                self.grad_scaler = None
            else:
                self.amp_dtype = torch.float16
                self.grad_scaler = torch.amp.GradScaler("cuda")

        # State
        self.global_step: int = 0
        self.start_epoch: int = 0
        self.train_losses: List[float] = []
        # Mid-epoch resume: the record of the interrupted epoch (consumed by its
        # first _train_one_epoch), the RNG state at the interruption, and the
        # state at the start of the running epoch (written into mid-epoch saves).
        self._resume_mid: Optional[Dict[str, Any]] = None
        self._resume_rng_at_step: Optional[Dict[str, torch.Tensor]] = None
        self._epoch_start_state: Optional[Dict[str, Any]] = None
        # Distributed: an error raised after the gradient all-reduce (clipping,
        # optimizer/scaler step, EMA update, the record of a skipped update)
        # on this rank, held until the next
        # agreement point so that every rank raises there (spec section 3.6).
        self._post_step_error: Optional[BaseException] = None
        # Distributed: the exception _agree_before_step just raised on this rank
        # (agreed with every rank, so _train_one_step raises it instead of holding it).
        self._agreed_pre_step_error: Optional[BaseException] = None
        # Distributed: this rank skipped its last update for a non-finite
        # gradient norm. Checked at the same agreement points (section 3.7):
        # every rank reads the same all-reduced gradients, so all or none skip.
        self._grad_skip_pending = False
        # The last skip was the GradScaler's own loss-scale backoff (routine in
        # AMP: warning only, no capsule); set by _apply_update.
        self._scaler_backoff = False
        # Skipped training steps in a row (RunnerConfig.max_consecutive_skips);
        # equal on every rank because every skip is agreed; resume restores it.
        self._consecutive_skips = 0
        self._capsule_limit_logged = False

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------

    def _loader_generators(self) -> Dict[str, torch.Generator]:
        """Explicit torch.Generator objects of the train/val loaders.

        make_reproducible_dataloader_kwargs() gives a shuffled loader its own
        generator. Its state is part of the run: without it, a resumed run
        repeats the seed's first permutation instead of continuing the
        uninterrupted sequence (Codex PR #58 round 2). A generator can also
        belong to the sampler alone (``sampler=RandomSampler(ds, generator=g)``,
        or one inside a ``batch_sampler``) or to the batch sampler itself: those
        are collected too, each object once (``DataLoader(shuffle=True, generator=g)``
        hands its ``g`` to its RandomSampler), under ``<loader>.sampler``,
        ``<loader>.batch_sampler.sampler`` (Codex #94) and
        ``<loader>.batch_sampler`` (since 2026-12-24).
        """
        gens: Dict[str, torch.Generator] = {}
        seen: set = set()
        for name, loader in (("train", self.train_loader), ("val", self.val_loader)):
            owners = (
                (name, loader),
                (f"{name}.sampler", getattr(loader, "sampler", None)),
                (f"{name}.batch_sampler.sampler",
                 getattr(getattr(loader, "batch_sampler", None), "sampler", None)),
                (f"{name}.batch_sampler", getattr(loader, "batch_sampler", None)),  # last: older files name the others
            )
            for key, owner in owners:
                gen = getattr(owner, "generator", None)
                if isinstance(gen, torch.Generator) and id(gen) not in seen:
                    seen.add(id(gen))
                    gens[key] = gen
        return gens

    def _restore_loader_generators(
        self, report: Dict[str, Any], resume_path: Path
    ) -> None:
        """Restore loader generator states saved by _save_checkpoints.

        Checkpoints written before this field existed carry no state: the
        loaders then continue from their seed (the first-epoch permutation
        repeats), which is logged and reported, not silently accepted.
        """
        saved = (report.get("dataloader_state_dict") or {}).get("generator_states") or {}
        restored, missing = [], []
        for name, gen in self._loader_generators().items():
            state = saved.get(name)
            if state is None:
                missing.append(name)
                continue
            if not (torch.is_tensor(state) and state.dtype == torch.uint8):
                raise ValueError(
                    f"Resume checkpoint {resume_path}: generator state for the "
                    f"{name} loader is not a uint8 tensor"
                )
            gen.set_state(state.cpu())  # map_location=<cuda> moved it; set_state needs CPU
            restored.append(name)
        report["loader_generators_restored"] = restored
        report["loader_generators_missing"] = missing
        if missing:
            logger.warning(
                "Resume checkpoint %s carries no generator state for the %s "
                "loader(s) (written before loader state was saved); their "
                "shuffle order restarts from the seed instead of continuing.",
                resume_path,
                ", ".join(missing),
            )

    def _loader_generator_payload(self) -> Optional[Dict[str, Any]]:
        gens = self._loader_generators()
        if not gens:
            return None
        return {"generator_states": {name: gen.get_state() for name, gen in gens.items()}}

    def maybe_resume(self) -> Optional[Dict[str, Any]]:
        """Resume from ``config.resume_from`` if configured.

        Returns None only when no resume path is configured. A configured but
        missing path raises FileNotFoundError (fail-closed): silently starting
        at epoch 0 would turn a typo in the resume path into an unnoticed
        full retraining that overwrites the run directory.

        Distributed: every rank loads the file; a failure on any rank raises
        on all of them, and the resumed epoch, step, best metric, run_id and
        model weights must equal rank 0's (DistributedContractError).
        """
        if self.config.resume_from is None:
            return None
        if self.dist is None:
            return self._resume_local()
        # Every rank loads the file itself (shared file system). A rank that
        # cannot (missing file, corrupt payload) fails all ranks instead of
        # leaving them in the first training collective.
        report = self.dist.run_agreed(self._resume_local, what="resume")
        best = self.ckpt_mgr.best_metric_value
        done = report.get("mid_epoch_batches_done")
        self.dist.require_rank0_agreement(
            [self.start_epoch, self.global_step, math.nan if best is None else best,
             -1 if done is None else done],
            what="resumed epoch/global_step/best metric/mid-epoch position",
        )
        # load_resume adopts the run_id recorded in the file on each rank.
        mine = hashlib.sha256(self.ckpt_mgr.run_id.encode("utf-8")).digest()
        ref = self.dist.broadcast_bytes(mine if self.dist.rank == 0 else None, 32)
        if self.dist.any_true(ref != mine):
            raise DistributedContractError("resumed run_id differs from rank 0 on at least one rank")
        # Same path, different bytes (no shared file system, a stale copy):
        # every state the ranks must share has to be rank 0's, not only the
        # weights (spec/DDP_RUNNER_v1.md section 6). Equal weights with another
        # optimizer state (momentum), learning-rate schedule, EMA average or
        # GradScaler scale diverge the ranks silently from the first step on:
        # DDP averages gradients that each rank then applies differently, and
        # with unequal loss scales it averages gradients scaled differently.
        self._agree_shared_state("resumed")
        return report

    def _agree_shared_state(self, when: str, *, buffers: bool = True) -> None:
        """Every rank's shared state must be rank 0's, else DistributedContractError on all ranks.

        One broadcast of the five digests and one 5-element all-reduce of
        per-component mismatch counts, so every rank names the same components.
        Runs at construction, after a resume, and (v1.5) at the end of every
        epoch and before every mid-epoch save: every rank reaches each of these
        points (epoch ends and the step count are agreed), so the collectives
        are issued in the same order on every rank. ``buffers=False`` leaves the
        model's and the EMA module's buffers out (mid-epoch: they are rank-local
        between two validations, see ``_save_mid_epoch``).
        """
        # Computing the digests can fail on one rank only (a state_dict that
        # raises, an OOM while copying a GPU state to the CPU): agree on it, else
        # that rank leaves while its peers wait in the broadcast until the timeout.
        parts = self.dist.run_agreed(lambda: self._shared_state_digests(buffers=buffers),
                                     what=f"the {when} state digest")
        mine = b"".join(digest for _, digest in parts)
        ref = self.dist.broadcast_bytes(mine if self.dist.rank == 0 else None, len(mine))
        differs = self.dist.sum_ints(
            [int(ref[32 * i:32 * (i + 1)] != digest) for i, (_, digest) in enumerate(parts)]
        )
        names = [name for (name, _), n in zip(parts, differs) if n]
        if names:
            raise DistributedContractError(
                f"{when} state differs from rank 0 on at least one rank: {', '.join(names)}"
            )

    def _shared_state_digests(self, *, buffers: bool = True) -> List[Tuple[str, bytes]]:
        """The states every rank must hold equally (at construction and after a resume), with digests.

        Rank-local state is excluded by design: RNG streams, loader generators,
        the anomaly history and mid-epoch rank buffers (the latter are copied in
        after the resume check, ``_resume_local``). A component the run does not
        use (no scheduler, no EMA, no GradScaler) is digested as None on every rank.

        Optimizer, scheduler and GradScaler are compared only if equal states mean
        equal behaviour: exactly a built-in class, no instance-level override of
        its methods (``_comparable_state``, section 6, R8); else
        DistributedContractError, agreed like any digest failure.
        """
        optimizer = _comparable_state(self.optimizer, _TRUSTED_OPTIMIZERS, "optimizer",
                                      tolerated=_OPTIMIZER_INSTANCE_OVERRIDES_TOLERATED)
        scheduler = _comparable_state(self.scheduler, _TRUSTED_SCHEDULERS, "scheduler")
        grad_scaler = _comparable_state(self.grad_scaler, _TRUSTED_GRAD_SCALERS, "GradScaler")
        model_skip: frozenset = frozenset()
        ema_skip: frozenset = frozenset()
        if not buffers:
            # remove_duplicate=False: state_dict() exports a buffer under every name it
            # is registered under, named_buffers() by default under the first only, so
            # an alias would stay in the digest with its rank-local value (Codex P2 on aac364f)
            model_skip = frozenset(n for n, _ in self.raw_model.named_buffers(remove_duplicate=False))
            if self.ema_model is not None:
                # the averaged module's buffers only; n_averaged (a buffer of the
                # AveragedModel itself) is shared state and stays in
                ema_skip = frozenset(f"module.{n}"
                                     for n, _ in self.ema_model.module.named_buffers(remove_duplicate=False))
        return [
            ("model weights", _module_digest(self.raw_model, model_skip)),
            ("optimizer state", _state_digest(optimizer)),
            ("scheduler state", _state_digest(scheduler)),
            ("GradScaler state", _state_digest(grad_scaler)),
            ("EMA state", _module_digest(self.ema_model, ema_skip) if self.ema_model is not None
             else _state_digest(None)),
        ]

    def _resume_local(self) -> Dict[str, Any]:
        resume_path = Path(self.config.resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(
                f"resume_from is set but the checkpoint does not exist: "
                f"{resume_path}"
            )
        report = self.ckpt_mgr.load_resume(
            model=self.raw_model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            grad_scaler=self.grad_scaler,
            map_location=self.device,
            trusted=self.config.resume_trusted,
            path=resume_path,
            ema_model=self.ema_model,
            ema_decay=self.config.ema_decay if self.ema_model is not None else None,
            metric_name=self.config.best_metric_name,
        )
        self._check_resumed_state_finite(resume_path)
        for group in self.optimizer.param_groups:
            # Written by the warm-up before 2026-12-24, which left its scaled LR in the
            # group (_warmup_rates). A recursive scheduler went on from it, a closed-form
            # one (LambdaLR) has since set the right LR: the file does not say which.
            base = group.pop("_base_lr", group["lr"])
            if group["lr"] != base:
                raise ValueError(
                    f"Resume checkpoint {resume_path} was written by an older runner, whose warm-up could leave the "
                    f"learning rate scaled (lr={group['lr']}, before the warm-up {base}); the file does not say if "
                    f"this is the rate your schedule gives after epoch {report['epoch']}. Set that rate in the "
                    "checkpoint's optimizer param_groups and remove their _base_lr, or train again"
                )
        if self.ema_model is not None and not report.get("ema_restored"):
            logger.warning(
                "Resume checkpoint %s carries no EMA state; the EMA average "
                "restarts from the resumed weights.",
                resume_path,
            )
        self._restore_loader_generators(report, resume_path)
        if self.dist is not None:
            self._restore_rank_rng(report)
        extra = report.get("extra") or {}
        history = extra.get("anomaly_history")
        if history is not None:
            self.anomaly_detector.loss_history.clear()
            self.anomaly_detector.loss_history.extend(_float_list(history, "anomaly_history"))
        # Without it a resume would restart the count and step around the limit;
        # a checkpoint written before the limit existed carries none: 0.
        skips = extra.get("consecutive_skips", 0)
        if isinstance(skips, bool) or not isinstance(skips, int) or skips < 0:
            raise ValueError(f"Resume checkpoint {resume_path}: consecutive_skips {skips!r} is not an int >= 0")
        self._consecutive_skips = skips
        mid = extra.get("mid_epoch")
        if mid is None:
            self.start_epoch = report["epoch"] + 1
            report["mid_epoch_batches_done"] = None
        else:
            _refuse_persistent_workers(
                self.train_loader, f"resume checkpoint {resume_path} holds a mid-epoch position"
            )
            self._resume_mid = _check_mid_epoch_record(
                mid,
                epoch=report["epoch"],
                path=resume_path,
                loader_shape=_loader_shape(self.train_loader),
                rank=0 if self.dist is None else self.dist.rank,
                world_size=1 if self.dist is None else self.dist.world_size,
            )
            recorded = sorted(self._resume_mid["epoch_start"]["loader_generators"])
            current = sorted(self._loader_generators())
            if recorded != current:
                # a generator without its epoch-start state would replay
                # another epoch's permutation in the fast-forward
                raise ValueError(
                    f"Resume checkpoint {resume_path}: the mid-epoch record holds epoch-start "
                    f"states for the generators {recorded}, this run's loaders have {current}"
                )
            saved = self._resume_mid["buffers"]
            if saved is not None:
                # Checked here, inside the agreed resume; copied in at the start
                # of the interrupted epoch (after the weight-digest agreement).
                have = {n: (b.dtype, tuple(b.shape)) for n, b in self._persistent_buffers()}
                got = {n: (b.dtype, tuple(b.shape)) for n, b in saved.items()}
                if got != have:
                    raise ValueError(
                        f"Resume checkpoint {resume_path}: the mid-epoch rank buffers "
                        f"{sorted(got)} do not match the model's persistent buffers {sorted(have)} "
                        "(names, dtypes and shapes)"
                    )
                if self.config.check_finite_params:
                    # these overwrite the checked statistics of the loaded state
                    # (section 6): a NaN running_var here would train on unseen
                    stats = {n for n, _ in _norm_running_stats(self.raw_model, "")}
                    bad = sorted(n for n in stats & saved.keys() if not bool(torch.isfinite(saved[n]).all()))
                    if bad:
                        raise NonFiniteParameterError(
                            f"resume checkpoint {resume_path}: the mid-epoch rank buffers hold non-finite "
                            f"normalisation statistics {bad[:5]}{' ...' if len(bad) > 5 else ''} (this rank's "
                            "own buffers, broadcast_buffers=False); refused before any training step"
                        )
            # The RNG state of the interruption; the fast-forward through the
            # done batches consumes RNG and is followed by restoring this.
            self._resume_rng_at_step = rng_state_tensors()
            self.start_epoch = report["epoch"]
            report["mid_epoch_batches_done"] = self._resume_mid["batches_done"]
        if report.get("global_step") is not None:
            self.global_step = report["global_step"]
        logger.info(
            "Resumed from epoch %d, step %d",
            self.start_epoch,
            self.global_step,
        )
        return report

    # ------------------------------------------------------------------
    # Single training step
    # ------------------------------------------------------------------

    def _prepare_step(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        """Everything of a step before the model forward; returns (x, target, ctx).

        Kept apart from the forward because, distributed, its errors must be
        agreed before any rank enters DDP's forward: with buffers (BatchNorm,
        broadcast_buffers=True) that forward starts with a collective.
        """
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        x = batch["input"].to(self.device)
        target = batch["target"].to(self.device)

        # Build context if adapter is used
        ctx = None
        if self.adapter is not None and "context" in batch:
            ctx = batch["context"]
            if self.dist is not None:
                # The adapter validates before it calls the DDP model; a
                # rejection must surface here, before the agreement.
                self.adapter.validate_context(x, ctx)
        return x, target, ctx

    def _forward_and_check(
        self,
        batch: Dict[str, Any],
        prepared: Tuple[torch.Tensor, torch.Tensor, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, float, bool]:
        """Forward + loss + anomaly check; returns (pred, loss, loss_val, skip)."""
        x, target, ctx = prepared

        # Forward pass (optionally with AMP)
        use_autocast = (
            self.config.use_amp and self.device.type == "cuda"
        )

        with torch.autocast(device_type="cuda", dtype=self.amp_dtype) if use_autocast else contextlib.nullcontext():
            if self.adapter is not None and ctx is not None:
                pred = self.adapter(x, ctx)
            else:
                pred = self.model(x)
            _require_target_shape(pred, target, f"training step {self.global_step}")
            loss = self.loss_fn(pred, target)

        loss_val = loss.item()

        # NaN/Inf check BEFORE backward
        is_anomaly, reason = self.anomaly_detector.check_loss(loss_val)
        if is_anomaly:
            logger.error(
                "Anomaly at step %d: %s", self.global_step, reason
            )
            kind, _, numbers = reason.partition(" ")
            # A run of spikes is one event: only its first step gets a capsule.
            wanted = kind != "Loss_Spike" or not self.anomaly_detector.spike_continues
            FailureSignature(
                kind=kind,
                step=self.global_step,
                locus="train_step_loss_check",
                observable=f"loss={loss_val} {reason}" if numbers else f"loss={loss_val}",
                replay_capsule=self._limited_capsule(batch) if wanted else None,
            ).register(self.failure_dir)

        return pred, loss, loss_val, is_anomaly and kind != "Loss_Spike"

    def _limited_capsule(self, batch: Dict[str, Any]) -> Optional[str]:
        """A replay capsule of this step, or None once max_replay_capsules of them exist.

        Counted in the directory, so the limit also holds across a resume into it.
        """
        limit = self.config.max_replay_capsules
        written = len(list(self.failure_dir.glob("replay_capsule_*.pt"))) if limit else 0
        if limit and written >= limit:
            if not self._capsule_limit_logged:
                self._capsule_limit_logged = True
                logger.warning("max_replay_capsules=%d reached in %s: later anomalies are recorded without one",
                               limit, self.failure_dir)
            return None
        return dump_replay_capsule_safe(batch, self.raw_model, self.failure_dir, self.global_step)

    def _agreed_next(
        self, iterator: Any
    ) -> Optional[Tuple[Dict[str, Any], Tuple[torch.Tensor, torch.Tensor, Any]]]:
        """Distributed: the next batch, prepared, agreed before any forward.

        One int64 all-reduce of [ranks that raised, ranks out of data, ranks
        whose previous step failed after backward, ranks that skipped the
        previous update for a non-finite gradient]: a held step error (spec
        section 3.6) raises on every rank first, even at the end of the epoch;
        a split skip decision (section 3.7) raises next;
        an error (a missing key, an OOM in ``.to(device)``, a rejected adapter
        context) raises on every rank; all ranks out of data ends the epoch;
        some out of data is an unequal step count (a sized IterableDataset
        whose ``len`` is wrong, a sampler that lies) and raises on every rank.
        Returns None at the agreed end of the epoch.
        """
        error: Optional[BaseException] = None
        exhausted = False
        batch = prepared = None
        step_error, self._post_step_error = self._post_step_error, None
        grad_skipped, self._grad_skip_pending = self._grad_skip_pending, False
        if step_error is None:  # a rank about to raise loads no further batch
            try:
                batch = next(iterator)
                prepared = self._prepare_step(batch)
            except StopIteration:
                exhausted = True
            except Exception as exc:  # re-raised below, after the peers know
                error = exc
                if _is_oom(exc):
                    # Preparing runs outside _train_one_step's handler; an OOM in
                    # .to(device) gets the same rescue (review round 2).
                    self._rescue_oom(batch)
        with self.dist.keeping(step_error if step_error is not None else error):
            n_failed, n_exhausted, n_step_failed, n_grad_skipped = self.dist.sum_ints(
                [error is not None, exhausted, step_error is not None, grad_skipped]
            )
        # The previous step's failure first: it happened before this batch.
        if n_step_failed and error is not None:
            # a rare double failure: this rank's own preparing error is only logged
            logger.error("preparing training step %d failed too", self.global_step, exc_info=error)
        self.dist.raise_agreed_failure(step_error, n_step_failed > 0, self._held_what())
        self._agreed_grad_skip(n_grad_skipped, f"step {self.global_step}")
        self.dist.raise_agreed_failure(error, n_failed > 0, f"preparing training step {self.global_step}")
        if n_exhausted == self.dist.world_size:
            return None
        if n_exhausted:
            raise DistributedContractError(
                f"{n_exhausted} of {self.dist.world_size} ranks ran out of training batches at step "
                f"{self.global_step} while the others had more: unequal step counts (len() of the "
                "train loader does not match what it yields)"
            )
        return batch, prepared

    def _agreed_forward(
        self,
        batch: Dict[str, Any],
        prepared: Tuple[torch.Tensor, torch.Tensor, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, float, bool]:
        """Distributed forward: one agreed status per step before backward.

        Status 0 = step, 1 = skip (a non-finite loss on some rank), 2 = a rank
        raised in its forward. All ranks take the same branch: a rank that
        skips backward or leaves the step while its peers enter DDP's gradient
        all-reduce deadlocks them. The failing rank re-raises its exception
        (an OOM still reaches the rescue path), the others raise PeerRankError
        naming the failing ranks.
        The agreement is one int64 all-reduce per step; an agreed skip runs no
        backward on any rank (checked with default DDP, find_unused_parameters
        and static_graph, spec/DDP_RUNNER_v1.md section 3).
        """
        error: Optional[BaseException] = None
        result = None
        try:
            result = self._forward_and_check(batch, prepared)
        except Exception as exc:  # re-raised below, after the peers know
            error = exc
        local = 2 if error is not None else (1 if result[3] else 0)
        with self.dist.keeping(error):
            status = self.dist.max_int(local)
        self.dist.raise_agreed_failure(error, status == 2, f"training step {self.global_step} (forward or loss)")
        pred, loss, loss_val, skip_update = result
        if status == 1 and not skip_update:
            logger.error(
                "Step %d skipped: a peer rank reported a non-finite loss",
                self.global_step,
            )
        return pred, loss, loss_val, status == 1

    def _train_one_step(
        self,
        batch: Dict[str, Any],
        prepared: Optional[Tuple[torch.Tensor, torch.Tensor, Any]] = None,
    ) -> Tuple[float, bool, Optional[float]]:
        """
        Execute one training step with all safety guards.

        Returns (loss_value, is_healthy, grad_norm_before_clip).
        """
        # Initialize to None for safe cleanup on OOM
        pred = None
        loss = None

        try:
            if prepared is None:
                prepared = self._prepare_step(batch)
            if self.dist is None:
                pred, loss, loss_val, skip_update = self._forward_and_check(batch, prepared)
            else:
                pred, loss, loss_val, skip_update = self._agreed_forward(batch, prepared)
            if skip_update:
                # Do NOT backward or step — protect optimizer
                self._count_skip(batch, loss_val, counts=True)
                return loss_val, False, None

            # Backward (DDP's gradient all-reduce runs inside it)
            if self.grad_scaler is not None:
                self.grad_scaler.scale(loss).backward()
            else:
                loss.backward()

            if self.dist is None:
                grad_norm_val, stepped = self._apply_update()
                if not stepped:
                    self._record_skipped_update(batch, loss_val, grad_norm_val)
                    self._count_skip(batch, loss_val, counts=not self._routine_backoff())
            else:
                try:
                    grad_norm_val, stepped = self._apply_update()
                    if not stepped:
                        # The capsule and FailureSignature of a skip are written
                        # after the all-reduce too: an OSError there (a full disk
                        # on one rank) is held like the rest (HX102-01).
                        self._record_skipped_update(batch, loss_val, grad_norm_val)
                        self._count_skip(batch, loss_val, counts=not self._routine_backoff())
                except Exception as exc:
                    if exc is self._agreed_pre_step_error:
                        # Already agreed before the step (_agree_before_step): every
                        # rank raises right here, so nothing is held. An OOM goes on
                        # to the rescue below (the outer handler).
                        self._agreed_pre_step_error = None
                        raise
                    # After the gradient all-reduce: the peers have finished
                    # backward and head for the next agreement point. Raising
                    # here alone would leave them waiting there (or, worse, let
                    # a mid-epoch save run without this rank). Hold the error;
                    # _agreed_next / _save_mid_epoch raise it on every rank.
                    if _is_oom(exc):
                        del pred
                        del loss
                        self._rescue_oom(batch)
                    # one line now (the traceback comes with the agreement): if the
                    # agreement never completes, this rank's log still names the cause
                    logger.error("step %d failed after backward on this rank (%s: %s); held until the next "
                                 "agreement point", self.global_step, type(exc).__name__, exc)
                    self._post_step_error = exc
                    return loss_val, False, None

            if not stepped:
                return loss_val, False, None
            self._consecutive_skips = 0
            return loss_val, True, grad_norm_val

        except RuntimeError as e:
            if _is_oom(e):
                # 1. Destroy references holding VRAM
                del pred
                del loss
                self._rescue_oom(batch)
                raise
            raise

    def _apply_update(self) -> Tuple[float, bool]:
        """Unscale (AMP), clip, optimizer (or scaler) step and EMA update after backward.

        Returns (gradient norm before clipping, whether the step was taken).
        Without a GradScaler a non-finite norm skips the optimizer step and the
        EMA update: ``clip_grad_norm_`` would scale every gradient by NaN and
        the step would write NaN into all parameters (and from there into the
        EMA copy and every later checkpoint). That includes an fp32 overflow of
        the norm of finite gradients (elements around 1e19): clipping by an inf
        norm zeroes every gradient, and the step would apply only momentum and
        weight decay. With a GradScaler the scaler decides, as in PyTorch AMP:
        ``scaler.step`` skips when ``unscale_`` found inf/NaN and ``update``
        then backs the scale off; a lower scale after ``update`` is that skip
        (the scale only drops on a found inf). ``unscale_`` checks the
        gradients before it unscales them, so a non-finite norm it did not see
        (an fp32 overflow of finite gradients; a zero scale, whose 1/0 turns
        them into NaN) skips ``scaler.step`` here, ``update`` still runs.
        The EMA update is skipped with any skip (an EMA step on unchanged
        weights still moves the average).
        After a step every parameter must be finite, else NonFiniteParameterError
        (before the EMA update); with float16 parameters every optimizer state
        tensor too, else NonFiniteOptimizerStateError (issue #133). Distributed, every call runs after DDP's
        gradient all-reduce; its one collective is ``_agree_before_step``
        (after unscale/clipping, before the step: an error there or a refused
        behaviour check raises on every rank before any rank steps). An error
        after that point (the step, the EMA update) is held by _train_one_step
        and agreed later (spec section 3.6).
        """
        error: Optional[BaseException] = None
        grad_norm_val = math.nan
        try:
            self._refuse_sparse_gradients()
            if self.grad_scaler is not None:
                # Unscale BEFORE clipping (PyTorch AMP requirement)
                self.grad_scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config.grad_clip_max_norm,
            )
            grad_norm_val = float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
        except Exception as exc:
            if self.dist is None:
                raise
            error = exc  # agreed right below, before any rank steps
        # A non-finite norm skips the step (with a GradScaler too, before
        # scaler.step: unscale_ checks the gradients BEFORE it unscales them, so
        # finite gradients whose fp32 norm overflows (HX102-02) or that become NaN
        # by the 1/0 of a zero scale (HX102-04) pass its inf check and the scaler
        # would step).
        take = math.isfinite(grad_norm_val)
        if self.dist is not None:
            self._agree_before_step(error, take)

        self._scaler_backoff = False
        if self.grad_scaler is not None:
            scale_before = self.grad_scaler.get_scale()
            if take:
                self._step_optimizer()
            self.grad_scaler.update()
            backoff = self.grad_scaler.get_scale() < scale_before
            if backoff or not take:
                self._scaler_backoff = backoff
                self.optimizer.zero_grad(set_to_none=True)
                return grad_norm_val, False
        else:
            if not take:
                self.optimizer.zero_grad(set_to_none=True)
                return grad_norm_val, False
            self._step_optimizer()
        if self.config.check_finite_params:
            self._check_parameters_finite()
            self._check_optimizer_state_finite()

        if self.ema_model is not None:
            self.ema_model.update_parameters(self.raw_model)
        return grad_norm_val, True

    def _refuse_sparse_gradients(self) -> None:
        """ValueError naming the parameter if a gradient is not strided.

        ``clip_grad_norm_`` has no kernel for sparse gradients, not even with
        ``grad_clip_max_norm=inf``: it failed with ``Could not run
        'aten::linalg_vector_norm' ... 'SparseCPU'``, which names neither the
        parameter nor the way out.
        """
        for name, param in self.raw_model.named_parameters():
            if param.grad is not None and param.grad.layout != torch.strided:
                raise ValueError(
                    f"parameter {name!r} has a gradient of layout {param.grad.layout}: the runner clips by the "
                    "total gradient norm, which PyTorch computes for dense gradients only; build the layer "
                    "with sparse=False (nn.Embedding, nn.EmbeddingBag)"
                )

    def _agree_before_step(self, error: Optional[BaseException], take: bool) -> None:
        """Distributed: one agreement after unscale/clipping and the behaviour check, before any rank steps.

        Every rank reaches this point once per update, after DDP's gradient
        all-reduce: the errors of unscale_ and clipping are caught on the way here
        (``error``), so no rank is elsewhere. Then the behaviour check
        (``_admit_step_behaviour``) and ONE 2-element int64 all-reduce of [ranks
        that failed or refused, ranks that would take the step]:

        - a failure or refusal anywhere raises on every rank -- the failing rank
          its own exception, the others PeerRankError -- and NO rank has stepped
          (007acc2 R11 / R12 phase 2: before, a rank whose check refused held its
          error while its peers stepped, so the weights differed until the run
          stopped at the next agreement point);
        - a split skip decision (some ranks' gradient norm non-finite, the others'
          finite; impossible with identical all-reduced gradients unless they
          differ, spec section 3.7) raises DistributedContractError on every rank
          before any rank steps. A GradScaler that skips inside ``step`` on one
          rank only is still caught after the step (``_agreed_grad_skip``).

        Whatever leaves this method -- also a failure of the collective itself (a
        peer died, the process-group timeout) -- is marked as agreed, so
        ``_train_one_step`` raises it at once instead of holding it for the next
        collective on a broken group. Cost: one short all-reduce per update; the
        check itself runs once (about 0.6 ms on CPU for SGD).
        """
        try:
            if error is None:
                try:
                    self._admit_step_behaviour(take)
                except Exception as exc:  # re-raised below, after the peers know
                    error = exc
            with self.dist.keeping(error):
                n_failed, n_take = self.dist.sum_ints([error is not None, take])
            self.dist.raise_agreed_failure(
                error, n_failed > 0,
                f"training step {self.global_step} before the optimizer step (unscale, clipping or "
                "the behaviour check of optimizer/GradScaler)",
            )
            world = self.dist.world_size
            if 0 < n_take < world:
                raise DistributedContractError(
                    f"{world - n_take} of {world} ranks would skip training step {self.global_step} "
                    "(non-finite gradient norm) and the others would apply it: refused before the "
                    "optimizer step, no rank stepped"
                )
        except Exception as exc:
            self._agreed_pre_step_error = exc
            raise

    def _admit_step_behaviour(self, take: bool = True) -> None:
        """Distributed: the optimizer (and GradScaler) must still behave as held, immediately before the step.

        The shared-state agreement checks it at construction and resume; a change
        after that (a patch between two steps) would otherwise reach the next step
        unseen (007acc2 R11: checking once at the start is not enough). Called by
        ``_agree_before_step``, so a refusal on one rank stops every rank before
        any of them steps. The optimizer is checked when the step will be taken
        (``take``), the GradScaler whenever there is one (``update`` runs on a
        skip too). Single-process runs are not checked: the contract is that
        equal states mean equal training on every rank.
        """
        if self.dist is None:
            return
        if take:
            _admit_behaviour(self.optimizer, _TRUSTED_OPTIMIZERS, "optimizer before step",
                             tolerated=_OPTIMIZER_INSTANCE_OVERRIDES_TOLERATED)
        if self.grad_scaler is not None:
            _admit_behaviour(self.grad_scaler, _TRUSTED_GRAD_SCALERS, "GradScaler before step")

    def _step_optimizer(self) -> None:
        """The optimizer step, through the GradScaler when there is one (after the agreement)."""
        with self._warmup_rates():
            if self.grad_scaler is not None:
                self.grad_scaler.step(self.optimizer)
            else:
                self.optimizer.step()

    @contextlib.contextmanager
    def _warmup_rates(self) -> Iterator[None]:
        """Scale every group's LR by the warm-up factor of this step, for the step only.

        Until 2026-12-24 the scaled LR stayed in the group: nothing set it back when
        the warm-up ended (warmup_steps=1 trained the whole run at
        warmup_start_factor times the LR), and a scheduler that computes the next LR
        from the current one (CosineAnnealingLR, ExponentialLR) went on from it.
        """
        steps, start = self.config.warmup_steps, self.config.warmup_start_factor
        if self.global_step >= steps:
            yield
            return
        factor = start + (1.0 - start) * (self.global_step / steps)
        rates = [group["lr"] for group in self.optimizer.param_groups]
        try:
            for group, rate in zip(self.optimizer.param_groups, rates):
                group["lr"] = rate * factor
            yield
        finally:
            for group, rate in zip(self.optimizer.param_groups, rates):
                group["lr"] = rate

    def _check_parameters_finite(self) -> None:
        """Raise NonFiniteParameterError if the step left a NaN/Inf parameter.

        Exact and overflow-free (``_all_finite``: max-abs norm, one fused
        kernel per (device, dtype) group), checked for fp16/bf16/fp32/fp64.
        Empty tensors are left out (their inf norm is undefined).
        """
        checked: List[torch.Tensor] = []
        for p in self.raw_model.parameters():
            if p.numel() and (p.is_floating_point() or p.is_complex()):
                checked.append(p.detach())
        if _all_finite(checked):
            return
        names = [n for n, p in self.raw_model.named_parameters()
                 if p.numel() and not bool(torch.isfinite(p.detach()).all())]
        raise NonFiniteParameterError(
            f"non-finite parameter(s) after the optimizer step of training step {self.global_step}: "
            f"{names[:5]}{' ...' if len(names) > 5 else ''} (finite gradients, so the optimizer itself "
            "diverged, e.g. a learning rate or state overflow); the run stops before the EMA update "
            "and before any checkpoint"
        )

    def _check_optimizer_state_finite(self) -> None:
        """Raise NonFiniteOptimizerStateError if the step left a NaN/Inf optimizer state.

        Runs only when the optimizer holds a float16 parameter (issue #133);
        otherwise it costs one dtype comparison per parameter tensor. For
        float32, float64 and bfloat16 a finite gradient norm bounds every
        squared gradient inside the range of the state, and an overflowing
        momentum reaches the weights, where ``_check_parameters_finite`` sees
        it. For float16 neither holds: ``clip_grad_norm_`` accumulates the norm
        in float32, so 9000 is a finite norm while 9000**2 is inf in the
        float16 state; with L2 weight decay (``grad + wd * p``) even the
        default clip of 1.0 does not bound the state. A threshold on
        ``grad_clip_max_norm`` is therefore not sufficient, the state itself is
        checked: exact and overflow-free like the parameter check
        (``_all_finite``), over every floating tensor in ``optimizer.state``,
        whatever the optimizer.
        """
        if not any(p.dtype == torch.float16 for group in self.optimizer.param_groups for p in group["params"]):
            return
        entries = self._optimizer_state_entries()
        if _all_finite([t for _, _, t in entries]):
            return
        bad = self._non_finite_state_labels(entries)
        raise NonFiniteOptimizerStateError(
            f"non-finite optimizer state after the optimizer step of training step {self.global_step}: "
            f"{bad[:5]}{' ...' if len(bad) > 5 else ''} (finite gradient norm and finite parameters: a "
            "float16 state overflowed, e.g. Adam's exp_avg_sq = inf turns every later update of that "
            "entry into 0 and the weight freezes silently). Train with AMP (float32 master weights) or "
            "float32/bfloat16 parameters; the run stops before the EMA update and before any checkpoint"
        )

    def _optimizer_state_entries(self) -> List[Tuple[Any, Any, torch.Tensor]]:
        """(parameter, state key, tensor) for every non-empty floating/complex optimizer state tensor."""
        return [(param, key, t.detach()) for param, key, t in _optimizer_state_tensors(self.optimizer)
                if t.numel() and (t.is_floating_point() or t.is_complex())]

    def _non_finite_state_labels(self, entries: List[Tuple[Any, Any, torch.Tensor]]) -> List[str]:
        """``<parameter name>.<state key>`` of every entry that holds a NaN/Inf."""
        names = {id(p): n for n, p in self.raw_model.named_parameters()}
        return [f"{names.get(id(param), '<unnamed>')}.{key}" for param, key, t in entries
                if not bool(torch.isfinite(t).all())]

    def _check_resumed_state_finite(self, path: Path) -> None:
        """Refuse a resume checkpoint whose weights, EMA weights or optimizer state hold NaN/Inf.

        Runs once, right after loading, for every dtype (one read of the
        loaded state), with ``check_finite_params``. Without it a checkpoint
        written before the per-step checks (an inf Adam state, measured: the
        resumed float32 weight stayed frozen to the end of the run, the run
        finished and wrote new checkpoints), a corrupted file, or a finite
        float32 state above 65504 that ``Optimizer.load_state_dict`` casts to
        float16 parameters (inf before any step, measured) trains on silently.
        The per-step checks cannot see a float32 state at all and a float16 one
        only after the next step, under a message that blames that step.
        Distributed it runs inside the agreed resume (every rank raises).
        Of the buffers only the running statistics of normalisation layers are
        checked (``running_mean``/``running_var`` of BatchNorm/InstanceNorm with
        ``track_running_stats``): a NaN there passes training unnoticed (train
        mode normalises with the batch statistics, measured: the run finished,
        validation logged ``val_loss=nan`` every epoch, no best checkpoint).
        Other buffers are left out: a persistent buffer may hold -inf on purpose
        (an attention mask).
        """
        if not self.config.check_finite_params:
            return
        weights = list(self.raw_model.named_parameters())
        if self.ema_model is not None:
            weights += [(f"ema:{n}", p) for n, p in self.ema_model.module.named_parameters()]
        weights += _norm_running_stats(self.raw_model, "")
        if self.ema_model is not None:
            weights += _norm_running_stats(self.ema_model.module, "ema:")
        weights = [(n, p.detach()) for n, p in weights if p.numel() and (p.is_floating_point() or p.is_complex())]
        if not _all_finite([t for _, t in weights]):
            bad = [n for n, t in weights if not bool(torch.isfinite(t).all())]
            raise NonFiniteParameterError(
                f"resume checkpoint {path} holds non-finite weight(s) {bad[:5]}{' ...' if len(bad) > 5 else ''} "
                "(written before the finiteness checks, or corrupted); refused before any training step"
            )
        entries = self._optimizer_state_entries()
        if not _all_finite([t for _, _, t in entries]):
            bad = self._non_finite_state_labels(entries)
            raise NonFiniteOptimizerStateError(
                f"resume checkpoint {path} holds a non-finite optimizer state {bad[:5]}"
                f"{' ...' if len(bad) > 5 else ''} (written before the state check of issue #133, corrupted, "
                "or a float32 state above 65504 cast to float16 parameters by Optimizer.load_state_dict); "
                "an inf square average freezes its weight silently: refused before any training step"
            )

    def _record_skipped_update(self, batch: Dict[str, Any], loss_val: float, grad_norm_val: float) -> None:
        """A skipped update: log it; unless a scale backoff also capsule + FailureSignature.

        A non-finite gradient norm is a failure worth replaying: the capsule
        holds the weights the gradient was taken at (the step was not applied).
        A skip the GradScaler backed its scale off for is the routine loss-scale
        backoff of AMP (frequent early in training): logged, counted as skipped,
        no capsule (a capsule per overflow would fill the disk). A skip with an
        active scaler but no backoff (norm overflow of finite gradients, zero
        scale) is a failure like the no-scaler case. Distributed, this runs in
        the held region of _train_one_step (spec section 3.6).
        """
        if self.dist is not None:
            self._grad_skip_pending = True
        if self._scaler_backoff:
            logger.warning("Step %d skipped by the GradScaler (inf/NaN gradient at loss scale %s, grad_norm=%s)",
                           self.global_step, self.grad_scaler.get_scale(), grad_norm_val)
            return
        reason = "NaN_or_Inf_Grad"
        logger.error("Anomaly at step %d: %s (loss=%s finite, grad_norm=%s); update skipped",
                     self.global_step, reason, loss_val, grad_norm_val)
        cap_path = self._limited_capsule(batch)
        FailureSignature(
            kind=reason,
            step=self.global_step,
            locus="train_step_grad_check",
            observable=f"loss={loss_val} grad_norm={grad_norm_val}",
            replay_capsule=cap_path,
        ).register(self.failure_dir)

    def _routine_backoff(self) -> bool:
        """The last skip was AMP's routine loss-scale backoff to a still positive scale.

        Such a skip does not count towards max_consecutive_skips (early AMP
        training backs off many times in a row). A scale that reached 0 can
        never recover (growth multiplies it), so a backoff to 0 counts.
        """
        return self._scaler_backoff and self.grad_scaler.get_scale() > 0

    def _count_skip(self, batch: Dict[str, Any], loss_val: float, *, counts: bool) -> None:
        """Count a skipped step; stop at the max_consecutive_skips-th in a row (spec 3.7).

        The stop writes a replay capsule and a FailureSignature of kind
        ``Consecutive_Skips_Exceeded`` (never raising: a failed write is only
        logged), then raises ConsecutiveSkipsError; distributed the error is
        held (section 3.6) and agreed at the next agreement point, so every
        rank stops there. The count is equal on every rank (every skip is
        agreed), so in practice every rank raises its own error.
        """
        if not counts:
            return
        self._consecutive_skips += 1
        limit = self.config.max_consecutive_skips
        if limit == 0 or self._consecutive_skips < limit:
            return
        error = ConsecutiveSkipsError(
            f"{self._consecutive_skips} training steps in a row were skipped (the last: step "
            f"{self.global_step}, loss={loss_val}); max_consecutive_skips={limit}: the run trains "
            "nothing (a non-finite loss or gradient that does not go away, a GradScaler scale of 0)"
        )
        try:
            cap_path = dump_replay_capsule_safe(batch, self.raw_model, self.failure_dir, self.global_step)
            FailureSignature(
                kind="Consecutive_Skips_Exceeded",
                step=self.global_step,
                locus="train_step_skip_limit",
                observable=f"consecutive_skips={self._consecutive_skips} limit={limit} loss={loss_val}",
                replay_capsule=cap_path,
            ).register(self.failure_dir)
        except Exception:
            logger.exception("Failed to record the consecutive-skip stop at step %d", self.global_step)
        if self.dist is None:
            raise error
        logger.error("step %d: %s; held until the next agreement point", self.global_step, error)
        self._post_step_error = error

    def _agreed_grad_skip(self, n_grad_skipped: int, before: str) -> None:
        """Distributed: all ranks or none skipped the last update (spec section 3.7).

        Every rank reads the same all-reduced gradients, so the decision is the
        same everywhere; a split means the ranks' weights already differ (some
        stepped, some did not) and the run stops on every rank before anything
        reads them.
        """
        if 0 < n_grad_skipped < self.dist.world_size:
            raise DistributedContractError(
                f"{n_grad_skipped} of {self.dist.world_size} ranks skipped training step "
                f"{self.global_step - 1} (non-finite gradient norm or GradScaler skip) and the others "
                f"applied it: the ranks' weights differ (stopped before {before})"
            )

    def _held_what(self, before: str = "") -> str:
        """What a held step error (spec section 3.6) is reported as; the step is the one just taken."""
        before = before or f"step {self.global_step}"
        return (f"training step {self.global_step - 1} after backward (unscale, clipping, optimizer step, "
                f"EMA update, the record of a skipped update or the consecutive-skip limit; "
                f"stopped before {before})")

    def _rescue_oom(self, batch: Optional[Dict[str, Any]]) -> None:
        """OOM rescue: GC + CUDA cache (order matters), then capsule + FailureSignature.

        Never raises: distributed, it runs on the failing rank before the
        agreement, and a rank that left there would hang its peers.
        """
        try:
            logger.critical(
                "CUDA OOM at step %d! Attempting rescue...",
                self.global_step,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.error("OOM rescue: freeing memory failed")
        # Now safe to dump capsule
        try:
            cap_path = dump_replay_capsule_safe(
                batch if batch is not None else {},
                self.raw_model,
                self.failure_dir,
                self.global_step,
            )
            FailureSignature(
                kind="CUDA_OOM",
                step=self.global_step,
                locus="train_step_oom",
                observable="OOM exception caught",
                replay_capsule=cap_path,
            ).register(self.failure_dir)
        except Exception:
            logger.error("Failed to dump OOM replay capsule")

    # ------------------------------------------------------------------
    # Epoch
    # ------------------------------------------------------------------

    @staticmethod
    def _set_sampler_epoch(loader: Any, epoch: int) -> None:
        """Call ``set_epoch`` on the loader's sampler(s) if they have one.

        DistributedSampler shuffles with seed + epoch; without set_epoch every
        epoch repeats the first permutation. Its order is a function of the
        epoch, so it also needs no generator state on resume. A batch sampler
        with a ``set_epoch`` of its own (bucketing by length) gets the call too:
        until 2026-12-24 it repeated its first order in every epoch.
        """
        seen = set()
        for sampler in (
            getattr(loader, "sampler", None),
            getattr(loader, "batch_sampler", None),
            getattr(getattr(loader, "batch_sampler", None), "sampler", None),
        ):
            if sampler is None or id(sampler) in seen:
                continue
            seen.add(id(sampler))
            set_epoch = getattr(sampler, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(epoch)

    def _require_equal_batch_count(self) -> None:
        """Distributed fast fail: the declared step counts must be equal.

        Each step is a DDP gradient all-reduce; a rank with an extra batch
        would wait forever for its peers. ``len()`` can be wrong (a sized
        IterableDataset), so the binding check is the per-step agreement in
        _agreed_next; this one only fails before the first step when the
        declared counts already differ. Unsized loaders count as -1.
        """
        try:
            n = len(self.train_loader)
        except TypeError:
            n = -1
        self.dist.require_equal_int(n, what="number of training batches per epoch (len of the train loader)")

    def _train_one_epoch(self, epoch: int) -> Dict[str, Any]:
        """Run one training epoch (continuing an interrupted one after a mid-epoch resume)."""
        self._set_sampler_epoch(self.train_loader, epoch)
        if self.dist is not None:
            self._require_equal_batch_count()
        mid, self._resume_mid = self._resume_mid, None
        if mid is not None:
            # Back to the state the interrupted epoch started from: the new
            # iterator then draws the same sampler permutation and the same
            # worker base seed as the original one.
            self._epoch_start_state = mid["epoch_start"]
            if mid["buffers"] is not None:
                # broadcast_buffers=False: this rank's own buffers at the save,
                # not rank 0's from the loaded state dict.
                buffers = dict(self._persistent_buffers())
                with torch.no_grad():
                    for name, saved in mid["buffers"].items():
                        buffers[name].copy_(saved.to(buffers[name].device))
            torch.random.set_rng_state(mid["epoch_start"]["torch_rng"].cpu())
            for name, gen in self._loader_generators().items():
                state = mid["epoch_start"]["loader_generators"].get(name)
                if state is not None:
                    gen.set_state(state.cpu())
        else:
            self._epoch_start_state = {
                "torch_rng": torch.random.get_rng_state(),
                "loader_generators": {n: g.get_state() for n, g in self._loader_generators().items()},
            }
        self.model.train()
        epoch_losses: List[float] = list(mid["losses"]) if mid is not None else []
        epoch_grad_norms: List[float] = list(mid["grad_norms"]) if mid is not None else []
        n_anomalies = mid["n_anomalies"] if mid is not None else 0
        skip = mid["batches_done"] if mid is not None else 0

        def start_iterator() -> Any:
            iterator = iter(self.train_loader)
            for done in range(skip):
                # Fast-forward: load and drop the batches the interrupted run
                # already trained on. Loading (not just advancing the sampler)
                # also replays every worker's RNG consumption, so the later
                # batches come out identical.
                try:
                    next(iterator)
                except StopIteration:
                    raise ValueError(
                        f"mid-epoch resume: the train loader yields only {done} batches in epoch "
                        f"{epoch}, the checkpoint recorded {skip} as done (loader or dataset changed)"
                    ) from None
            return iterator

        if self.dist is None:
            iterator = start_iterator()
        else:
            iterator = self.dist.run_agreed(start_iterator, what="creating the train loader iterator")
        if mid is not None:
            restore_rng_state_tensors(self._resume_rng_at_step)
            self._resume_rng_at_step = None
        position = skip
        while True:
            if self.dist is None:
                try:
                    batch = next(iterator)
                except StopIteration:
                    break
                prepared = None
            else:
                step = self._agreed_next(iterator)
                if step is None:
                    break
                batch, prepared = step
            loss_val, is_healthy, grad_norm = self._train_one_step(batch, prepared)
            position += 1
            self.global_step += 1

            if is_healthy:
                epoch_losses.append(loss_val)
                if grad_norm is not None:
                    epoch_grad_norms.append(grad_norm)
            else:
                n_anomalies += 1

            if (
                self.config.log_every_n_steps > 0
                and self.global_step % self.config.log_every_n_steps == 0
            ):
                logger.info(
                    "epoch=%d step=%d loss=%.6f grad_norm=%.4f",
                    epoch,
                    self.global_step,
                    loss_val,
                    grad_norm if grad_norm is not None else -1.0,
                )

            if (
                self.config.save_every_n_steps > 0
                and self.global_step % self.config.save_every_n_steps == 0
            ):
                self._save_mid_epoch(
                    epoch, position, epoch_losses, epoch_grad_norms, n_anomalies
                )

        # Scheduler step (per epoch)
        if self.scheduler is not None:
            if self.dist is not None:
                # The scheduler must still behave as held (R12 phase 2): a patch
                # after the initial agreement would change the learning rate on
                # one rank only. Every rank reaches the epoch's end together (the
                # end is agreed in _agreed_next), so one agreement per epoch.
                self.dist.run_agreed(
                    lambda: _admit_behaviour(self.scheduler, _TRUSTED_SCHEDULERS, "scheduler before step"),
                    what=f"the scheduler behaviour check at the end of epoch {epoch}",
                )
            self.scheduler.step()

        # No healthy step means no measurement: NaN, not a perfect 0.0.
        loss_sum, loss_n = sum(epoch_losses), len(epoch_losses)
        grad_sum, grad_n = sum(epoch_grad_norms), len(epoch_grad_norms)
        if self.dist is not None:
            # Means over all ranks' healthy steps. Skips are agreed, so the
            # step counts (n_batches, n_anomalies) are already global.
            loss_sum, loss_n, grad_sum, grad_n = self.dist.all_reduce_sum(
                [loss_sum, loss_n, grad_sum, grad_n]
            )
        mean_loss = loss_sum / loss_n if loss_n else float("nan")
        mean_grad_norm = grad_sum / grad_n if grad_n else float("nan")

        return {
            "epoch": epoch,
            "mean_loss": mean_loss,
            "mean_grad_norm": mean_grad_norm,
            "n_batches": len(epoch_losses),
            "n_anomalies": n_anomalies,
            "lr": self.optimizer.param_groups[0]["lr"],
        }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _validate(self, epoch: int) -> Dict[str, Any]:
        """
        Run validation.

        EMA handling:
        - If EMA is active, validate with EMA model weights
        - AveragedModel.forward() delegates to its internal module copy,
          so calling ema_model(x, **kwargs) uses the averaged weights
        - The adapter wraps the TRAINING model, not the EMA model.
          For EMA validation, we call ema_model.module directly with
          the same kwargs the adapter would build, or we temporarily
          wrap EMA's module in the adapter.
        """
        self._set_sampler_epoch(self.val_loader, epoch)
        if self.dist is None:
            loss_sum, n_batches, sq_err_sum, sq_ref_sum = self._validate_local()
        else:
            # Every rank evaluates (and rank 0 then saves) rank 0's model:
            # training forwards updated buffers with local batches.
            self._sync_buffers()
            # Every sample on exactly one rank, then the sufficient statistics
            # are summed: the pooled nRMSE is then independent of how the
            # samples were split (a mean of rank nRMSEs is not).
            indices = self.dist.run_agreed(
                self._deterministic_val_indices, what="reading the validation sampler"
            )
            self.dist.check_exact_partition(
                indices, len(self.val_loader.dataset), what="validation sampler"
            )
            local = self.dist.run_agreed(self._validate_local, what="validation")
            loss_sum, n_batches, sq_err_sum, sq_ref_sum = self.dist.all_reduce_sum_rank0(local)
            n_batches = int(n_batches)

        if n_batches:
            mean_val_loss = loss_sum / n_batches
            # sq_ref_sum == 0 (all-zero targets): the relative metric is
            # undefined -- nan for 0/0, inf for e/0. Both are non-finite, so
            # the best-checkpoint skip path records them; 0/0 must never
            # become a "perfect" best value (Codex PR #58).
            if sq_ref_sum > 0:
                val_nrmse = math.sqrt(sq_err_sum / sq_ref_sum)
            elif sq_err_sum == 0:
                val_nrmse = float("nan")
            else:
                val_nrmse = float("inf")
        else:
            # No validation batch: no measurement. 0.0 used to become the
            # best value and blocked every later real improvement.
            mean_val_loss = float("nan")
            val_nrmse = float("nan")

        return {
            "epoch": epoch,
            "val_loss": mean_val_loss,
            "val_nrmse": val_nrmse,
            "n_batches": n_batches,
            "used_ema": self.ema_model is not None,
        }

    def _sync_buffers(self) -> None:
        self.dist.sync_buffers_from_rank0(self.raw_model, what="model")
        if self.ema_model is not None:
            self.dist.sync_buffers_from_rank0(self.ema_model, what="EMA model")

    def _deterministic_val_indices(self) -> List[int]:
        """The validation indices, read twice: the check sees one iteration of
        the sampler and the loop runs another, so they must be the same."""
        first, second = self._val_indices(), self._val_indices()
        if first != second:
            raise DistributedContractError(
                "the validation sampler yields a different index sequence on each "
                "iteration; the partition checked would not be the one evaluated"
            )
        return first

    def _val_indices(self) -> List[int]:
        """The dataset indices this rank's validation loader will visit."""
        loader = self.val_loader
        if isinstance(loader.dataset, IterableDataset):
            raise DistributedContractError(
                "distributed validation needs a map-style dataset; an IterableDataset "
                "has no index set whose partition could be checked"
            )
        if loader.batch_sampler is not None:
            return [int(i) for batch in loader.batch_sampler for i in batch]
        return [int(i) for i in loader.sampler]

    @torch.no_grad()
    def _validate_local(self) -> List[float]:
        """This process's validation sums: [loss_sum, n_batches, sq_err, sq_ref].

        Runs on the unwrapped module (EMA copy if enabled): a DDP forward may
        broadcast buffers, a collective that ranks with different batch
        counts would not all reach.
        """
        # Select which model to evaluate
        if self.ema_model is not None:
            eval_module = self.ema_model.module
        else:
            eval_module = self.raw_model

        eval_module.eval()

        val_losses: List[float] = []
        # Pooled relative L2 error over the whole validation set, accumulated
        # in float64: nRMSE = sqrt(sum ||pred - y||^2 / sum ||y||^2).
        sq_err_sum = 0.0
        sq_ref_sum = 0.0

        for batch in self.val_loader:
            x = batch["input"].to(self.device)
            target = batch["target"].to(self.device)

            # Rebind the canonical adapter to the actual evaluation module.
            # This keeps raw and EMA validation on the same context, dispatch,
            # and output-shape contract as training instead of duplicating it.
            if self.adapter is not None and "context" in batch:
                ctx = batch["context"]
                eval_adapter = OperatorAdapterV3(eval_module, self.adapter.model_type)
                pred = eval_adapter(x, ctx)
            else:
                pred = eval_module(x)
            _require_target_shape(pred, target, "validation")

            loss = self.loss_fn(pred, target)
            val_losses.append(float(loss.item()))
            ref = target.detach().to(torch.float64)
            err = pred.detach().to(torch.float64) - ref
            sq_err_sum += float(err.pow(2).sum().item())
            sq_ref_sum += float(ref.pow(2).sum().item())

        # Restore training mode
        self.model.train()

        return [sum(val_losses), len(val_losses), sq_err_sum, sq_ref_sum]

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        """
        Execute the full training run.

        Returns a summary dict with training history.
        """
        # Maybe resume
        resume_report = self.maybe_resume()

        history: Dict[str, List[Any]] = {
            "train": [],
            "val": [],
            "checkpoints": [],
        }

        logger.info(
            "Starting training: epochs=%d-%d, device=%s, ema=%s, amp=%s",
            self.start_epoch,
            self.config.num_epochs - 1,
            self.device,
            self.config.use_ema,
            self.config.use_amp,
        )

        for epoch in range(self.start_epoch, self.config.num_epochs):
            # Train
            train_report = self._train_one_epoch(epoch)
            history["train"].append(train_report)
            self.train_losses.append(train_report["mean_loss"])

            logger.info(
                "Epoch %d: loss=%.6f grad_norm=%.4f lr=%.2e anomalies=%d",
                epoch,
                train_report["mean_loss"],
                train_report["mean_grad_norm"],
                train_report["lr"],
                train_report["n_anomalies"],
            )

            # Validate
            val_report = self._validate(epoch)
            history["val"].append(val_report)

            logger.info(
                "Epoch %d val: loss=%.6f (ema=%s)",
                epoch,
                val_report["val_loss"],
                val_report["used_ema"],
            )

            # Checkpointing: best every epoch (validation already ran, a
            # better model at a non-save epoch was silently lost before);
            # last/resume periodically and always after the final epoch, so
            # the end state of the run is never dropped.
            is_final_epoch = epoch == self.config.num_epochs - 1
            ckpt_reports = self._save_checkpoints(
                epoch=epoch,
                val_report=val_report,
                train_report=train_report,
                save_state=(
                    epoch % self.config.save_every_n_epochs == 0 or is_final_epoch
                ),
            )
            history["checkpoints"].append(ckpt_reports)

        # Final summary
        return {
            "history": history,
            "final_epoch": self.config.num_epochs - 1,
            "global_step": self.global_step,
            "resume_report": resume_report,
        }

    # ------------------------------------------------------------------
    # Checkpoint orchestration
    # ------------------------------------------------------------------

    def _skip_non_finite_best_metric(
        self,
        epoch: int,
        metric_value: Any,
        *,
        kind: str = "NaN_or_Inf_Metric",
        reason: str = "non_finite_metric",
    ) -> Dict[str, Any]:
        """Record a NaN/inf (or absent) metric instead of saving a best checkpoint."""
        metric_name = self.config.best_metric_name
        logger.error(
            "%s: %s=%s at epoch %d; best checkpoint not updated",
            kind,
            metric_name,
            metric_value,
            epoch,
        )
        signature_path = FailureSignature(
            kind=kind,
            step=self.global_step,
            locus="save_checkpoints_best_metric",
            observable=f"{metric_name}={metric_value}",
            extra={"epoch": epoch, "metric_name": metric_name},
        ).register(self.failure_dir)
        return {
            "saved": False,
            "reason": reason,
            "checkpoint_semantics": "best_model",
            "metric_name": metric_name,
            "metric_value": metric_value,
            "best_metric_value": self.ckpt_mgr.best_metric_value,
            "path": self.ckpt_mgr.best_model_path,
            "failure_signature": signature_path,
        }

    def _ema_state_snapshot(self) -> Dict[str, Any]:
        """Host copy of the averaged weights (called lazily by the manager)."""
        return {
            k: v.detach().cpu()
            for k, v in self.ema_model.module.state_dict().items()
        }

    def _save_checkpoints(
        self,
        epoch: int,
        val_report: Dict[str, Any],
        train_report: Dict[str, Any],
        *,
        save_state: bool = True,
    ) -> Dict[str, Any]:
        """Save the best checkpoint if improved; last + resume if save_state.

        The report always has the keys "best", "last" and "resume"; skipped
        periodic saves carry reason "not_scheduled".

        Distributed: rank 0 writes, every rank runs the same validation and
        best-policy update; a failure on any rank (e.g. rank 0's write)
        raises on all ranks, and no rank continues before rank 0's write
        finished (the agreement all-reduce is the barrier).
        """
        if self.dist is None:
            return self._save_checkpoints_local(
                epoch, val_report, train_report, save_state=save_state
            )
        # v1.5 (end of every epoch, before any checkpoint of it): every shared
        # state must still be rank 0's. DDP all-reduces gradients, nothing
        # checks what each rank does with them: a clipping or a comm hook that
        # scales one rank's gradients trained the ranks apart to the end of the
        # run (red on 47cda7f), and rank 0 wrote its own weights as the run's.
        # Runs after validation, whose buffer sync made the buffers rank 0's.
        self._agree_shared_state(f"end-of-epoch-{epoch}")
        rank_rng = self._gather_rank_rng_states() if save_state else None
        return self.dist.run_agreed(
            lambda: self._save_checkpoints_local(
                epoch, val_report, train_report, save_state=save_state, rank_rng=rank_rng
            ),
            what=f"checkpoint save at epoch {epoch}",
        )

    def _save_mid_epoch(
        self,
        epoch: int,
        batches_done: int,
        losses: List[float],
        grad_norms: List[float],
        n_anomalies: int,
    ) -> Dict[str, Any]:
        """Rewrite the resume checkpoint with the position inside ``epoch``.

        Records, per rank: the RNG and loader-generator states the epoch
        started from (to rebuild the same iterator), the healthy losses and
        gradient norms so far (the epoch means come out as without the
        interruption) and the step count. The current RNG states are the
        payload's own (rank 0) plus, distributed, every rank's.

        Distributed, a step error held since the step just taken is agreed
        first (one int64 all-reduce, which also checks that all ranks or none
        skipped that step for a non-finite gradient): no rank writes a
        checkpoint of a step that failed on a peer, and the gathers below never
        run with a rank missing.
        """
        if self.dist is not None:
            step_error, self._post_step_error = self._post_step_error, None
            grad_skipped, self._grad_skip_pending = self._grad_skip_pending, False
            with self.dist.keeping(step_error):
                n_step_failed, n_grad_skipped = self.dist.sum_ints([step_error is not None, grad_skipped])
            self.dist.raise_agreed_failure(step_error, n_step_failed > 0, self._held_what("the mid-epoch save"))
            self._agreed_grad_skip(n_grad_skipped, "the mid-epoch save")
            # v1.5: no rank writes a checkpoint of states that differ (as at the
            # end of an epoch). Buffers are left out: they are rank-local between
            # two validations (see below), the parameters, optimizer, scheduler,
            # GradScaler and the EMA parameters with n_averaged are not.
            self._agree_shared_state(f"mid-epoch-save-step-{self.global_step}", buffers=False)
        start = self._epoch_start_state
        rank_buffers = None
        if self.dist is None:
            per_rank = {
                "losses": [list(losses)],
                "grad_norms": [list(grad_norms)],
                "torch_rng": [start["torch_rng"]],
                "loader_generators": {n: [s] for n, s in start["loader_generators"].items()},
                "train_loader": [_loader_shape(self.train_loader)],
            }
            rank_rng = None
        else:
            # No buffer sync here: where a training forward reads a buffer, the
            # save cadence would change the run. EMA buffers
            # never feed back into training and the sync before the next
            # validation equalises them. The model's buffers: with
            # broadcast_buffers=True DDP overwrites them with rank 0's at the
            # next forward, so rank 0's (in the payload) are every rank's;
            # without it each rank keeps its own, recorded below
            # (spec/MID_EPOCH_RESUME_v1.md section 2).
            gather = self.dist.all_gather_tensor
            self.dist.require_same_names(sorted(start["loader_generators"]), what="loader generator names")

            def lists(values: List[float], what: str) -> List[List[float]]:
                # Equal length on every rank: skips are agreed, every rank ran
                # the same steps (an empty list needs no collective).
                n = self.dist.require_equal_int(len(values), what=f"{what} count")
                if n == 0:
                    return [[] for _ in range(self.dist.world_size)]
                t = torch.tensor(values, dtype=torch.float64)
                return [part.tolist() for part in gather(t, what=what)]

            per_rank = {
                "losses": lists(losses, "mid-epoch losses"),
                "grad_norms": lists(grad_norms, "mid-epoch gradient norms"),
                "torch_rng": gather(start["torch_rng"], what="epoch-start RNG state"),
                "loader_generators": {
                    n: gather(s, what=f"epoch-start {n} generator state")
                    for n, s in sorted(start["loader_generators"].items())
                },
                "train_loader": [
                    part.tolist()
                    for part in gather(
                        torch.tensor(_loader_shape(self.train_loader), dtype=torch.int64),
                        what="train loader shape",
                    )
                ],
            }
            if not getattr(self.model, "broadcast_buffers", True):
                buffers = self._persistent_buffers()
                self.dist.require_same_names(
                    [f"{n}|{b.dtype}|{tuple(b.shape)}" for n, b in buffers],
                    what="model buffer names, dtypes or shapes",
                )
                rank_buffers = {
                    n: [part.reshape(b.shape) for part in gather(b.detach(), what=f"buffer {n}")]
                    for n, b in buffers
                }
            rank_rng = self._gather_rank_rng_states()
        record = {
            "version": _MID_EPOCH_VERSION,
            "epoch": epoch,
            "batches_done": batches_done,
            "world_size": 1 if self.dist is None else self.dist.world_size,
            "n_anomalies": n_anomalies,
            "losses": per_rank["losses"],
            "grad_norms": per_rank["grad_norms"],
            "epoch_start": {
                "torch_rng": per_rank["torch_rng"],
                "loader_generators": per_rank["loader_generators"],
            },
            "train_loader": per_rank["train_loader"],
        }
        if rank_buffers is not None:
            record["rank_buffers"] = rank_buffers
        extra: Dict[str, Any] = {"mid_epoch": record, "consecutive_skips": self._consecutive_skips}
        if self.dist is None:
            extra["anomaly_history"] = list(self.anomaly_detector.loss_history)
        else:
            extra["rank_rng_states"] = rank_rng

        def save() -> Dict[str, Any]:
            return self.ckpt_mgr.save_resume(
                model=self.raw_model,
                optimizer=self.optimizer,
                epoch=epoch,
                global_step=self.global_step,
                scheduler=self.scheduler,
                grad_scaler=self.grad_scaler,
                include_python_rng=True,
                include_numpy_rng=True,
                include_torch_rng=True,
                ema_state_dict=(
                    self.ema_model.state_dict() if self.ema_model is not None else None
                ),
                ema_decay=self.config.ema_decay if self.ema_model is not None else None,
                include_dataloader_state=self._loader_generator_payload(),
                extra=extra,
            )

        if self.dist is None:
            return save()
        return self.dist.run_agreed(save, what=f"mid-epoch save at step {self.global_step}")

    def _persistent_buffers(self) -> List[Tuple[str, torch.Tensor]]:
        """The model's buffers that are part of its state dict (resume state)."""
        state = self.raw_model.state_dict(keep_vars=True)
        return [(n, b) for n, b in self.raw_model.named_buffers() if n in state]

    def _gather_rank_rng_states(self) -> Dict[str, Any]:
        """Every rank's RNG states and anomaly history for rank 0's resume checkpoint.

        The resume payload records the RNG of the process that writes it
        (rank 0). Ranks that draw different numbers (per-rank seeds, dropout)
        would all continue rank 0's streams after a resume; with these states
        each rank continues its own (spec/DDP_RUNNER_v1.md section 6). The
        anomaly detector's loss history is rank-local too (each rank checks
        its own loss): without it a resumed rank starts the spike median from
        an empty window.
        """
        local = rng_state_tensors()
        gathered: Dict[str, Any] = {
            key: self.dist.all_gather_tensor(local[key], what=f"{key} RNG state")
            for key in ("torch", "python", "numpy")
        }
        # Loader generators too: ranks may shuffle their own shards with their
        # own seeds; the payload's generator states are rank 0's.
        gens = self._loader_generators()
        names = sorted(gens)
        self.dist.require_same_names(names, what="loader generator names")
        gathered["loader_generators"] = {
            name: self.dist.all_gather_tensor(gens[name].get_state(), what=f"{name} loader generator")
            for name in names
        }
        # Fixed length (window + 1): [count, values..., NaN padding]; the counts
        # differ between ranks when a loss was non-finite on one rank only.
        history = list(self.anomaly_detector.loss_history)
        encoded = torch.full((self.anomaly_detector.window_size + 1,), math.nan, dtype=torch.float64)
        encoded[0] = len(history)
        encoded[1:1 + len(history)] = torch.tensor(history, dtype=torch.float64)
        gathered["anomaly_history"] = [
            part[1:1 + int(part[0])].tolist()
            for part in self.dist.all_gather_tensor(encoded, what="anomaly history")
        ]
        return {"world_size": self.dist.world_size, **gathered}

    def _restore_rank_rng(self, report: Dict[str, Any]) -> None:
        """Distributed resume: this rank's own RNG streams, if recorded."""
        states = (report.get("extra") or {}).get("rank_rng_states")
        if not isinstance(states, dict):
            reason = "absent"
        elif states.get("world_size") != self.dist.world_size:
            reason = f"world_size {states.get('world_size')} != {self.dist.world_size}"
        else:
            restore_rng_state_tensors({key: states[key][self.dist.rank] for key in ("torch", "python", "numpy")})
            for name, gen in self._loader_generators().items():
                per_rank = (states.get("loader_generators") or {}).get(name)
                if per_rank is not None:
                    gen.set_state(per_rank[self.dist.rank].cpu())
            history = states.get("anomaly_history")
            if history is not None:
                self.anomaly_detector.loss_history.clear()
                self.anomaly_detector.loss_history.extend(
                    _float_list(history[self.dist.rank], "anomaly_history")
                )
            report["rank_rng_restored"] = True
            return
        report["rank_rng_restored"] = False
        logger.warning(
            "Resume: per-rank RNG states and anomaly histories not restored (%s); every "
            "rank continues rank 0's RNG streams with an empty anomaly window.",
            reason,
        )

    def _save_checkpoints_local(
        self,
        epoch: int,
        val_report: Dict[str, Any],
        train_report: Dict[str, Any],
        *,
        save_state: bool = True,
        rank_rng: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        reports: Dict[str, Any] = {}

        if self.config.best_metric_name not in val_report:
            raise KeyError(
                f"configured best metric {self.config.best_metric_name!r} "
                "is absent from validation report"
            )
        metric_value = val_report[self.config.best_metric_name]

        # EMA state for best model: a callable the manager invokes only when
        # the best policy accepted the metric on the main process, so a
        # non-improving epoch never copies the EMA to the host (Codex #46 T6).
        ema_state = self._ema_state_snapshot if self.ema_model is not None else None

        # Best model. A NaN/inf metric is never promoted: the manager would
        # reject it with ValueError; the runner records it and keeps training
        # (same policy as a NaN train loss: skip, record, continue).
        if val_report.get("n_batches", 1) == 0:
            best_report = self._skip_non_finite_best_metric(
                epoch,
                metric_value,
                kind="Empty_Validation",
                reason="empty_validation",
            )
        elif _is_non_finite_metric(metric_value):
            best_report = self._skip_non_finite_best_metric(epoch, metric_value)
        else:
            best_report = self.ckpt_mgr.save_best_model_checkpoint(
                model=self.raw_model,
                metric_value=metric_value,
                metric_name=self.config.best_metric_name,
                epoch=epoch,
                global_step=self.global_step,
                ema_model_state=ema_state,
                extra={
                    "train_loss": train_report["mean_loss"],
                    "val_report": val_report,
                },
            )
        reports["best"] = best_report

        if not save_state:
            not_scheduled = {"saved": False, "reason": "not_scheduled"}
            reports["last"] = {**not_scheduled, "checkpoint_semantics": "last_model_only"}
            reports["resume"] = {**not_scheduled, "checkpoint_semantics": "resume_full"}
            return reports

        # Last model
        last_report = self.ckpt_mgr.save_last_model_checkpoint(
            model=self.raw_model,
            epoch=epoch,
            global_step=self.global_step,
        )
        reports["last"] = last_report

        # Resume (full state)
        resume_report = self.ckpt_mgr.save_resume(
            model=self.raw_model,
            optimizer=self.optimizer,
            epoch=epoch,
            global_step=self.global_step,
            scheduler=self.scheduler,
            grad_scaler=self.grad_scaler,
            include_python_rng=True,
            include_numpy_rng=True,
            include_torch_rng=True,
            ema_state_dict=(
                self.ema_model.state_dict() if self.ema_model is not None else None
            ),
            ema_decay=self.config.ema_decay if self.ema_model is not None else None,
            include_dataloader_state=self._loader_generator_payload(),
            extra={
                "train_loss": train_report["mean_loss"],
                "val_loss": val_report["val_loss"],
                "consecutive_skips": self._consecutive_skips,
                **({"rank_rng_states": rank_rng} if rank_rng is not None else {}),
                **({"anomaly_history": list(self.anomaly_detector.loss_history)}
                   if self.dist is None else {}),
            },
        )
        reports["resume"] = resume_report

        if best_report.get("saved"):
            logger.info(
                "New best model saved: %s=%.6f at epoch %d",
                self.config.best_metric_name,
                metric_value,
                epoch,
            )

        return reports
