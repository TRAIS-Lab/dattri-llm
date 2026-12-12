"""Gradient sources for attribution -- on-disk and live, behind one contract.

An attributor scores by iterating ``(step, Gradient, hashes)`` blocks.  Where
those blocks come from is abstracted by :class:`GradientSource`, which has two
concrete implementations so the same scoring loop serves both workflows:

* :class:`DiskGradientSource` -- *store-then-attribute*: reads pre-collected
  gradients off disk via a :class:`GradientStorageManager`.
  ``reusable=True``.
* :class:`ReplayGradientSource` -- *snapshot-then-recompute*: re-runs each
  stored step of a trajectory (its parameters and batch, from a
  :class:`~dattri_llm.gradient.snapshots.TrajectorySnapshots`) under the
  capture hooks and yields the recomputed block.  ``reusable=True``.

* :class:`GradientStreamer` -- *on-the-fly*: runs a forward+backward pass over a
  dataset and yields each per-step block on demand, never persisting it.  Its
  ``enable_update`` flag selects the two regimes:

  * ``enable_update=False`` (default) -- a **frozen probe** at a fixed checkpoint;
    ``reusable=True``.  Required by methods with a pre-pass (K-FAC/EK-FAC fit the
    Fisher, then score).
  * ``enable_update=True`` -- **advances the optimizer** as it streams, so each
    step is a real checkpoint along the training trajectory; ``reusable=False``
    (single-shot).  Suits single-pass methods (TracIn).

The only axis attributors branch on is :attr:`GradientSource.reusable` -- whether
the source can be iterated more than once at the *same* parameters.  The
method-specific logic (TracIn dot vs. K-FAC whitening) stays in the attributors;
this module is method-agnostic.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager
from typing import (
    TYPE_CHECKING,
    Protocol,
    runtime_checkable,
)

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from dattri_llm.gradient.callbacks import CaptureCallback
from dattri_llm.gradient.datasets import iter_gradient_blocks, resolve_steps
from dattri_llm.gradient.gradient import Gradient
from dattri_llm.gradient.hooks import REGISTER_ALL, HookManager, HookManagerConfig
from dattri_llm.gradient.snapshots import TrajectorySnapshots

if TYPE_CHECKING:
    from typing_extensions import Self

    from dattri_llm.attribution.arguments import AttributionArguments
    from dattri_llm.gradient.storage_manager import GradientStorageManager

logger = logging.getLogger(__name__)

# (step, factorized per-sample gradient block, per-sample input hashes)
StreamBatch = tuple[int, Gradient, list[str]]

# A loss callable: ``(model, batch) -> scalar loss``.  It MUST run the model on
# ``batch`` (so HookManager's forward pre-hook captures the inputs for hashing)
# and produce a loss whose ``.backward()`` flows through the hooked layers.
LossFn = Callable[[nn.Module, object], torch.Tensor]


@runtime_checkable
class GradientSource(Protocol):
    """A source of per-step ``(step, Gradient, hashes)`` blocks.

    Satisfied by :class:`DiskGradientSource` (on-disk) and
    :class:`GradientStreamer` (live), so an attributor scores either through the
    same loop.  The only behavioural axis is :attr:`reusable`.
    """

    def __iter__(self) -> Iterator[StreamBatch]:
        """(Re)start iteration from the first step."""

    def __len__(self) -> int:
        """Number of ``(step, Gradient, hashes)`` blocks yielded per pass."""

    @property
    def reusable(self) -> bool:
        """Whether the source can be iterated more than once at the *same*
        parameters (required by attributors with a pre-pass, e.g. K-FAC).
        """


class DiskGradientSource(GradientSource):
    """A re-iterable :class:`GradientSource` backed by on-disk gradients.

    Wraps a :class:`GradientStorageManager` and yields the same
    ``(step, Gradient, hashes)`` blocks as :class:`GradientStreamer`, but read
    from disk (the *store-then-attribute* workflow) rather than computed live.
    Each file is ``torch.load``-ed once even when it holds several requested
    steps.  ``reusable=True``: the parameters are already fixed on disk, so the
    blocks can be re-read any number of times.

    Args:
        file_manager: Manager opened on the gradient directory.
        args: :class:`AttributionArguments` (dataloader settings + logging).
        steps: Which stored steps to consume (e.g. the checkpoint subset for a
            TracIn ensemble).  ``None`` reads every step present.  Validated and
            intersected with what is on disk via :func:`resolve_steps`.
        layer_name: Restrict each block to these layers (``str`` or list);
            ``None`` keeps every stored layer.
        desc: Optional tqdm label for the read (shown when ``verbose``).
        verbose: Whether to show the per-block progress bar (rank-0 only).
    """

    def __init__(
        self,
        file_manager: GradientStorageManager,
        args: AttributionArguments,
        *,
        steps: Iterable[int] | None = None,
        layer_name: str | list[str] | None = None,
        desc: str | None = None,
        verbose: bool = False,
    ) -> None:
        self._fm = file_manager
        self._args = args
        if isinstance(layer_name, str):
            self._layer_name: list[str] | None = [layer_name]
        elif layer_name is None:
            self._layer_name = None
        else:
            self._layer_name = list(layer_name)
        # Resolve + validate the step set once (disk is immutable for our run).
        self._steps = resolve_steps(file_manager, steps)
        self._desc = desc
        self._verbose = verbose

    @property
    def reusable(self) -> bool:
        """Disk is immutable for the run, so the source re-reads identically."""
        return True

    @property
    def args(self) -> AttributionArguments:
        """The :class:`AttributionArguments` this source reads with."""
        return self._args

    @property
    def file_manager(self) -> GradientStorageManager:
        """The store this source reads from."""
        return self._fm

    @property
    def steps(self) -> list[int]:
        """The ascending stored steps this source yields."""
        return list(self._steps)

    @property
    def layer_name(self) -> list[str] | None:
        """The layer filter applied to every block (``None`` = all layers)."""
        return None if self._layer_name is None else list(self._layer_name)

    def __len__(self) -> int:
        # One block per (file, step) pair -- matches what __iter__ yields.
        return sum(len(by_step) for _, by_step in self._fm.iter_steps(self._steps))

    def __iter__(self) -> Iterator[StreamBatch]:
        return iter_gradient_blocks(
            self._fm,
            self._steps,
            self._args,
            layer_name=self._layer_name,
            desc=self._desc,
            verbose=self._verbose,
        )

    def for_steps(self, steps: Iterable[int]) -> DiskGradientSource:
        """A view of this source restricted to ``steps`` (same file manager and
        layer filter).  Disk is random-access by step, so a trajectory attributor
        (e.g. DVEmb) can pull one step's blocks at a time for its latest->earliest
        sweep while still going through the source abstraction.  The sub-read
        shows no progress bar (``verbose=False``) to avoid nesting under the
        sweep's own bar.
        """
        return DiskGradientSource(
            self._fm,
            self._args,
            steps=steps,
            layer_name=self._layer_name,
            desc=self._desc,
            verbose=False,
        )


def rebatch_blocks(
    source: Iterable[StreamBatch],
    batch_size: int,
) -> Iterator[tuple[list[int], Gradient, list[str]]]:
    """Re-batch a source's blocks into ``batch_size``-sample batches.

    Dense (materialized) blocks are concatenated layer by layer -- one ``cat``
    per layer, O(N) not pairwise -- so the tiny per-block matmuls downstream
    collapse into big GEMMs.  Factorized blocks cannot be stacked into a dense
    ``(B, D)`` and are yielded one block at a time (a pending dense batch is
    flushed first, so a mixed source stays in order).  Nothing is moved
    between devices.

    A block is never held longer than its consumer holds it: a batch made of a
    single block reuses that block's tensors (no copy), only the block's
    metadata is remembered, and the reference to a block is dropped before the
    source is asked for the next one -- for a live source that request *is*
    the next forward and backward pass, which is where the memory peak sits.

    Yields:
        ``(per_row_steps, Gradient, per_row_ids)`` batches in the source's
        sample order -- every row is stamped with the step it came from.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    pending: dict[str, list[torch.Tensor]] = {}
    pending_ids: list[str] = []
    pending_steps: list[int] = []
    pending_n = 0
    # (representation, layer_types, indexing) of the pending blocks -- the
    # metadata only, so the block itself is not kept alive.
    meta: tuple[dict, dict, dict] | None = None

    def build() -> tuple[list[int], Gradient, list[str]]:
        nonlocal pending, pending_ids, pending_steps, pending_n
        data = {
            name: tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=0)
            for name, tensors in pending.items()
        }
        representation, layer_types, indexing = meta
        big = Gradient(
            representation=representation,
            data=data,
            layer_types=layer_types,
            indexing=indexing,
            validate_on_init=False,
        )
        batch = (pending_steps, big, pending_ids)
        pending, pending_ids, pending_steps, pending_n = {}, [], [], 0
        return batch

    for step, block, hashes in source:
        if not all(isinstance(v, torch.Tensor) for v in block.data.values()):
            if pending_n:
                yield build()
            batch = ([step] * block.batch_size, block, list(hashes))
            block = None  # noqa: PLW2901 - released before the next request
            yield batch
            del batch
            continue
        meta = (block.representation, block.layer_types, block.indexing)
        for name, tensor in block.data.items():
            pending.setdefault(name, []).append(tensor)
        del tensor  # the loop variable would keep the last layer alive
        pending_ids.extend(hashes)
        pending_steps.extend([step] * block.batch_size)
        pending_n += block.batch_size
        block = None  # noqa: PLW2901 - released before the next request
        if pending_n >= batch_size:
            yield build()
    if pending_n:
        yield build()


def _build_auto_wrap_policy(
    model: nn.Module,
    fsdp_config: dict,
) -> Callable | None:
    """Build an FSDP ``auto_wrap_policy`` from HF-style ``fsdp_config`` keys.

    Consumes (pops) the policy keys so the remaining dict is pure FSDP kwargs:

    * ``"transformer_layer_cls_to_wrap"`` -- module class name (or list of
      names); every instance becomes its own FSDP unit, so parameters are
      gathered one block at a time instead of the whole model at once.  This
      is what keeps peak memory at ``one_block + shard`` for large models.
    * ``"min_num_params"`` -- size-based policy: wrap any submodule with at
      least this many parameters.

    An explicit ``"auto_wrap_policy"`` callable in the config wins and passes
    through untouched.  With none of the keys present, returns ``None`` and
    the model is wrapped as a single flat FSDP unit (fine for small models;
    at large scale every rank then transiently materializes the full
    parameters each step).
    """
    if "auto_wrap_policy" in fsdp_config:
        return None
    cls_names = fsdp_config.pop("transformer_layer_cls_to_wrap", None)
    min_params = fsdp_config.pop("min_num_params", None)
    if cls_names is None and min_params is None:
        return None
    if cls_names is not None and min_params is not None:
        raise ValueError(
            "fsdp_config: pass either transformer_layer_cls_to_wrap or "
            "min_num_params, not both.",
        )
    if cls_names is not None:
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

        wanted = {cls_names} if isinstance(cls_names, str) else set(cls_names)
        classes = {type(m) for m in model.modules() if type(m).__name__ in wanted}
        missing = wanted - {c.__name__ for c in classes}
        if missing:
            raise ValueError(
                f"transformer_layer_cls_to_wrap: no module of class "
                f"{sorted(missing)} found in the model.",
            )
        return functools.partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=classes,
        )
    from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

    return functools.partial(
        size_based_auto_wrap_policy,
        min_num_params=int(min_params),
    )


def _default_loss_fn(model: nn.Module, batch: object) -> torch.Tensor:
    """HuggingFace convention: ``model(**batch).loss``.

    Override via the ``loss_fn`` constructor argument for non-HF models.
    """
    if not isinstance(batch, dict):
        raise TypeError(
            "The default loss_fn expects a dict batch (model(**batch).loss). "
            "Pass a custom loss_fn for other batch formats.",
        )
    out = model(**batch)
    loss = getattr(out, "loss", None)
    if loss is None:
        raise ValueError(
            "Default loss_fn expected the model output to carry a ``.loss``; "
            "none found. Pass an explicit loss_fn.",
        )
    return loss


class _ProbePassState:
    """What one frozen-probe pass must hand back to the model it shares: the
    parameters' gradients (a trajectory's partially accumulated window, or the
    gradient of a step whose update is deferred), the modules' train/eval
    modes, and the global torch RNG state.
    """

    def __init__(self, model: nn.Module, forward_model: nn.Module) -> None:
        # Clones, not references: a DDP bucket view or an FSDP flat-gradient
        # view would be overwritten in place by the probe's own backward.
        self._grads = [
            (p, None if p.grad is None else p.grad.detach().clone())
            for p in model.parameters()
        ]
        self.holds_grads = any(g is not None for _, g in self._grads)
        self._modes = [(m, m.training) for m in forward_model.modules()]
        self._cpu_rng = torch.get_rng_state()
        self._cuda_rng = (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() and torch.cuda.is_initialized()
            else None
        )

    def restore(self) -> None:
        """Hand the saved gradients, modes and RNG state back.

        Every gradient is attempted and the modes and RNG state are always
        restored; a gradient that cannot be handed back raises afterwards.
        """
        with torch.no_grad():
            failed = [
                err
                for p, grad in self._grads
                if (err := self._hand_back(p, grad)) is not None
            ]
        for m, training in self._modes:
            m.training = training
        torch.set_rng_state(self._cpu_rng)
        if self._cuda_rng is not None:
            torch.cuda.set_rng_state_all(self._cuda_rng)
        if failed:
            raise RuntimeError(
                f"A frozen probe could not copy {len(failed)} saved gradient(s) back "
                f"into the model it shares: {failed[0]}",
            ) from failed[0]

    @staticmethod
    def _hand_back(p: nn.Parameter, grad: torch.Tensor | None) -> RuntimeError | None:
        # In place when the storage is still there (the pass zeroes, not
        # frees, the gradients it hands back): keeps a wrapper's gradient
        # storage (a DDP bucket view, an FSDP flat gradient) and works for
        # low-precision gradients a direct assignment would reject.
        in_place = (
            grad is not None
            and p.grad is not None
            and p.grad.shape == grad.shape
            and p.grad.dtype == grad.dtype
        )
        try:
            if in_place:
                p.grad.copy_(grad)
            else:
                p.grad = grad
        except RuntimeError as err:
            return err
        return None


class GradientStreamer(GradientSource):
    """Yields per-step ``(step, Gradient, hashes)`` from a live forward+backward pass.

    Each step mirrors :meth:`transformers.Trainer.training_step` and the inner
    training loop, so that **under the same arguments the trajectory matches the
    HF Trainer**: ``args`` drives mixed precision (``bf16``/``fp16`` autocast, with
    a dynamic ``GradScaler`` for fp16), gradient clipping (``max_grad_norm``), and
    gradient checkpointing, and the per-step order is
    forward -> backward -> clip -> ``optimizer.step`` -> ``scheduler.step`` ->
    ``zero_grad``.
    DeepSpeed is **not** supported (the hook capture is incompatible with its
    engine); a ``deepspeed`` config raises.

    Use as a context manager (it registers/removes the :class:`HookManager`
    hooks), then iterate:

    .. code-block:: python

        with GradientStreamer(model, ds, args, batch_size=8) as src:   # frozen probe
            for step, grad, hashes in src:
                ...

    Args:
        model: The **unwrapped** model.  Hooks are registered on its submodules,
            then the streamer wraps it in DDP/FSDP per ``args`` (mirroring HF
            ``Trainer._wrap_model``), so the hooks survive wrapping.  Do not
            pre-wrap it.
        dataset: The dataset to stream.  A frozen probe (``enable_update=False``)
            iterates it deterministically (``shuffle=False``) so its order is
            stable and the source re-reads identically; a training trajectory
            (``enable_update=True``) shuffles each epoch like HF Trainer, seeded by
            ``data_seed``.  Either way rows/columns are keyed by per-sample content
            hash, so the score is order-independent.
        args: :class:`AttributionArguments`; supplies ``device`` and the
            ``dataloader_*`` settings.
        batch_size: Per-step batch size (``per_device_train_batch_size`` or
            ``per_device_eval_batch_size``, chosen by the caller).
        enable_update: If ``True``, advance the optimizer/scheduler as the
            stream progresses, so the pass is a real training trajectory
            (single-shot; ``reusable=False``).  With
            ``args.gradient_accumulation_steps == N > 1`` the update fires
            once per window of ``N`` micro-batches (the trailing ragged
            window also updates, as at a Trainer epoch end), and each
            micro-batch loss is scaled by ``1/N`` before backward --
            Trainer's convention for a model that does not accept loss
            kwargs.  Trainer's token-count-corrected accumulation for
            loss-kwargs-aware models (``num_items_in_batch``) is not
            replicated; bake any custom normalisation into ``loss_fn``.
            Every micro-batch still yields its own gradient block.  If
            ``False`` (default) the model is frozen, the source is
            re-iterable, and accumulation settings are ignored.
        loss_fn: ``(model, batch) -> scalar``.  Defaults to ``model(**batch).loss``.
            Must run the model on the batch so inputs are captured for hashing.
        optimizer: Optional; when ``enable_update`` and omitted, it is built from
            ``args`` (optim, learning_rate, scheduler) like HF Trainer.
        scheduler: Optional LR scheduler, stepped after the optimizer.
        config: :class:`HookManagerConfig` controlling which layers are hooked.
            Defaults to factorized per-sample hooks on every linear-IO-capable
            layer (``linear_io=REGISTER_ALL``) -- *without* the ``param_grad``
            fallback, since batch-collapsed parameter gradients (e.g. BatchNorm,
            which couples samples across the batch) are incompatible with
            per-sample attribution and would be silently skipped.
        collate_fn: Optional DataLoader collate (e.g. an HF data collator).
        checkpoint_step: The step index stamped on every yielded block when the
            model is frozen (all batches share one checkpoint).  Ignored when
            ``enable_update`` (the per-batch optimizer-step index is used).
        precondition: Capture the optimizer's per-sample update direction
            instead of the raw gradient (see ``HookManager(optimizer=...)``):
            the trajectory's own optimizer under ``enable_update``, else the
            ``optimizer`` given, which must then be supplied.  A shared
            ``hook_manager`` must have been built with an optimizer; the
            flag is set on it per pass, so a raw test probe can share a
            preconditioned train streamer's hooks.
        snapshots: Under ``enable_update``, store every step's parameters
            (before its update) and its batch here, so the step can be
            replayed later by a :class:`ReplayGradientSource` instead of
            storing its gradients.  Not supported under FSDP.
        hook_manager: Share another streamer's hooks (its ``.hook_manager``)
            instead of registering a second set over the same model.
        forward_model: The DDP/FSDP-wrapped module forward/backward run on,
            when ``model`` is already wrapped: the caller's own wrapper (a
            trainer's, or one built once for several passes), or the
            :attr:`forward_model` of the streamer whose ``hook_manager`` is
            shared.  Required with a shared ``hook_manager`` under
            distributed execution, since a model can only be wrapped once
            (under FSDP its parameters are already sharded).  ``None``
            (default) wraps ``model`` per ``args``.
        shard: Under distributed execution, split ``dataset`` across the
            ranks (a :class:`~torch.utils.data.DistributedSampler`; the
            default) or stream all of it on every rank (``False``).  A test
            set every rank scores its own training shard against must not be
            sharded.  Every rank must still run the same number of steps, so
            all ranks stream the same (unsharded) dataset.  No effect on a
            single process.
        defer_update: Under ``enable_update``, yield each block **before**
            the optimizer update its accumulation window ends with, and apply
            that update when the next block is requested (or when the pass
            ends, or on a clean ``__exit__``).  The consumer then sees the
            model at the parameters the block's gradient was taken at, so a
            frozen probe sharing the model (``loop_over_test``) is evaluated at
            the same ``theta_t``.  The trajectory itself is unchanged, but
            anything read at yield time -- the parameters, the optimizer
            state, the scheduler -- is pre-update, so do not combine it with
            consumers that expect the update applied (e.g. a callback
            recording post-update optimizer moments).  Also settable as the
            :attr:`defer_update` attribute before iterating.

    """

    def __init__(
        self,
        model: nn.Module,
        dataset: Dataset,
        args: AttributionArguments,
        *,
        batch_size: int,
        enable_update: bool = False,
        loss_fn: LossFn | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: object | None = None,
        config: HookManagerConfig | None = None,
        collate_fn: Callable | None = None,
        checkpoint_step: int = 0,
        hook_manager: HookManager | None = None,
        precondition: bool = False,
        snapshots: TrajectorySnapshots | str | None = None,
        forward_model: nn.Module | None = None,
        shard: bool = True,
        defer_update: bool = False,
    ) -> None:
        self._model = model
        self._dataset = dataset
        self._args = args
        self._batch_size = batch_size
        self._shard = shard
        self.enable_update = enable_update
        self.defer_update = defer_update
        # An update held back by ``defer_update``, applied on the next request.
        self._update_pending: bool = False
        if snapshots is not None and not isinstance(snapshots, TrajectorySnapshots):
            snapshots = TrajectorySnapshots(snapshots)
        if snapshots is not None and not enable_update:
            raise ValueError(
                "snapshots= records a trajectory; needs enable_update=True."
            )
        if snapshots is not None and args.fsdp:
            raise NotImplementedError(
                "parameter snapshots are not supported under FSDP (the "
                "parameters are sharded); use DDP or a single device.",
            )
        self._snapshots = snapshots
        self._window_start: int = 0
        self._loss_fn = loss_fn if loss_fn is not None else _default_loss_fn
        self._optimizer = optimizer
        self._scheduler = scheduler
        self._collate_fn = collate_fn
        self._checkpoint_step = checkpoint_step
        self._precondition = precondition
        if precondition and not enable_update and optimizer is None:
            raise ValueError(
                "precondition=True needs an optimizer to read the state from: "
                "pass optimizer= (a frozen probe at a checkpoint's optimizer) or "
                "enable_update=True (the trajectory's own optimizer).",
            )

        if hook_manager is not None:
            if precondition and not hook_manager.supports_preconditioning:
                raise ValueError(
                    "precondition=True on a shared hook_manager that was built "
                    "without an optimizer.",
                )
            self._hm = hook_manager
            self._owns_hm = False
            shared = next(
                (
                    cb
                    for cb in hook_manager._callbacks
                    if isinstance(cb, CaptureCallback)
                ),
                None,
            )
            if shared is None:
                raise ValueError(
                    "A shared hook_manager must carry a CaptureCallback; pass the "
                    "``.hook_manager`` of another GradientStreamer.",
                )
            self._capture = shared
        else:
            # Register hooks on the UNWRAPPED submodules first, then wrap, so the
            # hooks survive DDP/FSDP wrapping (the documented collection ordering).
            self._capture = CaptureCallback()
            self._hm = HookManager(
                model,
                config=config
                if config is not None
                else HookManagerConfig(
                    linear_io=REGISTER_ALL,
                ),
                callbacks=[self._capture],
                # Resolved on first use: an updating pass builds its optimizer
                # below, after the hooks are registered.
                optimizer=(lambda: self.optimizer) if precondition else None,
            )
            self._owns_hm = True

        # -- Compute-shaping options, mirroring HF ``Trainer`` so that the same
        # ``AttributionArguments`` yield the same forward/backward and (for the
        # training streamer) the same optimizer trajectory. ------------------
        if args.deepspeed:
            raise NotImplementedError(
                "GradientStreamer does not yet support DeepSpeed. Run "
                "single-process, DDP, or FSDP instead.",
            )
        # Gradient checkpointing must be enabled on the *unwrapped* model, before
        # DDP/FSDP wrapping -- exactly as Trainer does (Trainer._inner_training_loop).
        if args.gradient_checkpointing and hasattr(
            model,
            "gradient_checkpointing_enable",
        ):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=args.gradient_checkpointing_kwargs,
            )
        # Mixed precision: bf16/fp16 autocast around the forward; fp16 also needs a
        # dynamic GradScaler -- but only when we actually step the optimizer (a
        # frozen probe must capture *unscaled* gradients).  bf16 needs no scaler.
        self._amp_dtype: torch.dtype | None = (
            torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else None
        )
        self._scaler = torch.amp.GradScaler(
            "cuda",
            enabled=bool(args.fp16 and enable_update and not args.use_cpu),
        )
        self._max_grad_norm = args.max_grad_norm

        # Place the model on its device before wrapping.
        model = model.to(args.device)

        # ``_model`` is the unwrapped reference (hooks, params, eval/grad state);
        # ``_fwd_model`` is what forward/backward actually run on (DDP/FSDP when
        # distributed, otherwise the same object).  A model the caller (or
        # the streamer whose hooks are shared) already wrapped is not wrapped
        # again: it can only be wrapped once.
        if forward_model is not None:
            self._fwd_model = forward_model
        elif hook_manager is not None and args.world_size > 1:
            raise ValueError(
                "A shared hook_manager under distributed execution needs the "
                "sharing streamer's forward_model= as well (the model is "
                "already wrapped; pass ``other.forward_model``).",
            )
        else:
            self._fwd_model = self._wrap_model(model, args)

        self._loader = self._build_loader()
        # Gradient accumulation (enable_update only): micro-batches per
        # optimizer update.  Set before the optimizer/scheduler build, which
        # sizes the schedule in updates.  Frozen probes never touch it.
        self._accum_steps: int = max(1, int(args.gradient_accumulation_steps))
        self._accum_count: int = 0
        # Trajectory optimizer/scheduler: when stepping but none supplied, build
        # them from ``args`` (mirroring Trainer.create_optimizer_and_scheduler).
        if self.enable_update and self._optimizer is None:
            self._optimizer, self._scheduler = self._create_optimizer_and_scheduler()
        # Iteration state.
        self._batch_iter: Iterator | None = None
        self._batch_index: int = 0
        self._consumed: bool = False
        # Per-step LR actually applied (``enable_update``), keyed by step index --
        # so a trajectory attributor can use/verify the true schedule.
        self._step_lrs: dict[int, float] = {}
        # Context state.
        self._entered: bool = False
        self._collect_ctx = None
        # A frozen probe's per-pass save of the shared model's gradients and
        # the RNG state (restored when the pass ends).
        self._pass_state: _ProbePassState | None = None

    # ------------------------------------------------------------------ #
    # GradientSource contract                                            #
    # ------------------------------------------------------------------ #

    @property
    def args(self) -> AttributionArguments:
        """The :class:`AttributionArguments` this streamer runs under."""
        return self._args

    @property
    def reusable(self) -> bool:
        """A frozen probe re-iterates; an updating trajectory is single-shot."""
        return not self.enable_update

    @property
    def model(self) -> nn.Module:
        """The unwrapped model the hooks are registered on."""
        return self._model

    @property
    def forward_model(self) -> nn.Module:
        """The module forward/backward run on: the DDP/FSDP wrapper under
        distributed execution, else :attr:`model` itself.  Pass it, together
        with :attr:`hook_manager`, to a streamer sharing these hooks.
        """
        return self._fwd_model

    @property
    def hook_manager(self) -> HookManager:
        """The underlying :class:`HookManager`.  Pass it to another streamer's
        ``hook_manager=`` (over the same model) so both share one set of hooks.
        """
        return self._hm

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        """The optimizer an updating pass advances (built at construction when
        none was given), or the one a frozen probe was handed to precondition
        with.  Optimizer-aware capture and callbacks read its state through it.
        """
        if self._optimizer is None:
            raise RuntimeError(
                "No optimizer: this streamer is a frozen probe built without one.",
            )
        return self._optimizer

    @property
    def learning_rates(self) -> dict[int, float]:
        """The LR actually applied at each optimizer step of the last pass
        (``enable_update``), keyed by step index.  Empty for a frozen probe.
        Lets a trajectory attributor (DVEmb) recover the true schedule.
        """
        return dict(self._step_lrs)

    def __len__(self) -> int:
        return len(self._loader)

    # ------------------------------------------------------------------ #
    # Hook lifecycle                                                      #
    # ------------------------------------------------------------------ #

    def __enter__(self) -> Self:
        if self._entered:
            raise RuntimeError("GradientStreamer is already active.")
        self._entered = True
        # Seed at the start of the pass, exactly as Trainer does at the top of
        # ``_inner_training_loop``: enable_full_determinism (also seeds) or set_seed.
        from transformers import enable_full_determinism, set_seed

        if self._args.full_determinism:
            enable_full_determinism(self._args.seed)
        else:
            set_seed(self._args.seed)
        # A frozen probe leaves the model's gradients untouched per pass (see
        # the class doc and __iter__, which also applies the eval() that keeps
        # repeated passes bit-identical -- e.g. K-FAC's fit and score passes).
        # Only the owner registers/activates hooks; a sharer rides the owner's
        # collection context (the owner is entered first under ``with a, b:``).
        if self._owns_hm:
            self._collect_ctx = self._hm.collect()
            self._collect_ctx.__enter__()
        return self

    def __exit__(self, *exc) -> bool:
        try:
            ctx_exc = exc
            try:
                pending, self._update_pending = self._update_pending, False
                if pending and exc[0] is None:
                    # The last update of a pass the consumer stopped early (an
                    # exception drops it instead).
                    self._optimizer_step()
            except BaseException as err:
                ctx_exc = (type(err), err, err.__traceback__)
                raise
            finally:
                if self._owns_hm and self._collect_ctx is not None:
                    self._collect_ctx.__exit__(*ctx_exc)
        finally:
            try:
                self._release()
            except Exception as err:
                if exc[0] is None:
                    raise
                # Never mask the error already propagating.
                warnings.warn(
                    f"While handling {exc[0].__name__}: {err}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            finally:
                self._entered = False
        return False

    def _release(self) -> None:
        """Remove owned hooks and hand back an unfinished probe pass."""
        try:
            if self._owns_hm:
                self._hm.remove()
        finally:
            # A frozen probe's pass the consumer did not finish (an early
            # break, or an exception) hands the model back here.
            self._end_probe_pass()

    # ------------------------------------------------------------------ #
    # Iteration                                                           #
    # ------------------------------------------------------------------ #

    def __iter__(self) -> Iterator[StreamBatch]:
        if not self._entered:
            raise RuntimeError(
                "Use the streamer as a context manager before iterating: "
                "``with streamer as s: for ... in s: ...``.",
            )
        if self._consumed and not self.reusable:
            raise RuntimeError(
                "This streamer is single-shot (enable_update=True) and was "
                "already consumed; the training trajectory cannot be replayed.",
            )
        self._update_pending = False
        if not self.enable_update:
            # Before the mode switch and iter(loader), which draws the loader's
            # base seed from the RNG.
            self._end_probe_pass()
            self._pass_state = _ProbePassState(self._model, self._fwd_model)
        # Set the train/eval mode for THIS pass on the (possibly shared) model: a
        # training trajectory runs in train() to match real training (dropout/BN
        # active); a frozen probe runs in eval() for deterministic, repeatable
        # scoring.  Per-pass -- not per-context -- so a frozen test probe and an
        # updating train pass over the same model each get the correct mode.
        self._fwd_model.train(self.enable_update)
        self._batch_iter = iter(self._loader)
        self._batch_index = 0
        self._accum_count = 0
        self._step_lrs = {}
        # Zero baseline for the HookManager's capture counter; __next__ then
        # re-aligns it to this streamer's own batch index before every step,
        # so ``record.step`` validates one-capture-per-batch even when another
        # streamer sharing the hooks ran in between (loop_over_test).
        self._hm.reset_steps()
        self._consumed = True
        return self

    def __next__(self) -> StreamBatch:
        if self._batch_iter is None:
            raise RuntimeError("Call iter(streamer) before next(streamer).")
        if self._update_pending:
            self._apply_pending_update()
        try:
            batch = next(self._batch_iter)  # raises StopIteration at the end
        except StopIteration:
            self._end_probe_pass()
            raise
        batch = self._to_device(batch)
        if self._snapshots is not None:
            # The parameters this micro-batch's gradient is taken at: those of
            # the window start under accumulation (no update in between).
            if self._accum_count == 0:
                self._window_start = self._batch_index
                self._snapshots.save_parameters(self._batch_index, self._model)
            else:
                self._snapshots.save_parameters(
                    self._batch_index, self._model, same_as=self._window_start
                )
            self._snapshots.save_batch(self._batch_index, batch)

        # Re-align the (possibly shared) capture counter to THIS streamer's
        # next index: another streamer riding the same hooks may have advanced
        # it since our last batch (e.g. the test source re-streamed between
        # train blocks under loop_over_test).  Records stay stamped with the
        # owning streamer's pass-local step, and the desync check below keeps
        # catching extra or missing captures within the batch.
        self._hm.reset_steps(self._batch_index)
        # A shared manager serves passes of both kinds (a preconditioned train
        # pass and a raw test pass), so each pass sets the mode per batch.
        if self._hm.supports_preconditioning:
            self._hm.precondition = self._precondition
        self._forward_backward(batch)
        if self.enable_update:
            # LR that the update consuming this micro-batch will apply (the
            # scheduler only advances at window boundaries, so every
            # micro-batch of a window records the same value).
            self._step_lrs[self._batch_index] = float(
                self._optimizer.param_groups[0]["lr"],  # type: ignore[union-attr]
            )
            self._accum_count += 1
            # Update at the accumulation boundary -- and unconditionally on
            # the final batch, as Trainer does for a ragged trailing window
            # at the end of an epoch.
            if self._accum_count >= self._accum_steps or self._batch_index + 1 >= len(
                self._loader
            ):
                if self.defer_update:
                    self._update_pending = True
                else:
                    self._optimizer_step()
                self._accum_count = 0

        record = self._capture.record
        if record is None:
            # The manager reports the *reason* a step does not complete (a
            # backward that reached no hooked layer raises at its end); this
            # is left for a loss_fn that never ran the hooked model at all.
            raise RuntimeError(
                "loss_fn produced no capture step: it must run the streamer's "
                "model on the batch and its backward must reach the hooked layers.",
            )
        # Consistency check: with both counters zeroed at __iter__, the manager's
        # capture index must advance exactly once per batch.  A mismatch means a
        # step was captured that the streamer did not account for (e.g. an extra
        # backward, or a missed/duplicated capture).
        if record.step != self._batch_index:
            raise RuntimeError(
                f"Step desync: HookManager captured step {record.step} but the "
                f"streamer is on batch {self._batch_index}. Exactly one capture "
                f"step is expected per streamed batch.",
            )

        step = self._step_label()
        grad = record.gradient
        hashes = (
            list(record.input_hash)
            if isinstance(record.input_hash, list)
            else [record.input_hash]
        )
        if self._pass_state is not None and not self._pass_state.holds_grads:
            # A frozen pass that found no gradients hands none back, so its
            # own serve nobody once captured: freeing them spares a probe
            # nested in it copying them.  (A pass that will hand gradients
            # back keeps their storage, so they are restored in place.)
            self._fwd_model.zero_grad(set_to_none=True)
        self._batch_index += 1
        return step, grad, hashes

    # ------------------------------------------------------------------ #
    # Forward / backward / optimizer step (mirrors HF Trainer)            #
    # ------------------------------------------------------------------ #

    def _autocast(self) -> AbstractContextManager:
        """Mixed-precision context for the forward pass (``Trainer``'s
        ``autocast_smart_context_manager`` / accelerate autocast).  No-op in
        full precision.
        """
        return autocast_for(self._args)

    def _forward_backward(self, batch: object) -> torch.Tensor:
        """One forward + backward, mirroring ``Trainer.training_step``.

        Runs on the wrapped model so DDP/FSDP gradient sync engages; the hooks
        still fire on the unwrapped submodules they were registered on.  fp16
        scales the loss before backward (``accelerator.backward``); bf16/fp32 do
        not.  Leaves the per-sample gradient in ``self._capture.record``.
        """
        if self.enable_update:
            self._fwd_model.train()  # Trainer calls model.train() each step
        if self._accum_count == 0:
            # Start of an accumulation window (every batch when N == 1):
            # under accumulation, Trainer zero-grads only after an optimizer
            # update, letting the window's micro-batch gradients sum.  A
            # frozen pass that hands gradients back zeroes them in place
            # instead, keeping their storage for the restore.
            hands_back = self._pass_state is not None and self._pass_state.holds_grads
            self._fwd_model.zero_grad(set_to_none=not hands_back)
        self._capture.record = None
        with self._autocast():
            loss = self._loss_fn(self._fwd_model, batch)
        if self.enable_update and self._accum_steps > 1:
            # Trainer.training_step scales each micro-batch loss so the
            # accumulated gradient equals one large mean-reduced batch.
            loss /= self._accum_steps
        if self._scaler.is_enabled():
            self._scaler.scale(loss).backward()
        else:
            loss.backward()
        return loss

    def _optimizer_step(self) -> None:
        """Clip -> step -> schedule, mirroring ``Trainer``'s inner loop.

        Order matches ``Trainer._inner_training_loop``: unscale (fp16) ->
        ``clip_grad_norm_(max_grad_norm)`` -> ``optimizer.step`` -> ``scheduler.step``.
        Runs once per accumulation window (every batch when
        ``gradient_accumulation_steps == 1``); ``zero_grad`` happens at the
        start of the next window's ``_forward_backward``.
        """
        if self._scaler.is_enabled():
            self._scaler.unscale_(self._optimizer)
        if self._max_grad_norm is not None and self._max_grad_norm > 0:
            self._clip_gradients()
        if self._scaler.is_enabled():
            self._scaler.step(self._optimizer)
            self._scaler.update()
        else:
            self._optimizer.step()  # type: ignore[union-attr]
        if self._scheduler is not None:
            self._scheduler.step()

    def _apply_pending_update(self) -> None:
        """Apply the update ``defer_update`` held back (see the class doc)."""
        self._update_pending = False
        self._optimizer_step()

    def _end_probe_pass(self) -> None:
        """Restore what a frozen probe's pass saved, if a pass is open."""
        state, self._pass_state = self._pass_state, None
        if state is not None:
            state.restore()  # closes the pass even if a gradient fails

    def _clip_gradients(self) -> None:
        """Clip gradients to ``max_grad_norm``, dispatching on the wrapping.

        Mirrors ``accelerate.Accelerator.clip_grad_norm_`` (what HF ``Trainer``
        delegates to):

        * **FSDP** -- ``param.grad`` is a rank-local *shard*, so a vanilla
          ``nn.utils`` clip would compute a per-rank norm and scale each rank
          differently.  The FSDP module's own ``clip_grad_norm_`` all-reduces
          the shard norms into the global gradient norm and scales every shard
          by the same factor (a collective; ``_optimizer_step`` runs on every
          rank each step, so it is naturally lock-step).
        * **DDP / single device** -- gradients are full replicas after the
          allreduce, so the vanilla clip on the (unwrapped) parameters is
          exact, and identical on every rank.
        """
        fsdp_cls = None
        if torch.distributed.is_available():
            from torch.distributed.fsdp import FullyShardedDataParallel

            fsdp_cls = FullyShardedDataParallel
        if fsdp_cls is not None and isinstance(self._fwd_model, fsdp_cls):
            self._fwd_model.clip_grad_norm_(self._max_grad_norm)
        else:
            nn.utils.clip_grad_norm_(self._model.parameters(), self._max_grad_norm)

    def _create_optimizer_and_scheduler(self) -> tuple[torch.optim.Optimizer, object]:
        """Build the trajectory optimizer + LR scheduler from ``args`` -- the
        streamer analogue of ``Trainer.create_optimizer_and_scheduler``.

        Weight decay excludes biases and 1-D (norm) parameters, as in HF; the
        scheduler is sized to one pass over the loader.
        """
        a = self._args
        decay, no_decay = [], []
        for name, p in self._model.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if (p.ndim < 2 or name.endswith(".bias")) else decay).append(p)
        groups = [
            {"params": decay, "weight_decay": a.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        if a.optim == "sgd":
            optimizer: torch.optim.Optimizer = torch.optim.SGD(
                groups,
                lr=a.learning_rate,
            )
        elif a.optim in ("adamw_torch", "adamw"):
            optimizer = torch.optim.AdamW(
                groups,
                lr=a.learning_rate,
                betas=(a.adam_beta1, a.adam_beta2),
                eps=a.adam_epsilon,
            )
        else:
            raise ValueError(
                f"Unsupported args.optim={a.optim!r}; use 'adamw_torch' or 'sgd'.",
            )
        from transformers import get_scheduler

        # One scheduler step per optimizer update: under gradient
        # accumulation that is ceil(batches / N), exactly HF Trainer's
        # ``num_update_steps_per_epoch``.
        num_updates = -(-len(self._loader) // self._accum_steps)
        scheduler = get_scheduler(
            a.lr_scheduler_type,
            optimizer,
            num_warmup_steps=a.warmup_steps,
            num_training_steps=num_updates,
        )
        return optimizer, scheduler

    # ------------------------------------------------------------------ #
    # Internals                                                           #
    # ------------------------------------------------------------------ #

    def _step_label(self) -> int:
        """Semantic step stamp for the current block (the attribution index).

        Frozen: a constant checkpoint index (all batches share one checkpoint).
        Updating: the optimizer-step index (each batch is its own checkpoint) --
        which equals the manager's per-pass ``record.step`` (cross-checked in
        :meth:`__next__`).  ``_batch_index`` always tracks capture order; only the
        *label* differs between the two modes.
        """
        return self._batch_index if self.enable_update else self._checkpoint_step

    def _build_loader(self) -> DataLoader:
        kwargs: dict = {
            "dataset": self._dataset,
            "batch_size": self._batch_size,
            "num_workers": self._args.dataloader_num_workers,
            "pin_memory": self._args.dataloader_pin_memory,
        }
        # A *training* trajectory shuffles each epoch (matching HF Trainer); a
        # *frozen* probe keeps a deterministic order so its row/column hashes are
        # stable and the source re-reads identically (K-FAC's pre-pass).  The
        # shuffle is seeded by ``data_seed`` for reproducibility (per-sample
        # content hashes keep rows hash-keyed regardless of order, so shuffling is
        # safe for correctness).
        shuffle = self.enable_update
        seed = (
            self._args.data_seed
            if self._args.data_seed is not None
            else self._args.seed
        )
        # Distributed: each rank streams a disjoint shard via DistributedSampler
        # (sampler and shuffle are mutually exclusive, so set only one). Content
        # hashes stay globally unique, so per-rank rows concatenate cleanly -- the
        # on-the-fly analogue of GradientStorageManager's per-rank index merge.
        # ``shard=False`` (a test set) streams the whole dataset on every rank.
        if self._args.world_size > 1 and self._shard:
            kwargs["sampler"] = DistributedSampler(
                self._dataset,
                num_replicas=self._args.world_size,
                rank=self._args.process_index,
                shuffle=shuffle,
                seed=seed,
            )
        else:
            kwargs["shuffle"] = shuffle
            if shuffle:
                kwargs["generator"] = torch.Generator().manual_seed(seed)
        if self._collate_fn is not None:
            kwargs["collate_fn"] = self._collate_fn
        if self._args.dataloader_num_workers > 0:
            kwargs["persistent_workers"] = self._args.dataloader_persistent_workers
            if self._args.dataloader_prefetch_factor is not None:
                kwargs["prefetch_factor"] = self._args.dataloader_prefetch_factor
        return DataLoader(**kwargs)

    @staticmethod
    def _wrap_model(model: nn.Module, args: AttributionArguments) -> nn.Module:
        """Wrap the model for distributed execution, mirroring HF ``Trainer``.

        Hooks are already registered on ``model``'s submodules (in ``__init__``),
        so wrapping here preserves them.  Returns the model unchanged when not
        distributed.  The returned module is the forward/backward target; the
        unwrapped ``model`` stays the hook + parameter reference.

        Args:
            model: The unwrapped model.
            args: Supplies ``fsdp``/``fsdp_config`` (FSDP), ``world_size`` +
                ``ddp_find_unused_parameters`` (DDP), and the local rank.

        Returns:
            The (possibly wrapped) module to run forward/backward on.
        """
        fsdp = args.fsdp
        fsdp_tokens = set(fsdp.split() if isinstance(fsdp, str) else (fsdp or []))

        if args.world_size > 1:
            if args.device.type == "cuda":
                torch.cuda.set_device(args.local_process_index)

            if fsdp_tokens:
                from torch.distributed.fsdp import CPUOffload, ShardingStrategy
                from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

                strategy = (
                    ShardingStrategy.SHARD_GRAD_OP
                    if "shard_grad_op" in fsdp_tokens
                    else ShardingStrategy.FULL_SHARD
                )
                fsdp_kwargs = dict(args.fsdp_config or {})
                # HF-style policy keys (transformer_layer_cls_to_wrap /
                # min_num_params) become an auto_wrap_policy; without one the
                # model is a single flat FSDP unit.
                policy = _build_auto_wrap_policy(model, fsdp_kwargs)
                if policy is not None:
                    fsdp_kwargs["auto_wrap_policy"] = policy
                # use_orig_params keeps the original submodule params (what the hooks
                # captured and what per-sample gradient reads need).
                fsdp_kwargs.setdefault("use_orig_params", True)
                fsdp_kwargs.setdefault("sharding_strategy", strategy)
                # Pin FSDP's compute device to ours: without it FSDP assumes
                # the current CUDA device even for a CPU (gloo) run.
                fsdp_kwargs.setdefault("device_id", args.device)
                if "offload" in fsdp_tokens:
                    fsdp_kwargs.setdefault(
                        "cpu_offload",
                        CPUOffload(offload_params=True),
                    )
                return FSDP(model, **fsdp_kwargs)

            device_ids = (
                [args.local_process_index] if args.device.type == "cuda" else None
            )
            return nn.parallel.DistributedDataParallel(
                model,
                device_ids=device_ids,
                find_unused_parameters=bool(args.ddp_find_unused_parameters),
            )

        return model

    def _to_device(self, batch: object) -> object:
        return move_batch(batch, self._args.device)


def autocast_for(args: AttributionArguments) -> AbstractContextManager:
    """The mixed-precision context ``args`` asks for (``bf16``/``fp16``), or a
    no-op in full precision.
    """
    dtype = torch.bfloat16 if args.bf16 else torch.float16 if args.fp16 else None
    if dtype is None:
        return contextlib.nullcontext()
    device_type = "cuda" if (torch.cuda.is_available() and not args.use_cpu) else "cpu"
    return torch.autocast(device_type=device_type, dtype=dtype)


def move_batch(batch: object, device: torch.device | str) -> object:
    """*batch* (a tensor, or a dict / list / tuple of them) on *device*."""
    if isinstance(batch, dict):
        return {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
    if isinstance(batch, (list, tuple)):
        return type(batch)(
            v.to(device) if isinstance(v, torch.Tensor) else v for v in batch
        )
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    return batch


class _ReplayState:
    """The hooks and the original parameters shared by every view of a replay."""

    def __init__(
        self,
        model: nn.Module,
        config: HookManagerConfig | None,
        device: torch.device | str,
    ) -> None:
        self.model = model.to(device)
        self.capture = CaptureCallback()
        self.hm = HookManager(
            model,
            config=config
            if config is not None
            else HookManagerConfig(linear_io=REGISTER_ALL),
            callbacks=[self.capture],
        )
        self.original = {
            n: p.detach().to("cpu", copy=True)
            for n, p in model.named_parameters()
            if p.requires_grad
        }
        self.closed = False

    def close(self) -> None:
        if self.closed:
            return
        self.hm.remove()
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if n in self.original:
                    p.copy_(self.original[n].to(p.device, p.dtype))
        self.model.zero_grad(set_to_none=True)
        self.closed = True


class ReplayGradientSource(GradientSource):
    """Per-step blocks recomputed from a trajectory's snapshots.

    For every requested step the stored parameters are loaded into *model*,
    the stored batch is run forward and backward under the capture hooks,
    and the resulting per-sample block is yielded -- the same block the
    trajectory pass would have stored, at the cost of one backward pass per
    step per iteration instead of ``batch x parameters`` values on disk.
    ``reusable=True``: every pass reloads the same snapshots.

    The hooks are registered on first use and stay registered across passes
    (a sweep pulls one step at a time through :meth:`for_steps`); call
    :meth:`close` -- or use the source as a context manager -- to remove
    them and restore the parameters the model had before the first replay.
    The model's ``.grad`` fields are overwritten by every replayed step.

    Args:
        model: The **unwrapped** model the trajectory was trained on, with
            the same trainable parameters.
        args: :class:`AttributionArguments`; supplies the device, the
            mixed-precision setting and the ``gradient_accumulation_steps``
            the trajectory ran under.
        snapshots: The snapshot store (or its directory).
        loss_fn: ``(model, batch) -> scalar``, the training loss the
            trajectory used; defaults to ``model(**batch).loss``.
        config: Capture configuration; use the one the trajectory was
            captured with so the blocks carry the same layers and reduction.
        steps: Restrict to these stored steps (``None`` = all), replayed in
            the order given.
        layer_name: Restrict every block to these layers (``None`` = all).
        train_mode: Run the forward in ``train()`` mode, as the trajectory
            did (``False``: ``eval()``).  Layers that draw randomness
            (dropout) redraw it, so their blocks reproduce the trajectory's
            only in expectation.
        desc: Progress-bar label (shown when *verbose*).
        verbose: Show a per-step progress bar.
    """

    def __init__(
        self,
        model: nn.Module,
        args: AttributionArguments,
        snapshots: TrajectorySnapshots | str,
        *,
        loss_fn: LossFn | None = None,
        config: HookManagerConfig | None = None,
        steps: Iterable[int] | None = None,
        layer_name: str | list[str] | None = None,
        train_mode: bool = True,
        desc: str | None = None,
        verbose: bool = False,
        _state: _ReplayState | None = None,
    ) -> None:
        if args.world_size > 1:
            raise NotImplementedError(
                "ReplayGradientSource runs single-process; the replayed steps "
                "are not sharded across ranks.",
            )
        if not isinstance(snapshots, TrajectorySnapshots):
            snapshots = TrajectorySnapshots(snapshots)
        self._model = model
        self._args = args
        self._snapshots = snapshots
        self._loss_fn = loss_fn if loss_fn is not None else _default_loss_fn
        self._config = config
        available = snapshots.steps()
        if steps is None:
            self._steps = list(available)
        else:
            have = set(available)
            self._steps = [int(t) for t in steps if int(t) in have]
            if not self._steps:
                raise ValueError(
                    f"none of the requested steps {sorted(set(steps))[:10]} has "
                    f"a snapshot; available: {available[:10]}...",
                )
        self._layer_name = (
            [layer_name]
            if isinstance(layer_name, str)
            else (None if layer_name is None else list(layer_name))
        )
        self._train_mode = train_mode
        self._desc = desc
        self._verbose = verbose
        self._state = _state

    @property
    def reusable(self) -> bool:
        """Always ``True``: every pass reloads the same snapshots."""
        return True

    @property
    def args(self) -> AttributionArguments:
        """The :class:`AttributionArguments` the replay runs under."""
        return self._args

    @property
    def snapshots(self) -> TrajectorySnapshots:
        """The snapshot store the steps are replayed from."""
        return self._snapshots

    @property
    def steps(self) -> list[int]:
        """The steps this source replays, in replay order."""
        return list(self._steps)

    @property
    def layer_name(self) -> list[str] | None:
        """The layer restriction applied to every block (``None`` = all)."""
        return None if self._layer_name is None else list(self._layer_name)

    def __len__(self) -> int:
        return len(self._steps)

    def for_steps(self, steps: Iterable[int]) -> ReplayGradientSource:
        """A view replaying only *steps* (in the order given), sharing this
        source's hooks.
        """
        return ReplayGradientSource(
            self._model,
            self._args,
            self._snapshots,
            loss_fn=self._loss_fn,
            config=self._config,
            steps=steps,
            layer_name=self._layer_name,
            train_mode=self._train_mode,
            desc=self._desc,
            verbose=self._verbose,
            _state=self._ensure_state(),
        )

    def _ensure_state(self) -> _ReplayState:
        if self._state is None or self._state.closed:
            self._state = _ReplayState(self._model, self._config, self._args.device)
        return self._state

    def __iter__(self) -> Iterator[StreamBatch]:
        state = self._ensure_state()
        model = state.model
        steps: Iterable[int] = self._steps
        if self._verbose and self._args.should_log:
            from tqdm.auto import tqdm

            steps = tqdm(
                self._steps, desc=self._desc or "replay", unit="step", leave=False
            )
        accum_steps = max(1, int(self._args.gradient_accumulation_steps))
        with state.hm.collect():
            state.hm.reset_steps()
            for step in steps:
                self._snapshots.load_parameters(step, model)
                batch = move_batch(self._snapshots.load_batch(step), self._args.device)
                model.train(self._train_mode)
                model.zero_grad(set_to_none=True)
                state.capture.record = None
                with autocast_for(self._args):
                    loss = self._loss_fn(model, batch)
                if accum_steps > 1:
                    # As the trajectory's GradientStreamer scaled it.
                    loss /= accum_steps
                loss.backward()
                record = state.capture.record
                if record is None:
                    raise RuntimeError(
                        f"loss_fn produced no capture step replaying step {step}: "
                        "it must run the model on the batch and its backward must "
                        "reach the hooked layers.",
                    )
                grad = record.gradient
                if self._layer_name is not None:
                    grad = grad.select_layers(self._layer_name)
                hashes = (
                    list(record.input_hash)
                    if isinstance(record.input_hash, list)
                    else [record.input_hash]
                )
                yield step, grad, hashes

    def close(self) -> None:
        """Remove the hooks and restore the model's original parameters."""
        if self._state is not None:
            self._state.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> bool:
        self.close()
        return False
