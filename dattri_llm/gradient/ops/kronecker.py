"""K-FAC / EK-FAC and empirical-Fisher kernels, plus streaming accumulators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from dattri_llm.gradient.ops import dtypes
from dattri_llm.gradient.ops.dot import cross_gram
from dattri_llm.gradient.ops.materialize import materialize_factors
from dattri_llm.gradient.ops.preprocess import preprocess_factors
from dattri_llm.gradient.ops.types import (
    is_conv,
    is_conv_transpose,
    is_embedding,
    is_norm,
)
from dattri_llm.utils.distributed import all_reduce_sum

if TYPE_CHECKING:
    from collections.abc import Iterable

    from dattri_llm.gradient.gradient import Factorized, Gradient


# ---------------------------------------------------------------------------
# kfac
# ---------------------------------------------------------------------------


def _flatten_for_kfac(
    a: torch.Tensor,
    g: torch.Tensor,
    layer_type: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten spatial/token dims for K-FAC; raise for norm/embedding types."""
    if is_norm(layer_type):
        raise NotImplementedError("K-FAC is not defined for normalization layers")
    if is_embedding(layer_type):
        raise NotImplementedError("K-FAC is not defined for embedding layers")
    # fp32 before the Gram products: a half-precision sum over the fit set
    # overflows (fp16) or drifts (bf16); see the ops.dtypes policy.
    a, g = dtypes.align(a, g, minimum=torch.float32)
    if a.ndim == 4:
        # Grouped convolution (N, L, G, K): one covariance per group, so the
        # flattened rows are (G, N*L, K) and the factors (G, K, K).
        groups = a.shape[2]
        a_f = a.permute(2, 0, 1, 3).reshape(groups, -1, a.shape[-1])
        g_f = g.permute(2, 0, 1, 3).reshape(groups, -1, g.shape[-1])
        return a_f, g_f
    a_f = a.reshape(-1, a.shape[-1])
    g_f = g.reshape(-1, g.shape[-1])
    return a_f, g_f


def _right_multiply(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """``x @ matrix`` on the feature axis; per group when *matrix* is a
    ``(G, K, K)`` stack and *x* a grouped ``(N, L, G, K)`` factor.
    """
    if matrix.ndim == 3:
        return torch.einsum("...gk,gkj->...gj", x, matrix)
    return x @ matrix


def _drop_gradient_free_rows(
    a_f: torch.Tensor,
    g_f: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop flattened token rows whose output-gradient is exactly zero.

    Such rows contribute nothing to the true Fisher: their ``g g^T`` term
    vanishes and their activation carries no learning signal.  Excluding them
    from both factors *and* the row count keeps ``(A, G)`` proper means over
    the gradient-carrying token distribution.  Detection is on the gradient
    side (exact zeros), so no mask metadata is needed.  Whether to drop at all
    is the caller's policy decision.
    """
    keep = ~(g_f == 0).all(dim=1)
    if bool(keep.all()):
        return a_f, g_f
    return a_f[keep], g_f[keep]


def kfac_factors(
    a: torch.Tensor,
    g: torch.Tensor,
    layer_type: str,
    module_kwargs: dict | None = None,
    include_bias: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (A, G) K-FAC covariance factor matrices.

    *module_kwargs* is passed to :func:`preprocess_factors` when provided.
    For sequence (linear) layers, gradient-free (padded / fully masked) token
    rows are excluded from both factors -- see :func:`_drop_gradient_free_rows`.
    """
    a, g = preprocess_factors(a, g, layer_type, module_kwargs, include_bias)
    a_f, g_f = _flatten_for_kfac(a, g, layer_type)
    # Sequence layers only: conv zero-gradient spatial rows are architectural
    # (max-pooling losers, dead ReLU paths), not padding -- the KFC convention
    # estimates A over all spatial positions.
    if not (is_conv(layer_type) or is_conv_transpose(layer_type)):
        a_f, g_f = _drop_gradient_free_rows(a_f, g_f)
    N = a_f.shape[-2]
    if N == 0:
        raise ValueError(
            "K-FAC factors are undefined: every token row carries a zero "
            "gradient (fully padded / masked input).",
        )
    # (K, K) and (D, D); for a grouped convolution (G, K, K) and (G, D, D).
    A = (a_f.transpose(-1, -2) @ a_f).float() / N
    G = (g_f.transpose(-1, -2) @ g_f).float() / N
    return A, G


# ---------------------------------------------------------------------------
# fim
# ---------------------------------------------------------------------------


def fim_factors(
    a: torch.Tensor,
    g: torch.Tensor,
    layer_type: str,
    module_kwargs: dict | None = None,
    include_bias: bool = True,
) -> torch.Tensor:
    """Return (d, d) empirical Fisher information matrix.

    Built from the per-sample :func:`materialize_factors` (token-summed for norm layers,
    so the Fisher is over the layer's actual parameters).  *module_kwargs* is
    passed to :func:`preprocess_factors` when provided.
    """
    # Promote before materialization: its token sum can overflow in fp16.
    a, g = dtypes.align(a, g, minimum=torch.float32)
    grad = materialize_factors(a, g, layer_type, module_kwargs, include_bias)  # (B, d)
    (grad,) = dtypes.align(grad, minimum=torch.float32)  # as for the K-FAC factors
    B = grad.shape[0]
    return (grad.T @ grad) / B


# ---------------------------------------------------------------------------
# K-FAC / EK-FAC attribution kernels
# ---------------------------------------------------------------------------


def sym_inverse(matrix: torch.Tensor, damping: float = 0.0) -> torch.Tensor:
    """Damped symmetric inverse ``(matrix + damping*I)^{-1}``.

    Computed via eigendecomposition so the result stays symmetric and a small
    *damping* keeps a rank-deficient K-FAC covariance factor invertible.
    """
    evals, evecs = torch.linalg.eigh(matrix.float())
    # Batched over a leading group axis when *matrix* is a (G, K, K) stack.
    return (evecs / (evals + damping).unsqueeze(-2)) @ evecs.transpose(-1, -2)


def dense_inverse(matrix: torch.Tensor, damping: float = 0.0) -> torch.Tensor:
    """Damped symmetric inverse ``(matrix + damping*I)^{-1}`` via Cholesky.

    Mathematically identical to :func:`sym_inverse` (both return the damped
    inverse ``(M + damping*I)^{-1}``) but cheaper on the **large dense
    empirical-Fisher** blocks: a Cholesky factorization + triangular solve
    instead of a full eigendecomposition.  ``M`` is PSD and ``M + damping*I``
    is therefore positive-definite for any ``damping > 0``; should Cholesky
    still fail numerically (too small a damping on a near-singular block) it
    falls back to :func:`sym_inverse`.

    Used for the dense Fisher; :func:`sym_inverse` serves the small, possibly
    rank-deficient K-FAC covariance factors, whose eigenbasis is reused.
    """
    m = matrix.float()
    damped = m + damping * torch.eye(m.shape[-1], device=m.device, dtype=m.dtype)
    try:
        chol = torch.linalg.cholesky(damped)
        return torch.cholesky_inverse(chol)
    except RuntimeError:
        return sym_inverse(matrix, damping)


def kfac_cross_factors(
    a1: torch.Tensor,
    g1: torch.Tensor,
    a2: torch.Tensor,
    g2: torch.Tensor,
    layer_type: str,
    A_inv: torch.Tensor,
    G_inv: torch.Tensor,
    module_kwargs1: dict | None = None,
    module_kwargs2: dict | None = None,
    include_bias: bool = True,
) -> torch.Tensor:
    """K-FAC preconditioned cross-gram between two factorized gradient sets.

    Returns ``K[i, j] = vec(dW1_i)^T (A^-1 x G^-1) vec(dW2_j)`` -- i.e.
    :func:`cross_dot_factors` with the side-1 factors whitened by the inverse K-FAC
    covariances (``A_inv`` over the input dim, ``G_inv`` over the output dim).
    Both inverses are symmetric, so whitening either side gives the same value.
    Defined for linear and convolution layers.
    """
    a1, g1 = preprocess_factors(a1, g1, layer_type, module_kwargs1, include_bias)
    a2, g2 = preprocess_factors(a2, g2, layer_type, module_kwargs2, include_bias)
    a1 = _right_multiply(a1.float(), A_inv.float())
    g1 = _right_multiply(g1.float(), G_inv.float())
    return cross_gram(a1, g1, a2, g2, layer_type)


def kfac_eigh(
    A: torch.Tensor,
    G: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eigendecompose both K-FAC factors: returns ``(s_A, U_A, s_G, U_G)``."""
    s_A, U_A = torch.linalg.eigh(A.float())
    s_G, U_G = torch.linalg.eigh(G.float())
    return s_A, U_A, s_G, U_G


def ekfac_materialize_factors(
    a: torch.Tensor,
    g: torch.Tensor,
    layer_type: str,
    U_A: torch.Tensor,
    U_G: torch.Tensor,
    module_kwargs: dict | None = None,
    include_bias: bool = True,
) -> torch.Tensor:
    """Per-sample weight gradient rotated into the K-FAC eigenbasis.

    Returns ``(B, d_out*d_in)`` flattened ``U_G^T dW U_A`` -- the eigenbasis
    coordinates whose empirical second moments are the EK-FAC corrected
    eigenvalues, and against which test/train gradients are scored.
    """
    a, g = preprocess_factors(a, g, layer_type, module_kwargs, include_bias)
    a = _right_multiply(a.float(), U_A.float())
    g = _right_multiply(g.float(), U_G.float())
    return materialize_factors(a, g, layer_type)


def kfac(
    f: Factorized,
    layer_type: str,
    include_bias: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`kfac_factors` on a :class:`Factorized` (batch-first-safe)."""
    bf = f.as_batch_first()
    return kfac_factors(
        bf.activation,
        bf.pre_activation_grad,
        layer_type,
        bf.module_kwargs,
        include_bias,
    )


def fim(
    f: Factorized,
    layer_type: str,
    include_bias: bool = True,
) -> torch.Tensor:
    """:func:`fim_factors` on a :class:`Factorized` (batch-first-safe)."""
    bf = f.as_batch_first()
    return fim_factors(
        bf.activation,
        bf.pre_activation_grad,
        layer_type,
        bf.module_kwargs,
        include_bias,
    )


def kfac_cross(
    f1: Factorized,
    f2: Factorized,
    layer_type: str,
    A_inv: torch.Tensor,
    G_inv: torch.Tensor,
    include_bias: bool = True,
) -> torch.Tensor:
    """:func:`kfac_cross_factors` on two :class:`Factorized` (batch-first-safe)."""
    b1, b2 = f1.as_batch_first(), f2.as_batch_first()
    return kfac_cross_factors(
        b1.activation,
        b1.pre_activation_grad,
        b2.activation,
        b2.pre_activation_grad,
        layer_type,
        A_inv,
        G_inv,
        b1.module_kwargs,
        b2.module_kwargs,
        include_bias,
    )


def ekfac_materialize(
    f: Factorized | torch.Tensor,
    layer_type: str,
    U_A: torch.Tensor,
    U_G: torch.Tensor,
    include_bias: bool = True,
) -> torch.Tensor:
    """:func:`ekfac_materialize_factors` on a :class:`Factorized` (batch-first-safe),
    or the same rotation applied to an already **materialized** block.

    A dense *f* is one per-sample gradient matrix per row, flattened in the
    layout :func:`materialize_factors` uses for *layer_type* -- e.g. a
    materialized ``"logra"`` capture, ``(B, k_g * k_a)`` laid out ``(k_g, k_a)``
    row-major.  Rotating the token-summed matrix, ``U_G^T dW U_A``, equals
    rotating each token's factors and summing, so the result is the same
    ``(B, D)`` eigenbasis coordinates either way.
    """
    if isinstance(f, torch.Tensor):
        return _ekfac_rotate_materialized(f, layer_type, U_A, U_G)
    bf = f.as_batch_first()
    return ekfac_materialize_factors(
        bf.activation,
        bf.pre_activation_grad,
        layer_type,
        U_A,
        U_G,
        bf.module_kwargs,
        include_bias,
    )


def _ekfac_rotate_materialized(
    block: torch.Tensor,
    layer_type: str,
    U_A: torch.Tensor,
    U_G: torch.Tensor,
) -> torch.Tensor:
    """``vec(U_G^T dW U_A)`` per row of a materialized ``(B, D)`` block.

    The inverse of the rotation :func:`ekfac_precondition` undoes, in the
    same per-family layout: linear/conv blocks are ``(d_out, d_in)``-major
    (``U_G`` on the left), conv-transpose blocks ``(C_in, P)``-major (``U_A``
    on the left).
    """
    batch = block.shape[0]
    if U_A.ndim == 3:  # grouped: (G, ., .) bases, block laid out per group
        groups, k_a, k_g = U_A.shape[0], U_A.shape[-1], U_G.shape[-1]
        if is_conv_transpose(layer_type):
            d_w = block.reshape(batch, groups, k_a, k_g).float()
            M = torch.einsum("gce,bgcp,gpf->bgef", U_A.float(), d_w, U_G.float())
        else:
            d_w = block.reshape(batch, groups, k_g, k_a).float()
            M = torch.einsum("goe,bgoi,gif->bgef", U_G.float(), d_w, U_A.float())
        return M.reshape(batch, -1)
    if is_conv_transpose(layer_type):
        c_in, p = U_A.shape[0], U_G.shape[0]
        d_w = block.reshape(batch, c_in, p).float()
        M = torch.einsum("ce,bcp,pf->bef", U_A.float(), d_w, U_G.float())
        return M.reshape(batch, c_in * p)
    d_out, d_in = U_G.shape[0], U_A.shape[0]
    d_w = block.reshape(batch, d_out, d_in).float()
    M = torch.einsum("oe,boi,if->bef", U_G.float(), d_w, U_A.float())
    return M.reshape(batch, d_out * d_in)


def kfac_precondition(
    f: Factorized,
    layer_type: str,
    A_inv: torch.Tensor,
    G_inv: torch.Tensor,
    include_bias: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preprocess and whiten one side's factors by the inverse K-FAC covariances.

    Returns the *preprocessed* ``(a @ A_inv, g @ G_inv)`` factor pair.  Because
    both inverses are symmetric, a cross-gram of these whitened factors against
    a raw (preprocessed) side equals :func:`kfac_cross` -- so the whitening can
    be paid **once on the small side** (typically the test/query gradients)
    instead of once per train block.
    """
    bf = f.as_batch_first()
    a, g = preprocess_factors(
        bf.activation,
        bf.pre_activation_grad,
        layer_type,
        bf.module_kwargs,
        include_bias,
    )
    return (
        _right_multiply(a.float(), A_inv.float()),
        _right_multiply(g.float(), G_inv.float()),
    )


def kfac_precondition_materialized(
    block: torch.Tensor,
    A_inv: torch.Tensor,
    G_inv: torch.Tensor,
) -> torch.Tensor:
    """Two-sided K-FAC preconditioning of a **compact materialized** block.

    *block* is one per-sample gradient matrix flattened to ``(B, k_g * k_a)`` --
    e.g. a materialized ``"logra"`` capture, ``dW = sum_t (P_g g_t)(P_a a_t)^T`` in
    the projected space, laid out ``(k_g, k_a)`` row-major (see
    :func:`materialize_factors`).  With the projected inverse covariances ``A_inv``
    (``k_a x k_a``) and ``G_inv`` (``k_g x k_g``) this applies
    ``(A_inv (x) G_inv) vec(dW) = vec(G_inv dW A_inv)`` as two small matmuls,
    returning the preconditioned block flattened back to ``(B, k_g * k_a)``,
    ready to dot against a raw materialized train block.
    """
    batch = block.shape[0]
    k_g, k_a = G_inv.shape[-1], A_inv.shape[-1]
    if A_inv.ndim == 3:  # grouped: per-group inverses on per-group blocks
        d_w = block.reshape(batch, A_inv.shape[0], k_g, k_a).float()
        pre = torch.einsum("gde,bgek,gkj->bgdj", G_inv.float(), d_w, A_inv.float())
        return pre.reshape(batch, -1)
    d_w = block.reshape(batch, k_g, k_a).float()
    preconditioned = G_inv.float() @ d_w @ A_inv.float()  # (B, k_g, k_a)
    return preconditioned.reshape(batch, k_g * k_a)


def ekfac_precondition(
    M: torch.Tensor,
    U_A: torch.Tensor,
    U_G: torch.Tensor,
    lam: torch.Tensor,
    layer_type: str,
) -> torch.Tensor:
    """Apply the full damped EK-FAC inverse to eigenbasis coordinates.

    *M* is a ``(B, D)`` block of :func:`ekfac_materialize` outputs and *lam*
    the damped corrected eigenvalues ``(D,)``.  Returns the **original-basis**
    representation flattened back to ``(B, D)`` in the same layout
    :func:`materialize_factors` uses for *layer_type*, so that ``<dW_raw, R>`` equals
    the EK-FAC score -- gradients on the other side then need *no* rotation.

    The materialize layout differs by layer family: linear/conv flatten the
    weight gradient ``(d_out, d_in)``-major (``U_G`` on the output/left side),
    while conv-transpose flattens ``(C_in, P)``-major (``U_A`` on the left).
    """
    Md = M / lam
    if U_A.ndim == 3:  # grouped: per-group bases on per-group blocks
        groups, k_a, k_g = U_A.shape[0], U_A.shape[-1], U_G.shape[-1]
        if is_conv_transpose(layer_type):
            M3 = Md.reshape(M.shape[0], groups, k_a, k_g)
            R = torch.einsum("gce,bgef,gpf->bgcp", U_A.float(), M3, U_G.float())
        else:
            M3 = Md.reshape(M.shape[0], groups, k_g, k_a)
            R = torch.einsum("goe,bgef,gif->bgoi", U_G.float(), M3, U_A.float())
        return R.reshape(M.shape[0], -1)
    if is_conv_transpose(layer_type):
        # dW' = U_A^T dW U_G, flattened (C_in, P) = (U_A rows, U_G rows).
        c_in, p = U_A.shape[0], U_G.shape[0]
        M3 = Md.reshape(M.shape[0], c_in, p)
        R = torch.einsum("ce,bef,pf->bcp", U_A.float(), M3, U_G.float())
        return R.reshape(M.shape[0], c_in * p)
    # Linear / conv: dW' = U_G^T dW U_A, flattened (d_out, d_in).
    d_out, d_in = U_G.shape[0], U_A.shape[0]
    M3 = Md.reshape(M.shape[0], d_out, d_in)
    R = torch.einsum("oe,bef,if->boi", U_G.float(), M3, U_A.float())
    return R.reshape(M.shape[0], d_out * d_in)


# ---------------------------------------------------------------------------
# Per-layer streaming accumulators
# ---------------------------------------------------------------------------


@dataclass
class LayerKroneckerAccumulator:
    """Streaming K-FAC covariance accumulator for a *single* layer.

    Accumulates the Kronecker factors ``(A, G)`` (input-activation and
    output-gradient covariances).  For the across-layers version see
    :class:`KroneckerAccumulator`.
    """

    _A: torch.Tensor | None = field(default=None, init=False, repr=False)
    _G: torch.Tensor | None = field(default=None, init=False, repr=False)
    _n: int = field(default=0, init=False, repr=False)

    def update(
        self,
        a: torch.Tensor,
        g: torch.Tensor,
        layer_type: str,
        module_kwargs: dict | None = None,
        include_bias: bool = True,
    ) -> None:
        """Accumulate one batch of factorized gradient data.

        *module_kwargs* is passed to :func:`preprocess_factors` when provided.
        """
        a, g = preprocess_factors(a, g, layer_type, module_kwargs, include_bias)
        a_f, g_f = _flatten_for_kfac(a, g, layer_type)
        # Sequence layers only: padded / fully masked positions carry
        # exactly-zero gradients and no learning signal; keep (A, G) means over
        # gradient-carrying rows.  Conv spatial zeros are architectural -- kept.
        if not (is_conv(layer_type) or is_conv_transpose(layer_type)):
            a_f, g_f = _drop_gradient_free_rows(a_f, g_f)
        N = a_f.shape[-2]
        if self._A is None:
            # fp32 buffers regardless of the operands' dtype: these are summed
            # over the whole fit set, where bf16 accumulation drifts.  A
            # grouped convolution's rows are (G, N, K): one factor per group.
            lead = a_f.shape[:-2]
            self._A = torch.zeros(
                *lead,
                a_f.shape[-1],
                a_f.shape[-1],
                dtype=torch.float32,
                device=a_f.device,
            )
            self._G = torch.zeros(
                *lead,
                g_f.shape[-1],
                g_f.shape[-1],
                dtype=torch.float32,
                device=g_f.device,
            )
        self._A += (a_f.transpose(-1, -2) @ a_f).float()
        self._G += (g_f.transpose(-1, -2) @ g_f).float()
        self._n += N

    def all_reduce(self) -> None:
        """Sum the accumulated sums and counts over every rank in place, so
        :meth:`result` is the covariance of the whole (sharded) fit set.
        A no-op outside a distributed context.  Every rank must call it,
        and each must have accumulated at least one batch for this layer.
        """
        if self._A is None:
            raise RuntimeError("No gradient-carrying data has been accumulated")
        all_reduce_sum(self._A)
        all_reduce_sum(self._G)
        n = torch.tensor([self._n], dtype=torch.int64)
        self._n = int(all_reduce_sum(n).item())

    def result(self, *, consume: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (A, G) normalized covariance matrices.

        With ``consume=True`` the running sums are normalized in place and
        handed over, and the accumulator is reset: no second copy of the
        covariances is made, which for a large model is as big as the
        factors themselves.
        """
        if self._A is None or self._n == 0:
            raise RuntimeError("No gradient-carrying data has been accumulated")
        if not consume:
            return self._A / self._n, self._G / self._n
        A, G = self._A.div_(self._n), self._G.div_(self._n)
        self.reset()
        return A, G

    def reset(self) -> None:
        """Reset accumulator state."""
        self._A = None
        self._G = None
        self._n = 0


@dataclass
class LayerFisherAccumulator:
    """Streaming empirical Fisher accumulator for a *single* layer.

    Accumulates ``sum_i g_i g_i^T`` over the per-sample
    :func:`materialize_factors` ``g_i``.  For the across-layers version see
    :class:`FisherAccumulator`.
    """

    _F: torch.Tensor | None = field(default=None, init=False, repr=False)
    _n: int = field(default=0, init=False, repr=False)

    def update(
        self,
        a: torch.Tensor,
        g: torch.Tensor,
        layer_type: str,
        module_kwargs: dict | None = None,
        include_bias: bool = True,
    ) -> None:
        """Accumulate one batch from its factorized factors.

        *module_kwargs* is passed to :func:`preprocess_factors` when provided.
        """
        # Promote before materialization: its token sum can overflow in fp16.
        a, g = dtypes.align(a, g, minimum=torch.float32)
        self.update_from_grad(
            materialize_factors(a, g, layer_type, module_kwargs, include_bias),
        )

    def update_from_grad(self, grad: torch.Tensor) -> None:
        """Accumulate one batch from already-materialized per-sample gradients.

        *grad* is ``(B, d)``.  Use this when the caller has materialized the
        per-sample weight gradient itself (e.g. with a non-default token
        reduction) and only needs the streaming outer-product accumulation.
        """
        # fp32 whatever the operands' dtype: the sum runs over the whole fit
        # set (see the ops.dtypes policy).
        (grad,) = dtypes.align(grad, minimum=torch.float32)
        B = grad.shape[0]
        if self._F is None:
            self._F = torch.zeros(
                grad.shape[-1],
                grad.shape[-1],
                dtype=grad.dtype,
                device=grad.device,
            )
        self._F += grad.T @ grad
        self._n += B

    def all_reduce(self) -> None:
        """Sum the accumulated Fisher and count over every rank in place (a
        no-op outside a distributed context; every rank must call it).
        """
        if self._F is None:
            raise RuntimeError("No data has been accumulated")
        all_reduce_sum(self._F)
        n = torch.tensor([self._n], dtype=torch.int64)
        self._n = int(all_reduce_sum(n).item())

    def result(self) -> torch.Tensor:
        """Return normalized empirical Fisher matrix."""
        if self._F is None:
            raise RuntimeError("No data has been accumulated")
        return self._F / self._n

    def reset(self) -> None:
        """Reset accumulator state."""
        self._F = None
        self._n = 0


# ---------------------------------------------------------------------------
# Multi-layer streaming accumulators
# ---------------------------------------------------------------------------


class KroneckerAccumulator:
    """Streaming K-FAC covariance accumulator across a model's layers.

    Holds one :class:`LayerKroneckerAccumulator` per layer and fans each streamed
    :class:`~dattri_llm.gradient.gradient.Gradient` block out to the requested
    layers, so a fit loop is a single ``update`` call per block::

        acc = KroneckerAccumulator()
        for block in blocks:
            acc.update(block, kfac_eligible_layers)
        factors = acc.result()          # {layer: (A, G)}
    """

    def __init__(self) -> None:
        self._layers: dict[str, LayerKroneckerAccumulator] = {}

    def update(self, gradient: Gradient, layers: Iterable[str]) -> None:
        """Accumulate the factors for *layers* from one gradient block.

        Every named layer must hold **factorized** data -- the Kronecker
        covariances are built from the ``(a, g)`` factors, which a
        materialized capture (e.g. TRAK-projected, or ``param_grad``) does
        not carry.
        """
        for name in layers:
            value = gradient.data[name]
            if isinstance(value, torch.Tensor):
                raise TypeError(
                    f"K-FAC covariances need factorized (activation, "
                    f"output-gradient) factors, but layer {name!r} holds a "
                    "materialized tensor (e.g. a TRAK-projected or "
                    "param_grad capture). Exclude it from the K-FAC layer "
                    "set.",
                )
            bf = value.as_batch_first()
            self._layers.setdefault(name, LayerKroneckerAccumulator()).update(
                bf.activation,
                bf.pre_activation_grad,
                gradient.layer_types[name],
                bf.module_kwargs,
            )

    def all_reduce(self) -> None:
        """Sum every layer's accumulator over the ranks (see
        :meth:`LayerKroneckerAccumulator.all_reduce`).  The layer set must
        agree across ranks, which it does when every rank streams blocks of
        the same capture.
        """
        for name in sorted(self._layers):
            self._layers[name].all_reduce()

    def result(
        self, *, consume: bool = False
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Return ``{layer: (A, G)}`` for every accumulated layer.

        ``consume=True`` hands the accumulated buffers over instead of copying
        them (see :meth:`LayerKroneckerAccumulator.result`) and leaves this
        accumulator empty.
        """
        out = {name: acc.result(consume=consume) for name, acc in self._layers.items()}
        if consume:
            self._layers = {}
        return out


class FisherAccumulator:
    """Streaming empirical-Fisher accumulator across a model's layers.

    Holds one :class:`LayerFisherAccumulator` per layer, accumulating the dense
    Fisher from each layer's per-sample :func:`materialize_factors`.  When *max_params*
    is given, layers whose parameter count exceeds it are skipped (and recorded
    in :attr:`skipped`) to bound the dense ``O(d^2)`` Fisher::

        acc = FisherAccumulator(max_params=4096)
        for block in blocks:
            acc.update(block, fisher_eligible_layers)
        fishers = acc.result()          # {layer: F}
        dropped = acc.skipped           # {layer: param_count}
    """

    def __init__(self, max_params: int | None = None) -> None:
        self._max_params = max_params
        self._layers: dict[str, LayerFisherAccumulator] = {}
        self._skipped: dict[str, int] = {}

    def update(self, gradient: Gradient, layers: Iterable[str]) -> None:
        """Accumulate the Fisher for *layers* from one gradient block.

        A layer stored **materialized** (a plain ``(B, P)`` tensor, e.g. a
        TRAK-projected capture) already is the dense per-sample
        representation and is accumulated as-is; factorized layers are
        materialized first.
        """
        for name in layers:
            if name in self._skipped:
                continue
            value = gradient.data[name]
            if isinstance(value, torch.Tensor):
                g = value.reshape(value.shape[0], -1).float()  # (B, P)
            else:
                bf = value.as_batch_first()
                # Keep embedding token ids integer while promoting float factors.
                a, g = dtypes.align(
                    bf.activation, bf.pre_activation_grad, minimum=torch.float32
                )
                g = materialize_factors(
                    a, g, gradient.layer_types[name], bf.module_kwargs
                )  # (B, P)
            if self._max_params is not None and g.shape[-1] > self._max_params:
                self._skipped[name] = g.shape[-1]
                self._layers.pop(name, None)
                continue
            self._layers.setdefault(name, LayerFisherAccumulator()).update_from_grad(g)

    def all_reduce(self) -> None:
        """Sum every layer's accumulator over the ranks (see
        :meth:`LayerFisherAccumulator.all_reduce`); the layer set must agree
        across ranks.
        """
        for name in sorted(self._layers):
            self._layers[name].all_reduce()

    def result(self) -> dict[str, torch.Tensor]:
        """Return ``{layer: F}`` for every accumulated (non-skipped) layer."""
        return {name: acc.result() for name, acc in self._layers.items()}

    @property
    def skipped(self) -> dict[str, int]:
        """``{layer: param_count}`` for layers dropped by the ``max_params`` cap."""
        return dict(self._skipped)
