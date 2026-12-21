"""Ops-level unit tests for dattri_llm.gradient.ops.

These tests operate directly on synthetic factor tensors ``(a, g)`` -- they do
**not** run real modules.  End-to-end checks against ``param.grad`` (running a
forward+backward pass through an ``nn.Module`` and comparing to the captured
weight gradient) live in ``test_ground_truth.py``.

Two suites:

1.  **Algebraic identity tests** (all supported layer types): verify that
    ``pairwise_dot``, ``grad_norm_sq``, and ``dot`` are self-consistent with
    ``materialize`` -- i.e. the "ghost-scoring" identities hold:

        pairwise_dot_factors(a, g, lt)[i, j]  ==  mat[i] * mat[j]
        grad_norm_sq_factors(a, g, lt)[i]     ==  ||mat[i]||^2
        dot_factors(a1,g1, a2,g2, lt)[i]      ==  mat1[i] * mat2[i]

    where ``mat = materialize_factors(a, g, lt)`` is the true per-sample weight
    gradient (positions summed -- for norm layers this includes the
    cross-position terms).  Factors are supplied already in the preprocessed
    form (no ``module_kwargs``), so these tests exercise the core einsum
    kernels independently of layer-specific preprocessing.

2.  **K-FAC / FIM tests**: covariance-factor shapes, the NotImplementedError
    contract for norm/embedding layers, and streaming-equals-batch consistency
    for the accumulators.
"""

from __future__ import annotations

import types

import pytest
import torch
from dattri.func.projection import random_project

from dattri_llm.gradient import ops
from dattri_llm.gradient.gradient import Factorized
from dattri_llm.gradient.ops import (
    FisherAccumulator,
    KroneckerAccumulator,
    LayerFisherAccumulator,
    LayerKroneckerAccumulator,
    dot_factors,
    fim_factors,
    grad_norm_sq_factors,
    kfac_factors,
    materialize_factors,
    pairwise_dot_factors,
)

# ---------------------------------------------------------------------------
# Shared dimensions
# ---------------------------------------------------------------------------

B = 4  # batch size
T = 6  # token / spatial positions
D_IN = 8  # in-features / C_in
D_OUT = 12  # out-features / C_out
VOCAB = 32
E = 10  # embedding dim


# ---------------------------------------------------------------------------
# Factories -- build preprocessed (a, g) tensors for each layer type
# ---------------------------------------------------------------------------


def _linear_2d():
    return torch.randn(B, D_IN), torch.randn(B, D_OUT)


def _linear_3d():
    return torch.randn(B, T, D_IN), torch.randn(B, T, D_OUT)


def _conv():
    # (B, L, in_patch), (B, L, C_out)  -- L is the spatial dimension
    return torch.randn(B, T, D_IN), torch.randn(B, T, D_OUT)


def _conv_transpose():
    # (B, L, C_in), (B, L, out_patch)
    return torch.randn(B, T, D_IN), torch.randn(B, T, D_OUT)


def _norm_2d():
    return torch.randn(B, D_IN), torch.randn(B, D_IN)


def _norm_3d():
    return torch.randn(B, T, D_IN), torch.randn(B, T, D_IN)


def _embedding():
    ids = torch.randint(0, VOCAB, (B, T))
    return ids, torch.randn(B, T, E)


# Embedding materialization requires the layer's true vocab size (the width
# cannot be inferred from the factors); both embedding-family test cases hold
# per-token Embedding-form data, so they share one kwargs dict.
_EMB_MK = {"has_bias": False, "num_embeddings": VOCAB, "padding_idx": None}


def _mat(a, g, lt, **kw):
    """``materialize_factors`` with the kwargs the strict embedding API requires."""
    if lt in ("nn.Embedding", "nn.EmbeddingBag"):
        return materialize_factors(a, g, "nn.Embedding", module_kwargs=_EMB_MK, **kw)
    return materialize_factors(a, g, lt, **kw)


# (test-id tag, factory).  The "-3d" suffix only disambiguates test ids that
# reuse the same layer_type string; _lt() strips it before calling ops.
LAYER_CASES = [
    ("nn.Linear", _linear_2d),
    ("nn.Linear-3d", _linear_3d),
    ("nn.Bilinear", _linear_2d),
    ("nn.Conv1d", _conv),
    ("nn.Conv2d", _conv),
    ("nn.Conv3d", _conv),
    ("nn.ConvTranspose1d", _conv_transpose),
    ("nn.ConvTranspose2d", _conv_transpose),
    ("nn.ConvTranspose3d", _conv_transpose),
    ("nn.LayerNorm", _norm_2d),
    ("nn.LayerNorm-3d", _norm_3d),
    ("nn.RMSNorm", _norm_2d),
    ("nn.GroupNorm", _norm_2d),
    ("nn.InstanceNorm1d", _norm_2d),
    ("nn.Embedding", _embedding),
    ("nn.EmbeddingBag", _embedding),
]


def _lt(tag: str) -> str:
    """Strip the test-id-only '-3d' suffix to recover the ops layer_type string."""
    return tag.replace("-3d", "")


_PARAMS = [pytest.param(_lt(tag), *fn(), id=tag) for tag, fn in LAYER_CASES]
_PARAMS_CROSS = [
    pytest.param(_lt(tag), *fn(), *fn(), id=tag) for tag, fn in LAYER_CASES
]


# ---------------------------------------------------------------------------
# Algebraic identity tests
# ---------------------------------------------------------------------------


class TestPairwiseDotIdentity:
    """pairwise_dot_factors(a, g, lt)[i, j]  ==  mat[i] * mat[j]."""

    @pytest.mark.parametrize(("lt", "a", "g"), _PARAMS)
    def test_matches_materialized_gram(self, lt, a, g):
        mat = _mat(a, g, lt).float()  # true per-sample weight grads
        expected = mat @ mat.T  # (B, B)
        actual = pairwise_dot_factors(a, g, lt).float()
        assert actual.shape == (B, B)
        assert torch.allclose(expected, actual, atol=1e-4, rtol=1e-4), (
            f"[{lt}] max diff {(expected - actual).abs().max():.2e}"
        )

    @pytest.mark.parametrize(("lt", "a", "g"), _PARAMS)
    def test_symmetric(self, lt, a, g):
        K = pairwise_dot_factors(a, g, lt).float()
        assert torch.allclose(K, K.T, atol=1e-5)

    @pytest.mark.parametrize(("lt", "a", "g"), _PARAMS)
    def test_positive_semidefinite_diagonal(self, lt, a, g):
        K = pairwise_dot_factors(a, g, lt).float()
        assert (K.diagonal() >= -1e-6).all()


class TestGradNormSqIdentity:
    """grad_norm_sq_factors(a, g, lt)[i]  ==  ||mat[i]||^2."""

    @pytest.mark.parametrize(("lt", "a", "g"), _PARAMS)
    def test_matches_materialized_norm(self, lt, a, g):
        mat = _mat(a, g, lt).float()  # true per-sample weight grads
        expected = mat.pow(2).sum(-1)  # (B,)
        actual = grad_norm_sq_factors(a, g, lt).float()
        assert actual.shape == (B,)
        assert torch.allclose(expected, actual, atol=1e-4, rtol=1e-4), (
            f"[{lt}] max diff {(expected - actual).abs().max():.2e}"
        )

    @pytest.mark.parametrize(("lt", "a", "g"), _PARAMS)
    def test_equals_pairwise_diagonal(self, lt, a, g):
        diag = pairwise_dot_factors(a, g, lt).float().diagonal()
        norms = grad_norm_sq_factors(a, g, lt).float()
        assert torch.allclose(diag, norms, atol=1e-4, rtol=1e-4)


class TestDotIdentity:
    """dot_factors(a1,g1, a2,g2, lt)[i]  ==  mat1[i] * mat2[i]."""

    @pytest.mark.parametrize(("lt", "a1", "g1", "a2", "g2"), _PARAMS_CROSS)
    def test_matches_materialized_dot(self, lt, a1, g1, a2, g2):
        mat1 = _mat(a1, g1, lt).float()  # true per-sample weight grads
        mat2 = _mat(a2, g2, lt).float()
        expected = (mat1 * mat2).sum(-1)  # (B,)
        actual = dot_factors(a1, g1, a2, g2, lt).float()
        assert actual.shape == (B,)
        assert torch.allclose(expected, actual, atol=1e-4, rtol=1e-4), (
            f"[{lt}] max diff {(expected - actual).abs().max():.2e}"
        )

    @pytest.mark.parametrize(("lt", "a", "g"), _PARAMS)
    def test_self_dot_equals_grad_norm_sq(self, lt, a, g):
        """dot_factors(a,g, a,g, lt) == grad_norm_sq_factors(a, g, lt)."""
        self_dot = dot_factors(a, g, a, g, lt).float()
        norms = grad_norm_sq_factors(a, g, lt).float()
        assert torch.allclose(self_dot, norms, atol=1e-4, rtol=1e-4)

    def test_embedding_padding_idx_matches_autograd(self):
        """With padding_idx, materialize_factors and dot_factors match autograd,
        whose embedding backward zeroes the pad row of weight.grad: pad
        positions contribute nothing.
        """
        from torch import nn

        pad = 0
        emb = nn.Embedding(VOCAB, E, padding_idx=pad)
        ids = torch.randint(1, VOCAB, (B, T))
        ids[:, -2:] = pad  # padded tail
        g = torch.randn(B, T, E)
        mk = {"has_bias": False, "num_embeddings": VOCAB, "padding_idx": pad}

        # Autograd ground truth: per-sample weight gradients.
        true_grads = []
        for i in range(B):
            emb.weight.grad = None
            (emb(ids[i : i + 1]) * g[i : i + 1]).sum().backward()
            true_grads.append(emb.weight.grad.detach().flatten())
        true_mat = torch.stack(true_grads).float()  # (B, VOCAB * E)

        mat = materialize_factors(ids, g, "nn.Embedding", module_kwargs=mk).float()
        assert torch.allclose(mat, true_mat, atol=1e-5), (
            f"max diff {(mat - true_mat).abs().max():.2e}"
        )

        expected = (true_mat * true_mat).sum(-1)
        actual = dot_factors(
            ids,
            g,
            ids,
            g,
            "nn.Embedding",
            module_kwargs1=mk,
            module_kwargs2=mk,
        ).float()
        assert torch.allclose(expected, actual, atol=1e-4, rtol=1e-4), (
            f"max diff {(expected - actual).abs().max():.2e}"
        )

    @pytest.mark.parametrize("mode", ["sum", "mean"])
    def test_embedding_bag_padding_idx_matches_autograd(self, mode):
        """With padding_idx, the bag expansion excludes pad tokens and, for
        mode='mean', divides by each bag's non-pad count.
        """
        from torch import nn

        pad = 0
        bag = nn.EmbeddingBag(VOCAB, E, mode=mode, padding_idx=pad)
        ids = torch.randint(1, VOCAB, (B, T))
        ids[:, -2:] = pad  # padded tail, varying real content per bag
        ids[1, -3] = pad  # one bag with a different non-pad count
        g = torch.randn(B, E)  # per-bag output gradient
        mk = {
            "has_bias": False,
            "num_embeddings": VOCAB,
            "mode": mode,
            "padding_idx": pad,
        }

        # Autograd ground truth: per-bag weight gradients.
        true_grads = []
        for i in range(B):
            bag.weight.grad = None
            (bag(ids[i : i + 1]) * g[i : i + 1]).sum().backward()
            true_grads.append(bag.weight.grad.detach().flatten())
        true_mat = torch.stack(true_grads).float()  # (B, VOCAB * E)

        mat = materialize_factors(ids, g, "nn.EmbeddingBag", module_kwargs=mk).float()
        assert torch.allclose(mat, true_mat, atol=1e-5), (
            f"[{mode}] max diff {(mat - true_mat).abs().max():.2e}"
        )

    def test_embedding_width_is_batch_independent(self):
        """Materialized embedding gradients are always (B, num_embeddings * E),
        whatever token range a batch touches, so cross-batch dots are
        well-defined.
        """
        ids_lo = torch.randint(0, 5, (B, T))  # small token ids only
        ids_hi = torch.randint(VOCAB - 5, VOCAB, (B, T))  # large ids only
        g_lo, g_hi = torch.randn(B, T, E), torch.randn(B, T, E)
        m_lo = materialize_factors(ids_lo, g_lo, "nn.Embedding", module_kwargs=_EMB_MK)
        m_hi = materialize_factors(ids_hi, g_hi, "nn.Embedding", module_kwargs=_EMB_MK)
        assert m_lo.shape == m_hi.shape == (B, VOCAB * E)
        # Disjoint token ranges -> exactly orthogonal weight gradients.
        assert torch.equal((m_lo * m_hi).sum(-1), torch.zeros(B))
        # Declared width must bound the captured ids -- corrupt kwargs raise.
        with pytest.raises(ValueError, match="out of range"):
            materialize_factors(
                ids_hi,
                g_hi,
                "nn.Embedding",
                module_kwargs={
                    "has_bias": False,
                    "num_embeddings": 5,
                    "padding_idx": None,
                },
            )

    def test_embedding_different_token_counts(self):
        """Embedding dot_factors accepts factor pairs with different token
        counts (T1 != T2) and matches the materialized dot.
        """
        t1, t2 = T, T + 3
        ids1 = torch.randint(0, VOCAB, (B, t1))
        ids2 = torch.randint(0, VOCAB, (B, t2))
        g1 = torch.randn(B, t1, E)
        g2 = torch.randn(B, t2, E)
        mat1 = _mat(ids1, g1, "nn.Embedding").float()
        mat2 = _mat(ids2, g2, "nn.Embedding").float()
        expected = (mat1 * mat2).sum(-1)  # (B,)
        actual = dot_factors(ids1, g1, ids2, g2, "nn.Embedding").float()
        assert actual.shape == (B,)
        assert torch.allclose(expected, actual, atol=1e-4, rtol=1e-4), (
            f"max diff {(expected - actual).abs().max():.2e}"
        )


# ---------------------------------------------------------------------------
# K-FAC / FIM tests
# ---------------------------------------------------------------------------


class TestKFACShapes:
    @pytest.mark.parametrize(
        ("lt", "a", "g"),
        [
            pytest.param("nn.Linear", *_linear_2d(), id="linear-2d"),
            pytest.param("nn.Linear", *_linear_3d(), id="linear-3d"),
            pytest.param("nn.Conv1d", *_conv(), id="conv1d"),
            pytest.param("nn.ConvTranspose1d", *_conv_transpose(), id="convT1d"),
        ],
    )
    def test_kfac_shapes(self, lt, a, g):
        A, G = kfac_factors(a, g, lt)
        assert A.shape == (D_IN, D_IN)
        assert G.shape == (D_OUT, D_OUT)

    @pytest.mark.parametrize("lt", ["nn.LayerNorm", "nn.Embedding"])
    def test_kfac_not_implemented(self, lt):
        a, g = _norm_2d() if "Norm" in lt else _embedding()
        with pytest.raises(NotImplementedError):
            kfac_factors(a, g, lt)

    @pytest.mark.parametrize(
        ("lt", "a", "g"),
        [
            pytest.param("nn.Linear", *_linear_2d(), id="linear-2d"),
            pytest.param("nn.Linear", *_linear_3d(), id="linear-3d"),
            pytest.param("nn.Conv1d", *_conv(), id="conv1d"),
        ],
    )
    def test_fim_shape(self, lt, a, g):
        F = fim_factors(a, g, lt)
        assert F.shape[0] == F.shape[1]  # square


class TestKfacGradientFreeRows:
    """Padded / fully masked token rows (g exactly 0) are excluded from the
    K-FAC covariance factors and from the normalizing row count.
    """

    def _padded(self):
        """(B, T, d) factors where the last 2 of 5 positions are 'padded':

        nonzero activations (as real pads have) but exactly-zero gradients.
        """
        torch.manual_seed(0)
        a = torch.randn(B, 5, D_IN)
        g = torch.randn(B, 5, D_OUT)
        g[:, 3:] = 0.0
        return a, g

    def test_padded_rows_excluded(self):
        a, g = self._padded()
        A_pad, G_pad = kfac_factors(a, g, "nn.Linear")
        # Reference: the same data with the padded positions physically removed.
        A_ref, G_ref = kfac_factors(a[:, :3], g[:, :3], "nn.Linear")
        assert torch.allclose(A_pad, A_ref, atol=1e-6)
        assert torch.allclose(G_pad, G_ref, atol=1e-6)

    def test_accumulator_matches_one_shot(self):
        a, g = self._padded()
        acc = LayerKroneckerAccumulator()
        acc.update(a, g, "nn.Linear")
        A_s, G_s = acc.result()
        A_b, G_b = kfac_factors(a, g, "nn.Linear")
        assert torch.allclose(A_s, A_b, atol=1e-6)
        assert torch.allclose(G_s, G_b, atol=1e-6)

    def test_padding_invariance(self):
        # Padding the same sequences to a longer length must not change (A, G).
        a, g = self._padded()
        a_long = torch.cat([a, torch.randn(B, 4, D_IN)], dim=1)  # pads: a != 0
        g_long = torch.cat([g, torch.zeros(B, 4, D_OUT)], dim=1)  # g == 0
        A1, G1 = kfac_factors(a, g, "nn.Linear")
        A2, G2 = kfac_factors(a_long, g_long, "nn.Linear")
        assert torch.allclose(A1, A2, atol=1e-6)
        assert torch.allclose(G1, G2, atol=1e-6)

    def test_all_rows_gradient_free_raises(self):
        a = torch.randn(B, 3, D_IN)
        g = torch.zeros(B, 3, D_OUT)
        with pytest.raises(ValueError, match="zero"):
            kfac_factors(a, g, "nn.Linear")
        acc = LayerKroneckerAccumulator()
        acc.update(a, g, "nn.Linear")
        with pytest.raises(RuntimeError, match="gradient-carrying"):
            acc.result()


class TestStreamingAccumulators:
    def test_kfac_streaming_equals_batch(self):
        a1, g1 = _linear_2d()
        a2, g2 = _linear_2d()
        lt = "nn.Linear"

        A_b, G_b = kfac_factors(torch.cat([a1, a2]), torch.cat([g1, g2]), lt)

        acc = LayerKroneckerAccumulator()
        acc.update(a1, g1, lt)
        acc.update(a2, g2, lt)
        A_s, G_s = acc.result()

        assert torch.allclose(A_b, A_s, atol=1e-5)
        assert torch.allclose(G_b, G_s, atol=1e-5)

    def test_fim_streaming_equals_batch(self):
        a1, g1 = _linear_2d()
        a2, g2 = _linear_2d()
        lt = "nn.Linear"

        F_b = fim_factors(torch.cat([a1, a2]), torch.cat([g1, g2]), lt)

        acc = LayerFisherAccumulator()
        acc.update(a1, g1, lt)
        acc.update(a2, g2, lt)
        F_s = acc.result()

        assert torch.allclose(F_b, F_s, atol=1e-5)

    def test_fim_update_from_grad_equals_update(self):
        """update_from_grad on the materialized gradient matches update()."""
        a, g = _linear_2d()
        lt = "nn.Linear"

        ref = LayerFisherAccumulator()
        ref.update(a, g, lt)

        direct = LayerFisherAccumulator()
        direct.update_from_grad(materialize_factors(a, g, lt))

        assert torch.allclose(ref.result(), direct.result(), atol=1e-6)

    def test_reset_clears_state(self):
        acc = LayerKroneckerAccumulator()
        a, g = _linear_2d()
        acc.update(a, g, "nn.Linear")
        acc.reset()
        with pytest.raises(RuntimeError):
            acc.result()


class TestHalfPrecisionFitSums:
    """The fit-set covariance and Fisher sums are formed in fp32 whatever the
    factors' dtype (the ops.dtypes policy): fp16 overflows, bf16 drifts.
    """

    @staticmethod
    def _large():
        # 1024 rows of exact values whose sums exceed the fp16 maximum (65504):
        # A entries sum to 1024 * 64, Fisher entries to 1024 * 16**2.
        return torch.full((1024, 1, 4), 8.0), torch.full((1024, 1, 3), 2.0)

    def test_kfac_fp16_sums_do_not_overflow(self):
        a, g = self._large()
        want = kfac_factors(a, g, "nn.Linear")
        acc = LayerKroneckerAccumulator()
        acc.update(a.half(), g.half(), "nn.Linear")
        for got in (acc.result(), kfac_factors(a.half(), g.half(), "nn.Linear")):
            for x, y in zip(got, want, strict=True):
                assert torch.equal(x, y)

    def test_kfac_bf16_sums_match_fp32(self):
        torch.manual_seed(0)
        a, g = torch.randn(64, T, D_IN).bfloat16(), torch.randn(64, T, D_OUT).bfloat16()
        want = kfac_factors(a.float(), g.float(), "nn.Linear")
        acc = LayerKroneckerAccumulator()
        acc.update(a, g, "nn.Linear")
        for x, y in zip(acc.result(), want, strict=True):
            assert torch.allclose(x, y, rtol=1e-5, atol=1e-6)

    def test_fisher_fp16_sums_do_not_overflow(self):
        a, g = self._large()
        want = fim_factors(a, g, "nn.Linear")
        acc = LayerFisherAccumulator()
        acc.update(a.half(), g.half(), "nn.Linear")
        assert acc.result().dtype == torch.float32
        assert torch.equal(acc.result(), want)
        assert torch.equal(fim_factors(a.half(), g.half(), "nn.Linear"), want)

    def test_fisher_fp16_long_sequence_token_sum_does_not_overflow(self):
        # 1024 tokens per sample: each per-sample gradient entry sums
        # 1024 * 8 * 8 = 65536, above the fp16 maximum (65504), so the token
        # sum inside materialize_factors must already run in fp32.
        a = torch.full((2, 1024, 4), 8.0)
        g = torch.full((2, 1024, 3), 8.0)
        want = fim_factors(a, g, "nn.Linear")
        acc = LayerFisherAccumulator()
        acc.update(a.half(), g.half(), "nn.Linear")
        assert acc.result().dtype == torch.float32
        assert torch.equal(acc.result(), want)
        got = fim_factors(a.half(), g.half(), "nn.Linear")
        assert got.dtype == torch.float32
        assert torch.equal(got, want)


# ---------------------------------------------------------------------------
# materialize -- token-collapse (default) vs per_token=True for norm layers
# ---------------------------------------------------------------------------


class TestMaterializeCollapse:
    def test_norm_sums_tokens(self):
        a, g = _norm_3d()  # (B, T, I)
        per_token = materialize_factors(a, g, "nn.LayerNorm", per_token=True)
        wg = materialize_factors(a, g, "nn.LayerNorm")  # (B, I), default collapse
        assert wg.shape == (B, D_IN)
        assert torch.allclose(wg, per_token.reshape(B, T, D_IN).sum(1), atol=1e-5)

    def test_norm_dim_independent_of_seq_len(self):
        m1 = materialize_factors(
            torch.randn(B, 3, D_IN), torch.randn(B, 3, D_IN), "nn.LayerNorm"
        )
        m2 = materialize_factors(
            torch.randn(B, 7, D_IN), torch.randn(B, 7, D_IN), "nn.LayerNorm"
        )
        assert m1.shape == m2.shape == (B, D_IN)

    @pytest.mark.parametrize(
        ("lt", "factory"),
        [
            ("nn.Linear", _linear_3d),
            ("nn.Embedding", _embedding),
        ],
    )
    def test_per_token_noop_for_token_contracting_types(self, lt, factory):
        a, g = factory()
        assert torch.allclose(
            _mat(a, g, lt, per_token=True),
            _mat(a, g, lt),
            atol=1e-6,
        )


# ---------------------------------------------------------------------------
# Random projection -- TRAK (materialized) and LoGRA (factorized) units
# ---------------------------------------------------------------------------

_PROJ = {"proj_max_batch_size": 8, "proj_type": "rademacher", "proj_seed": 0}


class TestProjection:
    def test_materialized_collapses_to_proj_dim(self):
        a, g = _linear_3d()
        f = Factorized(a, g, {"has_bias": False})
        out = ops.project_materialized(
            f,
            "nn.Linear",
            random_project,
            proj_dim=64,
            **_PROJ,
        )
        assert out.shape == (B, 64)

    def test_factorized_keeps_structure(self):
        a, g = _linear_3d()
        f = Factorized(a, g, {"has_bias": False})
        a_p, g_p = ops.project_factorized(
            f,
            "nn.Linear",
            random_project,
            proj_dim=32,
            **_PROJ,
        )
        assert a_p.shape == (B, T, 32)
        assert g_p.shape == (B, T, 32)

    def test_factorized_factors_use_independent_seeds(self):
        # Same proj_dim & base seed, but a uses seed+1, so the two projectors differ.
        a, g = torch.randn(B, T, D_IN), torch.randn(B, T, D_IN)  # square: d_in == d_out
        a_p, g_p = ops.project_factorized(
            Factorized(a, g, {"has_bias": False}),
            "nn.Linear",
            random_project,
            proj_dim=32,
            **_PROJ,
        )
        # Project an identical input through both factor slots; outputs must differ.
        assert not torch.allclose(a_p, g_p)

    def test_factorized_rejects_non_outer_product(self):
        # Norm gradients are diagonal (a * g), not an outer product.
        a, g = _norm_3d()
        with pytest.raises(ValueError, match="factorized projection is undefined"):
            ops.project_factorized(
                Factorized(a, g, {"has_bias": False}),
                "nn.LayerNorm",
                random_project,
                proj_dim=16,
                **_PROJ,
            )

    def test_factorized_embedding_matches_projected_true_gradient(self):
        """Embedding LoGRA projection (one-hot inputs): materializing the
        projected factors as a linear layer must equal ``G^T dW^T A`` computed
        from the true per-sample embedding gradient and the projectors' own
        matrices (recovered by projecting identity bases).
        """
        proj_dim = 16
        ids, g = _embedding()
        a_p, g_p = ops.project_factorized(
            Factorized(ids, g, _EMB_MK),
            "nn.Embedding",
            random_project,
            proj_dim=proj_dim,
            **_PROJ,
        )
        assert a_p.shape == (B, T, proj_dim)
        assert g_p.shape == (B, T, proj_dim)

        # Recover the two projection matrices by projecting identity bases
        # with the same seeds (project_factors uses seed for g, seed+1
        # for a).
        seed = _PROJ["proj_seed"]
        kw = {k: v for k, v in _PROJ.items() if k != "proj_seed"}
        A = ops.apply_projection(
            random_project,
            torch.eye(VOCAB),
            proj_dim=proj_dim,
            proj_seed=seed + 1,
            **kw,
        )  # (VOCAB, p)
        G = ops.apply_projection(
            random_project,
            torch.eye(E),
            proj_dim=proj_dim,
            proj_seed=seed,
            **kw,
        )  # (E, p)

        # True per-sample embedding gradient dW_i is (VOCAB, E); the projected
        # factorized gradient must be G^T dW_i^T A, materialized linear-style.
        got = materialize_factors(a_p, g_p, "nn.Linear").float()  # (B, p*p)
        dw = _mat(ids, g, "nn.Embedding").reshape(B, VOCAB, E).float()
        expected = torch.einsum("ep,bve,vq->bpq", G, dw, A).reshape(B, -1)
        assert torch.allclose(got, expected, atol=1e-3, rtol=1e-3), (
            f"max diff {(got - expected).abs().max():.2e}"
        )

    def test_materialized_accepts_dense_tensor(self):
        dense = torch.randn(B, 100)
        out = ops.project_materialized(
            dense,
            "nn.Linear",
            random_project,
            proj_dim=16,
            **_PROJ,
        )
        assert out.shape == (B, 16)

    def test_projection_approximately_preserves_gram(self):
        # Johnson-Lindenstrauss: random projection preserves pairwise dot products.
        torch.manual_seed(0)
        a, g = torch.randn(16, T, D_IN), torch.randn(16, T, D_OUT)
        f = Factorized(a, g, {"has_bias": False})
        full = materialize_factors(a, g, "nn.Linear").float()
        gram = full @ full.T
        proj = ops.project_materialized(
            f,
            "nn.Linear",
            random_project,
            proj_dim=2048,
            **_PROJ,
        )
        corr = torch.corrcoef(torch.stack([(proj @ proj.T).flatten(), gram.flatten()]))[
            0,
            1,
        ]
        assert corr > 0.9


# ---------------------------------------------------------------------------
# Coordinate subsets -- "mask"
# ---------------------------------------------------------------------------


class TestSubsetProjection:
    """``mask_factors(a, g, lt)`` == ``materialize_factors(a, g, lt)[:, S]``."""

    K = 20

    @staticmethod
    def _mk(lt):
        return _EMB_MK if lt in ("nn.Embedding", "nn.EmbeddingBag") else None

    @pytest.mark.parametrize(("lt", "a", "g"), _PARAMS)
    def test_matches_gathered_materialized(self, lt, a, g):
        proj = ops.DattriProjector()
        full = _mat(a, g, lt)
        k = min(self.K, full.shape[1])
        # Both embedding cases hold per-token Embedding-form data (see _mat).
        lt_ops = "nn.Embedding" if lt == "nn.EmbeddingBag" else lt
        got = ops.mask_factors(
            a, g, lt_ops, proj, self._mk(lt), proj_dim=k, proj_seed=3
        )
        idx = proj.mask_indices(
            full.shape[1], proj_dim=k, proj_seed=3, device=full.device
        )
        assert got.shape == (B, k)
        assert torch.allclose(got, full[:, idx], atol=1e-5), lt

    def test_indices_are_a_sorted_subset_and_deterministic(self):
        p1, p2 = ops.DattriProjector(), ops.DattriProjector()
        idx = p1.mask_indices(
            1000, proj_dim=64, proj_seed=5, device=torch.device("cpu")
        )
        assert idx.shape == (64,)
        assert torch.equal(idx, idx.sort().values)
        assert idx.unique().numel() == 64
        assert idx.max() < 1000
        # Same (seed, width, size) -> same subset, in a fresh projector too.
        again = p2.mask_indices(
            1000, proj_dim=64, proj_seed=5, device=torch.device("cpu")
        )
        assert torch.equal(idx, again)
        other = p2.mask_indices(
            1000, proj_dim=64, proj_seed=6, device=torch.device("cpu")
        )
        assert not torch.equal(idx, other)

    def test_subset_too_large_raises(self):
        with pytest.raises(ValueError, match="proj_dim <= d"):
            ops.DattriProjector().mask_indices(
                10, proj_dim=11, proj_seed=0, device=torch.device("cpu")
            )

    def test_rejects_projector_kwargs(self):
        a, g = _linear_3d()
        with pytest.raises(ValueError, match="unexpected"):
            ops.mask_factors(
                a, g, "nn.Linear", None, proj_dim=4, proj_type="rademacher"
            )

    def test_dense_input_is_gathered(self):
        dense = torch.randn(B, 100)
        proj = ops.DattriProjector()
        out = ops.mask_materialized(dense, proj, proj_dim=16, proj_seed=2)
        idx = proj.mask_indices(100, proj_dim=16, proj_seed=2, device=dense.device)
        assert torch.equal(out, dense[:, idx])

    def test_project_layer_routes_both_inputs(self):
        a, g = _linear_3d()
        f = Factorized(a, g, {"has_bias": True})
        proj = ops.DattriProjector()
        payload, is_fac = ops.project_layer(
            f, "nn.Linear", proj, style="mask", proj_dim=16, proj_seed=1
        )
        assert not is_fac
        full = ops.materialize(f, "nn.Linear")  # bias column included
        idx = proj.mask_indices(
            full.shape[1], proj_dim=16, proj_seed=1, device=full.device
        )
        assert torch.allclose(payload, full[:, idx], atol=1e-5)
        # A dense (already materialized) input is subset directly.
        dense_payload, is_fac = ops.project_layer(
            full,
            "nn.Linear",
            proj,
            style="mask",
            proj_dim=16,
            proj_seed=1,
        )
        assert not is_fac
        assert torch.equal(dense_payload, full[:, idx])

    def test_exact_inner_products_on_the_subset(self):
        # Kept entries are exact, so the subset dot equals the full dot restricted to S.
        torch.manual_seed(0)
        a1, g1 = _linear_3d()
        a2, g2 = _linear_3d()
        proj = ops.DattriProjector()
        s1 = ops.mask_factors(a1, g1, "nn.Linear", proj, proj_dim=32, proj_seed=0)
        s2 = ops.mask_factors(a2, g2, "nn.Linear", proj, proj_dim=32, proj_seed=0)
        idx = proj.mask_indices(
            D_OUT * D_IN, proj_dim=32, proj_seed=0, device=s1.device
        )
        m1 = materialize_factors(a1, g1, "nn.Linear")[:, idx]
        m2 = materialize_factors(a2, g2, "nn.Linear")[:, idx]
        assert torch.allclose(s1 @ s2.T, m1 @ m2.T, atol=1e-4)


# ---------------------------------------------------------------------------
# Multi-layer accumulators -- fan a Gradient block out to per-layer estimators
# ---------------------------------------------------------------------------


def _fake_gradient(layers):
    """``layers`` maps name -> (layer_type, a, g)."""
    return types.SimpleNamespace(
        data={n: Factorized(a, g) for n, (_lt, a, g) in layers.items()},
        layer_types={n: lt for n, (lt, _a, _g) in layers.items()},
    )


class TestMultiLayerAccumulators:
    def test_kronecker_matches_per_layer(self):
        a1, g1 = _linear_2d()
        a2, g2 = _linear_2d()
        block = _fake_gradient(
            {"fc": ("nn.Linear", a1, g1), "out": ("nn.Linear", a2, g2)},
        )

        multi = KroneckerAccumulator()
        multi.update(block, ["fc", "out"])
        res = multi.result()

        for name, (a, g) in {"fc": (a1, g1), "out": (a2, g2)}.items():
            ref = LayerKroneckerAccumulator()
            ref.update(a, g, "nn.Linear")
            A_ref, G_ref = ref.result()
            assert torch.allclose(res[name][0], A_ref, atol=1e-6)
            assert torch.allclose(res[name][1], G_ref, atol=1e-6)

    def test_fisher_matches_per_layer(self):
        a, g = _norm_3d()
        block = _fake_gradient({"ln": ("nn.LayerNorm", a, g)})

        multi = FisherAccumulator()
        multi.update(block, ["ln"])

        ref = LayerFisherAccumulator()
        ref.update(a, g, "nn.LayerNorm")
        assert torch.allclose(multi.result()["ln"], ref.result(), atol=1e-6)

    def test_fisher_skips_layers_over_cap(self):
        a, g = _norm_3d()  # norm param dim = I
        block = _fake_gradient({"ln": ("nn.LayerNorm", a, g)})

        multi = FisherAccumulator(max_params=D_IN - 1)
        multi.update(block, ["ln"])
        assert "ln" not in multi.result()
        assert multi.skipped == {"ln": D_IN}

    def test_fisher_within_cap_kept(self):
        a, g = _norm_3d()
        block = _fake_gradient({"ln": ("nn.LayerNorm", a, g)})
        multi = FisherAccumulator(max_params=D_IN)
        multi.update(block, ["ln"])
        assert "ln" in multi.result()
        assert multi.skipped == {}


# ---------------------------------------------------------------------------
# Factorized-input wrappers (``_f``) -- delegate to the raw ops, handle layout
# ---------------------------------------------------------------------------


def _seq_first(f: Factorized) -> Factorized:
    """A sequence-first twin of a batch-first ``(B, T, ...)`` factor pair."""
    return Factorized(
        f.activation.transpose(0, 1).contiguous(),
        f.pre_activation_grad.transpose(0, 1).contiguous(),
        module_kwargs=f.module_kwargs,
        batch_first=False,
    )


class TestFactorizedWrappers:
    """Each ``_f`` wrapper equals its raw counterpart on batch-first input, and
    produces the same result for a sequence-first capture (handled internally
    via ``as_batch_first``).
    """

    def test_materialize_f_matches_raw(self):
        a, g = _linear_3d()
        f = Factorized(a, g)
        assert torch.allclose(
            ops.materialize(f, "nn.Linear"),
            materialize_factors(a, g, "nn.Linear"),
        )

    def test_materialize_norm_f_matches_raw(self):
        a, g = _norm_3d()
        f = Factorized(a, g)
        assert torch.allclose(
            ops.materialize(f, "nn.LayerNorm"),
            materialize_factors(a, g, "nn.LayerNorm"),
        )

    def test_grad_norm_sq_f_matches_raw(self):
        a, g = _linear_3d()
        f = Factorized(a, g)
        assert torch.allclose(
            ops.grad_norm_sq(f, "nn.Linear"),
            grad_norm_sq_factors(a, g, "nn.Linear"),
        )

    def test_kfac_f_matches_raw(self):
        a, g = _linear_3d()
        f = Factorized(a, g)
        A1, G1 = ops.kfac(f, "nn.Linear")
        A2, G2 = kfac_factors(a, g, "nn.Linear")
        assert torch.allclose(A1, A2)
        assert torch.allclose(G1, G2)

    def test_cross_dot_f_matches_raw(self):
        a1, g1 = _linear_3d()
        a2, g2 = _linear_3d()
        f1, f2 = Factorized(a1, g1), Factorized(a2, g2)
        assert torch.allclose(
            ops.cross_dot(f1, f2, "nn.Linear"),
            ops.cross_dot_factors(a1, g1, a2, g2, "nn.Linear"),
        )

    @pytest.mark.parametrize(
        ("lt", "factory"),
        [
            ("nn.Linear", _linear_3d),
            ("nn.LayerNorm", _norm_3d),
        ],
    )
    def test_materialize_f_seq_first_equals_batch_first(self, lt, factory):
        a, g = factory()
        bf = Factorized(a, g)
        sf = _seq_first(bf)
        assert torch.allclose(
            ops.materialize(bf, lt),
            ops.materialize(sf, lt),
            atol=1e-5,
        )

    def test_materialize_norm_seq_first_equals_batch_first(self):
        bf = Factorized(*_norm_3d())
        sf = _seq_first(bf)
        assert torch.allclose(
            ops.materialize(bf, "nn.LayerNorm"),
            ops.materialize(sf, "nn.LayerNorm"),
            atol=1e-5,
        )

    def test_kfac_cross_f_seq_first_equals_batch_first(self):
        bf1, bf2 = Factorized(*_linear_3d()), Factorized(*_linear_3d())
        A, _G = kfac_factors(bf1.activation, bf1.pre_activation_grad, "nn.Linear")
        A_inv = ops.sym_inverse(A, 1e-3)
        G_inv = ops.sym_inverse(_G, 1e-3)
        sf1, sf2 = _seq_first(bf1), _seq_first(bf2)
        assert torch.allclose(
            ops.kfac_cross(bf1, bf2, "nn.Linear", A_inv, G_inv),
            ops.kfac_cross(sf1, sf2, "nn.Linear", A_inv, G_inv),
            atol=1e-4,
        )

    def test_ekfac_materialize_f_seq_first_equals_batch_first(self):
        bf = Factorized(*_linear_3d())
        A, G = kfac_factors(bf.activation, bf.pre_activation_grad, "nn.Linear")
        _sA, U_A, _sG, U_G = ops.kfac_eigh(A, G)
        sf = _seq_first(bf)
        assert torch.allclose(
            ops.ekfac_materialize(bf, "nn.Linear", U_A, U_G),
            ops.ekfac_materialize(sf, "nn.Linear", U_A, U_G),
            atol=1e-4,
        )

    def test_ekfac_materialize_dense_block_equals_factors(self):
        # Rotating the token-summed weight gradient into the eigenbasis must
        # equal rotating each token's factors and summing (linearity), so a
        # materialized block (e.g. a materialized "logra" store) fits and
        # scores EK-FAC exactly like its factorized capture.
        bf = Factorized(*_linear_3d())
        A, G = kfac_factors(bf.activation, bf.pre_activation_grad, "nn.Linear")
        _sA, U_A, _sG, U_G = ops.kfac_eigh(A, G)
        dense = ops.materialize(bf, "nn.Linear")
        assert torch.allclose(
            ops.ekfac_materialize(dense, "nn.Linear", U_A, U_G),
            ops.ekfac_materialize(bf, "nn.Linear", U_A, U_G),
            atol=1e-4,
        )
        # ekfac_precondition with lam = 1 is the inverse rotation.
        M = ops.ekfac_materialize(dense, "nn.Linear", U_A, U_G)
        back = ops.ekfac_precondition(M, U_A, U_G, torch.ones(M.shape[1]), "nn.Linear")
        assert torch.allclose(back, dense.float(), atol=1e-4)


class TestDenseInverse:
    """``dense_inverse`` (Cholesky) is the damped inverse and matches the
    eigendecomposition ``sym_inverse`` on the well-conditioned regime, with an
    eigh fallback when Cholesky fails.
    """

    def test_is_the_damped_inverse(self):
        torch.manual_seed(0)
        g = torch.randn(64, 32)
        m = g.T @ g  # (32, 32) PSD, full rank
        damping = 1e-2
        inv = ops.dense_inverse(m, damping)
        recon = (m + damping * torch.eye(32)) @ inv
        assert torch.allclose(recon, torch.eye(32), atol=1e-4)

    def test_matches_sym_inverse_well_conditioned(self):
        torch.manual_seed(1)
        g = torch.randn(128, 40)
        m = g.T @ g  # well-conditioned (rank 40 == dim)
        for damping in (1e-1, 1e-2):
            a = ops.sym_inverse(m, damping)
            b = ops.dense_inverse(m, damping)
            assert torch.allclose(a, b, rtol=1e-3, atol=1e-4), damping

    def test_symmetric_output(self):
        torch.manual_seed(2)
        g = torch.randn(50, 24)
        inv = ops.dense_inverse(g.T @ g, 1e-2)
        assert torch.allclose(inv, inv.T, atol=1e-5)

    def test_cholesky_failure_falls_back_to_eigh(self):
        # A rank-deficient matrix with zero damping is not positive-definite,
        # so Cholesky raises and dense_inverse falls back to sym_inverse.
        v = torch.randn(16, 1)
        m = v @ v.T  # rank-1, singular
        assert torch.allclose(
            ops.dense_inverse(m, 0.0),
            ops.sym_inverse(m, 0.0),
            atol=1e-4,
        )


# ---------------------------------------------------------------------------
# Per-token-position cross-gram: summing over token positions recovers the
# ordinary (B1, B2) cross-gram exactly (a heatmap is a decomposition, not a
# different quantity).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("layer_type", "factory"),
    [
        ("nn.Linear", _linear_3d),
        ("nn.LayerNorm", _norm_3d),
        ("nn.Embedding", _embedding),
    ],
)
def test_cross_gram_per_token_sums_to_full(layer_type, factory):
    from dattri_llm.gradient.ops import cross_gram, cross_gram_per_token

    a1, g1 = factory()
    a2, g2 = factory()
    full = cross_gram(a1, g1, a2, g2, layer_type)  # (B1, B2)
    per_token = cross_gram_per_token(a1, g1, a2, g2, layer_type)  # (B1, T1, B2)
    assert per_token.shape == (a1.shape[0], a1.shape[1], a2.shape[0])
    assert torch.allclose(per_token.sum(1), full, atol=1e-4, rtol=1e-4)


class TestOuterProductKernel:
    """``materialize_factors`` forms the token-summed outer product with
    ``bmm``; it must equal the einsum that defines it.
    """

    def test_linear_matches_einsum(self):
        a, g = torch.randn(3, 7, 5), torch.randn(3, 7, 4)
        want = torch.einsum("bto,bti->boi", g, a).flatten(1)
        got = materialize_factors(a, g, "nn.Linear")
        assert got.shape == (3, 4 * 5)
        assert torch.allclose(got, want, atol=1e-6)

    def test_conv_transpose_matches_einsum(self):
        a, g = torch.randn(3, 7, 5), torch.randn(3, 7, 4)
        want = torch.einsum("blc,blp->bcp", a, g).flatten(1)
        got = materialize_factors(a, g, "nn.ConvTranspose2d")
        assert got.shape == (3, 5 * 4)
        assert torch.allclose(got, want, atol=1e-6)


class TestProjectionMatrix:
    """``DattriProjector.resolve`` applies exactly what ``apply`` applies."""

    def _proj(self):
        from dattri_llm.gradient.ops.projection import DattriProjector

        return DattriProjector()

    @pytest.mark.parametrize("include_bias", [False, True])
    def test_matches_apply(self, include_bias):
        proj = self._proj()
        x = torch.randn(2, 5, 12)
        kw = {"proj_dim": 8, "proj_seed": 3, "proj_max_batch_size": 32}
        want = proj.apply(x, include_bias=include_bias, **kw)
        resolved = proj.resolve(
            12, include_bias=include_bias, device=x.device, dtype=x.dtype, **kw
        )
        assert resolved.matches(x)
        assert torch.equal(resolved(x), want)
        assert resolved(x).shape == (2, 5, 8)

    def test_detects_a_different_feature(self):
        proj = self._proj()
        resolved = proj.resolve(
            12, proj_dim=8, proj_max_batch_size=32, device="cpu", dtype=torch.float32
        )
        assert not resolved.matches(torch.randn(2, 5, 13))
        assert not resolved.matches(torch.randn(2, 5, 12, dtype=torch.float64))
