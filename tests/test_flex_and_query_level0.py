import os
import sys
import types

import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.common import HAS_FLEX_ATTENTION  # noqa: E402
from models.next_concept import NextConceptTransformer  # noqa: E402
from models.vqvae import VQVAE  # noqa: E402


def _make_tiny_vqvae():
    torch.manual_seed(0)
    return VQVAE(
        in_vocab_size=50,
        context_length=16,
        embed_dim=16,
        vqvae_vocab_size=[32, 32, 32],
        n_layers=2,
        vector_quantizer_config=OmegaConf.create({
            "clss": "multiscale_residual_vector_quantizer",
            "levels": {"use_manual_levels": True, "manual_levels": [2, 4, 16]},
        }),
        compression_factor=1,
    ).eval()


def _make_model(
    *,
    query_level0=False,
    use_flex_attention=False,
    l0_autoregressive=False,
    attn_pattern="block_diagonal",
    use_level_encoding=True,
    use_rope=False,
):
    vq = _make_tiny_vqvae()
    n_heads = 3 if query_level0 else 2
    cfg = types.SimpleNamespace(
        n_embd=32,
        n_layer=2,
        n_head=2,
        dropout=0.0,
        bias=True,
        vocab_size=[32] * n_heads,
        prefix_len=6,
        use_level_encoding=use_level_encoding,
        attn_pattern=attn_pattern,
        query_level0=query_level0,
        use_flex_attention=use_flex_attention,
        l0_autoregressive=l0_autoregressive,
        use_rope=use_rope,
    )
    torch.manual_seed(1)
    return NextConceptTransformer(vq, cfg).eval()


@pytest.mark.skipif(not HAS_FLEX_ATTENTION, reason="flex_attention not available")
@pytest.mark.parametrize("pattern", ["block_diagonal", "block_causal"])
@pytest.mark.parametrize("query_level0,l0_ar", [(False, False), (True, False), (True, True)])
def test_flex_attention_matches_dense_with_and_without_padding(pattern, query_level0, l0_ar):
    dense = _make_model(
        query_level0=query_level0,
        use_flex_attention=False,
        l0_autoregressive=l0_ar,
        attn_pattern=pattern,
    )
    flex = _make_model(
        query_level0=query_level0,
        use_flex_attention=True,
        l0_autoregressive=l0_ar,
        attn_pattern=pattern,
    )
    flex.load_state_dict(dense.state_dict())

    P = dense.prefix_len
    T = dense.L - (0 if query_level0 else dense.levels[0])
    torch.manual_seed(2)
    x = torch.randn(2, P + T, 16)
    pad = torch.zeros(2, P, dtype=torch.bool)
    pad[1, 3:] = True

    with torch.no_grad():
        torch.testing.assert_close(flex(x), dense(x), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            flex(x, prefix_pad_mask=pad),
            dense(x, prefix_pad_mask=pad),
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize("query_level0", [True, False])
@pytest.mark.parametrize("use_rope", [False, True])
def test_generate_without_level_encoding_matches_teacher_forced(query_level0, use_rope):
    net = _make_model(
        query_level0=query_level0,
        use_level_encoding=False,
        use_rope=use_rope,
    )
    vq = net.vqvae_local[0]
    torch.manual_seed(3)
    prefix_tokens = torch.randint(0, 50, (3, 16))
    l0 = None if query_level0 else torch.randint(0, 32, (3, 2))

    with torch.no_grad():
        generated = net.generate(l0, prefix_tokens, temperature=0)
        tgt = vq.vq.idx_to_ncm_input(generated)
        if query_level0:
            tgt = torch.cat([net.build_l0_query_input(3), tgt], dim=1)
        x = torch.cat([vq.encode_z(prefix_tokens)[:, :6], tgt], dim=1)
        pred = net(x).argmax(-1)

    expected = generated if query_level0 else generated[:, 2:]
    assert torch.equal(pred, expected)


@pytest.mark.skipif(not HAS_FLEX_ATTENTION, reason="flex_attention not available")
@pytest.mark.parametrize("pattern", ["block_diagonal", "block_causal"])
def test_flex_l0_autoregressive_changes_logits(pattern):
    m_ar = _make_model(
        query_level0=True,
        use_flex_attention=True,
        l0_autoregressive=True,
        attn_pattern=pattern,
    )
    m_noar = _make_model(
        query_level0=True,
        use_flex_attention=True,
        l0_autoregressive=False,
        attn_pattern=pattern,
    )
    m_noar.load_state_dict(m_ar.state_dict())

    torch.manual_seed(4)
    x = torch.randn(2, m_ar.prefix_len + m_ar.L, 16)
    with torch.no_grad():
        diff = float((m_ar(x) - m_noar(x)).abs().max())
    assert diff > 1e-3

