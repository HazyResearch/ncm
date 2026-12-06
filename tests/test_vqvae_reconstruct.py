import torch
from omegaconf import OmegaConf

from models.vqvae import VQVAE


def test_vqvae_reconstruct_matches_forward_logits():
    torch.manual_seed(0)
    vq_cfg = OmegaConf.create({
        "clss": "multiscale_residual_vector_quantizer",
        "decay": 0.99,
        "commitment_cost": 0.25,
        "levels": {"use_manual_levels": True, "manual_levels": [2, 4]},
    })
    model = VQVAE(
        in_vocab_size=32,
        context_length=4,
        compression_factor=1,
        embed_dim=16,
        vqvae_vocab_size=[16, 16],
        n_layers=2,
        dec_layers=1,
        dropout=0.0,
        vector_quantizer_config=vq_cfg,
    ).eval()
    x = torch.randint(0, 32, (2, 4))
    recon_logits = model.reconstruct(x)
    with torch.no_grad():
        fwd_logits, *_ = model(x)
    assert recon_logits.shape == (2, 4, 32)
    assert torch.allclose(recon_logits, fwd_logits, atol=1e-6)
