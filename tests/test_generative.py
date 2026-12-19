import torch

from small_model_foundry.generative.ae import PatchAutoEncoder
from small_model_foundry.generative.autoregressive import AutoregressiveModel
from small_model_foundry.generative.bsq import BSQ, diff_sign


def test_patch_autoencoder_roundtrip_shape_and_grad() -> None:
    ae = PatchAutoEncoder(patch_size=5, latent_dim=16, bottleneck=8)
    x = torch.randn(2, 20, 30, 3)
    recon, aux = ae(x)
    assert recon.shape == x.shape
    assert aux == {}
    recon.pow(2).mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in ae.parameters())


def test_bsq_straight_through_estimator_and_token_bijection() -> None:
    x = torch.randn(2, 4, 5, 8, requires_grad=True)
    signed = diff_sign(x)
    assert torch.all((signed == 1.0) | (signed == -1.0))
    signed.sum().backward()
    assert x.grad is not None and torch.equal(x.grad, torch.ones_like(x))

    bsq = BSQ(codebook_bits=6, embedding_dim=12)
    z = torch.randn(2, 4, 5, 12)
    indices = bsq.encode_index(z)
    assert indices.shape == (2, 4, 5)
    assert indices.dtype == torch.long
    assert int(indices.min().item()) >= 0
    assert int(indices.max().item()) < 2**6

    codes = bsq._index_to_code(indices)
    assert torch.equal(bsq._code_to_index(codes), indices)


def test_autoregressive_model_is_strictly_causal_and_generates() -> None:
    torch.manual_seed(0)
    model = AutoregressiveModel(d_latent=32, n_tokens=16)
    model.eval()

    x_a = torch.randint(0, 16, (2, 4, 4))
    x_b = x_a.clone()
    # Perturb token at flattened position 5 -> (row=1, col=1).
    x_b[:, 1, 1] = (x_b[:, 1, 1] + 1) % 16

    logits_a, _ = model(x_a)
    logits_b, _ = model(x_b)
    assert logits_a.shape == (2, 4, 4, 16)

    flat_a = logits_a.view(2, 16, 16)
    flat_b = logits_b.view(2, 16, 16)
    # All predictions at positions <= 5 must be completely unaffected by token 5.
    assert torch.allclose(flat_a[:, :6, :], flat_b[:, :6, :], atol=1e-6)

    samples = model.generate(B=2, h=2, w=3, device=torch.device("cpu"))
    assert samples.shape == (2, 2, 3)
    assert samples.dtype == torch.long
    assert int(samples.min().item()) >= 0 and int(samples.max().item()) < 16
