import torch

from small_model_foundry.quantization.bignet import BIGNET_DIM
from small_model_foundry.quantization.half_precision import HalfLinear
from small_model_foundry.quantization.lora import LoRALinear
from small_model_foundry.quantization.low_precision import (
    Linear4Bit,
    block_dequantize_4bit,
    block_quantize_4bit,
)
from small_model_foundry.quantization.qlora import QLoRALinear


def test_block_quantize_4bit_roundtrip_and_packing() -> None:
    torch.manual_seed(0)
    x = torch.randn(256, dtype=torch.float32)
    q4, scales = block_quantize_4bit(x, group_size=16)

    assert q4.shape == (16, 8)
    assert q4.dtype == torch.int8
    assert scales.shape == (16, 1)
    assert scales.dtype == torch.float16

    reconstructed = block_dequantize_4bit(q4, scales)
    assert reconstructed.shape == x.shape
    max_err = (reconstructed - x).abs().max().item()
    assert max_err < 0.25


def test_linear4bit_quantizes_fp32_checkpoint_and_preserves_input_grad() -> None:
    torch.manual_seed(1)
    ref = torch.nn.Linear(BIGNET_DIM, BIGNET_DIM, bias=True)
    layer = Linear4Bit(BIGNET_DIM, BIGNET_DIM, bias=True, group_size=16)
    layer.load_state_dict(ref.state_dict(), strict=True)

    x = torch.randn(2, BIGNET_DIM, requires_grad=True)
    out = layer(x)
    assert out.shape == (2, BIGNET_DIM)
    assert torch.isfinite(out).all()
    out.pow(2).mean().backward()
    assert x.grad is not None and x.grad.abs().sum().item() > 0.0


def test_half_lora_and_qlora_freeze_base_and_route_gradients() -> None:
    torch.manual_seed(2)
    ref = torch.nn.Linear(64, 64, bias=True)

    half = HalfLinear(64, 64, bias=True)
    half.load_state_dict(ref.state_dict(), strict=True)
    assert not half.weight.requires_grad
    xh = torch.randn(3, 64, requires_grad=True)
    yh = half(xh)
    yh.sum().backward()
    assert xh.grad is not None and xh.grad.abs().sum().item() > 0.0

    lora = LoRALinear(64, 64, lora_dim=8, bias=True)
    lora.load_state_dict(ref.state_dict(), strict=False)
    assert not lora.weight.requires_grad
    assert lora.lora_a.weight.requires_grad and lora.lora_b.weight.requires_grad
    # Zero-initialized lora_b means initial output matches the frozen base layer.
    assert torch.allclose(lora(xh.detach()), half(xh.detach()), atol=1e-4)

    qlora = QLoRALinear(64, 64, lora_dim=8, group_size=16, bias=True)
    qlora.load_state_dict(ref.state_dict(), strict=False)
    assert qlora.lora_a.weight.requires_grad and qlora.lora_b.weight.requires_grad
    xq = torch.randn(3, 64, requires_grad=True)
    yq = qlora(xq)
    yq.pow(2).mean().backward()
    assert xq.grad is not None and xq.grad.abs().sum().item() > 0.0
    assert qlora.lora_b.weight.grad is not None and qlora.lora_b.weight.grad.abs().sum().item() > 0.0
