from types import SimpleNamespace

import torch
import torch.nn as nn

from small_model_foundry.vlm_clip.clip import CLIP, compute_clip_loss
from small_model_foundry.vlm_clip.generate_qa import extract_frame_info


class _DummyVisionEncoder(nn.Module):
    def __init__(self, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.proj = nn.Linear(3, hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        # Flatten H*W tokens from (B, C, H, W).
        tokens = pixel_values.flatten(2).transpose(1, 2)
        return SimpleNamespace(last_hidden_state=self.proj(tokens))


class _DummyTextEncoder(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embed = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> SimpleNamespace:
        del attention_mask
        return SimpleNamespace(last_hidden_state=self.embed(input_ids))


def test_clip_embeddings_loss_and_backward() -> None:
    torch.manual_seed(0)
    model = CLIP(_DummyVisionEncoder(), _DummyTextEncoder(), proj_dim=8)
    images = torch.randn(4, 3, 2, 2)
    input_ids = torch.randint(0, 32, (4, 5))
    attention_mask = torch.ones(4, 5, dtype=torch.long)

    outputs = model(images, input_ids, attention_mask)
    img_emb, txt_emb, scale = outputs
    assert img_emb.shape == (4, 8)
    assert txt_emb.shape == (4, 8)
    assert torch.allclose(img_emb.norm(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(txt_emb.norm(dim=-1), torch.ones(4), atol=1e-5)
    assert float(scale.item()) > 0.0

    loss = compute_clip_loss(outputs, labels=input_ids)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.vision_projection.weight.grad is not None
    assert model.text_projection.weight.grad is not None


def test_extract_frame_info_parses_hex_frame_and_view() -> None:
    frame_id, view_idx = extract_frame_info("data/0001a_03_im.png")
    assert frame_id == 0x1A
    assert view_idx == 3
    assert extract_frame_info("unexpected.png") == (0, 0)
