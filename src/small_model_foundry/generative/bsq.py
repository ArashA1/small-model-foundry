import abc

import torch
import torch.nn.functional as F

from .ae import PatchAutoEncoder


def load() -> torch.nn.Module:
    from pathlib import Path

    model_name = "BSQPatchAutoEncoder"
    model_path = Path(__file__).parent / f"{model_name}.pth"
    print(f"Loading {model_name} from {model_path}")
    return torch.load(model_path, weights_only=False)


def diff_sign(x: torch.Tensor) -> torch.Tensor:
    """
    A differentiable sign function using the straight-through estimator.
    Returns -1 for negative values and 1 for non-negative values.
    """
    sign = 2 * (x >= 0).float() - 1
    return x + (sign - x).detach()


class Tokenizer(abc.ABC):
    """Abstract base class for spatial image tokenizers."""

    @abc.abstractmethod
    def encode_index(self, x: torch.Tensor) -> torch.Tensor:
        """
        Tokenize an image tensor of shape (B, H, W, C) into
        an integer tensor of shape (B, h, w) where h * patch_size = H and w * patch_size = W
        """

    @abc.abstractmethod
    def decode_index(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decode a tokenized image into an image tensor.
        """


class BSQ(torch.nn.Module):
    def __init__(self, codebook_bits: int, embedding_dim: int):
        super().__init__()
        self._codebook_bits = codebook_bits
        self.down = torch.nn.Linear(embedding_dim, codebook_bits)
        self.up = torch.nn.Linear(codebook_bits, embedding_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project into codebook_bits, L2-normalize, and apply straight-through sign."""
        x = self.down(x)
        x = F.normalize(x, p=2, dim=-1)
        return diff_sign(x)

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """Project binary spherical codes back to embedding_dim."""
        return self.up(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def encode_index(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run BQS and encode the input tensor x into a set of integer tokens
        """
        return self._code_to_index(self.encode(x))

    def decode_index(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decode a set of integer tokens into an image.
        """
        return self.decode(self._index_to_code(x))

    def _code_to_index(self, x: torch.Tensor) -> torch.Tensor:
        x = (x >= 0).int()
        powers = 2 ** torch.arange(x.size(-1), device=x.device)
        return (x * powers).sum(dim=-1).long()

    def _index_to_code(self, x: torch.Tensor) -> torch.Tensor:
        powers = 2 ** torch.arange(self._codebook_bits, device=x.device)
        bits = torch.remainder(torch.div(x[..., None].long(), powers, rounding_mode="floor"), 2)
        return 2 * bits.float() - 1


class BSQPatchAutoEncoder(PatchAutoEncoder, Tokenizer):
    """PatchAutoEncoder paired with a Binary Spherical Quantization bottleneck."""

    def __init__(self, patch_size: int = 5, latent_dim: int = 128, codebook_bits: int = 10):
        super().__init__(patch_size=patch_size, latent_dim=latent_dim)
        self.codebook_bits = codebook_bits
        self.bsq = BSQ(codebook_bits, latent_dim)

    def encode_index(self, x: torch.Tensor) -> torch.Tensor:
        return self.bsq.encode_index(super().encode(x))

    def decode_index(self, x: torch.Tensor) -> torch.Tensor:
        return super().decode(self.bsq.decode_index(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.bsq.encode(super().encode(x))

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return super().decode(self.bsq.decode(x))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the reconstructed image and auxiliary metrics dictionary."""
        z = super().encode(x)
        z = self.bsq(z)
        x_hat = super().decode(z)
        return x_hat, {}
