import abc

import torch


def load() -> torch.nn.Module:
    from pathlib import Path

    model_name = "AutoregressiveModel"
    model_path = Path(__file__).parent / f"{model_name}.pth"
    print(f"Loading {model_name} from {model_path}")
    return torch.load(model_path, weights_only=False)


class Autoregressive(abc.ABC):
    """Abstract base class for autoregressive spatial token models."""

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Take an integer token tensor x (B, h, w) and return next-token logits
        (B, h, w, n_token) under a strict causal ordering in raster-scan order.
        """

    def generate(self, B: int = 1, h: int = 20, w: int = 30, device=None) -> torch.Tensor:  # noqa
        """
        Use your generative model to produce B new token images of size (B, h, w) and type (int/long).
        """


class AutoregressiveModel(torch.nn.Module, Autoregressive):
    """
    Causal Transformer over flattened patch tokens (n_tokens = 2**codebook_bits).
    Shifts embedded inputs right by one position with a learned start token.
    """

    def __init__(self, d_latent: int = 128, n_tokens: int = 2**10):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_latent = d_latent
        self.max_len = 1024

        self.embedding = torch.nn.Embedding(n_tokens, d_latent)
        self.start = torch.nn.Parameter(torch.zeros(1, 1, d_latent))
        self.position = torch.nn.Embedding(self.max_len, d_latent)

        layer = torch.nn.TransformerEncoderLayer(
            d_model=d_latent,
            nhead=4,
            dim_feedforward=4 * d_latent,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = torch.nn.TransformerEncoder(layer, num_layers=4)
        self.output = torch.nn.Linear(d_latent, n_tokens)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        B, h, w = x.shape
        seq_len = h * w
        if seq_len > self.max_len:
            raise ValueError("sequence is longer than this simple model expects")

        x_flat = x.long().view(B, seq_len)
        emb = self.embedding(x_flat)

        first = self.start.expand(B, 1, self.d_latent)
        emb = torch.cat([first, emb[:, :-1]], dim=1)

        pos = torch.arange(seq_len, device=x.device)
        emb = emb + self.position(pos)[None, :, :]

        mask = torch.nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        out = self.transformer(emb, mask=mask)
        out = self.output(out)
        return out.view(B, h, w, self.n_tokens), {}

    def generate(self, B: int = 1, h: int = 30, w: int = 20, device=None) -> torch.Tensor:  # noqa
        if device is None:
            device = next(self.parameters()).device

        was_training = self.training
        self.eval()

        x = torch.zeros(B, h * w, dtype=torch.long, device=device)
        with torch.no_grad():
            for i in range(h * w):
                logits, _ = self.forward(x.view(B, h, w))
                logits = logits.view(B, h * w, self.n_tokens)[:, i]
                probs = torch.softmax(logits, dim=-1)
                x[:, i] = torch.multinomial(probs, 1).squeeze(-1)

        if was_training:
            self.train()
        return x.view(B, h, w)
