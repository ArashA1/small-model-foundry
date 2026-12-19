from pathlib import Path
from typing import cast

import numpy as np
import torch
from PIL import Image

from .autoregressive import Autoregressive
from .bsq import Tokenizer


class Compressor:
    def __init__(self, tokenizer: Tokenizer, autoregressive: Autoregressive):
        super().__init__()
        self.tokenizer = tokenizer
        self.autoregressive = autoregressive
        self.precision = 12
        self.total = 1 << self.precision
        self.n_tokens = 1024

    class _BitWriter:
        def __init__(self):
            self.data = bytearray()
            self.cur = 0
            self.used = 0

        def write(self, bit: int):
            self.cur = (self.cur << 1) | int(bit)
            self.used += 1
            if self.used == 8:
                self.data.append(self.cur)
                self.cur = 0
                self.used = 0

        def finish(self) -> bytes:
            if self.used:
                self.data.append(self.cur << (8 - self.used))
            return bytes(self.data)

    class _BitReader:
        def __init__(self, data: bytes):
            self.data = data
            self.idx = 0
            self.bit = 0

        def read(self) -> int:
            if self.idx >= len(self.data):
                return 0
            val = (self.data[self.idx] >> (7 - self.bit)) & 1
            self.bit += 1
            if self.bit == 8:
                self.bit = 0
                self.idx += 1
            return val

    def _cdf(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits.float(), dim=-1).detach().cpu()
        scaled = probs * (self.total - self.n_tokens)
        freq = torch.floor(scaled).long() + 1
        left = self.total - int(freq.sum().item())
        if left > 0:
            frac = scaled - torch.floor(scaled)
            add_idx = torch.topk(frac, left).indices
            freq[add_idx] += 1
        return torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(freq, dim=0)])

    def _finish_pending(self, writer: _BitWriter, bit: int, pending: int):
        writer.write(bit)
        for _ in range(pending):
            writer.write(1 - bit)

    def compress(self, x: torch.Tensor) -> bytes:
        """
        Compress the image into a torch.uint8 bytes stream (1D tensor).

        Use arithmetic coding.
        """
        self.tokenizer.eval()
        self.autoregressive.eval()

        with torch.no_grad():
            tokens = self.tokenizer.encode_index(x).long()
            if tokens.dim() == 3:
                tokens = tokens[0]
            h, w = tokens.shape
            logits, _ = self.autoregressive(tokens[None])
            logits = logits.reshape(h * w, -1)

        flat = tokens.reshape(-1).detach().cpu().tolist()
        low = 0
        high = (1 << 32) - 1
        half = 1 << 31
        quarter = 1 << 30
        three_quarter = 3 * quarter
        pending = 0
        writer = self._BitWriter()

        for i, token in enumerate(flat):
            cdf = self._cdf(logits[i])
            sym_low = int(cdf[token].item())
            sym_high = int(cdf[token + 1].item())

            span = high - low + 1
            high = low + (span * sym_high) // self.total - 1
            low = low + (span * sym_low) // self.total

            while True:
                if high < half:
                    self._finish_pending(writer, 0, pending)
                    pending = 0
                elif low >= half:
                    self._finish_pending(writer, 1, pending)
                    pending = 0
                    low -= half
                    high -= half
                elif low >= quarter and high < three_quarter:
                    pending += 1
                    low -= quarter
                    high -= quarter
                else:
                    break
                low = low * 2
                high = high * 2 + 1

        pending += 1
        if low < quarter:
            self._finish_pending(writer, 0, pending)
        else:
            self._finish_pending(writer, 1, pending)

        header = b"ARC0" + h.to_bytes(2, "little") + w.to_bytes(2, "little")
        return header + writer.finish()

    def decompress(self, x: bytes) -> torch.Tensor:
        """
        Decompress a tensor into a PIL image.
        You may assume the output image is 150 x 100 pixels.
        """
        self.tokenizer.eval()
        self.autoregressive.eval()

        if x[:4] != b"ARC0":
            raise ValueError("bad compressed image")

        h = int.from_bytes(x[4:6], "little")
        w = int.from_bytes(x[6:8], "little")
        device = next(self.tokenizer.parameters()).device
        tokens = torch.zeros(h * w, dtype=torch.long, device=device)

        low = 0
        high = (1 << 32) - 1
        half = 1 << 31
        quarter = 1 << 30
        three_quarter = 3 * quarter
        reader = self._BitReader(x[8:])
        value = 0
        for _ in range(32):
            value = value * 2 + reader.read()

        with torch.no_grad():
            for i in range(h * w):
                cur = tokens.view(1, h, w)
                logits, _ = self.autoregressive(cur)
                cdf = self._cdf(logits.view(h * w, -1)[i])

                span = high - low + 1
                scaled = ((value - low + 1) * self.total - 1) // span
                token = int(torch.searchsorted(cdf, torch.tensor(scaled + 1), right=False).item() - 1)
                token = max(0, min(self.n_tokens - 1, token))
                tokens[i] = token

                sym_low = int(cdf[token].item())
                sym_high = int(cdf[token + 1].item())
                high = low + (span * sym_high) // self.total - 1
                low = low + (span * sym_low) // self.total

                while True:
                    if high < half:
                        pass
                    elif low >= half:
                        value -= half
                        low -= half
                        high -= half
                    elif low >= quarter and high < three_quarter:
                        value -= quarter
                        low -= quarter
                        high -= quarter
                    else:
                        break
                    low = low * 2
                    high = high * 2 + 1
                    value = value * 2 + reader.read()

            return self.tokenizer.decode_index(tokens.view(h, w))


def compress(tokenizer: Path, autoregressive: Path, image: Path, compressed_image: Path):
    """
    Compress images using a pre-trained model.

    tokenizer: Path to the tokenizer model.
    autoregressive: Path to the autoregressive model.
    images: Path to the image to compress.
    compressed_image: Path to save the compressed image tensor.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tk_model = cast(Tokenizer, torch.load(tokenizer, weights_only=False).to(device))
    ar_model = cast(Autoregressive, torch.load(autoregressive, weights_only=False).to(device))
    cmp = Compressor(tk_model, ar_model)

    x = torch.tensor(np.array(Image.open(image)), dtype=torch.uint8, device=device)
    cmp_img = cmp.compress(x.float() / 255.0 - 0.5)
    with open(compressed_image, "wb") as f:
        f.write(cmp_img)


def decompress(tokenizer: Path, autoregressive: Path, compressed_image: Path, image: Path):
    """
    Decompress images using a pre-trained model.

    tokenizer: Path to the tokenizer model.
    autoregressive: Path to the autoregressive model.
    compressed_image: Path to the compressed image tensor.
    images: Path to save the image to compress.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tk_model = cast(Tokenizer, torch.load(tokenizer, weights_only=False).to(device))
    ar_model = cast(Autoregressive, torch.load(autoregressive, weights_only=False).to(device))
    cmp = Compressor(tk_model, ar_model)

    with open(compressed_image, "rb") as f:
        cmp_img = f.read()

    x = cmp.decompress(cmp_img)
    img = Image.fromarray(((x + 0.5) * 255.0).clamp(min=0, max=255).byte().cpu().numpy())
    img.save(image)


if __name__ == "__main__":
    from fire import Fire

    Fire({"compress": compress, "decompress": decompress})
