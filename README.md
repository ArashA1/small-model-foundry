# Small Model Foundry

[![CI](https://github.com/ArashA1/small-model-foundry/actions/workflows/ci.yml/badge.svg)](https://github.com/ArashA1/small-model-foundry/actions/workflows/ci.yml)

Four PyTorch implementations covering parameter-efficient quantization, tokenized autoregressive image generation, LLM fine-tuning, and vision-language contrastive learning.

## Source Modules

| Module | Implementation |
|---|---|
| [`src/small_model_foundry/quantization/`](src/small_model_foundry/quantization) | FP16 `HalfLinear`, packed group-wise 4-bit `Linear4Bit` (`block_quantize_4bit` / `block_dequantize_4bit` + `load_state_dict` pre-hook), frozen-base `LoRALinear`, and `QLoRALinear` with FP32 adapters. |
| [`src/small_model_foundry/generative/`](src/small_model_foundry/generative) | Convolutional `PatchAutoEncoder`, L2-normalized binary spherical quantization (`BSQ`) with straight-through estimator and integer token packing, and a causal masked `AutoregressiveModel` Transformer with ancestral sampling. |
| [`src/small_model_foundry/llm_tuning/`](src/small_model_foundry/llm_tuning) | Chain-of-thought prompting (`cot.py`), rejection-sampling trace generation (`datagen.py`), supervised fine-tuning with prompt masking (`sft.py`), rejection fine-tuning (`rft.py`), and `<answer>` tag evaluation utilities. |
| [`src/small_model_foundry/vlm_clip/`](src/small_model_foundry/vlm_clip) | `CLIP` dual-encoder projection with symmetric InfoNCE loss (`compute_clip_loss`), LoRA fine-tuning scripts, and spatial/counting QA & caption generation from frame annotations. |
| [`tests/`](tests) | CPU `pytest` suite covering quantization error bounds, frozen-base gradient flow, BSQ token bijection, strict autoregressive causality, SFT label masking, and CLIP contrastive loss. |

Datasets and pre-trained checkpoints are excluded from Git. The full Hugging Face training scripts under `llm_tuning/` and `vlm_clip/` require the optional `[llm]` dependency extra and GPU hardware.

## Setup and Verification

Requires Python 3.12 and `uv`. Core dependencies use the CPU-only PyTorch wheel index on Linux CI.

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked pytest -v
```

To install optional LLM/VLM fine-tuning dependencies:

```sh
uv sync --extra llm
```

## Recorded Image Generation Samples

Saved outputs from three autoregressive generation variants trained on BSQ-encoded patch tokens (three samples per variant).

![Nine sampled images from three autoregressive generation variants](media/samples.png)
