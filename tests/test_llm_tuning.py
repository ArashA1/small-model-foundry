import math

from small_model_foundry.llm_tuning.base_llm import BaseLLM
from small_model_foundry.llm_tuning.data import is_answer_valid
from small_model_foundry.llm_tuning.sft import format_example, tokenize


class _WhitespaceTokenizer:
    eos_token = "<eos>"
    padding_side = "left"
    pad_token = None

    def __call__(
        self,
        text: str,
        padding: str | None = None,
        truncation: bool = False,
        max_length: int = 128,
    ) -> dict[str, list[int]]:
        tokens = [abs(hash(tok)) % 1000 + 1 for tok in text.split()]
        mask = [1] * len(tokens)
        if truncation:
            tokens = tokens[:max_length]
            mask = mask[:max_length]
        if padding == "max_length":
            pad = max_length - len(tokens)
            tokens += [0] * pad
            mask += [0] * pad
        return {"input_ids": tokens, "attention_mask": mask}


def test_parse_answer_and_relative_tolerance() -> None:
    llm = BaseLLM.__new__(BaseLLM)
    assert llm.parse_answer("6 * 1000 = 6000. <answer>6000</answer>") == 6000.0
    assert llm.parse_answer("Result: <answer>3.1415</answer>") == 3.1415
    assert math.isnan(llm.parse_answer("no answer tag here"))

    assert is_answer_valid(6000.0, 6000.0)
    assert is_answer_valid(102.0, 100.0, relative_tolerance=0.05)
    assert not is_answer_valid(120.0, 100.0, relative_tolerance=0.05)


def test_sft_tokenize_masks_prompt_and_padding() -> None:
    tokenizer = _WhitespaceTokenizer()
    formatted = format_example("How many grams per 6 kg?", "6000")
    assert formatted["answer"] == "<answer>6000</answer>"

    encoded = tokenize(tokenizer, formatted["question"], formatted["answer"])
    q_len = len(tokenizer(formatted["question"])["input_ids"])
    assert len(encoded["labels"]) == 128
    assert all(label == -100 for label in encoded["labels"][:q_len])
    assert any(label != -100 for label in encoded["labels"][q_len:])
    for label, mask in zip(encoded["labels"], encoded["attention_mask"], strict=True):
        if mask == 0:
            assert label == -100
