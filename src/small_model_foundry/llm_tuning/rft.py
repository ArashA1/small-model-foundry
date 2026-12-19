from .base_llm import BaseLLM
from .data import Dataset
from .sft import test_model, train_adapter


def load() -> BaseLLM:
    from pathlib import Path

    from peft import PeftModel

    model_name = "rft_model"
    model_path = Path(__file__).parent / model_name

    llm = BaseLLM()
    llm.model = PeftModel.from_pretrained(llm.model, model_path).to(llm.device)
    llm.model.eval()

    return llm


def train_model(
    output_dir: str | None = None,
    **kwargs,
):
    from pathlib import Path

    if output_dir is None:
        output_dir = str(Path(__file__).parent / "rft_model")

    def format_rft_example(question: str, answer: float, reasoning: str) -> dict[str, str]:
        return {"question": question, "answer": reasoning.strip()}

    # Rejection-sampling fine-tuning dataset (Yuan et al., arXiv:2308.01825).
    data = Dataset("rft")
    return train_adapter(output_dir, data, format_rft_example, rank=8, **kwargs)


if __name__ == "__main__":
    from fire import Fire

    Fire({"train": train_model, "test": test_model, "load": load})
