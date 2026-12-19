from .base_llm import BaseLLM
from .data import Dataset, benchmark


def load() -> BaseLLM:
    from pathlib import Path

    from peft import PeftModel

    model_name = "sft_model"
    model_path = Path(__file__).parent / model_name

    llm = BaseLLM()
    llm.model = PeftModel.from_pretrained(llm.model, model_path).to(llm.device)
    llm.model.eval()

    return llm


def tokenize(tokenizer, question: str, answer: str):

    full_text = f"{question} {answer}{tokenizer.eos_token}"

    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token
    full = tokenizer(full_text, padding="max_length", truncation=True, max_length=128)

    input_ids = full["input_ids"]
    question_len = len(tokenizer(question)["input_ids"])

    # Create labels: mask out the prompt part
    labels = [-100] * question_len + input_ids[question_len:]

    for i in range(len(labels)):
        if full["attention_mask"][i] == 0:
            labels[i] = -100

    full["labels"] = labels
    return full


def format_example(prompt: str, answer: str) -> dict[str, str]:

    rounded_answer = f"{float(answer):.6g}"
    return {"question": prompt, "answer": f"<answer>{rounded_answer}</answer>"}


class TokenizedDataset:
    def __init__(self, tokenizer, data: Dataset, format_fn):
        self.format_fn = format_fn
        self.tokenizer = tokenizer
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        formated_data = self.format_fn(*self.data[idx])
        return tokenize(self.tokenizer, **formated_data)


def train_model(
    output_dir: str | None = None,
    **kwargs,
):
    if output_dir is None:
        from pathlib import Path

        output_dir = str(Path(__file__).parent / "sft_model")

    data = Dataset("train")
    return train_adapter(output_dir, data, format_example, rank=4, **kwargs)


def train_adapter(output_dir: str, data: Dataset, format_fn, rank: int = 4, **kwargs):
    """Shared LoRA training code used by both SFT and RFT."""
    from pathlib import Path

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, default_data_collator

    llm = BaseLLM()
    config = LoraConfig(
        r=int(rank),
        lora_alpha=int(rank) * 4,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    llm.model = get_peft_model(llm.model, config)
    llm.model.enable_input_require_grads()
    llm.model.config.use_cache = False
    llm.model.print_trainable_parameters()

    output_path = Path(output_dir)
    output_path = output_path.resolve()
    project_dir = output_path.parent
    run_dir = project_dir / "training_runs" / output_path.name
    epochs = float(kwargs.pop("num_train_epochs", 5))
    batch_size = int(kwargs.pop("per_device_train_batch_size", 32)) 
    learning_rate = float(kwargs.pop("learning_rate", 5e-4))
    logging_steps = int(kwargs.pop("logging_steps", 10))

    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=str(run_dir),
        logging_dir=str(run_dir),
        report_to="tensorboard",
        logging_steps=logging_steps,
        save_strategy="no",
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.05,
        weight_decay=0.01,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=use_cuda and not use_bf16,
        bf16=use_bf16,
        remove_unused_columns=False,
        **kwargs,
    )
    trainer = Trainer(
        model=llm.model,
        args=args,
        train_dataset=TokenizedDataset(llm.tokenizer, data, format_fn),
        data_collator=default_data_collator,
        processing_class=llm.tokenizer,
    )
    trainer.train()
    llm.model.save_pretrained(output_path, save_embedding_layers=False)
    return str(output_path)


def test_model(ckpt_path: str):
    testset = Dataset("valid")
    llm = BaseLLM()

    from peft import PeftModel

    llm.model = PeftModel.from_pretrained(llm.model, ckpt_path).to(llm.device)

    benchmark_result = benchmark(llm, testset, 100)
    print(f"{benchmark_result.accuracy=}  {benchmark_result.answer_rate=}")


if __name__ == "__main__":
    from fire import Fire

    Fire({"train": train_model, "test": test_model, "load": load})
