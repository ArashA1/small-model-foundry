import json
from pathlib import Path

from tqdm import tqdm

from .cot import CoTModel
from .data import Dataset, is_answer_valid


def generate_dataset(
    output_json: str = "data/rft.json",
    oversample: int = 10,
    temperature: float = 0.6,
    max_attempts: int = 2,
):
    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    accepted = []
    if output_path.exists():
        with output_path.open() as f:
            accepted = json.load(f)
    completed_questions = {item[0] for item in accepted}

    data = Dataset("train")
    model = CoTModel(checkpoint="HuggingFaceTB/SmolLM2-1.7B-Instruct")

    try:
        for question, correct_answer in tqdm(data, desc="Generating RFT examples"):
            if question in completed_questions:
                continue

            chosen = None
            prompt = model.format_prompt(question)
            # Rejection sampling over candidate reasoning traces (Yuan et al., arXiv:2308.01825).
            for _ in range(int(max_attempts)):
                candidates = model.batched_generate(
                    [prompt],
                    num_return_sequences=int(oversample),
                    temperature=float(temperature),
                )[0]
                valid = [
                    candidate.strip()
                    for candidate in candidates
                    if is_answer_valid(model.parse_answer(candidate), correct_answer)
                ]
                if valid:
                    reasoned = [candidate for candidate in valid if len(candidate.split("<answer>")[0].split()) >= 4]
                    chosen = min(reasoned or valid, key=len)
                    break

             # Rejection sampling over candidate reasoning traces (Yuan et al., arXiv:2308.01825).
            if chosen is not None:
                accepted.append([question, correct_answer, chosen])
                completed_questions.add(question)
                with output_path.open("w") as f:
                    json.dump(accepted, f, indent=2)
    finally:
        with output_path.open("w") as f:
            json.dump(accepted, f, indent=2)
    print(f"Saved {len(accepted)} accepted examples to {output_path}")
    return len(accepted)


if __name__ == "__main__":
    from fire import Fire

    Fire(generate_dataset)
