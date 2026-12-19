import json
from pathlib import Path

from .generate_qa import draw_detections, extract_frame_info, extract_kart_objects, extract_track_info


def generate_caption(info_path: str, view_index: int, img_width: int = 150, img_height: int = 100) -> list:
    """
    Generate caption for a specific view.
    """
    # 1. Ego car
    # {kart_name} is the ego car.

    # 2. Counting
    # There are {num_karts} karts in the scenario.

    # 3. Track name
    # The track is {track_name}.

    # 4. Relative position
    # {kart_name} is {position} of the ego car.

    karts = extract_kart_objects(info_path, view_index, img_width, img_height)
    if not karts:
        return []

    ego = next(kart for kart in karts if kart["is_center_kart"])
    captions = [
        f"{ego['kart_name']} is the ego car.",
        f"There are {len(karts)} karts in the scene.",
        f"The track is {extract_track_info(info_path)}.",
    ]

    for kart in karts:
        if kart["is_center_kart"]:
            continue

        name = kart["kart_name"]
        if kart["center"][0] < ego["center"][0]:
            captions.append(f"{name} is left of the ego car.")
        else:
            captions.append(f"{name} is right of the ego car.")

        if kart["center"][1] < ego["center"][1]:
            captions.append(f"{name} is in front of the ego car.")
        else:
            captions.append(f"{name} is behind the ego car.")

    return captions


def generate_dataset(data_dir: str = "supertux_data", split: str = "train", output_file: str | None = None):
    """Generate image-caption pairs for one dataset split."""
    split_dir = Path(data_dir) / split
    info_files = sorted(split_dir.glob("*_info.json"))
    all_captions = []

    from tqdm import tqdm

    for info_path in tqdm(info_files, desc=f"Generating {split} captions"):
        with open(info_path) as f:
            number_of_views = len(json.load(f)["detections"])

        base_name = info_path.stem.replace("_info", "")
        for view_index in range(number_of_views):
            image_file = f"{split}/{base_name}_{view_index:02d}_im.jpg"
            for caption in generate_caption(str(info_path), view_index):
                all_captions.append({"image_file": image_file, "caption": caption})

    save_path = Path(output_file) if output_file else split_dir / "generated_captions.json"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(all_captions, f)

    print(f"Saved {len(all_captions)} captions to {save_path}")


def validate_dataset(
    data_dir: str = "supertux_data",
    reference_file: str = "data/valid/all_mc_qas.json",
):
    """Check whether each validation image's reference caption was generated."""
    generated_file = Path(data_dir) / "valid" / "generated_captions.json"
    generate_dataset(data_dir, "valid", str(generated_file))

    with open(generated_file) as f:
        generated = json.load(f)
    with open(reference_file) as f:
        reference = json.load(f)

    captions_by_image = {}
    for item in generated:
        captions_by_image.setdefault(item["image_file"], set()).add(item["caption"])

    matches = 0
    for item in reference:
        correct_caption = item["candidates"][item["correct_index"]]
        matches += correct_caption in captions_by_image.get(item["image_file"], set())
    print(f"Validation matches: {matches}/{len(reference)}")


def check_caption(info_file: str, view_index: int):
    captions = generate_caption(info_file, view_index)

    print("\nCaption:")
    print("-" * 50)
    for i, caption in enumerate(captions):
        print(f"{i + 1}. {caption}")
        print("-" * 50)

    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    annotated_image = draw_detections(str(image_file), info_file)

    from matplotlib import pyplot as plt

    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_captions.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""


def main():
    import fire

    fire.Fire({"check": check_caption, "generate": generate_dataset, "validate": validate_dataset})


if __name__ == "__main__":
    main()
