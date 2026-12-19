import json
from pathlib import Path

import numpy as np

# Define object type mapping
OBJECT_TYPES = {
    1: "Kart",
    2: "Track Boundary",
    3: "Track Element",
    4: "Special Element 1",
    5: "Special Element 2",
    6: "Special Element 3",
}

# Define colors for different object types (RGB format)
COLORS = {
    1: (0, 255, 0),  # Green for karts
    2: (255, 0, 0),  # Blue for track boundaries
    3: (0, 0, 255),  # Red for track elements
    4: (255, 255, 0),  # Cyan for special elements
    5: (255, 0, 255),  # Magenta for special elements
    6: (0, 255, 255),  # Yellow for special elements
}

# Original image dimensions for the bounding box coordinates
ORIGINAL_WIDTH = 600
ORIGINAL_HEIGHT = 400


def extract_frame_info(image_path: str) -> tuple[int, int]:
    """
    Extract frame ID and view index from image filename.

    Args:
        image_path: Path to the image file

    Returns:
        Tuple of (frame_id, view_index)
    """
    filename = Path(image_path).name
    # Format is typically: XXXXX_YY_im.png where XXXXX is frame_id and YY is view_index
    parts = filename.split("_")
    if len(parts) >= 2:
        frame_id = int(parts[0], 16)  # Convert hex to decimal
        view_index = int(parts[1])
        return frame_id, view_index
    return 0, 0  # Default values if parsing fails


def draw_detections(
    image_path: str, info_path: str, font_scale: float = 0.5, thickness: int = 1, min_box_size: int = 5
) -> np.ndarray:
    """
    Draw detection bounding boxes and labels on the image.

    Args:
        image_path: Path to the image file
        info_path: Path to the corresponding info.json file
        font_scale: Scale of the font for labels
        thickness: Thickness of the bounding box lines
        min_box_size: Minimum size for bounding boxes to be drawn

    Returns:
        The annotated image as a numpy array
    """
    from PIL import Image, ImageDraw

    # Read the image using PIL
    pil_image = Image.open(image_path)
    if pil_image is None:
        raise ValueError(f"Could not read image at {image_path}")

    # Get image dimensions
    img_width, img_height = pil_image.size

    # Create a drawing context
    draw = ImageDraw.Draw(pil_image)

    # Read the info.json file
    with open(info_path) as f:
        info = json.load(f)

    # Extract frame ID and view index from image filename
    _, view_index = extract_frame_info(image_path)

    # Get the correct detection frame based on view index
    if view_index < len(info["detections"]):
        frame_detections = info["detections"][view_index]
    else:
        print(f"Warning: View index {view_index} out of range for detections")
        return np.array(pil_image)

    # Calculate scaling factors
    scale_x = img_width / ORIGINAL_WIDTH
    scale_y = img_height / ORIGINAL_HEIGHT

    # Draw each detection
    for detection in frame_detections:
        class_id, track_id, x1, y1, x2, y2 = detection
        class_id = int(class_id)
        track_id = int(track_id)

        if class_id != 1:
            continue

        # Scale coordinates to fit the current image size
        x1_scaled = int(x1 * scale_x)
        y1_scaled = int(y1 * scale_y)
        x2_scaled = int(x2 * scale_x)
        y2_scaled = int(y2 * scale_y)

        # Skip if bounding box is too small
        if (x2_scaled - x1_scaled) < min_box_size or (y2_scaled - y1_scaled) < min_box_size:
            continue

        if x2_scaled < 0 or x1_scaled > img_width or y2_scaled < 0 or y1_scaled > img_height:
            continue

        # Get color for this object type
        if track_id == 0:
            color = (255, 0, 0)
        else:
            color = COLORS.get(class_id, (255, 255, 255))

        # Draw bounding box using PIL
        draw.rectangle([(x1_scaled, y1_scaled), (x2_scaled, y2_scaled)], outline=color, width=thickness)

    # Convert PIL image to numpy array for matplotlib
    return np.array(pil_image)


def extract_kart_objects(
    info_path: str, view_index: int, img_width: int = 150, img_height: int = 100, min_box_size: int = 5
) -> list:
    """
    Extract kart objects from the info.json file, including their center points and identify the center kart.
    Filters out karts that are out of sight (outside the image boundaries).

    Args:
        info_path: Path to the corresponding info.json file
        view_index: Index of the view to analyze
        img_width: Width of the image (default: 150)
        img_height: Height of the image (default: 100)

    Returns:
        List of kart objects, each containing:
        - instance_id: The track ID of the kart
        - kart_name: The name of the kart
        - center: (x, y) coordinates of the kart's center
        - is_center_kart: Boolean indicating if this is the kart closest to image center
    """

    with open(info_path) as f:
        info = json.load(f)

    if view_index >= len(info["detections"]):
        return []

    scale_x = img_width / ORIGINAL_WIDTH
    scale_y = img_height / ORIGINAL_HEIGHT
    kart_objects = []

    for detection in info["detections"][view_index]:
        class_id, track_id, x1, y1, x2, y2 = detection
        if int(class_id) != 1:
            continue

        # The boxes in the json file use the original 600 x 400 image size.
        x1 = int(x1 * scale_x)
        y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x)
        y2 = int(y2 * scale_y)

        if (x2 - x1) < min_box_size or (y2 - y1) < min_box_size:
            continue
        if x2 < 0 or x1 > img_width or y2 < 0 or y1 > img_height:
            continue

        track_id = int(track_id)
        if track_id < 0 or track_id >= len(info["karts"]):
            continue

        kart_objects.append(
            {
                "instance_id": track_id,
                "kart_name": info["karts"][track_id],
                "center": ((x1 + x2) / 2, (y1 + y2) / 2),
                "is_center_kart": False,
            }
        )

    if kart_objects:
        image_center = (img_width / 2, img_height / 2)
        ego_kart = min(
            kart_objects,
            key=lambda kart: (kart["center"][0] - image_center[0]) ** 2
            + (kart["center"][1] - image_center[1]) ** 2,
        )
        ego_kart["is_center_kart"] = True

    return kart_objects


def extract_track_info(info_path: str) -> str:
    """
    Extract track information from the info.json file.

    Args:
        info_path: Path to the info.json file

    Returns:
        Track name as a string
    """

    with open(info_path) as f:
        return json.load(f)["track"]


def generate_qa_pairs(info_path: str, view_index: int, img_width: int = 150, img_height: int = 100) -> list:
    """
    Generate question-answer pairs for a given view.

    Args:
        info_path: Path to the info.json file
        view_index: Index of the view to analyze
        img_width: Width of the image (default: 150)
        img_height: Height of the image (default: 100)

    Returns:
        List of dictionaries, each containing a question and answer
    """
    # 1. Ego car question
    # What kart is the ego car?

    # 2. Total karts question
    # How many karts are there in the scenario?

    # 3. Track information questions
    # What track is this?

    # 4. Relative position questions for each kart
    # Is {kart_name} to the left or right of the ego car?
    # Is {kart_name} in front of or behind the ego car?
    # Where is {kart_name} relative to the ego car?

    # 5. Counting questions
    # How many karts are to the left of the ego car?
    # How many karts are to the right of the ego car?
    # How many karts are in front of the ego car?
    # How many karts are behind the ego car?

    karts = extract_kart_objects(info_path, view_index, img_width, img_height)
    if not karts:
        return []

    ego = next(kart for kart in karts if kart["is_center_kart"])
    other_karts = [kart for kart in karts if not kart["is_center_kart"]]

    qa_pairs = [
        {"question": "What kart is the ego car?", "answer": ego["kart_name"]},
        {"question": "How many karts are there in the scenario?", "answer": str(len(karts))},
        {"question": "What track is this?", "answer": extract_track_info(info_path)},
    ]

    left_count = 0
    right_count = 0
    front_count = 0
    back_count = 0

    for kart in other_karts:
        horizontal = "left" if kart["center"][0] < ego["center"][0] else "right"
        depth = "front" if kart["center"][1] < ego["center"][1] else "back"

        if horizontal == "left":
            left_count += 1
        else:
            right_count += 1
        if depth == "front":
            front_count += 1
        else:
            back_count += 1

        name = kart["kart_name"]
        qa_pairs.extend(
            [
                {
                    "question": f"Is {name} to the left or right of the ego car?",
                    "answer": horizontal,
                },
                {
                    "question": f"Is {name} in front of or behind the ego car?",
                    "answer": depth,
                },
                {
                    "question": f"Where is {name} relative to the ego car?",
                    "answer": f"{depth} and {horizontal}",
                },
            ]
        )

    qa_pairs.extend(
        [
            {
                "question": "How many karts are to the left of the ego car?",
                "answer": str(left_count),
            },
            {
                "question": "How many karts are to the right of the ego car?",
                "answer": str(right_count),
            },
            {
                "question": "How many karts are in front of the ego car?",
                "answer": str(front_count),
            },
            {
                "question": "How many karts are behind the ego car?",
                "answer": str(back_count),
            },
        ]
    )

    return qa_pairs


def generate_dataset(data_dir: str = "supertux_data", split: str = "train", output_file: str | None = None):
    """Generate all question-answer pairs for one dataset split."""
    split_dir = Path(data_dir) / split
    info_files = sorted(split_dir.glob("*_info.json"))
    all_pairs = []

    from tqdm import tqdm

    for info_path in tqdm(info_files, desc=f"Generating {split} QA pairs"):
        with open(info_path) as f:
            number_of_views = len(json.load(f)["detections"])

        base_name = info_path.stem.replace("_info", "")
        for view_index in range(number_of_views):
            image_file = f"{split}/{base_name}_{view_index:02d}_im.jpg"
            for pair in generate_qa_pairs(str(info_path), view_index):
                all_pairs.append({"image_file": image_file, **pair})

    save_path = Path(output_file) if output_file else split_dir / "generated_qa_pairs.json"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(all_pairs, f)

    print(f"Saved {len(all_pairs)} QA pairs to {save_path}")


def validate_dataset(
    data_dir: str = "supertux_data",
    reference_file: str = "data/valid/balanced_qa_pairs.json",
):
    """Compare generated validation answers against reference QA pairs."""
    generated_file = Path(data_dir) / "valid" / "generated_qa_pairs.json"
    generate_dataset(data_dir, "valid", str(generated_file))

    with open(generated_file) as f:
        generated = json.load(f)
    with open(reference_file) as f:
        reference = json.load(f)

    generated_answers = {(item["image_file"], item["question"]): item["answer"] for item in generated}
    matches = sum(
        generated_answers.get((item["image_file"], item["question"])) == item["answer"] for item in reference
    )
    print(f"Validation matches: {matches}/{len(reference)}")


def check_qa_pairs(info_file: str, view_index: int):
    """
    Check QA pairs for a specific info file and view index.

    Args:
        info_file: Path to the info.json file
        view_index: Index of the view to analyze
    """
    # Find corresponding image file
    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    # Visualize detections
    annotated_image = draw_detections(str(image_file), info_file)

    # Display the image
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()

    # Generate QA pairs
    qa_pairs = generate_qa_pairs(info_file, view_index)

    # Print QA pairs
    print("\nQuestion-Answer Pairs:")
    print("-" * 50)
    for qa in qa_pairs:
        print(f"Q: {qa['question']}")
        print(f"A: {qa['answer']}")
        print("-" * 50)


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_qa.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""


def main():
    import fire

    fire.Fire({"check": check_qa_pairs, "generate": generate_dataset, "validate": validate_dataset})


if __name__ == "__main__":
    main()
