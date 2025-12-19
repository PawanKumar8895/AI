"""
Inference script for the cat vs dog classifier.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from src.data_utils import get_eval_transform
from src.model import SimpleCNN


def load_model(checkpoint_path: str, device: torch.device) -> tuple[SimpleCNN, list[str], int]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names: list[str] = checkpoint["class_names"]
    image_size: int = checkpoint.get("image_size", 224)
    model = SimpleCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, class_names, image_size


def predict_image(
    model: SimpleCNN,
    image_path: str,
    transform,
    device: torch.device,
    class_names: list[str],
) -> tuple[str, float]:
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        conf, pred_idx = probs.max(dim=1)
    return class_names[pred_idx.item()], conf.item()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict if an image is a cat or a dog.")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the trained model checkpoint (.pt).",
    )
    parser.add_argument(
        "images",
        nargs="+",
        help="One or more image paths to classify.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device used for inference.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model, class_names, image_size = load_model(args.checkpoint, device)
    transform = get_eval_transform(image_size=image_size)

    for image_path in args.images:
        path = Path(image_path)
        if not path.exists():
            print(f"[WARN] {image_path} does not exist, skipping.")
            continue
        label, confidence = predict_image(model, image_path, transform, device, class_names)
        print(f"{path.name}: {label} ({confidence*100:.2f}% confidence)")


if __name__ == "__main__":
    main()
