"""
Training script for the cat vs dog classifier.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import torch
from torch import nn, optim
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from src.data_utils import create_dataloaders
from src.model import SimpleCNN


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, class_names = create_dataloaders(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=args.val_split,
        image_size=args.image_size,
    )

    model = SimpleCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    best_val_acc = 0.0
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_file = output_path / "cat_dog_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for images, targets in progress:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            progress.set_postfix(
                loss=epoch_loss / total,
                acc=correct / total,
            )

        scheduler.step()

        val_loss, val_acc = (0.0, 0.0)
        if val_loader:
            val_loss, val_acc = evaluate(model, val_loader, device, criterion)
            tqdm.write(f"Validation loss: {val_loss:.4f} | accuracy: {val_acc:.4f}")

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "class_names": class_names,
                    "image_size": args.image_size,
                },
                checkpoint_file,
            )
            tqdm.write(f"Saved checkpoint to {checkpoint_file}")

    print("Training finished.")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Model saved at: {checkpoint_file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a cat vs dog classifier.")
    parser.add_argument("--train-dir", required=True, help="Path to training images")
    parser.add_argument(
        "--val-dir",
        default=None,
        help="Optional validation directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts",
        help="Directory where the trained model checkpoint will be stored.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate.")
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Validation split when no validation directory is provided.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Square image size used for training and evaluation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
