"""Train and evaluate the GTSRB CNN; also exposes a callback for the web app."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from data_loader import GTSRBFolderDataset, GTSRBTestDataset
from model import TrafficSignCNN

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "traffic_sign_cnn.pth"


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        count += labels.size(0)
    return total_loss / count, correct / count


def train_model(epochs=10, batch_size=128, learning_rate=1e-3, workers=0, seed=42, callback=None):
    """Train, save the best validation checkpoint, then evaluate that checkpoint.

    callback receives a dictionary with epoch metrics after every epoch and a
    final test result. The function raises errors for the UI/CLI to report.
    """
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = GTSRBFolderDataset()
    val_size = max(1, int(len(dataset) * 0.15))
    train_data, val_data = random_split(
        dataset, [len(dataset) - val_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=workers)
    model = TrafficSignCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_val_accuracy = -1.0

    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, loss_fn, device)
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save({
                "model_state_dict": model.state_dict(),
                "num_classes": 43,
                "image_size": 48,
                "epoch": epoch,
                "validation_accuracy": val_accuracy,
            }, CHECKPOINT_PATH)
        if callback:
            callback({
                "status": "training", "epoch": epoch, "epochs": epochs,
                "train_loss": train_loss, "train_accuracy": train_accuracy,
                "validation_loss": val_loss, "validation_accuracy": val_accuracy,
                "best_validation_accuracy": best_val_accuracy, "device": str(device),
            })

    # Reload the best checkpoint before measuring final test performance.
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loader = DataLoader(GTSRBTestDataset(), batch_size=batch_size, shuffle=False, num_workers=workers)
    test_loss, test_accuracy = run_epoch(model, test_loader, loss_fn, device)
    result = {
        "status": "completed", "test_loss": test_loss, "test_accuracy": test_accuracy,
        "best_validation_accuracy": best_val_accuracy, "checkpoint": str(CHECKPOINT_PATH),
        "device": str(device),
    }
    if callback:
        callback(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0, help="0 is reliable on Windows")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    def report(metrics):
        if metrics["status"] == "training":
            print(
                f"Epoch {metrics['epoch']:02d}/{metrics['epochs']} | "
                f"train loss {metrics['train_loss']:.4f}, accuracy {metrics['train_accuracy']:.2%} | "
                f"validation loss {metrics['validation_loss']:.4f}, "
                f"accuracy {metrics['validation_accuracy']:.2%}", flush=True
            )
        else:
            print(f"Test loss: {metrics['test_loss']:.4f} | Test accuracy: {metrics['test_accuracy']:.2%}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)
    train_model(args.epochs, args.batch_size, args.learning_rate, args.workers, args.seed, report)


if __name__ == "__main__":
    main()
