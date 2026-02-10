#!/usr/bin/env python3
"""
Train an MNIST classifier in PyTorch and export weights for Burn import.

This script trains the same CNN architecture defined in `src/model/mod.rs`
and exports the trained weights in both PyTorch (.pt) and SafeTensors
(.safetensors) formats.

Usage:
    python scripts/train_and_export_pytorch.py
    python scripts/train_and_export_pytorch.py --epochs 4 --output-dir weights/

Requirements:
    pip install torch torchvision safetensors
"""

from __future__ import print_function

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from safetensors.torch import save_file
from torch.optim.lr_scheduler import StepLR
from torchvision import datasets, transforms


class Net(nn.Module):
    """MNIST CNN matching the Burn model architecture.

    Architecture:
        conv1: Conv2d(1 -> 8, kernel=3x3)
        conv2: Conv2d(8 -> 16, kernel=3x3)
        conv3: Conv2d(16 -> 24, kernel=3x3)
        norm1: BatchNorm2d(24)
        fc1:   Linear(11616 -> 32)
        fc2:   Linear(32 -> 10)
        norm2: BatchNorm1d(10)
    """

    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 8, 3)
        self.conv2 = nn.Conv2d(8, 16, 3)
        self.conv3 = nn.Conv2d(16, 24, 3)
        self.norm1 = nn.BatchNorm2d(24)
        self.dropout1 = nn.Dropout(0.3)
        self.fc1 = nn.Linear(24 * 22 * 22, 32)
        self.fc2 = nn.Linear(32, 10)
        self.norm2 = nn.BatchNorm1d(10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = self.conv3(x)
        x = F.relu(x)
        x = self.norm1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.norm2(x)
        output = F.log_softmax(x, dim=1)
        return output


def train_epoch(model, device, train_loader, optimizer, epoch, log_interval=10):
    """Train for one epoch."""
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % log_interval == 0:
            print(
                f"Train Epoch: {epoch} "
                f"[{batch_idx * len(data)}/{len(train_loader.dataset)} "
                f"({100.0 * batch_idx / len(train_loader):.0f}%)]\t"
                f"Loss: {loss.item():.6f}"
            )


def test_model(model, device, test_loader):
    """Evaluate the model on the test set."""
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction="sum").item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100.0 * correct / len(test_loader.dataset)
    print(
        f"\nTest set: Average loss: {test_loss:.4f}, "
        f"Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.0f}%)\n"
    )
    return accuracy


def main():
    parser = argparse.ArgumentParser(
        description="Train MNIST model and export weights for Burn import"
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Training batch size (default: 64)"
    )
    parser.add_argument(
        "--epochs", type=int, default=8, help="Number of training epochs (default: 8)"
    )
    parser.add_argument(
        "--lr", type=float, default=1.0, help="Learning rate (default: 1.0)"
    )
    parser.add_argument(
        "--gamma", type=float, default=0.7, help="LR scheduler gamma (default: 0.7)"
    )
    parser.add_argument(
        "--seed", type=int, default=1, help="Random seed (default: 1)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="weights",
        help="Output directory for weight files (default: weights/)",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    # Select device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Data loading
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    train_dataset = datasets.MNIST(
        "/tmp/mnist-data", train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        "/tmp/mnist-data", train=False, transform=transform
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=1000
    )

    # Training
    model = Net().to(device)
    optimizer = optim.Adadelta(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)

    for epoch in range(1, args.epochs + 1):
        train_epoch(model, device, train_loader, optimizer, epoch)
        test_model(model, device, test_loader)
        scheduler.step()

    # Export weights
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pt_path = output_dir / "mnist.pt"
    safetensors_path = output_dir / "mnist.safetensors"

    torch.save(model.state_dict(), pt_path)
    print(f"Saved PyTorch weights to: {pt_path}")

    save_file(model.state_dict(), safetensors_path)
    print(f"Saved SafeTensors weights to: {safetensors_path}")


if __name__ == "__main__":
    main()
