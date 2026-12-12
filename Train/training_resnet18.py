#!/usr/bin/env python3
"""Benchmark an ImageNet-pretrained ResNet-18 for fresh and rotten apples.

Expected layout: dataset/{train,valid,test}/{fresh apples,rotten apples}/
Class folder names are matched without regard to capitalization.
Saves a .pth file with the weights from the epoch with the lowest validation loss.
Torchvision downloads and caches the ImageNet weights if needed.
"""

import argparse
from copy import deepcopy
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18


CLASS_NAMES = ("fresh apples", "rotten apples")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class AppleImages(datasets.ImageFolder):
    def find_classes(self, directory):
        folders = [path.name for path in Path(directory).iterdir() if path.is_dir()]
        by_name = {folder.casefold(): folder for folder in folders}
        if len(folders) != len(CLASS_NAMES) or set(by_name) != {name.casefold() for name in CLASS_NAMES}:
            raise ValueError(f"{directory}: expected 'fresh apples' and 'rotten apples', found {folders}")
        ordered = [by_name[name.casefold()] for name in CLASS_NAMES]
        # Keep fresh = 0 and rotten = 1 in every split.
        return ordered, {folder: index for index, folder in enumerate(ordered)}


def build_model():
    # Load the ImageNet weights before replacing the original classifier.
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    sample_count = 0
    total_loss = 0.0
    confusion = torch.zeros((2, 2), dtype=torch.int64)
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            sample_count += labels.numel()
            total_loss += loss.item() * labels.numel()
            predictions = logits.detach().argmax(dim=1)
            # Rows are actual classes; columns are predicted classes.
            counts = torch.bincount(2 * labels + predictions, minlength=4)
            confusion += counts.reshape(2, 2).cpu()
    return total_loss / sample_count, confusion


def accuracy(confusion):
    return confusion.diag().sum().item() / confusion.sum().item()


def print_test_results(loss, confusion):
    print(f"Test loss: {loss:.4f} | accuracy: {accuracy(confusion):.2%}")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print("                 Fresh  Rotten")
    print(f"Actual fresh  {confusion[0, 0].item():8d}{confusion[0, 1].item():8d}")
    print(f"Actual rotten {confusion[1, 0].item():8d}{confusion[1, 1].item():8d}")
    recalls = confusion.diag() / confusion.sum(dim=1)
    print(f"Balanced accuracy: {recalls.mean().item():.2%}")
    for label, recall in zip(CLASS_NAMES, recalls):
        print(f"Recall ({label}): {recall.item():.2%}")


def save_weights(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
    torch.save(state, path)
    print(f"Saved best PyTorch weights to {path.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--dataset", type=Path, default=script_dir / "dataset")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--save-weights", type=Path, default=script_dir / "apple_resnet18_best.pth",
        help="Path for the best PyTorch weights (default: apple_resnet18_best.pth beside the script)",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("use positive epochs and batch size, and zero or more workers")
    if not isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    torch.manual_seed(args.seed)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    # Match the existing Raspberry Pi classifier's image preprocessing.
    # Use the same transform for each split for a baseline without augmentation.
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    loaders = {}
    for split in ("train", "valid", "test"):
        split_path = args.dataset / split
        if not split_path.is_dir():
            parser.error(f"missing dataset folder: {split_path}")
        try:
            images = AppleImages(split_path, transform=transform)
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
        counts = torch.bincount(torch.tensor(images.targets), minlength=2).tolist()
        print(f"{split:5}: {len(images):5} images | fresh {counts[0]} | rotten {counts[1]}")
        loaders[split] = DataLoader(
            images, batch_size=args.batch_size, shuffle=(split == "train"),
            num_workers=args.workers,
        )

    print("Loading ResNet-18 with default ImageNet weights...", flush=True)
    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Device: {device} | Seed: {args.seed} | Trainable parameters: {parameter_count:,}", flush=True)

    best_loss = float("inf")
    best_state = None
    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = perf_counter()
        train_loss, train_matrix = run_epoch(model, loaders["train"], criterion, device, optimizer)
        valid_loss, valid_matrix = run_epoch(model, loaders["valid"], criterion, device)
        if valid_loss < best_loss:
            best_loss, best_epoch = valid_loss, epoch
            best_state = deepcopy(model.state_dict())
        print(
            f"Epoch {epoch:2}/{args.epochs} | "
            f"train loss {train_loss:.4f}, acc {accuracy(train_matrix):.2%} | "
            f"valid loss {valid_loss:.4f}, acc {accuracy(valid_matrix):.2%} | "
            f"{perf_counter() - epoch_start:.1f}s",
            flush=True,
        )

    if best_state is None:
        raise RuntimeError("No epoch produced a finite validation loss")
    print(f"Training and validation took {perf_counter() - start:.1f}s")
    print(f"Best epoch by validation loss: {best_epoch} (loss {best_loss:.4f})")
    model.load_state_dict(best_state)
    save_weights(model, args.save_weights)
    loss, confusion = run_epoch(model, loaders["test"], criterion, device)
    print_test_results(loss, confusion)


if __name__ == "__main__":
    main()
