"""Train and evaluate the CIFAR-10 CNN with optional training augmentation."""

import argparse
import csv
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10


AUGMENTATIONS = ("none", "crop", "flip", "crop_flip")
CROP_PADDING = 4
FLIP_PROBABILITY = 0.5


class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        in_channels = 3
        for out_channels in (32, 64, 128):
            for _ in range(2):
                layers.extend([
                    nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ])
                in_channels = out_channels
            if out_channels != 128:
                layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, 10)
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def stratified_split(labels, seed):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) != 5000:
            raise ValueError(f"Expected 5000 training images for class {label}.")
        val.extend(indices[:500])
        train.extend(indices[500:])
    return rng.permutation(train), rng.permutation(val)


def make_loader(source, indices, batch_size, shuffle_seed=None):
    # Keep raw CIFAR-10 images compact in memory. Normalize per batch.
    dataset = TensorDataset(
        torch.from_numpy(source.data[indices]),
        torch.from_numpy(np.asarray(source.targets, dtype=np.int64)[indices]),
        torch.from_numpy(indices),
    )
    generator = torch.Generator()
    if shuffle_seed is not None:
        generator.manual_seed(shuffle_seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle_seed is not None, generator=generator
    )


def augment_images(images, augmentation, generator):
    """Apply per-image choices to raw NHWC images before normalization."""
    count, height, width, _ = images.shape
    device = images.device
    # Draw both choices so shared operations get the same draws across runs.
    offsets = torch.randint(
        2 * CROP_PADDING + 1, (count, 2), device=device, generator=generator
    )
    flips = torch.rand(count, 1, device=device, generator=generator) < FLIP_PROBABILITY
    rows = torch.arange(height, device=device).expand(count, -1)
    cols = torch.arange(width, device=device).expand(count, -1)
    if augmentation in ("flip", "crop_flip"):
        cols = torch.where(flips, cols.flip(1), cols)
    if augmentation in ("crop", "crop_flip"):
        images = F.pad(images, (0, 0, CROP_PADDING, CROP_PADDING, CROP_PADDING, CROP_PADDING))
        rows = rows + offsets[:, :1]
        cols = cols + offsets[:, 1:]
    image_ids = torch.arange(count, device=device)
    return images[image_ids[:, None, None], rows[:, :, None], cols[:, None, :]]


def run_epoch(model, loader, criterion, device, optimizer=None, collect=False,
              augmentation="none", augmentation_rng=None):
    training = optimizer is not None
    model.train(training)
    loss_total, correct = 0.0, 0
    predictions = []
    with torch.set_grad_enabled(training):
        for images, labels, indices in loader:
            if training and augmentation != "none":
                images = augment_images(images.to(device), augmentation, augmentation_rng)
            inputs = images.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
            inputs.mul_(2.0 / 255.0).sub_(1.0)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            predicted = logits.detach().argmax(dim=1)
            correct += (predicted == labels).sum().item()
            loss_total += loss.item() * len(labels)
            if collect:
                confidence = logits.softmax(dim=1).amax(dim=1)
                predictions.extend(zip(
                    indices.tolist(), labels.tolist(), predicted.tolist(), confidence.tolist()
                ))
    count = len(loader.dataset)
    return loss_total / count, correct / count, predictions


def load_checkpoint(path):
    # PyTorch 1.13's weights-only loader cannot read scalar metrics in these checkpoints.
    return torch.load(path, map_location="cpu", weights_only=False)


def train(args, device):
    source = CIFAR10(args.data_dir, train=True, download=args.download)
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    split_file = run_dir / "split.npz"
    last_path = run_dir / "last.pt"
    if not args.resume and (split_file.exists() or last_path.exists()):
        raise SystemExit("Run directory already contains training data. Use --resume or a new --run-dir.")

    train_indices, val_indices = stratified_split(np.asarray(source.targets), args.seed)
    if args.smoke:
        train_indices, val_indices = train_indices[:1024], val_indices[:512]
    settings = {
        "seed": args.seed, "batch_size": args.batch_size, "epochs": args.epochs,
        "learning_rate": args.lr, "weight_decay": 0.0001, "dropout": 0.25,
        "scheduler": "cosine", "augmentation": args.augmentation, "smoke": args.smoke,
        "device": str(device), "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda" else "CPU",
        "threads": args.threads, "python": platform.python_version(),
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "train_count": len(train_indices), "validation_count": len(val_indices),
    }
    if args.augmentation != "none":
        settings["augmentation_policy"] = {
            "crop_padding": CROP_PADDING, "padding_mode": "zero", "flip_probability": FLIP_PROBABILITY,
            "combination_order": "crop_then_flip", "stage": "train_before_normalization",
        }
    torch.manual_seed(args.seed)
    model = BaselineCNN().to(device=device, memory_format=torch.channels_last)
    settings["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history, first_epoch, best_accuracy = [], 1, -1.0
    if args.resume:
        saved_settings = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if saved_settings != settings:
            raise SystemExit("Resume settings differ from the saved run.")
        with np.load(split_file) as split:
            if not (np.array_equal(split["train"], train_indices)
                    and np.array_equal(split["validation"], val_indices)):
                raise SystemExit("Saved split differs from the expected indices.")
        if last_path.exists():
            checkpoint = load_checkpoint(last_path)
            if checkpoint["settings"] != settings:
                raise SystemExit("Resume settings differ from the saved checkpoint.")
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            history = checkpoint["history"]
            first_epoch = checkpoint["epoch"] + 1
            best_accuracy = checkpoint["best_accuracy"]
            torch.set_rng_state(checkpoint["cpu_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
    else:
        np.savez_compressed(split_file, train=train_indices, validation=val_indices)
        write_json(run_dir / "config.json", settings)

    train_loader = make_loader(source, train_indices, args.batch_size, shuffle_seed=args.seed)
    val_loader = make_loader(source, val_indices, args.batch_size)
    augmentation_rng = torch.Generator(device=device)
    print(f"train={len(train_indices)} validation={len(val_indices)} device={device}", flush=True)
    history_columns = [
        "epoch", "learning_rate", "train_loss", "train_accuracy",
        "validation_loss", "validation_accuracy", "seconds",
    ]
    for epoch in range(first_epoch, args.epochs + 1):
        start = perf_counter()
        train_loader.generator.manual_seed(args.seed + epoch)
        augmentation_rng.manual_seed(args.seed + epoch + 1000000)
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy, _ = run_epoch(
            model, train_loader, criterion, device, optimizer,
            augmentation=args.augmentation, augmentation_rng=augmentation_rng,
        )
        val_loss, val_accuracy, _ = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = perf_counter() - start
        history.append((epoch, learning_rate, train_loss, train_accuracy,
                        val_loss, val_accuracy, elapsed))
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            save_checkpoint(run_dir / "best.pt", {
                "model": model.state_dict(), "epoch": epoch, "validation_accuracy": val_accuracy,
            })
        save_checkpoint(last_path, {
            "epoch": epoch, "settings": settings, "history": history, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "best_accuracy": best_accuracy, "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        })
        write_csv(run_dir / "history.csv", history_columns, history)
        print(f"epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} acc {train_accuracy:.2%}"
              f" | val loss {val_loss:.4f} acc {val_accuracy:.2%} | {elapsed:.1f}s", flush=True)


def evaluate(args, device):
    run_dir = args.run_dir
    settings = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    checkpoint = load_checkpoint(run_dir / "best.pt")
    is_validation = args.split == "validation"
    if settings["smoke"] and not is_validation:
        raise SystemExit("Smoke runs can only be evaluated on validation data.")
    source = CIFAR10(args.data_dir, train=is_validation)
    if is_validation:
        with np.load(run_dir / "split.npz") as split:
            indices = split["validation"]
    else:
        indices = np.arange(len(source))
    loader = make_loader(source, indices, settings["batch_size"])
    model = BaselineCNN().to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model"])
    loss, accuracy, predictions = run_epoch(model, loader, nn.CrossEntropyLoss(), device, collect=True)
    confusion = np.zeros((10, 10), dtype=np.int64)
    for _, actual, predicted, _ in predictions:
        confusion[actual, predicted] += 1
    counts = confusion.sum(axis=1)
    assert confusion.sum() == len(indices) and np.trace(confusion) / len(indices) == accuracy
    class_accuracy = confusion.diagonal() / counts
    pairs = sorted(
        ((int(confusion[i, j] + confusion[j, i]), i, j)
         for i in range(10) for j in range(i + 1, 10)),
        reverse=True,
    )
    output = run_dir / args.split
    output.mkdir(exist_ok=True)
    write_json(output / "metrics.json", {
        "split": args.split, "best_epoch": checkpoint["epoch"],
        "selected_validation_accuracy": checkpoint["validation_accuracy"],
        "samples": len(indices), "loss": loss, "accuracy": accuracy,
        "classes": source.classes, "class_accuracy": class_accuracy.tolist(),
        "class_counts": counts.tolist(), "confusion_matrix": confusion.tolist(),
        "top_pairs": [
            {"first": i, "second": j, "first_as_second": int(confusion[i, j]),
             "second_as_first": int(confusion[j, i])}
            for total, i, j in pairs[:5] if total > 0
        ],
    })
    write_csv(output / "predictions.csv", [
        "sample_index", "true_class", "predicted_class", "predicted_probability",
    ], predictions)
    print(f"{args.split}: {accuracy:.2%}, loss {loss:.4f}, n={len(indices)}, "
          f"checkpoint epoch {checkpoint['epoch']}", flush=True)
    if is_validation and accuracy != checkpoint["validation_accuracy"]:
        raise RuntimeError("Reloaded validation accuracy differs from the saved checkpoint metric.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", type=Path, default=Path("data"))
    common.add_argument("--run-dir", type=Path, default=Path("outputs/baseline"))
    common.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    common.add_argument("--threads", type=int, default=8)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", parents=[common])
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--batch-size", type=int, default=128)
    train_parser.add_argument("--lr", type=float, default=0.001)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--augmentation", choices=AUGMENTATIONS, default="none")
    train_parser.add_argument("--download", action="store_true")
    train_parser.add_argument("--resume", action="store_true")
    train_parser.add_argument("--smoke", action="store_true")
    eval_parser = commands.add_parser("evaluate", parents=[common])
    eval_parser.add_argument("--split", choices=("validation", "test"), required=True)
    args = parser.parse_args()
    if args.threads < 1 or (args.command == "train" and min(args.epochs, args.batch_size, args.lr) <= 0):
        parser.error("Threads, epochs, batch size, and learning rate must be positive.")
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if args.device == "auto" else torch.device(args.device)
    if args.command == "train":
        train(args, device)
    else:
        evaluate(args, device)


if __name__ == "__main__":
    main()
