"""Create baseline figures from saved metrics and predictions."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from torchvision.datasets import CIFAR10


def plot_curves(run_dir, figures, best_epoch):
    with (run_dir / "history.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), layout="constrained")
    for axis, metric, title, scale in zip(
        axes, ("loss", "accuracy"), ("Cross-entropy loss", "Accuracy (%)"), (1, 100)
    ):
        for split, color in (("train", "#245ca6"), ("validation", "#bf4f30")):
            axis.plot(epochs, [scale * float(row[f"{split}_{metric}"]) for row in history],
                      color=color, label=split.capitalize(), linewidth=1.8)
        axis.axvline(best_epoch, color="#666666", linestyle=":", label=f"Selected epoch {best_epoch}")
        axis.set(xlabel="Epoch", ylabel=title)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    figure.savefig(figures / "learning_curves.png", dpi=170)
    plt.close(figure)


def plot_confusion(metrics, figures):
    classes = metrics["classes"]
    matrix = np.asarray(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(6.1, 5.4), layout="constrained")
    view = axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(10), yticks=range(10), xticklabels=classes, yticklabels=classes,
             xlabel="Predicted class", ylabel="True class", title="CIFAR-10 confusion matrix")
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, str(value), ha="center", va="center", fontsize=8,
                  color="white" if value > matrix.max() / 2 else "#172536")
    figure.colorbar(view, ax=axis, shrink=0.82, label="Images")
    figure.savefig(figures / "confusion_matrix.png", dpi=170)
    plt.close(figure)


def plot_errors(evaluation, metrics, figures, data_dir, split, pairs):
    with (evaluation / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        mistakes = [
            (int(row["sample_index"]), int(row["true_class"]), int(row["predicted_class"]),
             float(row["predicted_probability"]))
            for row in csv.DictReader(stream) if row["true_class"] != row["predicted_class"]
        ]
    if not mistakes:
        return
    # Choose the highest-confidence example in each direction of the leading validation pairs.
    examples = []
    for pair in pairs[:2]:
        for actual, predicted in ((pair["first"], pair["second"]), (pair["second"], pair["first"])):
            matching = [item for item in mistakes if item[1:3] == (actual, predicted)]
            if matching:
                examples.append(max(matching, key=lambda item: item[3]))
    if not examples:
        examples = sorted(mistakes, key=lambda item: item[3], reverse=True)[:4]

    source = CIFAR10(data_dir, train=split == "validation")
    classes = metrics["classes"]
    figure, axes = plt.subplots(1, len(examples), figsize=(2.1 * len(examples), 2.5),
                                squeeze=False, layout="constrained")
    for axis, (index, actual, predicted, confidence) in zip(axes[0], examples):
        axis.imshow(source.data[index], interpolation="nearest")
        axis.set_title(f"#{index}  True: {classes[actual]}\nPred: {classes[predicted]}  ({confidence:.3%})",
                       fontsize=9)
        axis.axis("off")
    figure.savefig(figures / "misclassifications.png", dpi=170)
    plt.close(figure)
    (figures / "examples.json").write_text(json.dumps([
        {"sample_index": index, "true_class": classes[actual], "predicted_class": classes[predicted]}
        for index, actual, predicted, _ in examples
    ], indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--reference-validation", type=Path,
                        help="Validation metrics supplying the tracked error pairs.")
    args = parser.parse_args()
    evaluation = args.run_dir / args.split
    figures = evaluation / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((evaluation / "metrics.json").read_text(encoding="utf-8"))
    reference = args.reference_validation or args.run_dir / "validation" / "metrics.json"
    val_metrics = json.loads(reference.read_text(encoding="utf-8"))
    plot_curves(args.run_dir, figures, metrics["best_epoch"])
    plot_confusion(metrics, figures)
    plot_errors(evaluation, metrics, figures, args.data_dir, args.split, val_metrics["top_pairs"])


if __name__ == "__main__":
    main()
