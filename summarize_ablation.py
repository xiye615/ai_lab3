"""Verify the four matched runs, then summarize validation and evaluate the selected model."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import CIFAR10

from baseline import write_csv, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_run(run_dir, policy, lock, reference_config):
    config = read_json(run_dir / "config.json")
    shared = {k: v for k, v in config.items() if k not in ("augmentation", "augmentation_policy")}
    if shared != reference_config or config["augmentation"] != policy or config["smoke"]:
        raise ValueError(f"{run_dir} does not match the locked training settings.")
    if policy != "none" and config["augmentation_policy"] != lock["augmentation_policy"]:
        raise ValueError(f"{run_dir} does not match the locked augmentation settings.")
    if sha256((run_dir / "split.npz").read_bytes()).hexdigest() != lock["split_sha256"]:
        raise ValueError(f"{run_dir} does not match the locked split.")
    with (run_dir / "history.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    if [int(row["epoch"]) for row in history] != list(range(1, config["epochs"] + 1)):
        raise ValueError(f"{run_dir} is missing training epochs.")
    best = max(history, key=lambda row: float(row["validation_accuracy"]))
    validation = run_dir / "validation"
    metrics = read_json(validation / "metrics.json")
    with (validation / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        predictions = sorted(
            (int(row["sample_index"]), int(row["true_class"]), int(row["predicted_class"]))
            for row in csv.DictReader(stream)
        )
    indices, actual, predicted = np.asarray(predictions).T
    with np.load(run_dir / "split.npz") as split:
        if not np.array_equal(indices, np.sort(split["validation"])):
            raise ValueError(f"{run_dir} has mismatched validation predictions.")
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (actual, predicted), 1)
    if (int(best["epoch"]) != metrics["best_epoch"]
            or float(best["validation_accuracy"]) != metrics["accuracy"]
            or float(np.mean(actual == predicted)) != metrics["accuracy"]
            or not np.array_equal(confusion, metrics["confusion_matrix"])):
        raise ValueError(f"{run_dir} failed validation metric checks.")
    return metrics, confusion, indices, actual, predicted


def plot_pairs(output, data_dir, group, classes, pairs, indices, actual, a_pred, comparison):
    a_correct = a_pred == actual
    comparison_correct = comparison == actual
    tracked = np.zeros(len(indices), dtype=bool)
    for pair in pairs:
        first, second = pair["first"], pair["second"]
        tracked |= ((actual == first) & ((a_pred == second) | (comparison == second)))
        tracked |= ((actual == second) & ((a_pred == first) | (comparison == first)))
    examples = []
    for title, mask in (
        ("Corrected", ~a_correct & comparison_correct),
        ("New error", a_correct & ~comparison_correct),
        ("Both wrong", ~a_correct & ~comparison_correct),
    ):
        options = np.flatnonzero(mask & tracked)
        if not options.size:
            options = np.flatnonzero(mask)
        if options.size:
            examples.append((title, options[0]))
    if not examples:
        return []

    dataset = CIFAR10(data_dir, train=True)
    figure, axes = plt.subplots(1, len(examples), figsize=(2.6 * len(examples), 2.7),
                                squeeze=False, layout="constrained")
    records = []
    for axis, (title, row) in zip(axes[0], examples):
        index = int(indices[row])
        true_class, baseline, enhanced = (
            classes[label] for label in (actual[row], a_pred[row], comparison[row])
        )
        axis.imshow(dataset.data[index], interpolation="nearest")
        axis.set_title(f"{title}  #{index}\nTrue: {true_class}  |  A: {baseline}  |  {group}: {enhanced}",
                       fontsize=8)
        axis.axis("off")
        records.append({"type": title, "index": index, "true": true_class,
                        "baseline": baseline, "enhanced": enhanced})
    figure.savefig(output / "paired_validation_examples.png", dpi=170)
    plt.close(figure)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluate-selected", action="store_true",
        help="Evaluate the validation-selected configuration on the official test set.",
    )
    args = parser.parse_args()
    lock = read_json(Path("ablation_config.json"))
    output = Path(lock["output_dir"])
    reference = Path(lock["reference_run"])
    paths = {group: reference if group == "A" else output / group for group in lock["groups"]}
    reference_config = {
        k: v for k, v in read_json(reference / "config.json").items()
        if k not in ("augmentation", "augmentation_policy")
    }
    for key, value in lock["training"].items():
        if reference_config[key] != value:
            raise ValueError(f"Reference disagrees with the locked {key}.")
    runs = {group: read_run(paths[group], policy, lock, reference_config)
            for group, policy in lock["groups"].items()}
    a_metrics, _, a_indices, a_actual, a_pred = runs["A"]
    pairs = a_metrics["top_pairs"][:2]
    classes = a_metrics["classes"]
    rows = []
    results = {}
    for group, (metrics, confusion, indices, actual, predicted) in runs.items():
        if not (np.array_equal(indices, a_indices) and np.array_equal(actual, a_actual)):
            raise ValueError(f"Predictions for {group} do not align with A.")
        corrected = int(((a_pred != actual) & (predicted == actual)).sum())
        new_errors = int(((a_pred == actual) & (predicted != actual)).sum())
        both_wrong = int(((a_pred != actual) & (predicted != actual)).sum())
        tracked = [[int(confusion[pair["first"], pair["second"]]),
                    int(confusion[pair["second"], pair["first"]])] for pair in pairs]
        results[group] = {
            "augmentation": lock["groups"][group], "best_epoch": metrics["best_epoch"],
            "accuracy": metrics["accuracy"], "loss": metrics["loss"],
            "class_accuracy": metrics["class_accuracy"],
            "corrected_vs_a": corrected, "new_errors_vs_a": new_errors,
            "both_wrong_vs_a": both_wrong, "tracked_pairs": tracked,
        }
        rows.append([
            group, lock["groups"][group], metrics["best_epoch"], metrics["accuracy"], metrics["loss"],
            corrected, new_errors, both_wrong, *(count for pair in tracked for count in pair),
        ])

    # Stable iteration order implements the announced final tie break.
    ranking = sorted(results, key=lambda group: (
        -results[group]["accuracy"], len(lock["groups"][group].split("_")) if group != "A" else 0,
    ))
    winner = ranking[0]
    best_augmented = next(group for group in ranking if group != "A")
    examples = plot_pairs(
        output, lock["data_dir"], best_augmented, classes, pairs,
        a_indices, a_actual, a_pred, runs[best_augmented][4],
    )
    summary = {
        "selected_group": winner, "best_augmented_group": best_augmented,
        "selection_rule": lock["selection_rule"], "classes": classes,
        "tracked_pairs": [[classes[pair["first"]], classes[pair["second"]]] for pair in pairs],
        "groups": results, "validation_examples": examples,
    }
    pair_columns = [f"{first}_as_{second}" for pair in summary["tracked_pairs"]
                    for first, second in (pair, pair[::-1])]
    write_csv(output / "validation_comparison.csv", [
        "group", "augmentation", "epoch", "accuracy", "loss", "corrected_vs_a",
        "new_errors_vs_a", "both_wrong_vs_a", *pair_columns,
    ], rows)
    write_json(output / "summary.json", summary)

    if args.evaluate_selected:
        threads = str(lock["training"]["threads"])
        device = lock["training"]["device"]
        winner_path = paths[winner]
        if winner != "A":
            subprocess.run([
                sys.executable, "baseline.py", "evaluate", "--split", "test", "--threads", threads,
                "--device", device, "--run-dir", str(winner_path), "--data-dir", lock["data_dir"],
            ], check=True)
        subprocess.run([
            sys.executable, "plot_baseline.py", "--run-dir", str(winner_path),
            "--data-dir", lock["data_dir"], "--reference-validation",
            str(reference / "validation" / "metrics.json"),
        ], check=True)
        summary["test_metrics"] = str(winner_path / "test" / "metrics.json")
        write_json(output / "summary.json", summary)
    print(f"Validation-selected group: {winner} ({results[winner]['accuracy']:.2%})")


if __name__ == "__main__":
    main()
