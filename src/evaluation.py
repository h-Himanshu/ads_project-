"""Functions for measuring model performance."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # draw into image files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from data_loader import LABEL_ORDER


def metric_summary(actual_labels, predicted_labels):
    """Return the main classification scores, overall and for each class."""
    actual = list(actual_labels)
    predicted = list(predicted_labels)
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, labels=LABEL_ORDER, average="macro", zero_division=0
    )
    p_each, r_each, f_each, support = precision_recall_fscore_support(
        actual, predicted, labels=LABEL_ORDER, average=None, zero_division=0
    )
    per_class = {
        label: {
            "precision": float(p_each[i]),
            "recall": float(r_each[i]),
            "f1": float(f_each[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(LABEL_ORDER)
    }
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "per_class": per_class,
    }


def majority_baseline(train_labels, test_labels):
    """Scores of a 'model' that always predicts the most common training class.

    With about 85% positive reviews this already gives about 85% accuracy,
    so every real model has to be compared with it.
    """
    majority = pd.Series(list(train_labels)).value_counts().idxmax()
    result = metric_summary(test_labels, [majority] * len(test_labels))
    result["predicts_always"] = majority
    return result


def bootstrap_macro_f1(actual_labels, predicted_labels, n_rounds=1000, seed=42):
    """95% confidence interval of macro-F1 (resampling the test reviews).

    If the intervals of two models overlap a lot, the difference between them
    may just be noise.
    """
    actual = np.asarray(list(actual_labels))
    predicted = np.asarray(list(predicted_labels))
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_rounds):
        pick = rng.integers(0, len(actual), len(actual))
        scores.append(f1_score(actual[pick], predicted[pick], labels=LABEL_ORDER,
                               average="macro", zero_division=0))
    low, high = np.percentile(scores, [2.5, 97.5])
    return [float(low), float(high)]


def save_confusion_matrix(actual_labels, predicted_labels, model_name, output_folder):
    """Save a picture with counts (left) and the share of each true class (right)."""
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(list(actual_labels), list(predicted_labels), labels=LABEL_ORDER)
    row_sums = matrix.sum(axis=1, keepdims=True)
    share = np.divide(matrix, row_sums, out=np.zeros(matrix.shape, dtype=float), where=row_sums > 0)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER)
    axes[0].set_title("Counts")
    sns.heatmap(share, annot=True, fmt=".0%", cmap="Blues", vmin=0, vmax=1, ax=axes[1],
                xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER)
    axes[1].set_title("Share of each actual class")
    for ax in axes:
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
    fig.suptitle(model_name + " confusion matrix")
    fig.tight_layout()
    file_name = model_name.lower().replace(" ", "_") + "_confusion_matrix.png"
    fig.savefig(Path(output_folder) / file_name, dpi=160)
    plt.close(fig)


def comparison_table(results):
    """One row per model: the numbers that go into the report table.

    `results` maps model name -> {"test": metric_summary(...), ...}.
    """
    rows = []
    for name, info in results.items():
        test = info["test"]
        row = {
            "model": name,
            "accuracy": test["accuracy"],
            "macro_f1": test["macro_f1"],
            "f1_negative": test["per_class"]["negative"]["f1"],
            "f1_neutral": test["per_class"]["neutral"]["f1"],
            "f1_positive": test["per_class"]["positive"]["f1"],
            "recall_neutral": test["per_class"]["neutral"]["recall"],
        }
        if "macro_f1_ci95" in info:
            row["macro_f1_ci95"] = "{:.3f}-{:.3f}".format(*info["macro_f1_ci95"])
        rows.append(row)
    return pd.DataFrame(rows).round(4)