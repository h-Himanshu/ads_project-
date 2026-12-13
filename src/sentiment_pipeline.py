"""Run the complete sentiment classification experiment.

    python src/sentiment_pipeline.py
    python src/sentiment_pipeline.py --epochs 5 --seeds 42 43 44
    python src/sentiment_pipeline.py --skip-transformer          # classical models only

Steps: load + clean -> 80/10/10 stratified split -> majority baseline ->
classical models -> XLM-R -> save metrics, comparison table and test predictions.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from classical_models import train_classical_models
from data_loader import (
    DEFAULT_LABEL_COLUMN,
    DEFAULT_TEXT_COLUMN,
    GOLD_COLUMN,
    LABEL_ORDER,
    load_dataset,
)
from evaluation import (
    bootstrap_macro_f1,
    comparison_table,
    majority_baseline,
    metric_summary,
)

MIN_GOLD_FOR_REPORT = 30


def read_arguments():
    parser = argparse.ArgumentParser(description="Train classical and transformer sentiment models.")
    parser.add_argument("--data", default="data/review_dataset.csv", help="Path to the CSV file")
    parser.add_argument("--output-dir", default="results/sentiment_results")
    parser.add_argument("--text-column", default=DEFAULT_TEXT_COLUMN)
    parser.add_argument("--label-column", default=DEFAULT_LABEL_COLUMN)
    parser.add_argument("--gold-column", default=GOLD_COLUMN,
                        help="Optional column with hand-labelled sentiment")
    parser.add_argument("--transformer-model", default="xlm-roberta-base")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42],
                        help="One or more random seeds for the transformer, e.g. --seeds 42 43 44")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--weight-power", type=float, default=0.5,
                        help="0 = no class weights, 1 = fully balanced, 0.5 = softened")
    parser.add_argument("--skip-transformer", action="store_true")
    return parser.parse_args()


def split_data(data, seed=42):
    """80% train, 10% validation, 10% test, each with the same class shares."""
    train, rest = train_test_split(data, test_size=0.2, random_state=seed, stratify=data["label"])
    validation, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=rest["label"])
    return train.reset_index(drop=True), validation.reset_index(drop=True), test.reset_index(drop=True)


def main():
    args = read_arguments()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data, label_source = load_dataset(Path(args.data), args.text_column,
                                      args.label_column, args.gold_column)
    train, validation, test = split_data(data)
    print(f"Split -> train {len(train)} | validation {len(validation)} | test {len(test)}")

    results = {
        "dataset": {
            "rows_used": len(data),
            "class_distribution": data["label"].value_counts().reindex(LABEL_ORDER, fill_value=0).to_dict(),
            "label_source": label_source,
            "hand_labelled_rows": int(data["is_gold"].sum()),
            "split_sizes": {"train": len(train), "validation": len(validation), "test": len(test)},
        },
        "majority_baseline": majority_baseline(train["label"], test["label"]),
        "models": {},
    }

    predictions = {}
    classical, classical_predictions = train_classical_models(
        train["text"], validation["text"], test["text"],
        train["label"], validation["label"], test["label"], out)
    results["models"].update(classical)
    predictions.update(classical_predictions)

    if not args.skip_transformer:
        from transformer_model import train_transformer   # imported here: needs torch
        transformer, transformer_predictions = train_transformer(
            train, validation, test, out, args.transformer_model, args.epochs,
            seeds=tuple(args.seeds), batch_size=args.batch_size, max_length=args.max_length,
            weight_power=args.weight_power)
        results["models"]["xlm_roberta"] = transformer
        predictions["xlm_roberta"] = transformer_predictions

    # 95% confidence interval of macro-F1 for every model
    for name, info in results["models"].items():
        info.setdefault("macro_f1_ci95", bootstrap_macro_f1(test["label"], predictions[name]))

    # accuracy and macro-F1 on the hand-labelled part of the test set (the most trustworthy number)
    gold_rows = test["is_gold"].values
    if gold_rows.sum() >= MIN_GOLD_FOR_REPORT:
        results["hand_labelled_test_subset"] = {
            "rows": int(gold_rows.sum()),
            **{name: metric_summary(test.loc[gold_rows, "label"],
                                    [p for p, g in zip(preds, gold_rows) if g])
               for name, preds in predictions.items()},
        }
    else:
        print(f"Note: fewer than {MIN_GOLD_FOR_REPORT} hand-labelled test reviews, so no "
              "hand-labelled evaluation. Results measure agreement with the labels in the CSV.")

    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")

    table = comparison_table(results["models"])
    baseline = results["majority_baseline"]
    baseline_row = pd.DataFrame([{
        "model": f"always '{baseline['predicts_always']}' (baseline)",
        "accuracy": baseline["accuracy"], "macro_f1": baseline["macro_f1"],
        "f1_negative": baseline["per_class"]["negative"]["f1"],
        "f1_neutral": baseline["per_class"]["neutral"]["f1"],
        "f1_positive": baseline["per_class"]["positive"]["f1"],
        "recall_neutral": baseline["per_class"]["neutral"]["recall"],
    }])
    table = pd.concat([table, baseline_row], ignore_index=True)
    table.round(4).to_csv(out / "model_comparison.csv", index=False)

    # every test review with every model's prediction, for error analysis
    saved = pd.DataFrame({"text": test["text"], "actual": test["label"], "is_gold": test["is_gold"]})
    for column in ("Product", "Category"):
        if column in test.columns:
            saved[column] = test[column]
    for name, preds in predictions.items():
        saved[name] = preds
    saved.to_csv(out / "test_predictions.csv", index=False, encoding="utf-8-sig")

    print("\n" + table.to_string(index=False))
    print(f"\nSaved metrics.json, model_comparison.csv and test_predictions.csv to {out}")


if __name__ == "__main__":
    main()