"""Predict the sentiment of new reviews with the saved models.

    python src/predict_sentiment.py "battery backup is good but charger is slow"
    python src/predict_sentiment.py --csv data/review_dataset.csv --model logistic_regression
    python src/predict_sentiment.py --csv data/review_dataset.csv --model xlm_roberta

The CSV mode adds a `predicted_sentiment` column. Feed that file to
predict_topic.py and then analyze_product.py to analyse a particular product.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from data_loader import clean_text, read_reviews

CLASSICAL_FILES = {
    "logistic_regression": "logistic_regression.joblib",
    "linear_svm": "linear_svm.joblib",
}
DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Linear SVM",
    "xlm_roberta": "XLM-R Transformer",
}


def load_classical(results_folder, name):
    path = Path(results_folder) / "classical_models" / CLASSICAL_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run sentiment_pipeline.py first.")
    return joblib.load(path)


def predict_transformer(texts, model_folder, batch_size=32):
    """Return (labels, confidences) for a list of texts."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_folder)
    model = AutoModelForSequenceClassification.from_pretrained(model_folder)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    labels, confidences = [], []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], return_tensors="pt",
                          truncation=True, max_length=128, padding=True)
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.no_grad():
            probabilities = torch.softmax(model(**batch).logits, dim=1)
        top = probabilities.argmax(dim=1)
        labels += [model.config.id2label[i.item()] for i in top]
        confidences += [probabilities[row, i].item() for row, i in enumerate(top)]
    return labels, confidences


def predict_review(review_text, model_folder):
    """Single review with the transformer: returns (label, confidence)."""
    labels, confidences = predict_transformer([clean_text(review_text)], model_folder)
    return labels[0], confidences[0]


def predict_all_models(review_text, results_folder):
    """Prediction of every available model for one review."""
    text = clean_text(review_text)
    output = {}
    for name in CLASSICAL_FILES:
        try:
            output[DISPLAY_NAMES[name]] = (load_classical(results_folder, name).predict([text])[0], None)
        except FileNotFoundError:
            pass
    transformer_folder = Path(results_folder) / "xlm_roberta"
    if transformer_folder.exists():
        output[DISPLAY_NAMES["xlm_roberta"]] = predict_review(review_text, transformer_folder)
    return output


def main():
    parser = argparse.ArgumentParser(description="Predict sentiment for new reviews.")
    parser.add_argument("review", nargs="?", help="Review text to classify")
    parser.add_argument("--results-dir", default="results/sentiment_results",
                        help="Folder written by sentiment_pipeline.py")
    parser.add_argument("--csv", help="CSV file whose reviews should all be labelled")
    parser.add_argument("--column", default="Review", help="Text column in the CSV")
    parser.add_argument("--model", default="logistic_regression", choices=list(DISPLAY_NAMES),
                        help="Model used in CSV mode")
    parser.add_argument("--output", help="Output CSV (default: <csv>_with_sentiment.csv)")
    args = parser.parse_args()

    if args.csv:
        data = read_reviews(args.csv)
        texts = data[args.column].map(clean_text).tolist()
        if args.model == "xlm_roberta":
            folder = Path(args.results_dir) / "xlm_roberta"
            if not folder.exists():
                raise FileNotFoundError(f"{folder} not found. Run sentiment_pipeline.py first.")
            data["predicted_sentiment"], data["sentiment_confidence"] = predict_transformer(texts, folder)
        else:
            model = load_classical(args.results_dir, args.model)
            data["predicted_sentiment"] = model.predict(pd.Series(texts))
        data["sentiment_model"] = args.model
        output = args.output or str(Path(args.csv).with_name(Path(args.csv).stem + "_with_sentiment.csv"))
        data.to_csv(output, index=False, encoding="utf-8-sig")
        print(data["predicted_sentiment"].value_counts(normalize=True).round(3).to_string())
        print(f"Labelled {len(data)} reviews with {args.model} -> {output}")
        return

    if not args.review:
        parser.error("Give a review text, or use --csv.")
    results = predict_all_models(args.review, args.results_dir)
    if not results:
        raise FileNotFoundError("No saved models found. Run sentiment_pipeline.py first.")
    print(f"Review: {args.review}")
    for name, (label, confidence) in results.items():
        extra = f"  (confidence {confidence:.1%})" if confidence is not None else ""
        print(f"  {name}: {label}{extra}")


if __name__ == "__main__":
    main()