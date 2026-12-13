"""Classical machine-learning models for sentiment classification.

TF-IDF features (words + character n-grams) with Logistic Regression and a
Linear SVM. Character n-grams help with the many spellings of romanized Nepali.
The regularisation strength C is chosen by cross-validation on the TRAINING
data only, so the test set is never used for tuning.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from data_loader import normalize_variants
from evaluation import metric_summary, save_confusion_matrix


def make_features():
    """Word 1-2 grams plus character 2-5 grams, on text with merged spellings."""
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize_variants, ngram_range=(1, 2),
                                 min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize_variants, analyzer="char_wb",
                                 ngram_range=(2, 5), min_df=3, sublinear_tf=True)),
    ])


def train_classical_models(x_train, x_val, x_test, y_train, y_val, y_test,
                           output_dir, seed=42):
    """Train, tune and evaluate both models.

    Returns (results, test_predictions). The fitted pipelines (features + model)
    are saved with joblib so predict_sentiment.py can load them directly.
    """
    model_folder = Path(output_dir) / "classical_models"
    model_folder.mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    candidates = {
        "tfidf_logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"model__C": [0.5, 1, 3, 10]},
            "logistic_regression.joblib",
        ),
        "tfidf_linear_svm": (
            LinearSVC(class_weight="balanced"),
            {"model__C": [0.05, 0.1, 0.3, 1]},
            "linear_svm.joblib",
        ),
    }

    results, predictions = {}, {}
    for name, (model, grid, file_name) in candidates.items():
        print(f"Training {name} ...")
        pipeline = Pipeline([("features", make_features()), ("model", model)])
        search = GridSearchCV(pipeline, grid, scoring="f1_macro", cv=cv, n_jobs=1, refit=True)
        search.fit(pd.Series(x_train), pd.Series(y_train))
        best = search.best_estimator_
        joblib.dump(best, model_folder / file_name)

        test_pred = best.predict(pd.Series(x_test))
        val_pred = best.predict(pd.Series(x_val))
        results[name] = {
            "best_params": {k: float(v) for k, v in search.best_params_.items()},
            "cv_macro_f1": float(search.best_score_),
            "validation": metric_summary(y_val, val_pred),
            "test": metric_summary(y_test, test_pred),
        }
        predictions[name] = list(test_pred)
        save_confusion_matrix(y_test, test_pred, name, output_dir)
        print(f"   best C = {search.best_params_['model__C']}, "
              f"test macro-F1 = {results[name]['test']['macro_f1']:.3f}")
    return results, predictions