"""XLM-RoBERTa transformer model for sentiment classification.

Differences from a plain fine-tune (they address the problems seen in the
first results, where the model never predicted "neutral"):
  * class-weighted loss, so minority classes count more
  * the best epoch is chosen on the VALIDATION set (macro-F1), not the test set
  * dynamic padding and max_length 128 (faster, reviews are short)
  * several random seeds can be run and reported as mean +- std
"""

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from data_loader import LABEL_ORDER
from evaluation import bootstrap_macro_f1, metric_summary, save_confusion_matrix

LABEL_TO_NUMBER = {label: i for i, label in enumerate(LABEL_ORDER)}
NUMBER_TO_LABEL = {i: label for label, i in LABEL_TO_NUMBER.items()}


def compute_class_weights(train_labels, power=0.5):
    """Weight of class c = (N / (K * count_c)) ** power.

    power=1 is fully "balanced"; power=0.5 is a softer version that raises the
    minority classes without making the model ignore the majority class.
    """
    counts = pd.Series(list(train_labels)).value_counts().reindex(LABEL_ORDER, fill_value=0)
    counts = counts.clip(lower=1)
    weights = (len(train_labels) / (len(LABEL_ORDER) * counts)) ** power
    return torch.tensor(weights.values, dtype=torch.float)


def train_transformer(train_data, val_data, test_data, output_folder, model_name,
                      epochs=5, seeds=(42,), batch_size=16, max_length=128,
                      learning_rate=2e-5, weight_power=0.5):
    """Fine-tune the model. Returns (results, test_predictions)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Using GPU for transformer training: {torch.cuda.get_device_name(device)}")
    else:
        print("CUDA is unavailable; using CPU for transformer training (slow).")

    try:
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as error:
        raise RuntimeError(
            "Install torch, transformers, datasets and accelerate before running the transformer."
        ) from error

    output_folder = Path(output_folder)
    final_folder = output_folder / "xlm_roberta"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    class_weights = compute_class_weights(train_data["label"], weight_power)
    print("Class weights (negative, neutral, positive):",
          [round(float(w), 2) for w in class_weights])

    def to_dataset(frame):
        part = pd.DataFrame({
            "text": frame["text"].values,
            "label": frame["label"].map(LABEL_TO_NUMBER).values,
        })
        dataset = Dataset.from_pandas(part, preserve_index=False)
        return dataset.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
            batched=True,
        )

    train_dataset, val_dataset, test_dataset = (
        to_dataset(train_data), to_dataset(val_data), to_dataset(test_data)
    )
    collator = DataCollatorWithPadding(tokenizer)

    def calculate_metrics(result):
        predicted = np.argmax(result.predictions, axis=1)
        actual = result.label_ids
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual, predicted, average="macro", zero_division=0)
        return {
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        }

    class WeightedTrainer(Trainer):
        """Trainer whose loss gives more weight to the rare classes."""

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.get("labels")
            outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
            loss = torch.nn.functional.cross_entropy(
                outputs.logits, labels, weight=class_weights.to(outputs.logits.device))
            return (loss, outputs) if return_outputs else loss

    per_seed, best = {}, None
    for seed in seeds:
        print(f"\n=== XLM-R training, seed {seed} ===")
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=len(LABEL_ORDER),
            label2id=LABEL_TO_NUMBER, id2label=NUMBER_TO_LABEL)
        checkpoint_folder = output_folder / "xlm_roberta_checkpoints" / f"seed_{seed}"
        arguments = dict(
            output_dir=str(checkpoint_folder),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size * 2,
            learning_rate=learning_rate,
            weight_decay=0.01,
            use_cpu=device.type == "cpu",
            fp16=device.type == "cuda",
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            logging_strategy="epoch",
            dataloader_num_workers=0,
            report_to="none",
            seed=seed,
        )
        # Older transformers versions use warmup_ratio; newer ones (5.x) removed it and
        # accept the same 10% as a fraction in warmup_steps. Use whichever exists.
        supported = {field.name for field in dataclasses.fields(TrainingArguments)}
        if "warmup_ratio" in supported:
            arguments["warmup_ratio"] = 0.1
        else:
            arguments["warmup_steps"] = 0.1
        ignored = [name for name in arguments if name not in supported]
        if ignored:
            print("Note: this transformers version does not know these settings, skipping:", ignored)
            arguments = {name: value for name, value in arguments.items() if name in supported}
        settings = TrainingArguments(**arguments)
        trainer = WeightedTrainer(
            model=model, args=settings,
            train_dataset=train_dataset, eval_dataset=val_dataset,
            processing_class=tokenizer, data_collator=collator,
            compute_metrics=calculate_metrics,
        )
        trainer.train()

        val_pred = [NUMBER_TO_LABEL[i] for i in np.argmax(trainer.predict(val_dataset).predictions, axis=1)]
        test_pred = [NUMBER_TO_LABEL[i] for i in np.argmax(trainer.predict(test_dataset).predictions, axis=1)]
        validation = metric_summary(val_data["label"], val_pred)
        test = metric_summary(test_data["label"], test_pred)
        per_seed[seed] = {"validation": validation, "test": test}
        print(f"seed {seed}: validation macro-F1 = {validation['macro_f1']:.3f} | "
              f"test macro-F1 = {test['macro_f1']:.3f}")

        # keep the model of the seed with the best VALIDATION macro-F1
        if best is None or validation["macro_f1"] > best["validation"]["macro_f1"]:
            best = {"seed": seed, "validation": validation, "test": test, "test_pred": test_pred}
            trainer.save_model(str(final_folder))
            tokenizer.save_pretrained(str(final_folder))

        del trainer, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    shutil.rmtree(output_folder / "xlm_roberta_checkpoints", ignore_errors=True)   # free disk space

    save_confusion_matrix(test_data["label"], best["test_pred"], "xlm_roberta", output_folder)
    results = {
        "settings": {
            "model": model_name, "epochs": epochs, "batch_size": batch_size,
            "max_length": max_length, "learning_rate": learning_rate,
            "weight_power": weight_power, "seeds": list(seeds),
        },
        "selected_seed": best["seed"],
        "validation": best["validation"],
        "test": best["test"],
        "macro_f1_ci95": bootstrap_macro_f1(test_data["label"], best["test_pred"]),
        "per_seed_test_macro_f1": {str(s): v["test"]["macro_f1"] for s, v in per_seed.items()},
    }
    if len(seeds) > 1:
        scores = [v["test"]["macro_f1"] for v in per_seed.values()]
        accuracies = [v["test"]["accuracy"] for v in per_seed.values()]
        results["across_seeds"] = {
            "macro_f1_mean": float(np.mean(scores)), "macro_f1_std": float(np.std(scores)),
            "accuracy_mean": float(np.mean(accuracies)), "accuracy_std": float(np.std(accuracies)),
        }
    return results, best["test_pred"]