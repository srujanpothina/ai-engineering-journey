"""Compare the shipped rules with a model on a fixed synthetic test set."""

import csv
from pathlib import Path
from typing import get_args

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline

from ai_service.models import ClassificationCategory
from ai_service.providers.rule_based import RuleBasedClassificationProvider

LABELS = get_args(ClassificationCategory)
DATASET = Path(__file__).with_name("tickets.csv")


def main() -> None:
    with DATASET.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    if any(
        row["split"] not in {"train", "test"} or row["category"] not in LABELS
        for row in rows
    ):
        raise ValueError("Every ticket needs a valid split and category.")

    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    if {row["scenario"] for row in train} & {row["scenario"] for row in test}:
        raise ValueError("A scenario appears in both splits.")
    if {row["text"].strip().casefold() for row in train} & {
        row["text"].strip().casefold() for row in test
    }:
        raise ValueError("A ticket appears in both splits.")
    if any({row["category"] for row in split} != set(LABELS) for split in (train, test)):
        raise ValueError("Both splits must cover all categories.")

    # Fitting the complete pipeline here keeps test vocabulary and statistics out of training.
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression())
    model.fit([row["text"] for row in train], [row["category"] for row in train])

    test_text = [row["text"] for row in test]
    expected = [row["category"] for row in test]
    rules = RuleBasedClassificationProvider()
    predictions = {
        "Rules": [rules.classify(text).category for text in test_text],
        "TF-IDF + logistic regression": model.predict(test_text).tolist(),
    }

    print(f"{len(train)} training tickets, {len(test)} held-out tickets")
    incident = LABELS.index("incident")
    for name, predicted in predictions.items():
        scores = confusion_matrix(expected, predicted, labels=LABELS)
        correct_incidents = scores[incident, incident]
        incident_total = scores[incident].sum()
        macro_f1 = f1_score(expected, predicted, labels=LABELS, average="macro")
        print(f"\n{name}")
        print(f"Macro F1: {macro_f1:.3f}")
        print(
            f"Incident recall: {correct_incidents}/{incident_total} "
            f"({correct_incidents / incident_total:.1%})"
        )
        print(f"Correct predictions: {(scores.trace())}/{len(test)}")
        print(classification_report(expected, predicted, labels=LABELS, zero_division=0))
        print(f"Confusion matrix (rows actual, columns predicted): {', '.join(LABELS)}")
        print(scores)
        print("\nMisclassified tickets")
        for text, actual, guess in zip(test_text, expected, predicted, strict=True):
            if actual != guess:
                print(f"  {actual} -> {guess}: {text}")


if __name__ == "__main__":
    main()
