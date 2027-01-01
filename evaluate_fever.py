from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import requests

DATASET_ID = "pietrolesci/nli_fever"
DATASET_REVISION = "09de73b2189fa60c9cdf77516ded599ecdf2857d"
DATASET_URL = (
    "https://huggingface.co/datasets/pietrolesci/nli_fever/resolve/"
    f"{DATASET_REVISION}/default/dev/0000.parquet"
)
MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MODEL_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
LABELS = ("entailment", "neutral", "contradiction")
REPORT_PATH = Path(__file__).resolve().parent / "reports" / "fever_nli_evaluation.json"


def calculate_metrics(
    gold_labels: list[int], predicted_labels: list[int]
) -> dict[str, object]:
    if not gold_labels or len(gold_labels) != len(predicted_labels):
        raise ValueError("Gold and predicted labels must be non-empty and equal in length.")

    confusion = [[0 for _ in LABELS] for _ in LABELS]
    for gold, predicted in zip(gold_labels, predicted_labels):
        if gold not in range(len(LABELS)) or predicted not in range(len(LABELS)):
            raise ValueError("Labels must be indices 0, 1, or 2.")
        confusion[gold][predicted] += 1

    class_metrics = {}
    precisions = []
    f1_scores = []
    for index, label in enumerate(LABELS):
        true_positive = confusion[index][index]
        false_positive = sum(confusion[row][index] for row in range(len(LABELS))) - true_positive
        false_negative = sum(confusion[index]) - true_positive
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        precisions.append(precision)
        f1_scores.append(f1)
        class_metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(confusion[index]),
        }

    accuracy = sum(confusion[index][index] for index in range(len(LABELS))) / len(gold_labels)
    return {
        "accuracy": accuracy,
        "macro_precision": sum(precisions) / len(precisions),
        "macro_f1": sum(f1_scores) / len(f1_scores),
        "per_class": class_metrics,
        "confusion_matrix": {
            "labels": list(LABELS),
            "rows_are_gold_columns_are_predicted": confusion,
        },
    }


def load_examples() -> tuple[list[str], list[str], list[int], str]:
    from pyarrow import parquet

    response = requests.get(DATASET_URL, timeout=60)
    response.raise_for_status()
    content = response.content
    table = parquet.read_table(BytesIO(content), columns=["premise", "hypothesis", "label"])
    columns = table.to_pydict()
    evidence = columns["premise"]
    claims = columns["hypothesis"]
    labels = columns["label"]
    if not claims or any(label is None or label not in range(len(LABELS)) for label in labels):
        raise ValueError("The pinned FEVER development split is empty or has unlabeled rows.")
    return claims, evidence, labels, hashlib.sha256(content).hexdigest()


def evaluate(limit: int | None, batch_size: int) -> dict[str, object]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    claims, evidence, gold_labels, dataset_sha256 = load_examples()
    if limit is not None:
        claims = claims[:limit]
        evidence = evidence[:limit]
        gold_labels = gold_labels[:limit]
    if not claims:
        raise ValueError("No benchmark examples were selected.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        use_fast=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        use_safetensors=True,
    ).to(device)
    model.eval()

    id_to_label = {
        int(index): str(label).casefold()
        for index, label in model.config.id2label.items()
    }
    if [id_to_label.get(index) for index in range(len(LABELS))] != list(LABELS):
        raise ValueError(f"Unexpected model label order: {id_to_label}")

    predictions: list[int] = []
    for start in range(0, len(claims), batch_size):
        batch = tokenizer(
            evidence[start : start + batch_size],
            claims[start : start + batch_size],
            truncation="only_first",
            max_length=512,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            logits = model(**batch).logits
        predictions.extend(logits.argmax(dim=-1).cpu().tolist())

    return {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "split": "dev",
            "sha256": dataset_sha256,
            "examples": len(gold_labels),
            "task": "claim-evidence pair classification; not end-to-end claim retrieval",
        },
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "device": str(device),
        },
        "metrics": calculate_metrics(gold_labels, predictions),
        "limitations": [
            "FEVER is a Wikipedia-based benchmark and does not represent every topic or current events.",
            "This measures inference when a claim-evidence pair is already supplied.",
            "It does not measure source retrieval, Google Fact Check search quality, or real-world truth detection.",
            "The model was trained using FEVER-related data, so this is not an independent out-of-domain test.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a Hugging Face NLI model on labeled FEVER claim-evidence pairs."
    )
    parser.add_argument("--limit", type=int, help="Evaluate only the first N examples.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, default=REPORT_PATH)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")

    report = evaluate(args.limit, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    print(f"\nSaved metrics to {args.output}")


if __name__ == "__main__":
    main()
