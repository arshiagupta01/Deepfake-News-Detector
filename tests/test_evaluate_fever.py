import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import evaluate_fever
from evaluate_fever import calculate_metrics


class FeverEvaluationTests(unittest.TestCase):
    def test_loaded_columns_put_evidence_in_premise_and_claim_in_hypothesis(self):
        class FakeTable:
            def to_pydict(self):
                return {
                    "premise": ["Evidence text"],
                    "hypothesis": ["Claim text"],
                    "label": [0],
                }

        fake_parquet = SimpleNamespace(read_table=lambda *_args, **_kwargs: FakeTable())
        fake_pyarrow = SimpleNamespace(parquet=fake_parquet)
        response = Mock(content=b"pinned-dataset-content")
        response.raise_for_status.return_value = None

        with patch.object(evaluate_fever.requests, "get", return_value=response):
            with patch.dict(sys.modules, {"pyarrow": fake_pyarrow}):
                claims, evidence, labels, _dataset_hash = evaluate_fever.load_examples()

        self.assertEqual(claims, ["Claim text"])
        self.assertEqual(evidence, ["Evidence text"])
        self.assertEqual(labels, [0])

    def test_model_receives_evidence_as_premise_and_claim_as_hypothesis(self):
        class FakeBatch(dict):
            def to(self, _device):
                return self

        class FakeLogits:
            def argmax(self, dim):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return [0]

        class FakeModel:
            config = SimpleNamespace(
                id2label={0: "entailment", 1: "neutral", 2: "contradiction"}
            )

            def to(self, _device):
                return self

            def eval(self):
                return None

            def __call__(self, **_batch):
                return SimpleNamespace(logits=FakeLogits())

        tokenizer = Mock(return_value=FakeBatch())
        fake_torch = SimpleNamespace(
            device=lambda name: name,
            cuda=SimpleNamespace(is_available=lambda: False),
            inference_mode=nullcontext,
        )
        fake_transformers = SimpleNamespace(
            AutoModelForSequenceClassification=SimpleNamespace(
                from_pretrained=Mock(return_value=FakeModel())
            ),
            AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
        )

        with patch.object(
            evaluate_fever,
            "load_examples",
            return_value=(["Claim text"], ["Evidence text"], [0], "dataset-hash"),
        ):
            with patch.dict(
                sys.modules,
                {"torch": fake_torch, "transformers": fake_transformers},
            ):
                report = evaluate_fever.evaluate(limit=None, batch_size=1)

        self.assertEqual(tokenizer.call_args.args[0], ["Evidence text"])
        self.assertEqual(tokenizer.call_args.args[1], ["Claim text"])
        self.assertEqual(report["metrics"]["accuracy"], 1.0)


class FeverMetricsTests(unittest.TestCase):
    def test_metrics_use_three_class_macro_precision_and_accuracy(self):
        result = calculate_metrics(
            gold_labels=[0, 0, 1, 1, 2, 2],
            predicted_labels=[0, 1, 1, 1, 0, 2],
        )

        self.assertAlmostEqual(result["accuracy"], 4 / 6)
        self.assertAlmostEqual(result["per_class"]["entailment"]["precision"], 1 / 2)
        self.assertAlmostEqual(result["per_class"]["neutral"]["precision"], 2 / 3)
        self.assertAlmostEqual(result["per_class"]["contradiction"]["precision"], 1)
        self.assertAlmostEqual(result["macro_precision"], (0.5 + 2 / 3 + 1) / 3)

    def test_metrics_reject_empty_or_unequal_label_lists(self):
        with self.assertRaises(ValueError):
            calculate_metrics([], [])
        with self.assertRaises(ValueError):
            calculate_metrics([0], [0, 1])


if __name__ == "__main__":
    unittest.main()
