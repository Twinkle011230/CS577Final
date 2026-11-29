import copy
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_saved_runs import metrics, paired, predict, select_threshold, LABELS
from notebook_functions import load_functions


def examples():
    return [dict(language="x", idiom_key=idiom, label=label,
                 prediction=label, label_scores={"literal": 0, "figurative": value})
            for idiom in ("a", "b") for label, value in [("literal", -1), ("figurative", 1)]]


class AnalysisTests(unittest.TestCase):
    def test_notebook_metrics_agree_for_all_binary_predictions(self):
        ns = load_functions(ROOT / "CS_577.ipynb", ["score_predictions", "paired_correctness"], {"LABELS": LABELS})
        for mask in range(16):
            guesses = [LABELS[(mask >> i) & 1] for i in range(4)]
            self.assertEqual(metrics(examples(), guesses), ns["score_predictions"](examples(), guesses))

    def test_order_does_not_change_pair_identity(self):
        rows = list(reversed(examples()))
        self.assertEqual(metrics(rows)["paired_accuracy"], 1)

    def test_rejects_missing_or_duplicate_reading(self):
        for rows in (examples()[:-1], examples() + [examples()[0]]):
            with self.assertRaises(ValueError):
                paired(rows, [r["prediction"] for r in rows])

    def test_idiom_only_deterministic_zero(self):
        self.assertEqual(metrics(examples(), ["literal"] * 4)["paired_accuracy"], 0)
        self.assertEqual(metrics(examples(), ["literal"] * 4)["balanced_accuracy"], .5)

    def test_tie_prefers_literal(self):
        rows = examples()
        rows[0]["label_scores"] = dict(literal=-1, figurative=-1)
        self.assertEqual(predict(rows)[0], "literal")

    def test_calibration_uses_dev_and_keeps_zero_on_tie(self):
        rows = examples()
        before = copy.deepcopy(rows)
        self.assertEqual(select_threshold(rows), 0)
        self.assertEqual(rows, before)
        for row in rows:
            row["label_scores"]["figurative"] += 2
        threshold = select_threshold(rows)
        self.assertEqual(metrics(rows, predict(rows, threshold))["paired_accuracy"], 1)

    def test_completion_marker_rejects_changed_hyperparameters(self):
        import tempfile, json
        ns = load_functions(ROOT / "CS_577.ipynb", ["validate_existing_runs"],
                            {"json": json, "LR": 1e-4, "BATCH_SIZE": 8, "EPOCHS": 3, "LORA_RANK": 8})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "Arabic_UAE/17/target_only/dev_complete.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(learning_rate=2e-4, batch_size=8, epochs=3, rank=8)))
            with self.assertRaisesRegex(ValueError, "EXPERIMENT_TAG"):
                ns["validate_existing_runs"](root)


if __name__ == "__main__":
    unittest.main()
