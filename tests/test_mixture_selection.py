import sys
from pathlib import Path
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_mixture_experiment import choose, freeze


class MixtureSelectionTests(unittest.TestCase):
    def test_common_winner_is_not_best_single_language(self):
        rows = []
        for name, scores in [("a", [.9, .2]), ("b", [.6, .6])]:
            for target, score in zip(["Arabic_UAE", "Javanese"], scores):
                rows.append(dict(condition=name, target=target, seed=17,
                                 paired_accuracy=score, balanced_accuracy=score))
        winner, _ = choose(rows, ["a", "b"])
        self.assertEqual(winner["condition"], "b")
        rows[0]["seed"] = 29
        with self.assertRaises(AssertionError):
            choose(rows, ["a", "b"])

    def test_frozen_selection_cannot_change(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "selection.json"
            freeze(path, {"winner": "a"})
            freeze(path, {"winner": "a"})
            with self.assertRaises(AssertionError):
                freeze(path, {"winner": "b"})


if __name__ == "__main__":
    unittest.main()
