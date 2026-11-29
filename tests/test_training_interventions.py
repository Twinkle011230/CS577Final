import random
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from training_interventions import make_batches


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"label": "literal" if i<50 else "figurative"} for i in range(100)]

    def test_balanced_preserves_examples_steps_and_tail(self):
        for seed in [17,29,43]:
            batches = make_batches(self.rows, random.Random(seed), "balanced")
            self.assertEqual(len(batches), 13)
            self.assertEqual(sorted(i for b in batches for i in b), list(range(100)))
            self.assertEqual(len(batches[-1]), 4)
            for b in batches:
                self.assertEqual(sum(self.rows[i]["label"]=="literal" for i in b), len(b)//2)

    def test_random_preserves_original_shuffle_across_epochs(self):
        old, new = random.Random(17), random.Random(17)
        for _ in range(3):
            order = list(range(100)); old.shuffle(order)
            self.assertEqual(make_batches(self.rows,new), [order[i:i+8] for i in range(0,100,8)])

    def test_rejects_unbalanced_data(self):
        with self.assertRaises(ValueError):make_batches(self.rows[:-1],random.Random(17),"balanced")


if __name__ == "__main__":unittest.main()
