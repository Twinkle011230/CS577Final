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

    def test_paired_balances_every_language_and_preserves_idiom_pairs(self):
        rows=[dict(language=str(i%4),idiom_key=str(i),label=label)
              for i in range(50) for label in ("literal","figurative")]
        for seed in (17,29,43):
            batches=make_batches(rows,random.Random(seed),"paired")
            self.assertEqual(len(batches),13)
            self.assertEqual(sorted(i for b in batches for i in b),list(range(100)))
            for batch in batches:
                keys={(rows[i]["language"],rows[i]["idiom_key"]) for i in batch}
                self.assertEqual(len(keys)*2,len(batch))
                for language in {rows[i]["language"] for i in batch}:
                    labels=[rows[i]["label"] for i in batch if rows[i]["language"]==language]
                    self.assertEqual(labels.count("literal"),labels.count("figurative"))
        with self.assertRaises(ValueError):make_batches(rows[:-1],random.Random(17),"paired")


if __name__ == "__main__":unittest.main()
