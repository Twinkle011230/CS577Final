"""Check that additive contrasts retain the exact target examples and budgets."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prepare_additive_experiment import build


def make_pair(language,number):
    return [dict(language=language,idiom_key=f"idiom_{number}",label=label,
                 sentence=f"{language} sentence {number} {label}") for label in ("literal","figurative")]


class AdditiveTests(unittest.TestCase):
    def setUp(self):
        self.target=[r for i in range(50) for r in make_pair("Javanese",i)]
        self.core=self.target[:50]
        aux=[r for language,n in (("Sundanese",8),("Japanese",8),("Arabic_Syrian",9))
             for i in range(n) for r in make_pair(language,i)]
        aux.sort(key=lambda r:r["label"])
        self.multi=self.core+aux
        self.related=self.core+sorted([r for i in range(25) for r in make_pair("Sundanese",i)],key=lambda r:r["label"])

    def test_contrasts_preserve_target_and_change_only_extra_rows(self):
        result=build(self.target,self.multi,self.related)
        for rows in result.values():
            self.assertEqual(rows[:100],self.target)
            self.assertEqual(len(rows),150)
            self.assertEqual(Counter(r["label"] for r in rows),{"literal":75,"figurative":75})
        self.assertEqual(result["target_repeat150"][100:],self.core)
        for name,extra in (("additive_multilingual",self.multi[50:]),("additive_related",self.related[50:])):
            self.assertCountEqual(result[name][100:],extra)
            self.assertEqual([r["label"] for r in result[name]],[r["label"] for r in result["target_repeat150"]])
        self.assertEqual(result["multilingual_target_finish"],result["additive_multilingual"])

    def test_rejects_conflicting_target_core(self):
        changed=[dict(r) for r in self.multi]
        changed[0]["sentence"]="Different training example"
        with self.assertRaises(AssertionError):build(self.target,changed,self.related)

    def test_rejects_incomplete_auxiliary_pairs(self):
        with self.assertRaises(AssertionError):build(self.target,self.multi[:-1],self.related)


if __name__=="__main__":unittest.main()
