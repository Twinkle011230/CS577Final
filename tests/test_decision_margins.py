import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from analyze_decision_margins import decompose


def example(label,value):
    return dict(language="Javanese",idiom_key="example",label=label,
        prediction="figurative" if value>0 else "literal",
        label_scores={"literal":-10.,"figurative":-10.+value})


class DecisionMarginTests(unittest.TestCase):
    def test_offset_can_hide_correct_context_order(self):
        result=decompose([example("literal",1.),example("figurative",2.)])
        self.assertEqual(result["paired_accuracy"],0.)
        self.assertEqual(result["pair_order_accuracy"],1.)
        self.assertEqual(result["oracle_threshold_paired"],1.)

    def test_wrong_order_cannot_be_repaired_by_threshold(self):
        result=decompose([example("literal",2.),example("figurative",1.)])
        self.assertEqual(result["pair_order_accuracy"],0.)
        self.assertEqual(result["oracle_threshold_paired"],0.)

    def test_tied_scores_cannot_disambiguate_a_pair(self):
        result=decompose([example("literal",0.),example("figurative",0.)])
        self.assertEqual(result["paired_accuracy"],0.)
        self.assertEqual(result["pair_order_accuracy"],0.)
        self.assertEqual(result["oracle_threshold_paired"],0.)


if __name__=="__main__":unittest.main()
