import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from training_phases import phase_plan,optimizer_steps


class PhasePlanTests(unittest.TestCase):
    def test_constant_plan_is_unchanged(self):
        self.assertEqual(phase_plan(3,.0002),([.0002]*3,[]))

    def test_staged_plan(self):
        rates=[.0002]*3+[.0001]*3
        self.assertEqual(phase_plan(6,.0002,rates,[4]),(rates,[4]))

    def test_invalid_plans_fail_before_training(self):
        for rates,resets in [([.0002],[]),([.0002,float('nan'),.0001],[]),
            ([.0002,0,.0001],[]),([.0001]*3,[]),([.0002]*3,[4]),
            ([.0002]*3,[2,2]),([.0002]*3,[1.5])]:
            with self.subTest(rates=rates,resets=resets),self.assertRaises(ValueError):
                phase_plan(3,.0002,rates,resets)

    def test_state_counter_records_reset(self):
        class Counter:
            def __init__(self,value):self.value=value
            def item(self):return self.value
        class Optimizer:pass
        optimizer=Optimizer()
        optimizer.state={0:{'step':Counter(21)},1:{'step':Counter(21)}}
        self.assertEqual(optimizer_steps(optimizer),[21])
        optimizer.state={}
        self.assertEqual(optimizer_steps(optimizer),[])


if __name__=='__main__':unittest.main()
