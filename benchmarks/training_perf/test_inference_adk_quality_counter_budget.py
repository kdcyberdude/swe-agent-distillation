import unittest
from unittest.mock import patch

import inference_adk_quality_counter_budget as controller


class CounterBudget(unittest.TestCase):
    def test_quality_duration_extends_actual_native_factory_and_restores_it(self):
        calls=[];result=object()
        class Original:
            def __init__(self,directory,duration):calls.append((directory,duration))
        def run():
            controller.metrics.HardwareCollectors('quality',duration=660)
            return result
        with patch.object(controller.metrics,'HardwareCollectors',Original):
            self.assertIs(controller.run_with_quality_counter_budget(run),result)
            self.assertIs(controller.metrics.HardwareCollectors,Original)
        self.assertEqual(calls,[('quality',1100)])

    def test_failure_restores_native_observer_and_rejects_unreviewed_contract(self):
        class Original:pass
        with patch.object(controller.metrics,'HardwareCollectors',Original):
            def run():
                controller.metrics.HardwareCollectors('quality',duration=720)
            with self.assertRaises(ValueError):controller.run_with_quality_counter_budget(run)
            self.assertIs(controller.metrics.HardwareCollectors,Original)


if __name__=='__main__':unittest.main()
