import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import inference_adk_31b_cast_budget as controller
from test_inference_adk_31b_cast_policy_prefix import rows


class CastBudget(unittest.TestCase):
    def test_observations_surround_both_screens_and_preserve_both_results(self):
        calls = []
        def observe(*a):
            calls.append('observe'); return dict(results=rows())
        def performance(*a, **kw):
            calls.append('performance'); (a[2]/'budget_screen').mkdir(); return dict(completed=True)
        def quality(*a, **kw):
            calls.append('quality'); return dict(short_canary_passed=False)
        with tempfile.TemporaryDirectory() as name, patch.object(controller, 'post', observe), patch.object(controller.canary.target, 'screen', performance), patch.object(controller.canary, 'screen', quality), patch.object(controller.canary.target.partition, 'verify_placement'):
            root = Path(name); result = controller.screen([], dict(port=0), root, None, clock=lambda: 0, spec=dict(pp_layer_partition=[]))
            self.assertEqual(calls, ['observe', 'performance', 'quality', 'observe'])
            self.assertEqual(json.loads((root/'budget_screen/result.json').read_text()), dict(completed=True))
            self.assertFalse(result['quality_canary']['short_canary_passed'])
            self.assertFalse(result['promoted']); self.assertFalse(result['full_quality_qualified']); self.assertFalse(result['sustained_50pct_qualified'])

    def test_bad_actual_policy_stops_before_any_model_screen(self):
        value = rows(); value[-1]['compiler_policy']['emulate_precision_casts'] = False
        with tempfile.TemporaryDirectory() as name, patch.object(controller, 'post', return_value=dict(results=value)), patch.object(controller.canary.target, 'screen') as performance, patch.object(controller.canary, 'screen') as quality:
            with self.assertRaises(ValueError):
                controller.screen([], dict(port=0), Path(name), None, clock=lambda: 0, spec={})
            performance.assert_not_called(); quality.assert_not_called()

    def test_performance_failure_preserves_partial_records_and_stops_canary(self):
        with tempfile.TemporaryDirectory() as name, patch.object(controller, 'post', return_value=dict(results=rows())), patch.object(controller.canary.target.partition, 'verify_placement'), patch.object(controller.canary.target, 'screen', side_effect=ValueError('lost original reply')), patch.object(controller.canary, 'screen') as quality:
            root = Path(name)
            with self.assertRaises(ValueError):
                controller.screen([], dict(port=0), root, None, clock=lambda: 0, spec=dict(pp_layer_partition=[]))
            quality.assert_not_called(); self.assertTrue((root/'native_cast_policy/before.json').exists())
            self.assertFalse((root/'summary.json').exists())

    def test_combined_summary_closes_the_actual_shared_observer(self):
        import inference_adk_metrics_10m as observer
        closed = []
        class Dummy:
            def __init__(self, *a, **kw): pass
            def start(self): pass
            def close(self): closed.append(True)
        def performance(*a, **kw):
            (a[2]/'budget_screen').mkdir(); return dict(completed=True)
        def campaign(*a, clock):
            return controller.screen(*a, clock=clock, spec=dict(pp_layer_partition=[]))
        with tempfile.TemporaryDirectory() as name, patch.object(controller, 'post', return_value=dict(results=rows())), patch.object(controller.canary.target.partition, 'verify_placement'), patch.object(controller.canary.target, 'screen', performance), patch.object(controller.canary, 'screen', return_value=dict(short_canary_passed=True)), patch.object(observer, 'HardwareCollectors', Dummy), patch.object(observer, 'Sampler', Dummy), patch.object(observer, 'ServerSamples', Dummy), patch.object(observer, 'wait_for_samples'):
            root = Path(name); observer.observe_campaign(campaign, [], dict(minutes=10, port=0), root, None, [])
            self.assertEqual(len(closed), 3)
            window = json.loads((root/'performance/window.json').read_text())
            self.assertGreaterEqual(window['measured_seconds'], 0)
            self.assertFalse(window['budget_exhausted'])


if __name__ == '__main__':
    unittest.main()
