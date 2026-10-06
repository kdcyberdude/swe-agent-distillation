"""CPU checks for plan publication and exact child cleanup boundaries."""
from pathlib import Path
import json
import signal
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'orchestration'))
import launch_BASE_shared_host_cycle_parent_v1 as parent
import shared_frozen_native_provider_v1 as provider


class ParentBoundaryTests(unittest.TestCase):
    def test_original_plan_roundtrip_keeps_actual_layout_order(self):
        plan = parent.make_plan()
        decoded = json.loads(parent.raw(plan, sort_keys=False))
        self.assertEqual(json.dumps(provider._checked_plan(decoded), sort_keys=True),
            json.dumps(decoded, sort_keys=True))
        self.assertEqual(list(decoded['specs']), list(plan['specs']))
        self.assertEqual(decoded['lengths'], {'dense': 58573455360, 'packed': 16535715840})
        with self.assertRaises(ValueError):
            provider._checked_plan(json.loads(parent.raw(plan)))

    def test_timeless_baseline_removes_only_variable_validation_time(self):
        old = {'owner': {'main_pid': 99}, 'observed_baseline_arm_elapsed_seconds': 7743.94272846,
            'validation_elapsed_seconds_charge_to_future_candidate': 2.8, 'historical_only': True}
        result = parent.timeless_baseline(old)
        self.assertEqual(result, {key: value for key, value in old.items()
            if key != 'validation_elapsed_seconds_charge_to_future_candidate'})
        self.assertIn('validation_elapsed_seconds_charge_to_future_candidate', old)

    def test_child_cleanup_never_signals_a_replaced_coordinator(self):
        owner = {'unit': 'test.service', 'main_pid': 99, 'main_start_ticks': 10,
            'control_group': '/test', 'cmdline': ['coordinator'], 'invocation_id': 'old'}
        with patch.object(parent.owned, 'identity', return_value={**owner, 'main_start_ticks': 11}), \
                patch.object(parent.os, 'pidfd_open') as descriptor:
            with self.assertRaisesRegex(RuntimeError, 'identity changed'):
                parent.close_owned_children(owner)
            descriptor.assert_not_called()

    def test_child_cleanup_inspects_owned_epoch_before_exact_signal(self):
        owner = {'unit': 'test.service', 'main_pid': 99, 'main_start_ticks': 10,
            'control_group': '/test', 'cmdline': ['coordinator'], 'invocation_id': 'old'}
        class Ops:
            def __init__(self): self.members = iter(({99, 101}, {99, 101}, {99}))
            def cgroup_pids(self, group):
                self.assert_group = group; return next(self.members)
            def start_ticks(self, pid): return 12
            def cmdline(self, pid): return ['owned-child']
        ops = Ops()
        with patch.object(parent.owned, 'Ops', return_value=ops), \
                patch.object(parent.owned, 'identity', return_value=owner), \
                patch.object(parent.os, 'pidfd_open', return_value=77) as opened, \
                patch.object(parent.os, 'close') as closed, \
                patch.object(parent.signal, 'pidfd_send_signal') as sent, \
                patch.object(parent.time, 'sleep'):
            result = parent.close_owned_children(owner)
        opened.assert_called_once_with(101); closed.assert_called_once_with(77)
        sent.assert_called_once_with(77, signal.SIGTERM)
        self.assertTrue(result['owned_children_gone'])
        self.assertEqual(result['signaled_epochs'], [{'pid': 101, 'start_ticks': 12,
            'cmdline': ['owned-child'], 'signal': 'SIGTERM'}])


if __name__ == '__main__':
    unittest.main()
