"""Independent CPU negatives for partial drain and caller exception boundaries."""
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import test_V8_eight_stream_component_v1 as fixture


def policy():
    config = lambda: SimpleNamespace(_attn_implementation=fixture.caller.ORIGINAL)
    return SimpleNamespace(config=config(), text_model=SimpleNamespace(layers=[
        SimpleNamespace(self_attn=SimpleNamespace(config=config())) for _ in range(60)]))


class PeerBoundaryChecks(unittest.TestCase):
    def test_last_V_add_failure_retains_front_packet_through_all_first_fences(self):
        ns, events, state, tensor, context, _ = fixture.fake_leaf()
        wait = ns['torch'].cuda.Event.synchronize
        original_wait = inspect.getclosurevars(wait).nonlocals['synchronize']
        references = inspect.getclosurevars(original_wait).nonlocals['references']
        original_add = tensor.add_
        original_fence = ns['torch'].cuda.Stream.synchronize
        fenced = []

        def add(self, other):
            result = original_add(self, other)
            if self.name == 'V' and other.call == 0:
                raise RuntimeError('peer final V addition failure')
            return result

        def fence(self):
            if len(fenced) < 8:
                self_refs = references[0]
                self_assert = all(ref() is not None for ref in self_refs)
                if not self_assert:
                    raise AssertionError('Front packet died before cleanup fencing')
                fenced.append(self.cuda_stream)
            return original_fence(self)

        tensor.add_ = add
        ns['torch'].cuda.Stream.synchronize = fence
        with self.assertRaisesRegex(RuntimeError, 'final V addition'):
            with ns['stream_scope'](0):
                ctx, dy = context(4, 512, None)
                ns['_EightStreamBackward'].backward(ctx, dy)
        self.assertEqual([(e[1], e[2]) for e in events if e[0] == 'drain'],
                         [(0, 'Q'), (0, 'K'), (0, 'V')])
        self.assertEqual(fenced, list(reversed(range(1, 9))))
        self.assertFalse(state.returned)
        self.assertIsNone(ns['_streams'])
        self.assertEqual(ns['scope_readout']()['eligible_backwards'], 0)

    def test_caller_body_and_fence_failure_restore_all_configs_and_refuse_success(self):
        caller = fixture.caller
        actual_policy = policy()
        ns, events, _, _, _, _ = fixture.fake_leaf(fail_fence=7)
        ns['register_training_backend'] = lambda: ns['NAME']
        with patch.dict(sys.modules, {ns['NAME']: SimpleNamespace(**ns)}):
            with self.assertRaisesRegex(RuntimeError, 'synchronization failure'):
                with caller.attention_scope(actual_policy, 0, enabled=True,
                        qualification={'both_actual_eight_stream_components_qualified': True}) as row:
                    self.assertTrue(all(c._attn_implementation == caller.BACKEND for c in
                        [actual_policy.config, *[l.self_attn.config for l in actual_policy.text_model.layers]]))
                    raise ValueError('peer caller body failure')
        self.assertEqual([e[1] for e in events if e[0] == 'fence_stream'],
                         list(reversed(range(1, 9))))
        self.assertFalse(caller._ACTIVE)
        self.assertTrue(row['all61_original_configs_restored'])
        self.assertIsNone(row['scope_statistics'])
        self.assertTrue(all(c._attn_implementation == caller.ORIGINAL for c in
            [actual_policy.config, *[l.self_attn.config for l in actual_policy.text_model.layers]]))
        self.assertIsNone(ns['_streams'])
        self.assertFalse(ns['scope_readout']()['all_streams_fenced'])


if __name__ == '__main__':
    unittest.main()
