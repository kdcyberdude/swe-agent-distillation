"""CPU-only refusal: an absent snapshot must preserve prior hook/thread policy."""
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import V8_eight_stream_fixed_six_storage_v1 as storage


class Checks(unittest.TestCase):
    def test_unobserved_refusal_restores_existing_hook_and_disabled_policy(self):
        state = {'enabled': False}

        @contextmanager
        def policy(enabled):
            prior = state['enabled']
            state['enabled'] = enabled
            try:
                yield
            finally:
                state['enabled'] = prior

        torch = SimpleNamespace(autograd=SimpleNamespace(
            is_multithreading_enabled=lambda: state['enabled'],
            set_multithreading_enabled=policy))
        backend = SimpleNamespace(__file__=__file__)
        helpers = SimpleNamespace(measured=lambda *args: (
            ('fixture-output',), {'peak_allocated_bytes': 1, 'peak_reserved_bytes': 1}))
        prior = sys.getprofile()
        hook = lambda frame, event, arg: None
        sys.setprofile(hook)
        try:
            with self.assertRaisesRegex(ValueError, 'full pending snapshot required'):
                storage.storage_call(torch, helpers, backend, 8, {}, [], None, None)
            self.assertFalse(state['enabled'])
            self.assertIs(sys.getprofile(), hook)
            self.assertNotIn('torch', sys.modules)
        finally:
            sys.setprofile(prior)


if __name__ == '__main__':
    unittest.main()
