"""No-network checks of the one repaired route and unchanged parent lifecycle."""
import ast
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import e2b_offpolicy_parent_v1 as original
import e2b_offpolicy_parent_v2 as candidate


class Routes(unittest.TestCase):
    def test_http_urls_payload_gate_and_timeout(self):
        runtime = candidate.prepared()
        requests, gates = [], []

        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return b'{"actual":true}'

        def opened(request, timeout):
            requests.append((request.full_url, request.data, request.headers, timeout))
            return Response()

        parent = SimpleNamespace(packet={'actor': {'endpoint': 'http://127.0.0.1:18080/v1'}},
                                 gate=lambda: gates.append('gate'))
        cases = (('/models', None, 5, '/v1/models'),
                 ('/tokenize', {'messages': [{'role': 'user', 'content': 'same prompt'}]}, 7, '/tokenize'),
                 ('/collective_rpc', {'method': 'same_rpc'}, 35, '/collective_rpc'),
                 ('/chat/completions', {'model': 'same_alias'}, 120, '/v1/chat/completions'))
        with patch.dict(runtime.Parent.http.__globals__, urlopen=opened):
            for path, body, timeout, expected in cases:
                value, raw = runtime.Parent.http(parent, path, body, timeout)
                self.assertEqual(value, {'actual': True})
                self.assertEqual(raw, '{"actual":true}')
                url, data, headers, actual_timeout = requests[-1]
                self.assertEqual(url, 'http://127.0.0.1:18080'+expected)
                self.assertEqual(data, None if body is None else json.dumps(body).encode())
                self.assertEqual(headers, {'Content-type': 'application/json'})
                self.assertEqual(actual_timeout, timeout)
        self.assertEqual(gates, ['gate']*4)
        self.assertNotIn('torch', sys.modules)

    def test_only_route_and_parent_version_change_in_runtime_ast(self):
        old = original.prepared(); new = candidate.prepared()
        namespace = {'__name__': '_route_source_test', '__file__': candidate.__file__,
                     'ROUTE_BEFORE': candidate.ROUTE_BEFORE, 'ROUTE_AFTER': candidate.ROUTE_AFTER}
        exec(compile(candidate.module_source(), str(candidate.SOURCE), 'exec'), namespace)
        old_code = original.lifecycle_source(); new_code = namespace['lifecycle_source']()
        restored = new_code.replace(candidate.ROUTE_AFTER, candidate.ROUTE_BEFORE)
        restored = restored.replace('e2b_prospective_offpolicy_parent_v2', 'e2b_prospective_offpolicy_parent_v1')
        self.assertEqual(ast.dump(ast.parse(restored)), ast.dump(ast.parse(old_code)))
        for name in ('start_actor', 'rpc', 'run', 'gate', 'spawn', 'wait', '_learn', '_reload_actor', '_learner_phase'):
            self.assertEqual(getattr(new.Parent, name).__code__.co_code, getattr(old.Parent, name).__code__.co_code)
        self.assertEqual(new.__file__, str(candidate.Path(candidate.__file__).resolve()))
        self.assertIs(new.learner, old.learner)
        self.assertEqual(new.LEARNER, old.LEARNER)

    def test_owner_and_admission_guards_remain_before_transport(self):
        runtime = candidate.prepared()
        parent = SimpleNamespace(packet={'actor': {'endpoint': 'http://127.0.0.1:18080/v1'}},
                                 gate=lambda: (_ for _ in ()).throw(ValueError('owned guard')))
        with patch.dict(runtime.Parent.http.__globals__, urlopen=lambda *a, **k: self.fail('transport before gate')):
            with self.assertRaisesRegex(ValueError, 'owned guard'):
                runtime.Parent.http(parent, '/tokenize', {})
        self.assertIn("HERE/'e2b_offpolicy_parent_v1.py'", candidate.module_source())
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main(verbosity=2)
