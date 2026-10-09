"""Focused V2 authority/budget/owned-cleanup checks; no real services or requests."""
import ast
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import grpo31_current_diagnostic_v2 as d
import grpo31_current_diagnostic_actor_v2 as a
import grpo31_current_actor_900s_v2 as c


class Checks(unittest.TestCase):
    def test_core_and_worker_only_declared_seams(self):
        self.assertTrue(all(n == 1 for n in d.SEMANTIC_SEAMS.values()))
        self.assertTrue(all(n == 1 for n in a.SEAMS.values()))
        import grpo31_current_diagnostic_v1 as prior
        for name in ('recipe', 'install_numeric', 'balanced_gate', 'verify_call', 'model_witness'):
            self.assertEqual(getattr(d, name).__code__.co_code, getattr(prior, name).__code__.co_code)
            self.assertEqual(getattr(d, name).__code__.co_consts, getattr(prior, name).__code__.co_consts)
        # The HTTP limits changed, not request body/numeric response publication.
        old = ast.parse(a.ORIGINAL_PATH.read_text())
        transformed = ast.parse(ast.unparse(a._tree))
        old_request = next(n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == 'request')
        new_request = next(n for n in transformed.body if isinstance(n, ast.FunctionDef) and n.name == 'request')
        new_request.body = [n for n in new_request.body if not (
            isinstance(n, ast.With) and 'body.raw.json' in ast.unparse(n)
            or isinstance(n, ast.Expr) and ast.unparse(n).startswith('transport.update(raw_request_body_sha256='))]
        for n in ast.walk(new_request):
            if isinstance(n, ast.Constant) and n.value == 520: n.value = 3000
            elif isinstance(n, ast.Constant) and n.value == 35: n.value = 180
        self.assertEqual(ast.dump(old_request), ast.dump(new_request))

    def test_no_admission_before_framework_and_no_compactor(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'manifest.json'
            d.write(path, dict(diagnostic_schema=d.SCHEMA, diagnostic_role='actor', optimizer_admission=False,
                root_authorized_once=False, GPU_input_layout='none', policy_version='base'))
            with self.assertRaisesRegex(ValueError, 'Explicit original BASE diagnostic'):
                d.preflight(path)
        with self.assertRaisesRegex(ValueError, 'actor-only'):
            a.build('compactor', 'RESUMFROZENNONE', 8053)
        self.assertNotIn('torch', sys.modules)

    def test_all_bounds_fit_without_old_cap_relabeling(self):
        self.assertEqual((c.SETUP_SECONDS, c.CAPACITY_SECONDS, c.SHORT_SECONDS, c.CLEANUP_SECONDS), (220, 530, 45, 45))
        self.assertLess(220 + 530 + 45 + 45 + 20, 900)
        self.assertIn(840, a._build.__code__.co_consts)
        self.assertIn(520, a.request.__code__.co_consts)
        self.assertIn(35, a.request.__code__.co_consts)
        self.assertEqual(d.ORIGINAL_SHA, '3fb2c9d332eac0c47f7c78d6762d558cb6f344298e88ff4beb7bb02c3f746a2a')
        self.assertNotIn('lease_run_parallel_v1.py', Path(c.__file__).read_text())

    def test_original_service_limits_and_inherited_cpu_affinity(self):
        m = dict(id='RESUMHEADPP1TESTV2', command=['/usr/bin/env', '--chdir=/x', '/usr/bin/python3', '/x/worker.py'],
            resource_request=dict(artifact_root='/tmp/declared-test', timeout_seconds=840, timeout_stop_seconds=20,
                cpu_threads=8, host_ram_peak_gib_estimate=64, host_ram_reserve_gib=0))
        argv = c.service_argv(m, list(range(8)))
        self.assertIn('--property=RuntimeMaxSec=840', argv)
        self.assertIn('--property=TimeoutStopSec=20', argv)
        self.assertIn('--property=MemoryMax=68719476736', argv)
        self.assertIn('--property=AllowedCPUs=0,1,2,3,4,5,6,7', argv)
        self.assertEqual(argv[-4:], m['command'])

    def test_exact_cleanup_and_terminal_natural_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            owner = dict(unit='grpo-lab-test.service', allowed_cmdlines=[['python3']], invocation_id='test',
                         main_pid=10, main_start_ticks=20, control_group='/test')
            m = dict(id='RESUMHEADPP1TESTV2', resource_request=dict(artifact_root=folder))
            for state in ('active', 'failed'):
                calls = []
                ops = SimpleNamespace(show=lambda unit: {'ActiveState': state},
                    terminate_exact_pid=lambda pid, ticks: calls.append((pid, ticks)))
                p = SimpleNamespace(Ops=lambda: ops, identity=lambda *args, **kwargs: owner,
                    terminal_owned=lambda *args: {'state': 'failed', 'main_pid': 0})
                value = c.cleanup(p, owner, m, time.monotonic() + 1)
                self.assertEqual(calls, [(10, 20)] if state == 'active' else [])
                self.assertFalse(value['private_TMP']['created'])
            p.identity = lambda *args, **kwargs: dict(owner, main_start_ticks=21)
            ops.show = lambda unit: {'ActiveState': 'active'}
            with self.assertRaisesRegex(ValueError, 'epoch changed'):
                c.cleanup(p, owner, m, time.monotonic() + 1)

    def test_short_raw_finite_failure_is_not_density_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder); d.write(out / 'request.json', c.short_body())
            value = dict(id='chat-test', model=d.MODEL.name, prompt_token_ids=[2, 235],
                choices=[dict(token_ids=[235], logprobs=dict(content=[dict(logprob=-1.)]))],
                usage=dict(prompt_tokens=2, completion_tokens=1))
            d.write(out / 'response.json', value)
            result = c.raw_short_gate(out, {})
            self.assertFalse(result['strict_native_density_qualified'])
            self.assertEqual(result['original_mean_max_limits'], [.02, .10])
            value['choices'][0]['logprobs']['content'][0]['logprob'] = float('inf')
            (out / 'response.json').write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'Finite raw action'):
                c.raw_short_gate(out, {})

    def test_exact_raw_http_retention_and_new_inactivity_cap(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); body = c.short_body(); d.write(root / 'body.json', body)
            raw = b'{ "id" : "chat-test", "unused_spacing" : true }\n'
            calls = []
            class HTTP:
                status = 200; headers = {}
                def __enter__(self): return self
                def __exit__(self, *args): return False
                def read(self, cap): return raw
            def request(call, timeout):
                calls.append((call.data, timeout)); return HTTP()
            m = dict(diagnostic_role='actor', resource_request=dict(ports=[8052]))
            d.write(root / 'manifest.json', m)
            with patch.object(d, 'preflight', return_value=m), patch.object(a, 'owned', return_value={'epoch': 'test'}), \
                    patch.object(a.urllib.request, 'urlopen', side_effect=request):
                transport = a.request(root / 'manifest.json', root / 'short', body_path=root / 'body.json')
            self.assertEqual(calls, [(json.dumps(body).encode(), 35)])
            self.assertEqual((root / 'short/request-body.raw.json').read_bytes(), calls[0][0])
            self.assertEqual((root / 'short/response-body.raw.json').read_bytes(), raw)
            self.assertEqual(transport['raw_response_body_sha256'], d.sha(root / 'short/response-body.raw.json'))


if __name__ == '__main__': unittest.main()
