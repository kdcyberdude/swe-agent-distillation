"""Focused exact-path, saved-proof and continuation namespace regressions."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import paired_internal_validation_exact8_cleanup_v1 as cleanup
import root_recover_actual_paired_saved_attempts_v1 as recovery
import paired_internal_validation_continuation_entry_v1 as entry
import launch_paired_internal_validation_continuation_parent_v1 as parent


class FocusedChecks(unittest.TestCase):
    def test_exact_eight_paths_and_wrong_task_refuse_before_commands(self):
        calls = []
        clean = cleanup.AttemptDockerCleanup(command=lambda argv: calls.append(argv) or '')
        paths = cleanup.exact_paths()
        self.assertEqual(len(paths), 8)
        for path in paths: self.assertTrue(clean(path)['reconciled'])
        before = len(calls)
        for path in (paths[0].with_name('attempt_00_seed_2026100600'),
                paths[0].with_name('attempt_00_rich_3471_seed_2026100600'), paths[0].parent / 'other'):
            with self.assertRaises(ValueError): clean(path)
        self.assertEqual(before, len(calls))

    def test_task_container_ambiguity_and_unrelated_mount(self):
        cid = 'a' * 64; run = cleanup.exact_paths()[0]
        item = {'Id': cid, 'Name': '/agent-22-fastapi_14360', 'Mounts':
            [{'Type': 'bind', 'Destination': '/other', 'Source': str(run / 'workspace')}]}
        clean = cleanup.AttemptDockerCleanup(command=lambda argv:
            cid + '\n' if argv[1] == 'ps' else json.dumps([item]))
        with self.assertRaisesRegex(ValueError, 'ambiguous attempt mount'): clean(run)
        item['Mounts'][0]['Source'] = '/tmp/unrelated'
        self.assertEqual(clean(run)['owned_before'], [])

    def test_saved_original_validator_compares_published_bytes(self):
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            run = Path(directory); output = run / 'validation_current_proofs'; output.mkdir()
            stream = run / 'actual_http_calls.jsonl'; stream.write_text('{}\n')
            http = {'request_kind': 'agent', 'request_body_sha256': 'request',
                'response_body_sha256': 'response', 'proxy_upstream_endpoint': 'http://original'}
            case = {'episode_segment_index': 0, 'native_join': {'raw_request_sha256': 'request', 'raw_response_sha256': 'response'}}
            strict = {'strict_selected_actions_pass': True, 'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1}}
            result = {'grader_version': 'fixture', 'all_agent_cases': [case], 'all_agent_calls': 1, 'all_agent_actions': 2}
            original_result = copy.deepcopy(result)
            policy = {'version': 'base'}
            def require(ok, message):
                if not ok: raise ValueError(message)
            fake_c = SimpleNamespace(require=require, rows=lambda path: [http],
                sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest(),
                verify_call=lambda *args: {'verified_policy': policy, 'current_policy_identity_verified': True,
                    'strict_current_native_vs_behavior': strict})
            payload = {**http, 'endpoint': 'http://original/chat/completions',
                'original_HTTP_stream': {'path': str(stream), 'sha256': fake_c.sha(stream)}}
            (output / 'http-0000.json').write_text(json.dumps(payload))
            terminal = {'status': 'pass', 'all_original_calls': 1, 'all_original_actions': 2,
                'per_call_strict_results': [strict], 'optimizer_admission': False}
            terminal_path = output / 'all_calls_strict_result.json'; terminal_path.write_text(json.dumps(terminal))
            before = terminal_path.read_bytes()
            namespace = {**recovery.validate_saved.__globals__, 'c': fake_c,
                'source': SimpleNamespace(validate_episode=lambda *args: copy.deepcopy(result)),
                'v': SimpleNamespace(PLAN='fixture', load=lambda path: {'grader_version': 'fixture'}),
                'receipt_index': SimpleNamespace(cache_clear=lambda: None)}
            validate = FunctionType(recovery.validate_saved.__code__, namespace)
            row = {'arm': 'unchanged_BASE', 'task_number': 63, 'instance_id': 'fastapi_14360'}
            self.assertTrue(validate(row, run, {'binding': {'policy': policy}})['all_calls_strict_current_verified'])
            self.assertEqual(before, terminal_path.read_bytes()); self.assertEqual(result, original_result)
            terminal['all_original_actions'] = 3; terminal_path.write_text(json.dumps(terminal))
            with self.assertRaisesRegex(ValueError, 'Published original strict receipt changed'):
                validate(row, run, {'binding': {'policy': policy}})

    def test_remaining_fixed_waves_and_rebound_attempt_cleaner(self):
        manifest = {'episodes': [{**row, 'output_directory': '/tmp/paired-fixture-unstarted-%d' % i}
            for i, row in enumerate(parent.v.old_manifest()['episodes'])],
            'policy_bindings': {arm: {} for arm in entry.v.ARMS}}
        calls = []
        def attempt(row, local, deadline):
            calls.append(row['attempt_index']); return {'rollout_index': row['attempt_index']}
        results = entry.run_waves(manifest, 100, attempt=attempt)
        self.assertEqual([row['rollout_index'] for row in results], [1, 3, 4, 5, 6, 7])
        self.assertEqual(sorted(calls), [1, 3, 4, 5, 6, 7])
        self.assertIs(entry.run_attempt.__globals__['AttemptDockerCleanup'], cleanup.AttemptDockerCleanup)
        self.assertIs(entry.run_attempt.__code__, entry.original.run_attempt.__code__)
        self.assertIs(entry.validate_episode.__code__, entry.original.validate_episode.__code__)

    def test_actual_owner_window_7500_no_extension(self):
        owner = {'main_pid': 17, 'invocation_id': 'original', 'control_group': '/original'}
        props = {'ActiveState': 'active', 'MainPID': '17', 'InvocationID': 'original',
            'ControlGroup': '/original', 'RuntimeMaxUSec': '3h 20min', 'ActiveEnterTimestampMonotonic': '100000000'}
        self.assertEqual(parent.owner_window(owner, props, 4600)['remaining_seconds'], 7500)
        with self.assertRaises(ValueError): parent.owner_window(owner, props, 4600.01)
        with self.assertRaises(ValueError): parent.owner_window(owner, {**props, 'MainPID': '18'}, 4000)
        self.assertIs(parent.bind_live.__globals__['_original_bind_live_v2'].__globals__['runtime_window'], parent.runtime_window)


if __name__ == '__main__': unittest.main()
