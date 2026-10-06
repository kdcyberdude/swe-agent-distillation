"""Focused CPU checks; HTTP/native rows in the bounded fixture are not runtime proof."""
import concurrent.futures
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import root_qualify_actual_PP1_pool_v2 as candidate


class FocusedQualification(unittest.TestCase):
    def args(self):
        old = candidate.load(LAB / 'experiments/RESUMHEADPP1P1A/manifest.json')['current_head_capture']
        return SimpleNamespace(actors=['RESUMHEADPP1P2' + i for i in 'ABC'], frozen='RESUMFROZENP3',
            adapter=Path(old['adapter_directory']), policy_version=old['policy_version'],
            policy_alias=old['policy_alias'], policy_checkpoint=old['policy_checkpoint'],
            seed_base=2026100560, output=LAB / 'orchestration/native_p2_actual_qualified_PP1_pool_v1.json')

    def test_original_proof_functions_and_exact_input_substitutions(self):
        self.assertEqual(len(candidate._substitutions), 4)
        self.assertIs(candidate.qualify.__globals__['scope'], candidate.previous.scope)
        self.assertIs(candidate.qualify.__globals__['dispatch'], candidate.previous.dispatch)
        self.assertIs(candidate.qualify.__globals__['owned'], candidate.previous.owned)
        code = candidate.inspect.getsource(candidate.previous.qualify)
        for old, new in candidate._substitutions:
            self.assertEqual(code.count(old), 1)
            code = code.replace(old, new, 1)
        self.assertEqual(code, candidate._code)
        self.assertIn('time.sleep(1)', code)
        self.assertIn('timeout=90', code)
        self.assertIn('8 * 1024 * 1024 + 1', code)
        self.assertIn('dispatch.verify_call(binding, case, spec(http_path))', code)

    def test_actual_p1_export_reader_and_wrong_requested_policy(self):
        args = self.args()
        config, binding, output = candidate.prepare(args)
        self.assertEqual(config, candidate.load(LAB / 'experiments/RESUMHEADPP1P1A/manifest.json')['current_head_capture'])
        self.assertEqual(binding['policy'], dict(version=args.policy_version,
            alias=args.policy_alias, checkpoint=args.policy_checkpoint))
        self.assertEqual(output, args.output)
        args.policy_version = 'native-p2'
        with self.assertRaises((AssertionError, ValueError)):
            candidate.prepare(args)
        args = self.args(); args.actors[2] = args.actors[0]
        with self.assertRaises(AssertionError): candidate.prepare(args)

    def test_three_parallel_warm_requests_preserve_every_other_control(self):
        old_http = candidate.load(LAB / 'experiments/RESUMHEADUPDATEDP1/root_actual_updated_warm_HTTP_v2.json')
        old_body = json.loads(old_http['request_body_utf8'])
        original = candidate.load(LAB / 'orchestration/native_p1_actual_qualified_PP1_pool_v1.json')
        template = candidate.load(LAB / 'orchestration/native_p1_actual_qualified_binding_v1.json')
        template['policy'] = dict(version='native-p2', alias='gemma4-resum-native-p2', checkpoint='a' * 64)
        calls, proofs, scopes = [], [], []
        def scoped(identity, port):
            scopes.append((identity, port))
            if identity == 'RESUMFROZENP3': return copy.deepcopy(original['actors'][0]['summary'])
            return copy.deepcopy(original['actors']['ABC'.index(identity[-1])]['acting'])
        def http(request, timeout):
            body = json.loads(request.data)
            expected = copy.deepcopy(old_body)
            expected.update(seed=body['seed'], model=template['policy']['alias'])
            self.assertEqual(body, expected); self.assertEqual(timeout, 90)
            self.assertEqual(request.data, json.dumps(expected, separators=(',', ':'), allow_nan=False).encode())
            calls.append(body['seed'])
            response = dict(prompt_token_ids=[10, 20], choices=[dict(token_ids=list(range(100, 116)),
                logprobs=dict(content=[dict(logprob=-1.0)] * 16))])
            class Response:
                status = 200
                def __enter__(self): return self
                def __exit__(self, *unused): pass
                def read(self, limit):
                    self_test.assertEqual(limit, 8 * 1024 * 1024 + 1)
                    return json.dumps(response).encode()
            self_test = self
            return Response()
        def create(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x') as handle: json.dump(value, handle)
        def verified(binding, case, http_spec):
            self.assertEqual(binding['policy'], template['policy'])
            self.assertEqual(case['action_positions'], list(range(2, 18)))
            self.assertEqual(len(case['server_scores']), 16)
            self.assertEqual(hashlib.sha256(Path(http_spec['path']).read_bytes()).hexdigest(), http_spec['sha256'])
            proofs.append(http_spec)
            return dict(strict_current_native_vs_behavior={'CPU_fixture_only': True})
        with tempfile.TemporaryDirectory() as directory, patch.dict(candidate.qualify.__globals__,
            LAB=Path(directory), scope=scoped,
            owned=SimpleNamespace(create=create), time=SimpleNamespace(monotonic=time.monotonic,
                sleep=lambda duration: self.assertEqual(duration, 1))), \
            patch.object(candidate.previous.urllib.request, 'urlopen', side_effect=http), \
            patch.object(candidate.previous.dispatch, 'verify_call', side_effect=verified), \
            patch('sys.stdout', new=io.StringIO()):
            warm = Path(directory) / 'experiments/RESUMHEADUPDATEDP1/root_actual_updated_warm_HTTP_v2.json'
            create(warm, old_http)
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                futures = [executor.submit(candidate.qualify, 'RESUMHEADPP1P2' + letter,
                    candidate.PORTS[index], 2026100560 + index, template, 'RESUMFROZENP3', 8040)
                    for index, letter in enumerate('ABC')]
                bindings = [future.result() for future in futures]
            bundle = dict(schema_version=3, kind=candidate.previous.pool.KIND, root_authorized_once=True,
                attempt_actor_indices=[0, 1, 2, 0, 1, 2], actors=bindings)
            candidate.previous.pool.validate_bundle(bundle)
        self.assertEqual(sorted(calls), [2026100560, 2026100561, 2026100562])
        self.assertEqual(len(proofs), 3)
        self.assertEqual(scopes.count(('RESUMFROZENP3', 8040)), 3)
        for field, value in (('attempt_actor_indices', [0, 1, 2, 1, 0, 2]),
            ('actors', [bindings[0], bindings[0], bindings[2]])):
            invalid = {**bundle, field: value}
            with self.assertRaises((AssertionError, ValueError)): candidate.previous.pool.validate_bundle(invalid)

    def test_wrong_actor_export_refuses_before_scope_http_or_file_publication(self):
        args = self.args()
        wrong = {'policy_version': 'native-p2'}
        with patch.object(candidate, 'load', return_value={'current_head_capture': wrong}), \
            patch.object(candidate, 'qualify') as qualify, patch.object(candidate.owned, 'create') as create:
            with self.assertRaises(AssertionError): candidate.run(args, {}, {}, args.output)
            qualify.assert_not_called(); create.assert_not_called()

    def test_restart_cli_and_effective_parent_numeric_controls(self):
        args = self.args()
        config = candidate.load(LAB / 'experiments/RESUMHEADPP1P1A/manifest.json')['current_head_capture']
        commands = candidate.restart_commands(args, config)
        self.assertEqual(len(commands), 4)
        import single5090_native_policy_actor_parent_v4 as actor
        import resume_frozen_compactor_actor_parent_v3 as frozen
        for index, command in enumerate(commands[:3]):
            manifest = candidate.load(LAB / 'experiments' / ('RESUMHEADPP1P1' + 'ABC'[index]) / 'manifest.json')
            actor.configure_namespace(args.actors[index], candidate.PORTS[index], [0, 1, 5][index])
            self.assertEqual(actor.actor_argv(config), manifest['actor_argv'])
            self.assertEqual(command[command.index('--packet-sha') + 1], actor.sha(actor.PACKET))
            for flag, key in (('capacity', 'actual_single5090_capacity'),
                ('model-receipt', 'current_checkpoint_full_hash_and_identity'),
                ('host-highwater', 'actual_host_highwater'), ('independent-review', 'independent_launch_review')):
                self.assertEqual(command[command.index('--' + flag) + 1], manifest[key]['path'])
                self.assertEqual(command[command.index('--' + flag + '-sha') + 1], manifest[key]['sha256'])
        old = candidate.load(LAB / 'experiments/RESUMFROZENP2/manifest.json')
        frozen.configure_namespace(args.frozen, candidate.FROZEN_PORT, old['actual_PP3_host_highwater'])
        rebuilt = frozen.build()
        self.assertEqual(rebuilt['actor_argv'], old['actor_argv'])
        old_request = dict(old['resource_request'], artifact_root=str(LAB / 'experiments' / args.frozen))
        self.assertEqual(rebuilt['resource_request'], old_request)
        self.assertFalse(rebuilt['current_head_capture_enabled'])
        self.assertNotIn('--lora-modules', rebuilt['actor_argv'])
        self.assertEqual(commands[-1][commands[-1].index('--packet-sha') + 1], frozen.sha(frozen.gate.PACKET))
        import torch
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
