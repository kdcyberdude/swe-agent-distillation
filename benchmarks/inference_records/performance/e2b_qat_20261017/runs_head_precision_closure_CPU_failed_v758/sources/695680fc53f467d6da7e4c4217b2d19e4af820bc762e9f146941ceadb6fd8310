"""Exercise diagnostic controls, partial retention and exact model binding on CPU."""
import argparse
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import inference_adk_qat_divergence_probe as probe


class FakeLLM:
    def __init__(self, observer_changes=False, fail_at=None, nonfinite=False):
        self.enabled = False
        self.selected = 0
        self.cache = set()
        self.calls = 0
        self.observer_changes = observer_changes
        self.fail_at = fail_at
        self.nonfinite = nonfinite

    def reset_prefix_cache(self):
        self.cache.clear()
        return True

    def collective_rpc(self, method, timeout, args=()):
        if method == 'set_prefill_attention_policy':
            self.enabled, = args
            self.selected = 0
        return [dict(installed=True, enabled=self.enabled, selected_calls=self.selected, query_tile=32,
            helper_sha256='d52256e352eea28fdb64e2f2ddef3e52f88fb7858a6e4c576c97d612803d7e17')]

    def generate(self, requests, params, use_tqdm):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError('original model error')
        self.selected += int(self.enabled)
        replies = []
        for request in requests:
            prompt = request['prompt_token_ids']
            changed = self.enabled or (self.observer_changes and params.logprobs is not None)
            token = 601 if changed else 600
            distribution = {600: NS(logprob=-.2 if changed else -.1), 601: NS(logprob=-.1 if changed else -.2)}
            if self.nonfinite:
                distribution[600].logprob = float('inf')
            choice = NS(token_ids=[token], finish_reason='length',
                        logprobs=[distribution] if params.logprobs is not None else None)
            replies.append(NS(prompt_token_ids=prompt, outputs=[choice], request_id=str(self.calls) + str(prompt[-1]),
                              num_cached_tokens=32 if tuple(prompt) in self.cache else 0))
            self.cache.add(tuple(prompt))
        return replies


class Diagnostic(unittest.TestCase):
    def cases(self):
        return [dict(dataset='gsm8k', index=index, rank=0,
            role='first_actual_token_divergence' if index == 0 else 'token_identical_control',
            prompt_token_ids=[1] * 64 + [index], parameters=dict(temperature=0., seed=42, max_tokens=1))
            for index in (0, 6, 12)]

    def test_actual_ABA_schedule_records_all_54_responses_and_controls(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = probe.observe(FakeLLM(), self.cases(), NS, Path(temporary))
            self.assertEqual(len(result['responses']), 54)
            self.assertEqual([row['phase'] for row in result['phases']], ['native_before', 'M32', 'native_after'])
            self.assertTrue(result['observer_token_neutral'])
            self.assertTrue(result['native_tokens_repeat'])
            self.assertEqual(result['candidate_token_changes'], 12)
            self.assertEqual(len((Path(temporary) / 'responses.jsonl').read_text().splitlines()), 54)

    def test_observer_changes_are_reported_separately(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = probe.observe(FakeLLM(observer_changes=True), self.cases(), NS, Path(temporary))
            self.assertFalse(result['observer_token_neutral'])
            self.assertTrue(result['native_tokens_repeat'])

    def test_original_model_error_retains_preceding_responses(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, 'original model error'):
                probe.observe(FakeLLM(fail_at=3), self.cases(), NS, output)
            self.assertEqual(len((output / 'responses.jsonl').read_text().splitlines()), 2)

    def test_nonfinite_logprobability_rejected_with_partial_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with self.assertRaisesRegex(ValueError, 'finite log probabilities'):
                probe.observe(FakeLLM(nonfinite=True), self.cases(), NS, output)
            self.assertEqual(len((output / 'responses.jsonl').read_text().splitlines()), 1)

    def test_frozen_input_hash_routing_roles_and_policy(self):
        for change in ('valid', 'hash', 'rank', 'duplicate', 'role', 'cap'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                cases = self.cases()
                if change == 'rank': cases[0]['rank'] = 1
                elif change == 'duplicate': cases[1] = cases[0]
                elif change == 'role': cases[0]['role'] = 'token_identical_control'
                elif change == 'cap': cases[0]['parameters']['max_tokens'] = 2
                path = root / 'requests.jsonl'
                path.write_text(''.join(json.dumps(row) + '\n' for row in cases))
                (root / 'manifest.json').write_text(json.dumps(dict(physical_rank=0,
                    requests_sha256='0' * 64 if change == 'hash' else probe.sha(path))))
                if change == 'valid':
                    self.assertEqual(probe.inputs(root)[1], cases)
                else:
                    with self.assertRaises(ValueError): probe.inputs(root)

    def test_exact_qualified_MTP2_model_configuration_is_retained(self):
        def binding(path):
            tree = ast.parse(path.read_text())
            worker = next(row for row in tree.body if isinstance(row, ast.FunctionDef) and row.name == 'worker')
            call = next(row for row in worker.body if isinstance(row, ast.Assign) and isinstance(row.value, ast.Call)
                        and isinstance(row.value.func, ast.Name) and row.value.func.id == 'LLM')
            namespace = dict(model=Path('/model'), assistant=Path('/reference/assistant'), LLM=lambda **kwargs: kwargs)
            exec(compile(ast.Module(body=[call], type_ignores=[]), '<real-LLM-binding>', 'exec'), namespace)
            return namespace['llm']
        path = Path(probe.__file__)
        self.assertEqual(binding(path), binding(path.with_name('inference_adk_qat_mtp2_prefill_witness.py')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    fixtures = args.output / 'fixtures'
    fixtures.mkdir()
    tempfile.tempdir = str(fixtures)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Diagnostic))
    (args.output / 'completion.json').write_text(json.dumps(dict(passed=result.wasSuccessful(), tests=result.testsRun,
        errors=len(result.errors), failures=len(result.failures), GPU_initialized=False), indent=2) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
