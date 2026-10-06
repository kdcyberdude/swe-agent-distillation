"""Focused CPU regression for the exact-mode constructor's legacy 65k guard."""
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import real5_capture_runner_v3 as capture
sys.path.insert(0, str(capture.CONTEXT_SOURCE.parent))
import resum_context


class CompetitionContextTests(unittest.TestCase):
    def setUp(self):
        self.original = resum_context.ContextManager
        self.directory = tempfile.TemporaryDirectory()
        self.calls = []
        self.summary_calls = []
        self.kwargs = dict(model='fixture', tokenize_base='http://127.0.0.1:8023/v1',
            run_dir=Path(self.directory.name), mode='summary', context=32768,
            max_output_tokens=2048, threshold=24576, summary_max_tokens=2048,
            temperature=1, top_p=1, seed=2026092900, tool_schema={'type': 'function'},
            prepare_messages=lambda messages: messages, model_query=self.actor,
            summary_query=self.compactor, lab_exact_ceiling=True)
        self.manager_class = capture.install_competition_context()

    def tearDown(self):
        resum_context.ContextManager = self.original
        self.directory.cleanup()

    def actor(self, messages, *, max_tokens):
        self.calls.append((messages, max_tokens))
        return {'role': 'assistant', 'content': 'CPU actor fixture'}

    def compactor(self, messages, *, max_tokens):
        self.summary_calls.append((messages, max_tokens))
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',
            message=SimpleNamespace(content='CPU summary fixture'))],
            usage=SimpleNamespace(completion_tokens=3))

    def test_actual_failure_then_exact32k_construction_and_unchanged_methods(self):
        with self.assertRaisesRegex(ValueError, '65,536'):
            self.original(**self.kwargs)
        manager = self.manager_class(**self.kwargs)
        self.assertEqual((manager.context, manager.safety_margin, manager.lab_exact_ceiling), (32768, 0, True))
        self.assertEqual((manager.max_output_tokens, manager.summary_max_tokens, manager.threshold), (2048, 2048, 24576))
        self.assertEqual(manager.seed, 2026092900)
        self.assertEqual(self.calls + self.summary_calls, [])
        for name in ('tokenize', 'query', '_working', '_summarize', '_summarize_incremental'):
            self.assertIs(getattr(self.manager_class, name), getattr(self.original, name))
        for change in ({'context': 65536}, {'context': 32767}, {'lab_exact_ceiling': False}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.manager_class(**{**self.kwargs, **change})
        with patch.object(capture, 'CONTEXT_SHA', '0' * 64), self.assertRaisesRegex(ValueError, 'source drift'):
            capture.install_competition_context()

    def test_actor_dynamic_output_budget_and_exact_tokenizer_rejection(self):
        full = [{'role': 'system', 'content': 'CPU fixture'}, {'role': 'user', 'content': 'task'}]
        for count, expected in ((30720, 2048), (31744, 1024), (32256, 512)):
            manager = self.manager_class(**{**self.kwargs, 'mode': 'append'})
            ids = list(range(count))
            manager.tokenize = lambda messages, tools: (count, ids)
            manager.query(full)
            self.assertEqual(self.calls[-1][1], expected)
            self.assertEqual(count + expected, 32768)
            self.assertEqual(manager.last_token_ids, ids)
        for count in (32257, 32769):
            before = len(self.calls)
            manager.tokenize = lambda messages, tools: (count, list(range(count)))
            with self.subTest(count=count), self.assertRaises(RuntimeError):
                manager.query(full)
            self.assertEqual(len(self.calls), before)
        manager = self.manager_class(**self.kwargs)
        with patch.object(resum_context, 'urlopen', return_value=io.StringIO('{"count":3,"tokens":[1,2]}')):
            with self.assertRaisesRegex(RuntimeError, 'Tokenizer count'):
                manager.tokenize(full, tools=True)
        with patch.object(resum_context, 'urlopen', return_value=io.StringIO('{"count":2,"tokens":[1,2]}')):
            self.assertEqual(manager.tokenize(full, tools=False), (2, [1, 2]))

    def test_both_compactor_paths_and_real_query_switch_keep_combined32k(self):
        full = [{'role': 'system', 'content': 'CPU fixture'}, {'role': 'user', 'content': 'task'},
                {'role': 'assistant', 'content': 'CPU action'},
                {'role': 'tool', 'content': 'CPU observation ' * 1100}]
        entries = full[2:]
        manager = self.manager_class(**self.kwargs)
        manager.tokenize = lambda messages, tools: (30720, list(range(30720)))
        self.assertEqual(manager._working(full, [(2, 4, entries)])[3]['content'], full[3]['content'])
        manager._summarize(full, entries, source_end=4)
        self.assertEqual(self.summary_calls[-1][1], 2048)
        manager._summarize_incremental(full, entries, source_begin=2, source_end=4)
        self.assertEqual(self.summary_calls[-1][1], 2048)
        before = len(self.summary_calls)
        manager.tokenize = lambda messages, tools: (30721, list(range(30721)))
        for name, options in (('_summarize', {'source_end': 4}),
                              ('_summarize_incremental', {'source_begin': 2, 'source_end': 4})):
            with self.subTest(path=name), self.assertRaises(RuntimeError):
                getattr(manager, name)(full, entries, **options)
        self.assertEqual(len(self.summary_calls), before)
        manager = self.manager_class(**self.kwargs)
        def tokens(messages, *, tools):
            count = (25000 if any(row['role'] == 'tool' for row in messages) else 100) if tools else 30720
            return count, list(range(count))
        manager.tokenize = tokens
        manager.query(full)
        self.assertEqual(manager.stats['summary_count'], 1)
        records = [json.loads(line) for line in (Path(self.directory.name) / 'context_requests.jsonl').read_text().splitlines()]
        self.assertTrue(any(row['kind'] == 'summary_chunk' for row in records))
        self.assertTrue(any(row['kind'] == 'agent' for row in records))
        self.assertTrue(all(row['input_tokens'] + row['max_tokens'] <= 32768 for row in records))

    def test_runner3_installs_before_delegating_frozen_capture_runner2(self):
        observed = []
        def frozen_main():
            manager = resum_context.ContextManager(**self.kwargs)
            observed.append((manager.context, manager.lab_exact_ceiling, manager.safety_margin))
        resum_context.ContextManager = self.original
        with patch.object(capture.prior, 'main', side_effect=frozen_main) as delegated:
            capture.main()
        delegated.assert_called_once_with()
        self.assertEqual(observed, [(32768, True, 0)])


if __name__ == '__main__':
    unittest.main(verbosity=2)
