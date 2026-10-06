"""CPU gate for lab-only exact 32,768 plus 32,768 token requests."""

import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from resum_context import ContextManager
import resum_context


class ExactContextTest(unittest.TestCase):
    def manager(self, directory, *, exact, count=32768, summary_max=2048):
        requested = []
        def model_query(messages, *, max_tokens):
            requested.append(max_tokens)
            return {"ok": True}
        manager = ContextManager(
            model="qat", tokenize_base="http://127.0.0.1:1/v1", run_dir=Path(directory),
            mode="summary", context=65536, max_output_tokens=32768,
            threshold=24576, summary_max_tokens=summary_max, temperature=1,
            top_p=1, seed=1, tool_schema={"type": "function"},
            prepare_messages=lambda messages: messages, model_query=model_query,
            summary_query=lambda messages, *, max_tokens: None,
            lab_exact_ceiling=exact)
        manager.tokenize = lambda messages, *, tools: (count, [1] * count)
        return manager, requested

    def test_exact_pair_available_only_under_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            full = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
            lab, lab_requests = self.manager(directory, exact=True)
            lab.query(full)
            self.assertEqual(lab_requests, [32768])
            default, default_requests = self.manager(directory, exact=False)
            default.query(full)
            self.assertEqual(default_requests, [32512])

    def test_lab_rejects_oversize_pretokenized_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            manager, requested = self.manager(directory, exact=True, count=32769)
            with self.assertRaisesRegex(RuntimeError, "input ceiling"):
                manager.query([{"role": "system"}, {"role": "user"}])
            self.assertEqual(requested, [])

    def test_summary_request_obeys_independent_caps(self):
        with tempfile.TemporaryDirectory() as directory:
            manager, _ = self.manager(directory, exact=True, count=32768, summary_max=40000)
            requested = []
            def summary_query(messages, *, max_tokens):
                requested.append(max_tokens)
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content="Progress saved"), finish_reason="stop")],
                    usage=SimpleNamespace(completion_tokens=2))
            manager.summary_query = summary_query
            manager._summarize([{"role": "system", "content": "s"},
                                {"role": "user", "content": "task"}], [], source_end=3)
            self.assertEqual(requested, [32768])
            other, _ = self.manager(directory, exact=True, count=32769, summary_max=40000)
            other.summary_query = summary_query
            with self.assertRaisesRegex(RuntimeError, "Summary prompt"):
                other._summarize([{"role": "system", "content": "s"},
                                  {"role": "user", "content": "task"}], [], source_end=3)
            self.assertEqual(requested, [32768])

    def test_tokenizer_count_must_match_exact_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            manager, _ = self.manager(directory, exact=True)
            del manager.__dict__["tokenize"]
            payload = json.dumps({"count": 2, "tokens": [7]}).encode()
            with patch.object(resum_context, "urlopen", return_value=io.BytesIO(payload)):
                with self.assertRaisesRegex(RuntimeError, "Tokenizer count"):
                    manager.tokenize([{"role": "user", "content": "x"}], tools=True)


if __name__ == "__main__":
    unittest.main()
