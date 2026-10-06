"""CPU simulation of a full output followed by ordered lab summary chunks."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
import resum_context


def saved(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class IncrementalCompactionTest(unittest.TestCase):
    def make_manager(self, directory, *, fail_count=0):
        actor_limits = []
        chunks = []
        attempts = []
        facts = set()
        def tokenize(messages, *, tools):
            if tools:
                if len(messages) == 2:
                    count = 32768
                else:
                    count = sum(len(str(message.get("content", ""))) for message in messages)
                return count, [1] * count
            count = sum(len(str(message.get("content", ""))) for message in messages)
            return count, [2] * count
        def actor_query(messages, *, max_tokens):
            actor_limits.append(max_tokens)
            return {"completion_token_ids": [3] * max_tokens}
        def summary_query(messages, *, max_tokens):
            attempts.append(max_tokens)
            if len(attempts) <= fail_count:
                raise RuntimeError("transient summary failure")
            source = messages[1]["content"].split("Continue the same summary.\n", 1)[1]
            chunks.append(source)
            for word in ("FACT_BEGIN", "FACT_MIDDLE", "FACT_END", "FACT_TOOL"):
                if word in "".join(chunks):
                    facts.add(word)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="Facts retained: " + " ".join(sorted(facts))),
                finish_reason="stop")], usage=SimpleNamespace(completion_tokens=9))
        manager = resum_context.ContextManager(
            model="qat", tokenize_base="http://127.0.0.1:1/v1", run_dir=Path(directory),
            mode="summary", context=65536, max_output_tokens=32768,
            threshold=24576, summary_max_tokens=2048, temperature=1, top_p=1, seed=5,
            tool_schema={"type": "function"}, prepare_messages=lambda value: value,
            model_query=actor_query, summary_query=summary_query,
            task_id="task", rollout_id="attempt", checkpoint_id="adapter",
            summary_checkpoint_id="frozen-base", summary_model="qat-base",
            lab_exact_ceiling=True)
        manager.tokenize = tokenize
        return manager, actor_limits, chunks, attempts

    def full_history(self):
        return [{"role": "system", "content": "system"},
                {"role": "user", "content": "task"},
                {"role": "assistant", "content":
                 "FACT_BEGIN " + "a" * 16000 + " FACT_MIDDLE " + "b" * 16740 + " FACT_END",
                 "tool_calls": [{"id": "call-1", "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call-1", "content": "<returncode>0</returncode> FACT_TOOL verified"}]

    def test_full_output_then_multi_chunk_summary_and_next_action(self):
        with tempfile.TemporaryDirectory() as directory:
            manager, actor_limits, chunks, attempts = self.make_manager(directory)
            first = self.full_history()[:2]
            first_response = manager.query(first)
            self.assertEqual(actor_limits, [32768])
            self.assertEqual(len(first_response["completion_token_ids"]), 32768)
            full = self.full_history()
            with patch.object(resum_context.time, "sleep"):
                manager.query(full)
            self.assertGreaterEqual(len(chunks), 2)
            self.assertEqual(manager.summary_cursor, len(full))
            self.assertEqual(manager.stats["summary_count"], 1)
            self.assertTrue(all(token_limit <= 32768 for token_limit in attempts))
            self.assertIn("FACT_BEGIN", manager.summary)
            self.assertIn("FACT_MIDDLE", manager.summary)
            self.assertIn("FACT_END", manager.summary)
            self.assertIn("FACT_TOOL", manager.summary)
            expected = json.dumps([{"source_message_index": i, "message": full[i]}
                                   for i in range(2, len(full))], ensure_ascii=False, default=str)
            self.assertEqual("".join(chunks), expected)
            records = saved(Path(directory) / "context_requests.jsonl")
            accepted = [row for row in records if row.get("request_kind") == "summary_chunk"]
            self.assertEqual(len(accepted), len(chunks))
            self.assertEqual([row["chunk_start"] for row in accepted],
                             [0] + [row["chunk_end"] for row in accepted[:-1]])
            self.assertEqual(accepted[-1]["chunk_end"], len(expected))
            self.assertTrue(all(row["input_tokens"] <= 32768 and
                                row["input_tokens"] + row["max_tokens"] <= 65536 and
                                row["chunk_sha256"] == hashlib.sha256(row["chunk_text"].encode()).hexdigest()
                                for row in accepted))

    def test_retry_and_failure_never_commit_partial_cursor(self):
        with tempfile.TemporaryDirectory() as directory:
            manager, _, chunks, _ = self.make_manager(directory, fail_count=1)
            with patch.object(resum_context.time, "sleep"):
                manager.query(self.full_history())
            self.assertTrue(chunks)
            self.assertEqual(manager.stats["summary_count"], 1)
            self.assertEqual(len([row for row in saved(Path(directory) / "context_requests.jsonl")
                                  if row.get("request_kind") == "summary_chunk_rejected"]), 1)
        with tempfile.TemporaryDirectory() as directory:
            manager, actor_limits, _, _ = self.make_manager(directory, fail_count=2)
            with patch.object(resum_context.time, "sleep"):
                with self.assertRaisesRegex(RuntimeError, "transient"):
                    manager.query(self.full_history())
            self.assertEqual(manager.summary_cursor, 2)
            self.assertEqual(manager.summary, "")
            self.assertEqual(manager.stats["summary_count"], 0)
            self.assertEqual(actor_limits, [])
            self.assertFalse(any(row.get("event") == "compaction" for row in
                                 saved(Path(directory) / "context_events.jsonl")))


if __name__ == "__main__":
    unittest.main()
