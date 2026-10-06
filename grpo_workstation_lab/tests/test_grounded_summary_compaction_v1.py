"""Focused real-source hallucination, failed-check, and chunk budget regression."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "grpo_workstation_lab/adapters"), str(ROOT / "benchmarks")]
import grounded_summary_compaction_v1 as grounded
import resum_context


def real_first_source():
    path = ROOT / "grpo_workstation_lab/experiments/LONG32KTRAINK6COLLECT1/group/attempt_00_seed_2026100310/context_requests.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    chunks = sorted((row for row in rows if row.get("kind") == "summary_chunk"
                     and row.get("source_begin") == 2 and row.get("source_end") == 58),
                    key=lambda row: row["chunk_index"])
    text = "".join(row["chunk_text"] for row in chunks)
    assert hashlib.sha256(text.encode()).hexdigest() == chunks[0]["source_sha256"]
    return [row["message"] for row in json.loads(text)]


class GroundedSummaryTest(unittest.TestCase):
    def test_real_completion_overclaim_is_not_publishable(self):
        catalog, required = grounded.evidence_catalog(real_first_source())
        memory, proof = grounded.select_memory('Completed theme.py; logging is Verified.', catalog, required)
        value = json.loads(memory)
        self.assertTrue(proof["proposal_fallback_used"])
        self.assertNotIn("Completed theme.py", memory)
        for index in (18, 19, 20, 21, 24, 25, 28, 29, 32, 33, 54, 55):
            self.assertIn(index, [i for record in value["evidence"] for i in record["source_ids"]])
        self.assertIn("here-document", memory)
        self.assertIn("rich/logging.py", memory)
        self.assertIn("IndentationError", memory)
        self.assertEqual(catalog[44]["file_effects"], "unverified")

    def test_issued_script_comment_is_not_a_file_fact_and_failed_checks_survive(self):
        entries = [{"role": "assistant", "tool_calls": [{"id": "a", "function": {
            "name": "bash", "arguments": json.dumps({"command": "cat > patch.py <<'EOF'\n# Verified implementation\nEOF"})}}]},
            {"role": "tool", "tool_call_id": "a", "content": "<returncode>0</returncode>\n<output></output>"},
            {"role": "assistant", "tool_calls": [{"id": "b", "function": {
                "name": "bash", "arguments": json.dumps({"command": "pytest tests/test_console.py"})}}]},
            {"role": "tool", "tool_call_id": "b", "content": "<returncode>2</returncode>\n<output>SyntaxError: invalid syntax\nERROR tests/test_console.py\n</output>"}]
        catalog, required = grounded.evidence_catalog(entries)
        memory, _ = grounded.select_memory('{"retain": []}', catalog, required)
        self.assertEqual(catalog[2]["type"], "issued_shell_text")
        self.assertEqual(catalog[2]["file_effects"], "unverified")
        self.assertIn("exit code 2", memory)
        self.assertIn("ERROR tests/test_console.py", memory)
        with self.assertRaisesRegex(RuntimeError, "Protected evidence"):
            grounded.select_memory('{"retain": []}', catalog, required, fits=lambda text: False)

    def test_full_source_chunks_and_next_memory_obey_combined_budget(self):
        entries = real_first_source()
        full = [{"role": "system", "content": "repair"}, {"role": "user", "content": "original task"}] + entries
        with tempfile.TemporaryDirectory() as directory:
            manager = resum_context.ContextManager(model="base", tokenize_base="http://127.0.0.1:1/v1",
                run_dir=Path(directory), mode="summary", context=32768, max_output_tokens=2048,
                threshold=24576, summary_max_tokens=4096, temperature=1, top_p=1, seed=42,
                tool_schema=None, prepare_messages=lambda value: value, model_query=None,
                summary_query=lambda *args, **kwargs: SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content='{"retain": [11, 49]}'), finish_reason="stop")],
                    usage=SimpleNamespace(completion_tokens=10)))
            # Deterministic CPU capacity simulation, not native tokenizer proof.
            manager.tokenize = lambda messages, **kwargs: (n := (sum(len(message["content"]) for message in messages) + 3) // 4, [1] * n)
            grounded.grounded_incremental(resum_context.ContextManager._summarize_incremental,
                manager, full, entries, source_begin=2, source_end=len(full))
            rows = [json.loads(line) for line in (Path(directory) / "context_requests.jsonl").read_text().splitlines()]
            chunks = [row for row in rows if row.get("kind") == "summary_chunk"]
            expected = json.dumps([{"source_message_index": i, "message": full[i]} for i in range(2, len(full))], ensure_ascii=False)
            self.assertEqual("".join(row["chunk_text"] for row in chunks), expected)
            self.assertGreaterEqual(len(chunks), 2)
            self.assertTrue(all(row["input_tokens"] + row["max_tokens"] <= 32768 for row in chunks))
            self.assertEqual(manager.summary_cursor, len(full))
            self.assertEqual(grounded.decode_memory(manager.summary, grounded.evidence_catalog(entries)[0]),
                             {i for record in json.loads(manager.summary)["evidence"] for i in record["source_ids"]})


if __name__ == "__main__":
    unittest.main()
