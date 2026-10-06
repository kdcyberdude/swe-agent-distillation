"""The new context arm must not inherit the historical 64k output budget."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import agentic_fp8_competition32k_v1 as arm


class CompetitionContextTests(unittest.TestCase):
    def test_actual_planned_server_and_runner_have_matching_32k_ceiling(self):
        row = arm.expected(20)
        server, runner = row["server_argv"], row["runner_argv"]
        self.assertEqual(server[server.index("--max-model-len") + 1], "32768")
        self.assertEqual(runner[runner.index("--context") + 1], "32768")
        self.assertEqual(runner[runner.index("--max-output-tokens") + 1], "16384")
        self.assertEqual(runner[runner.index("--history-mode") + 1], "recent")
        self.assertEqual(row["task_id"], "rich_3777")
        self.assertEqual(row["resource_request"]["physical_gpu_indices"], [2, 3, 4])

    def test_result_controls_reject_the_old_budget_and_unbounded_history(self):
        result = {"context_window": 32768, "history_mode": "recent",
                  "max_output_tokens_per_call": 16384, "max_steps": None,
                  "sampling": {"temperature": None, "top_p": None, "seed": None},
                  "tool_timeout_seconds": None}
        self.assertTrue(arm.competition_budget(result))
        for field, value in (("context_window", 262144),
                             ("max_output_tokens_per_call", 65536),
                             ("history_mode", "append"), ("max_steps", 3)):
            with self.subTest(field=field):
                self.assertFalse(arm.competition_budget(result | {field: value}))


if __name__ == "__main__":
    unittest.main()
