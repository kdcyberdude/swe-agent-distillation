"""CPU admission and integration-contract checks for one bounded task."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "openscience_workstation_lab/adapters"))
import agentic_fp8_first_task_v4 as subject  # noqa: E402


class FirstTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(subject.MANIFEST.read_text())

    def test_dry_run_exact_contract(self):
        subject.validate(self.manifest)
        output = subprocess.check_output([sys.executable, str(Path(subject.__file__)), "--dry-run"], text=True)
        plan = json.loads(output)
        self.assertEqual(plan["task_id"], "fastapi_14492")
        self.assertEqual(plan["admission"], "candidate_pending_independent_review")
        self.assertEqual(plan["resource_request"]["docker_slots"], 1)
        self.assertEqual(plan["resource_request"]["physical_gpu_indices"], [2, 3, 4])
        self.assertEqual(plan["server_argv"][2], str(ROOT / "models/agentic-27b"))
        self.assertNotIn("--max-steps", plan["runner_argv"])
        self.assertNotIn("--tool-timeout-seconds", plan["runner_argv"])
        self.assertNotIn("--temperature", plan["runner_argv"])
        self.assertNotIn("--top-p", plan["runner_argv"])
        self.assertNotIn("--seed", plan["runner_argv"])
        self.assertEqual(plan["runner_argv"][plan["runner_argv"].index(
            "--max-output-tokens") + 1], "65536")
        self.assertIn("--served-model-alias", plan["runner_argv"])

    def test_review_gate_prevents_any_gpu_or_docker_process(self):
        with patch.object(subject, "check_runner_environment", return_value={}):
            with patch.object(subject.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(RuntimeError, "Independent task review pending"):
                    subject.execute(self.manifest)
                popen.assert_not_called()

    def test_missing_runner_import_fails_before_any_server_or_docker(self):
        missing = subprocess.CompletedProcess(
            args=[str(subject.RUNNER_PYTHON), "-I", "-c", "import litellm"],
            returncode=1, stdout="", stderr="ModuleNotFoundError: No module named 'litellm'")
        with patch.object(subject.subprocess, "run", return_value=missing) as run:
            with patch.object(subject.subprocess, "Popen") as popen:
                with self.assertRaisesRegex(RuntimeError, "import preflight failed"):
                    subject.execute(self.manifest)
                popen.assert_not_called()
        self.assertEqual(run.call_args.args[0][0], str(subject.RUNNER_PYTHON))

    def test_runner_is_documented_pinned_agent_environment(self):
        self.assertEqual(subject.runner_args()[0], str(ROOT / "benchmarks/agent-env/bin/python"))
        actual = subject.check_runner_environment()
        self.assertEqual(actual["litellm"], "1.102.1")
        self.assertEqual(actual["mini_swe_agent"], "2.4.6")

    def test_matched_budget_metadata_and_eight_step_smoke_rejected(self):
        baseline = json.loads(subject.BASELINE.read_text())
        self.assertEqual(baseline["max_output_tokens_per_call"], 65536)
        self.assertEqual(baseline["model_calls"], 18)
        smoke = json.loads((ROOT / "openscience_workstation_lab/experiments/AGENTICFP8TASK3/episode/result.json").read_text())
        self.assertFalse(subject.matched_budget(smoke))
        matched = {"max_steps": None, "max_output_tokens_per_call": 65536,
                   "sampling": {"temperature": None, "top_p": None, "seed": None},
                   "tool_timeout_seconds": None}
        self.assertTrue(subject.matched_budget(matched))
        for key, value in (("max_steps", 8), ("max_output_tokens_per_call", 4096),
                           ("tool_timeout_seconds", 120),
                           ("sampling", {"temperature": 0, "top_p": None, "seed": None})):
            changed = dict(matched, **{key: value})
            with self.subTest(key=key):
                self.assertFalse(subject.matched_budget(changed))

    def test_transitive_monitor_source_tamper_rejected_before_process_access(self):
        inherited = (
            "openscience_workstation_lab/adapters/agentic_fp8_channel_diagnostic_v1.py",
            "openscience_workstation_lab/adapters/agentic_fp8_channel_protocol_v1.py",
            "openscience_workstation_lab/adapters/agentic_fp8_channel_probe_v1.py",
        )
        original_digest = subject.digest
        for relative in inherited:
            self.assertIn(relative, subject.SOURCE_PINS)

            def altered(path, relative=relative):
                if path == ROOT / relative:
                    return "0" * 64
                return original_digest(path)

            with self.subTest(relative=relative), patch.object(subject, "digest", side_effect=altered):
                with patch.object(subject.subprocess, "Popen") as popen, patch.object(subject.subprocess, "run") as run:
                    with self.assertRaisesRegex(RuntimeError, f"Source drift: {relative}"):
                        subject.execute(self.manifest)
                    popen.assert_not_called()
                    run.assert_not_called()

    def test_manifest_drift_fails(self):
        changed = json.loads(json.dumps(self.manifest))
        changed["runner_argv"][-1] = "/tmp/unrelated"
        with self.assertRaisesRegex(RuntimeError, "command or controls differ"):
            subject.validate(changed)
        changed = json.loads(json.dumps(self.manifest))
        changed["resource_request"]["docker_slots"] = 0
        with self.assertRaisesRegex(RuntimeError, "resource request differs"):
            subject.validate(changed)

    def test_predeclared_shortest_first24_task_and_original_runner(self):
        cohort = json.loads((ROOT / "openscience_workstation_lab/cohorts_v1.json").read_text())
        baseline = {row["instance_id"]: row for row in cohort["agentic_baseline_48"]}
        shortest = min(cohort["stage_one_24"], key=lambda task: baseline[task]["elapsed_seconds"])
        self.assertEqual(shortest, subject.TASK_ID)
        self.assertEqual(cohort["stage_one_24"].index(shortest) + 1, 9)
        argv = subject.runner_args()
        self.assertEqual(argv[1], str(ROOT / "benchmarks/run_one.py"))
        self.assertEqual(argv[argv.index("--model") + 1], "agentic-27b")
        self.assertEqual(argv[argv.index("--harness") + 1], "mini-swe-agent")
        self.assertEqual(argv[argv.index("--instance") + 1], subject.TASK_ID)


if __name__ == "__main__":
    unittest.main()
