"""Actual BF16 meta routing and fabricated raw-score terminal faults, no CUDA."""

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import natural17_bf16_recomputed_replay_v4 as candidate
import natural17_bf16_recomputed_replay_exec_v4 as executor
import natural17_bf16_recomputed_replay_monitor_v4 as monitor
import qat_bf16_recomputed_replay_binding_v3 as binding
import qat_bf16_recomputed_policy_v2 as bf16
import qat_full_update as updater
import grpo_workstation_lab.tests.test_natural17_chunked_replay_v1 as old
from lease_run import snapshot_code

scope = dict(old.__dict__, candidate=candidate, executor=executor, monitor=monitor, binding=binding)
_fixture = FunctionType(old.ChunkedReplayPackage.fixture.__code__, scope)


class BF16Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.manifest = json.loads(candidate.MANIFEST.read_text())

    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())

    def fixture(self, root):
        ns, owner = _fixture(self, root, numerical_failure=False)
        case = candidate.validate_capture(candidate.CAPTURE, self.manifest)
        for rank, uuid in enumerate(candidate.replay.UUIDS):
            calls = {}
            for label in candidate.LABELS:
                path = root / f"chunked_rank_{rank}_{label}.json"
                row = json.loads(path.read_text())
                row.update(nested_checkpoint_module_counts=binding.CHECKPOINT_COUNTS,
                    checkpoint_scoring_mode="no_grad; nested backward not exercised",
                    adapter_dtype="bfloat16", base_parameter_dtype="bfloat16",
                    bf16_adapter_formula_selected=True, model_values_loaded=True,
                    fsdp_loader=candidate.FACTORY["fsdp_loader"],
                    fsdp_layout="per_layer_and_root; tied_embedding_unsharded")
                path.write_text(json.dumps(row))
                count = len(row["scores"])
                calls[label] = {"input_ids": case["prompt"] + case["generated"][:count],
                    "action_positions": case["action_positions"][:count], "actor": case["server_scores"][:count],
                    "learner": row["scores"], "operator_counts": row["operator_counts"]}
            raw = {"rank": rank, "gpu_uuid": uuid, "worker_pid": 200 + rank,
                "worker_start_ticks": 300 + rank, "invocation_id": owner["invocation_id"],
                "manifest_sha256": owner["manifest_sha256"], "source_sha256": candidate.LEARNER_SOURCES,
                "model_values_loaded": True, "adapter_dtype": "bfloat16", "bf16_adapter_formula_selected": True,
                "optimizer_step": False, "backward_measured": False, "status": "raw_scores_complete",
                "raw_scores_by_label": calls, "score_arithmetic": "head_dtype_softcap_then_float32_log_softmax",
                "head_output_witnesses_by_label": {label: [{"dtype": "torch.bfloat16", "shape": [1, 262144],
                    "device": f"cuda:{rank}", "is_meta": False}] for label in candidate.LABELS}}
            (root / f"bf16_policy_rank_{rank}.json").write_text(json.dumps(raw))
        return ns, owner

    def test_real_source_draft_and_missing_review_reject_before_children(self):
        candidate.validate_sources(self.manifest)
        monitor.check_plan()
        with patch.object(executor.subprocess, "run") as called, self.assertRaisesRegex(ValueError, "not admitted"):
            executor.main()
        called.assert_not_called()
        changed = copy.deepcopy(self.manifest)
        changed["learner_source_sha256"] = {}
        changed["control_sha256"] = candidate.control_sha(changed)
        with self.assertRaisesRegex(ValueError, "BF16 learner source"):
            candidate.validate_sources(changed)

    def test_monitor_rejects_system_python_even_with_rehashed_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "plan.json"
            row = json.loads(monitor.PLAN.read_text())
            row["monitor_program"][0] = "/usr/bin/python3"
            path.write_text(json.dumps(row))
            with patch.object(monitor, "PLAN", path), self.assertRaisesRegex(
                    RuntimeError, "frozen Torch interpreter"):
                monitor.check_plan()

    def test_actual_executor_passes_attention2_binding_before_identity_cutoff(self):
        with patch.object(candidate, "validate_for_execution", side_effect=candidate.validate_sources), \
                patch.object(executor, "self_identity", side_effect=RuntimeError("CPU_IDENTITY_CUTOFF")), \
                patch.object(executor.subprocess, "run") as children, self.assertRaisesRegex(
                    RuntimeError, "CPU_IDENTITY_CUTOFF"):
            executor.main()
        children.assert_not_called()
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_kernel6_prerequisite_is_validated_without_gpu_execution(self):
        changed = copy.deepcopy(self.manifest)
        checked = candidate.checked_review
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "synthetic_admission.md"
            path.write_text(changed["control_sha256"])
            changed.update(status="approved_for_one_bounded_task",
                           admission="approved_after_independent_review",
                           independent_review={"candidate_control_sha256": changed["control_sha256"],
                                               "artifact_path": str(path)})
            def prerequisite_only(review, marker):
                if marker.startswith("APPROVED_GEMMA"):
                    return checked(review, marker)
            with patch.object(candidate, "checked_review", side_effect=prerequisite_only):
                candidate.validate_for_execution(changed)
                changed["kernel_prerequisite"]["result_sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "CUDA prerequisite"):
                    candidate.validate_for_execution(changed)
            self.assertFalse(torch.cuda.is_initialized())

    def test_tiled_terminal_review_requires_both_actual_raw_hashes(self):
        import gemma_tiled_kernel_probe_v6 as kernel
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "reports").mkdir()
            manifest, result = root / "manifest.json", root / "result.json"
            manifest.write_text("synthetic CPU manifest")
            result.write_text("synthetic CPU result")
            path = root / "reports/review.md"
            marker = "APPROVED_GEMMATILEDKERNEL6_TERMINAL"
            with patch.object(candidate.prior.prior, "LAB", root), \
                    patch.object(kernel, "MANIFEST", manifest), patch.object(kernel, "OUT", root):
                for text in (marker, marker + " " + candidate.replay.file_sha(manifest),
                        marker + " " + candidate.replay.file_sha(result)):
                    path.write_text(text)
                    link = {"decision": "approved", "artifact_path": str(path),
                            "artifact_sha256": candidate.replay.file_sha(path)}
                    with self.assertRaisesRegex(ValueError, "actual manifest and raw result"):
                        candidate.checked_review(link, marker)
                path.write_text(marker + " " + candidate.replay.file_sha(manifest) + " " + candidate.replay.file_sha(result))
                link = {"decision": "approved", "artifact_path": str(path),
                        "artifact_sha256": candidate.replay.file_sha(path)}
                candidate.checked_review(link, marker)

    def test_actual_worker_all_six_meta_factories_use_new_cached_loader_and_restore(self):
        replay, base = candidate.replay, candidate.base
        original_sha, original_read = replay.file_sha, Path.read_text
        case = candidate.validate_capture(candidate.CAPTURE, self.manifest)
        saved_loader, saved_scorer, saved_factory = replay.init_qat_fsdp2_policy, binding.make_scorer, updater.resum.make_policy
        facts = []
        def sha(path):
            return replay.BASE_SHA if Path(path) == replay.BASE / "model.safetensors" else original_sha(path)
        def read(path, *args, **kwargs):
            if str(path) == f"/proc/{os.getpid()}/cgroup":
                return "0::/cpu_fixture/" + candidate.UNIT + "\n"
            return original_read(path, *args, **kwargs)
        def cutoff(policy, model):
            self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()))
            self.assertIs(replay.init_qat_fsdp2_policy, bf16.init_policy)
            facts.append(binding.facts(policy))
            raise RuntimeError("CPU_BF16_TYPED_LOADER_CUTOFF")
        for rank in range(6):
            with self.subTest(rank=rank), tempfile.TemporaryDirectory() as temporary, \
                    patch.object(candidate, "OUT", Path(temporary)), \
                    patch.dict(os.environ, LOCAL_RANK=str(rank), INVOCATION_ID="a" * 32,
                        QAT_LAB_GPU_LEASE="1", CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0,1,2,3,4,5"), \
                    patch.object(candidate, "validate_for_execution", side_effect=candidate.validate_sources), \
                    patch.object(Path, "read_text", read), patch.object(replay, "file_sha", side_effect=sha), \
                    patch.object(replay, "memory_gate"), patch.object(bf16, "init_policy", side_effect=cutoff), \
                    patch.object(updater, "verify_rank_device_identity", return_value={"gpu_uuid": replay.UUIDS[rank]}), \
                    patch.object(torch.cuda, "set_device"), \
                    patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=32 * 2**30)), \
                    patch.object(torch.cuda, "set_per_process_memory_fraction"), \
                    patch.object(torch.distributed, "init_process_group"), \
                    patch.object(torch.distributed, "get_world_size", return_value=6), \
                    patch.object(torch.distributed, "broadcast_object_list", side_effect=lambda p, **kw: p.__setitem__(0, case)), \
                    patch.object(torch.distributed, "destroy_process_group") as destroy:
                with self.assertRaisesRegex(RuntimeError, "CPU_BF16_TYPED_LOADER_CUTOFF"):
                    candidate.run(Path(temporary))
                destroy.assert_called_once()
            self.assertIs(replay.init_qat_fsdp2_policy, saved_loader)
            self.assertIs(binding.make_scorer, saved_scorer)
            self.assertIs(updater.resum.make_policy, saved_factory)
        self.assertEqual(len(facts), 6)
        self.assertTrue(all(r["nested_checkpoint_module_counts"] == binding.CHECKPOINT_COUNTS
            and r["adapter_dtype"] == "bfloat16" and r["model_values_loaded"] is False for r in facts))
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_launcher_archives_direct_bf16_paths_and_complete_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            hashes = snapshot_code(candidate.MANIFEST, candidate.MANIFEST.read_bytes(), candidate.COMMAND, root)
            for name in monitor.ENTRY_SOURCE_NAMES:
                self.assertEqual(hashes[name], self.manifest["code_sha256"][name])
            with patch.object(candidate, "OUT", root):
                executor.snapshot_sources(self.manifest)
            for name, digest in self.manifest["code_sha256"].items():
                self.assertEqual(candidate.replay.file_sha(root / "runtime_code_snapshot" / name), digest)

    def test_real_scorer_four_calls_and_each_rank_raw_companion_with_fabricated_scores(self):
        case = candidate.validate_capture(candidate.CAPTURE, self.manifest)
        policy = bf16.make_policy(candidate.replay.BASE)
        actual_facts = binding.facts(policy)
        fake_loaded = dict(actual_facts, model_values_loaded=True)
        policy.lm_head = torch.nn.Linear(1, 4, dtype=torch.bfloat16)
        def fabricated_scores(p, ids, positions, r):
            p.lm_head(torch.ones((1, 1), dtype=torch.bfloat16))
            return case["server_scores"][:len(positions)]
        pid = os.getpid()
        ticks = int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19])
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, INVOCATION_ID="a" * 32), \
                patch.object(binding, "facts", return_value=fake_loaded), \
                patch.object(candidate.replay, "init_qat_fsdp2_policy", bf16.init_policy), \
                patch.object(torch.profiler, "profile", return_value=old.FakeTrace()), torch.no_grad():
            root = Path(temporary)
            for rank, uuid in enumerate(candidate.replay.UUIDS):
                identity = {"rank": rank, "gpu_uuid": uuid, "worker_pid": pid,
                    "worker_start_ticks": ticks, "invocation_id": "a" * 32, "manifest_sha256": "b" * 64}
                scorer = binding.make_scorer(fabricated_scores,
                    case, identity, root, candidate.LEARNER_SOURCES)
                for count in (183, 1, 2, 92):
                    scorer(policy, torch.tensor(case["prompt"] + case["generated"][:count]),
                        torch.tensor(case["action_positions"][:count]), updater.resum)
                raw = json.loads((root / f"bf16_policy_rank_{rank}.json").read_text())
                self.assertEqual(raw["rank"], rank)
                self.assertEqual(raw["lora_rank"], 32)
                self.assertEqual(raw["source_sha256"], candidate.LEARNER_SOURCES)
                self.assertEqual([len(raw["raw_scores_by_label"][k]["learner"]) for k in candidate.LABELS], [183, 1, 2, 92])

    def test_verified_terminal_publishes_source58_and_raw_worker_faults_reject(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ns, owner = self.fixture(root)
            result = ns["terminal_result"](old.ChunkedReplayPackage.terminal_row(self), owner, self.manifest)
            self.assertEqual(result["classification"], "passed_bounded_replay")
            report = json.loads((root / "bf16_policy_parity.json").read_text())
            self.assertEqual(report["kind"], "qat_bf16_recomputed_policy_parity_v1")
            self.assertEqual(report["source_sha256"], candidate.LEARNER_SOURCES)
            self.assertEqual(len(report["ranks"]), 6)
            self.assertEqual(report["status"], "pass")
        for key, value in {"source_sha256": {}, "worker_start_ticks": 999,
                "model_values_loaded": False, "adapter_dtype": "float32",
                "head_output_witnesses_by_label": {},
                "score_arithmetic": "float32_softcap"}.items():
            with self.subTest(key=key), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                ns, owner = self.fixture(root)
                path = root / "bf16_policy_rank_0.json"
                row = json.loads(path.read_text())
                row[key] = value
                path.write_text(json.dumps(row))
                with self.assertRaisesRegex(RuntimeError, "worker/source/scope|head/softcap"):
                    ns["terminal_result"](old.ChunkedReplayPackage.terminal_row(self), owner, self.manifest)
                self.assertFalse((root / "bf16_policy_parity.json").exists())

    def test_prefix_actor_gate_can_fail_after_old_full_and_suffix_gates_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ns, owner = self.fixture(root)
            case = candidate.validate_capture(candidate.CAPTURE, self.manifest)
            full = list(case["server_scores"])
            full[0] += .015
            raw_path = root / "bf16_policy_rank_0.json"
            raw = json.loads(raw_path.read_text())
            partials = {}
            for label in candidate.LABELS:
                path = root / f"chunked_rank_0_{label}.json"
                row = json.loads(path.read_text())
                values = full[:len(row["scores"])]
                if label == "first":
                    values[0] += .015
                partials[label] = values
                row.update(scores=values, score_array_sha256=candidate.replay.digest(
                    json.dumps(values, separators=(",", ":")).encode()))
                path.write_text(json.dumps(row))
                raw["raw_scores_by_label"][label]["learner"] = values
            raw_path.write_text(json.dumps(raw))
            rank_path = root / "rank_0.json"
            rank = json.loads(rank_path.read_text())
            rank.update(comparison=candidate.replay.compare_scores(case["server_scores"], full),
                sampled_suffix_invariance={label: candidate.replay.compare_prefix(full, partials.get(label, full), index)
                    for label, index in candidate.replay.PREFIX_ACTION_INDICES.items()})
            self.assertTrue(rank["comparison"]["within_predeclared_limits"])
            self.assertTrue(all(r["within_predeclared_limits"] for r in rank["sampled_suffix_invariance"].values()))
            rank_path.write_text(json.dumps(rank))
            summary_path = root / "replay.json"
            summary = json.loads(summary_path.read_text())
            summary["rank_results"][0]["rank_report_sha256"] = candidate.replay.file_sha(rank_path)
            summary_path.write_text(json.dumps(summary))
            result = ns["terminal_result"](old.ChunkedReplayPackage.terminal_row(self), owner, self.manifest)
            self.assertEqual(result["classification"], "failed_bf16_prefix_policy_parity")
            self.assertEqual(json.loads((root / "bf16_policy_parity.json").read_text())["status"], "fail")


if __name__ == "__main__":
    unittest.main()
