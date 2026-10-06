"""CPU worker cutoff, real source snapshots and fabricated terminal receipts."""

import copy
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import natural17_chunked_replay_v1 as candidate
import natural17_chunked_replay_exec_v1 as executor
import natural17_chunked_replay_monitor_v1 as monitor
import qat_chunked_replay_binding_v2 as binding
import qat_full_update as updater
from qat_chunked_activations_policy_v1 import make_chunked_activations_policy
from lease_run import snapshot_code, systemd_command


class FakeTrace:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def key_averages(self):
        return [SimpleNamespace(key="aten::_scaled_dot_product_efficient_attention", count=120)]


class ChunkedReplayPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.manifest = json.loads(candidate.MANIFEST.read_text())

    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_source_controls_admission_and_cuda_prerequisite_rejections(self):
        candidate.validate_sources(self.manifest)
        monitor.check_plan()
        with self.assertRaisesRegex(ValueError, "not admitted"):
            candidate.validate_for_execution(self.manifest)
        with self.assertRaisesRegex(ValueError, "not admitted"), patch.object(executor.subprocess, "run") as called:
            executor.main()
        called.assert_not_called()
        for key, value in (("optimizer_step", True), ("factory", {**candidate.FACTORY, "rank": 16}),
                           ("resource_request", {**candidate.REQUEST, "timeout_seconds": 10000}),
                           ("numerical_gate", {**self.manifest["numerical_gate"], "max_absolute_nat_max": .2})):
            changed = copy.deepcopy(self.manifest)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                candidate.validate_sources(changed)
        changed = copy.deepcopy(self.manifest)
        changed["code_sha256"].pop("grpo_workstation_lab/adapters/qat_chunked_replay_binding_v2.py")
        with self.assertRaisesRegex(ValueError, "contract differs"):
            candidate.validate_sources(changed)
        admitted = {**self.manifest, "status": "approved_for_one_bounded_task", "admission": "approved_after_independent_review"}
        with tempfile.TemporaryDirectory() as directory:
            review_path = Path(directory) / "cpu_review_fixture.txt"
            review_path.write_text(self.manifest["control_sha256"])
            admitted["independent_review"] = {"candidate_control_sha256": self.manifest["control_sha256"],
                                              "artifact_path": str(review_path)}
            with patch.object(candidate, "checked_review"), self.assertRaisesRegex(ValueError, "prerequisite missing"):
                candidate.validate_for_execution(admitted)
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_new_worker_reaches_chunked_meta_constructor_and_restores(self):
        replay, base = candidate.replay, candidate.base
        names = ("RUN_MANIFEST", "INPUT", "CAPTURE_DIR", "INPUT_SHA", "ACTION_SHA",
                 "validate_code_pins", "validate_capture", "score")
        saved = {name: getattr(replay, name) for name in names}
        previous = (base.OUT, base.MANIFEST, base.validate_sources, updater.resum.make_policy)
        original_sha, original_read = replay.file_sha, Path.read_text
        facts = []

        def safe_sha(path):
            return replay.BASE_SHA if Path(path) == replay.BASE / "model.safetensors" else original_sha(path)

        def safe_read(path, *args, **kwargs):
            if str(path) == f"/proc/{os.getpid()}/cgroup":
                return "0::/user.slice/" + candidate.UNIT + "\n"
            return original_read(path, *args, **kwargs)

        def cutoff(policy, model):
            self.assertEqual(model, replay.BASE)
            self.assertTrue(all(p.is_meta for p in policy.parameters()))
            facts.append(binding.facts(policy))
            self.assertIs(replay.score.__globals__["facts"], binding.facts)
            raise RuntimeError("CPU_NEW_WORKER_WEIGHT_LOADER_CUTOFF")

        with tempfile.TemporaryDirectory() as directory, patch.object(candidate, "OUT", Path(directory)), \
                patch.dict(os.environ, {"LOCAL_RANK": "0", "INVOCATION_ID": "a" * 32,
                    "QAT_LAB_GPU_LEASE": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5"}), \
                patch.object(candidate, "validate_for_execution", side_effect=candidate.validate_sources), \
                patch.object(Path, "read_text", safe_read), patch.object(replay, "file_sha", side_effect=safe_sha), \
                patch.object(replay, "memory_gate"), patch.object(replay, "init_qat_fsdp2_policy", side_effect=cutoff), \
                patch.object(updater, "verify_rank_device_identity", return_value={"gpu_uuid": replay.UUIDS[0]}), \
                patch.object(torch.cuda, "set_device"), \
                patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=32 * 1024**3)), \
                patch.object(torch.cuda, "set_per_process_memory_fraction"), \
                patch.object(torch.distributed, "init_process_group"), \
                patch.object(torch.distributed, "get_world_size", return_value=6), \
                patch.object(torch.distributed, "broadcast_object_list"), \
                patch.object(torch.distributed, "destroy_process_group") as destroy:
            with self.assertRaisesRegex(RuntimeError, "CPU_NEW_WORKER_WEIGHT_LOADER_CUTOFF"):
                candidate.run(Path(directory))
            destroy.assert_called_once()
        self.assertEqual(facts[0]["lora_rank"], 32)
        self.assertEqual(facts[0]["module_counts"], {"q": 60, "v": 50, "q_norm": 60, "mlp": 60})
        self.assertEqual((base.OUT, base.MANIFEST, base.validate_sources, updater.resum.make_policy), previous)
        for name, value in saved.items():
            self.assertIs(getattr(replay, name), value)
        self.assertFalse(torch.cuda.is_initialized())

    def test_v2_scorer_preserves_each_worker_rank_and_original_module_globals(self):
        case = candidate.validate_capture(candidate.CAPTURE, self.manifest)
        policy = make_chunked_activations_policy(candidate.replay.BASE)
        pid = os.getpid()
        ticks = int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19])
        ids, positions = torch.tensor(case["prompt"] + case["generated"]), torch.tensor(case["action_positions"])
        original_facts = binding.prior.make_scorer.__globals__["facts"]
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"INVOCATION_ID": "a" * 32}), \
                patch.object(torch.profiler, "profile", return_value=FakeTrace()), torch.no_grad():
            for rank in range(6):
                identity = {"rank": rank, "gpu_uuid": candidate.replay.UUIDS[rank], "worker_pid": pid,
                            "worker_start_ticks": ticks, "invocation_id": "a" * 32, "manifest_sha256": "b" * 64}
                score = binding.make_scorer(lambda *args: [-.125] * 183, case, identity, Path(directory))
                score(policy, ids, positions, updater.resum)
                row = json.loads((Path(directory) / f"chunked_rank_{rank}_full.json").read_text())
                self.assertEqual(row["rank"], rank)
                self.assertEqual(row["lora_rank"], 32)
        self.assertIs(binding.prior.make_scorer.__globals__["facts"], original_facts)
        self.assertFalse(torch.cuda.is_initialized())

    def test_executor_requires_current_original_unit_before_child(self):
        pid, invocation = os.getpid(), "a" * 32
        cgroup = "/user.slice/" + candidate.UNIT
        original_read = Path.read_text
        lease = {"id": candidate.RUN_ID, "unit": candidate.UNIT, "main_pid_at_launch": str(pid),
                 "gpu_uuids": candidate.replay.UUIDS, "artifact_root": str(candidate.OUT)}
        launch = {"returncode": 0, "stdout": "", "argv": systemd_command(self.manifest),
                  "stderr": f"Running as unit: {candidate.UNIT}; invocation ID: {invocation}\n",
                  "source_sha256": {str(candidate.MANIFEST.relative_to(ROOT)): candidate.replay.file_sha(candidate.MANIFEST)}}

        def read(path, *args, **kwargs):
            if str(path) == f"/proc/{pid}/cgroup":
                return "0::" + cgroup + "\n"
            if path == candidate.LAB / "orchestration/state.json":
                return json.dumps({"active_lab_jobs": [lease]})
            if path == candidate.OUT / "launch.json":
                return json.dumps(launch)
            return original_read(path, *args, **kwargs)

        for current_invocation in (invocation, "b" * 32):
            stdout = f"ActiveState=active\nMainPID={pid}\nInvocationID={current_invocation}\nControlGroup={cgroup}\n"
            with self.subTest(invocation=current_invocation), patch.dict(os.environ, {"INVOCATION_ID": invocation}), \
                    patch.object(Path, "read_text", read), \
                    patch.object(executor.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=stdout)):
                if current_invocation == invocation:
                    self.assertEqual(executor.self_identity(self.manifest)["main_pid"], pid)
                else:
                    with self.assertRaisesRegex(ValueError, "live main-process unit differs"):
                        executor.self_identity(self.manifest)

    def test_live_worker_start_ticks_persist_and_reuse_or_duplicates_reject(self):
        workers = {uuid: 200 + rank for rank, uuid in enumerate(candidate.replay.UUIDS)}
        ticks = {pid: 300 + rank for rank, pid in enumerate(workers.values())}
        cgroup = "/cpu-chunked-monitor-fixture"
        original_read = Path.read_text

        def read(path, *args, **kwargs):
            if str(path) == "/sys/fs/cgroup" + cgroup + "/cgroup.procs":
                return "\n".join(map(str, workers.values()))
            if str(path).startswith("/proc/") and path.name == "stat" and int(path.parent.name) in ticks:
                pid = int(path.parent.name)
                return f"{pid} (cpu fixture) " + " ".join(["S"] + ["0"] * 18 + [str(ticks[pid])])
            return original_read(path, *args, **kwargs)

        csv = "\n".join(f"{uuid}, {pid}" for uuid, pid in workers.items())
        with tempfile.TemporaryDirectory() as directory, patch.object(monitor, "OUT", Path(directory)), \
                patch.object(Path, "read_text", read), \
                patch.object(monitor.prior.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=csv)) as command:
            root = Path(directory)
            ns = monitor.monitor_namespace()
            ns["save_owner"]({"invocation_id": "a" * 32, "control_group": cgroup})
            self.assertEqual(ns["selected_workers"](set(candidate.replay.UUIDS), cgroup), workers)
            path = root / "monitor_worker_ticks.json"
            saved = original_read(path)
            ticks[200] += 1
            with self.assertRaisesRegex(RuntimeError, "start-time turnover"):
                ns["selected_workers"](set(candidate.replay.UUIDS), cgroup)
            self.assertEqual(original_read(path), saved)
            command.return_value = subprocess.CompletedProcess([], 0, stdout="\n".join(f"{uuid}, 200" for uuid in workers))
            with self.assertRaisesRegex(RuntimeError, "six distinct processes"):
                ns["selected_workers"](set(candidate.replay.UUIDS), cgroup)

    def fixture(self, root, *, numerical_failure=False):
        ns = monitor.monitor_namespace()
        ns["OUT"] = root
        ns["unit_start_events"] = lambda: [{"__CURSOR": "cursor-A"}]
        ns["original_process_or_cgroup_alive"] = lambda owner: False
        start = {"invocation_id": "a" * 32, "main_pid": 1234, "main_pid_start_ticks": 98765,
                 "cgroup_text": "0::/user.slice/" + candidate.UNIT + "\n", "start_monotonic_ns": 100,
                 "manifest_sha256": candidate.replay.file_sha(candidate.MANIFEST)}
        (root / "main_start.json").write_text(json.dumps(start))
        (root / "main_exit.json").write_text(json.dumps({**start, "returncode": int(numerical_failure), "exit_monotonic_ns": 200}))
        owner = {"invocation_id": start["invocation_id"], "main_pid": 1234, "main_pid_start_ticks": 98765,
                 "control_group": "/user.slice/" + candidate.UNIT, "unit_start_cursor": "cursor-A",
                 "main_start_sha256": candidate.replay.file_sha(root / "main_start.json"),
                 "manifest_sha256": start["manifest_sha256"]}
        workers = {uuid: 200 + rank for rank, uuid in enumerate(candidate.replay.UUIDS)}
        (root / "monitor_worker_binding.json").write_text(json.dumps({**owner, "workers": workers}))
        (root / "monitor_worker_ticks.json").write_text(json.dumps({**owner,
            "workers": {uuid: {"pid": pid, "start_ticks": 300 + rank} for rank, (uuid, pid) in enumerate(workers.items())}}))
        case = candidate.validate_capture(candidate.CAPTURE, self.manifest)
        full = list(case["server_scores"])
        if numerical_failure:
            full[0] += .2
        prefixes = {label: candidate.replay.compare_prefix(full, full[:index + 1], index)
                    for label, index in candidate.replay.PREFIX_ACTION_INDICES.items()}
        rank_results = []
        for rank, uuid in enumerate(candidate.replay.UUIDS):
            report = {"rank": rank, "rank_identity": {"gpu_uuid": uuid},
                "replay_manifest_sha256": owner["manifest_sha256"], "input_manifest_sha256": owner["manifest_sha256"],
                "action_capture_sha256": self.manifest["natural17_sha256"]["natural_join.json"],
                "v3_contract_sha256": self.manifest["contract_sha256"], "local_base_sha256": self.manifest["base_sha256"],
                "action_token_ids_sha256": candidate.replay.digest(json.dumps(case["generated"], separators=(",", ":")).encode()),
                "prompt_length": 1302, "generated_action_count": 183, "mask": case["context"],
                "policy": "exact packed QAT base + zero rank32 q/v LoRA", "attention_backend": "math_sdpa",
                "root_fsdp_forward": True, "full_per_action_prefix_invariance_verified": False,
                "gradient_sensitivity_measured": False, "optimizer_step": False, "qualified_for_optimizer": False,
                "peak_cuda_allocated_gib": 18, "peak_cuda_reserved_gib": 19,
                "comparison": candidate.replay.compare_scores(case["server_scores"], full), "sampled_suffix_invariance": prefixes}
            path = root / f"rank_{rank}.json"
            path.write_text(json.dumps(report))
            rank_results.append({"rank": rank, "rank_report_sha256": candidate.replay.file_sha(path),
                                 "parity_pass": not numerical_failure, "suffix_sample_pass": True})
            for label in candidate.LABELS:
                count = 183 if label == "full" else candidate.replay.PREFIX_ACTION_INDICES[label] + 1
                values = full[:count]
                receipt = {"schema_version": 1, "rank": rank, "lora_rank": 32, "alpha": 64, "token_chunk": 1024,
                    "gpu_uuid": uuid, "worker_pid": workers[uuid], "worker_start_ticks": 300 + rank,
                    "invocation_id": owner["invocation_id"], "manifest_sha256": owner["manifest_sha256"], "label": label,
                    "factory": candidate.FACTORY["name"], "selected_attention_backend": candidate.FACTORY["attention_backend"],
                    "module_counts": {"q": 60, "v": 50, "q_norm": 60, "mlp": 60},
                    "installed_attention_module_globals_modified": False, "bf16_reduction_before": True,
                    "bf16_reduction_after": True, "optimizer_step": False, "backward_measured": False,
                    "target_context_qualified": False, "action_positions": case["action_positions"][:count],
                    "input_ids_sha256": candidate.replay.digest(json.dumps((case["prompt"] + case["generated"])[:1302 + count], separators=(",", ":")).encode()),
                    "scores": values, "score_array_sha256": candidate.replay.digest(json.dumps(values, separators=(",", ":")).encode()),
                    "operator_counts": {"aten::_scaled_dot_product_efficient_attention": 120},
                    "legacy_rank_report_backend_field": "math_sdpa; not authoritative for this binding"}
                (root / f"chunked_rank_{rank}_{label}.json").write_text(json.dumps(receipt))
        (root / "replay.json").write_text(json.dumps({"status": "failed_numerical_gate" if numerical_failure else "passed_bounded_replay",
            "replay_manifest_sha256": owner["manifest_sha256"], "input_manifest_sha256": owner["manifest_sha256"],
            "action_capture_sha256": self.manifest["natural17_sha256"]["natural_join.json"],
            "v3_contract_sha256": self.manifest["contract_sha256"], "optimizer_step": False, "qualified_for_optimizer": False,
            "full_per_action_prefix_invariance_verified": False, "all_six_per_rank_action_parity_pass": not numerical_failure,
            "all_six_sampled_suffix_checks_pass": True, "rank_results": rank_results}))
        return ns, owner

    def terminal_row(self, *, failed=False):
        return {"ActiveState": "failed" if failed else "inactive", "SubState": "dead", "InvocationID": "",
                "MainPID": "0", "ControlGroup": "", "Result": "exit-code" if failed else "success",
                "ExecMainStatus": "1" if failed else "0"}

    def test_actual_source_snapshots_returned_owner_and_foreign_stop(self):
        original_out = monitor.prior.OUT
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ns, _ = self.fixture(root)
            sources = snapshot_code(candidate.MANIFEST, candidate.MANIFEST.read_bytes(), self.manifest["command"], root)
            for name in ("qat_chunked_replay_binding_v2", "qat_chunked_activations_policy_v1", "qat_chunked_qv_policy_v1", "gemma_tiled_efficient_training_v1"):
                key = "grpo_workstation_lab/adapters/" + name + ".py"
                self.assertEqual(sources[key], self.manifest["code_sha256"][key])
            with patch.object(candidate, "OUT", root):
                executor.snapshot_sources(self.manifest)
            plan = json.loads(monitor.PLAN.read_text())
            launch = {"returncode": 0, "stdout": "", "stderr": f"Running as unit: {candidate.UNIT}; invocation ID: {'a' * 32}\n",
                      "argv": systemd_command(self.manifest), "source_sha256": sources}
            (root / "launch.json").write_text(json.dumps(launch))
            lease = {"id": candidate.RUN_ID, "unit": candidate.UNIT, "main_pid_at_launch": "1234",
                     "gpu_uuids": candidate.replay.UUIDS, "artifact_root": str(root), "timeout_seconds": 900}
            (root / "lease_invocation.json").write_text(json.dumps({"returncode": 0, "argv": plan["gpu_lease_command"], "stdout": json.dumps(lease)}))
            live = {"ActiveState": "active", "InvocationID": "a" * 32, "MainPID": "1234", "ControlGroup": "/user.slice/" + candidate.UNIT}
            owner = ns["returned_owner"](self.manifest, plan, current=live)
            ns["save_owner"](owner)
            with patch.dict(ns, {"properties": lambda: {**live, "InvocationID": "b" * 32}}), \
                    patch.object(ns["subprocess"], "run") as called:
                with self.assertRaisesRegex(RuntimeError, "refusing foreign stop"):
                    ns["stop_exact"](owner, "fault")
                called.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "same-name unit"):
                ns["returned_owner"](self.manifest, plan, current={**live, "InvocationID": "b" * 32})
            (root / "runtime_code_snapshot/grpo_workstation_lab/adapters/qat_chunked_replay_binding_v1.py").unlink()
            with self.assertRaisesRegex(RuntimeError, "runtime source snapshot"):
                ns["returned_owner"](self.manifest, plan, current=live)
            self.assertIs(ns["run"].__code__, monitor.prior.run.__code__)
        self.assertEqual(monitor.prior.OUT, original_out)

    def test_terminal_pass_numerical_failure_and_prewritten_success_rejection(self):
        for failed in (False, True):
            with self.subTest(numerical_failure=failed), tempfile.TemporaryDirectory() as directory:
                ns, owner = self.fixture(Path(directory), numerical_failure=failed)
                result = ns["terminal_result"](self.terminal_row(failed=failed), owner, self.manifest)
                self.assertEqual(result["classification"], "failed_numerical_gate" if failed else "passed_bounded_replay")
        with tempfile.TemporaryDirectory() as directory:
            ns, owner = self.fixture(Path(directory))
            with self.assertRaisesRegex(RuntimeError, "Prewritten passing"):
                ns["terminal_result"](self.terminal_row(failed=True), owner, self.manifest)

    def test_terminal_worker_factory_dispatch_and_vector_faults_reject(self):
        changes = ({"rank": 32}, {"lora_rank": 16}, {"worker_start_ticks": 999},
                   {"factory": "original_sdpa"}, {"operator_counts": {}},
                   {"operator_counts": {"aten::_scaled_dot_product_efficient_attention": 120,
                                        "aten::_scaled_dot_product_attention_math": 1}}, {"bf16_reduction_before": False})
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                ns, owner = self.fixture(root)
                path = root / "chunked_rank_0_full.json"
                row = json.loads(path.read_text())
                row.update(change)
                path.write_text(json.dumps(row))
                with self.assertRaisesRegex(RuntimeError, "chunked worker/factory/dispatch/score"):
                    ns["terminal_result"](self.terminal_row(), owner, self.manifest)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ns, owner = self.fixture(root)
            path = root / "chunked_rank_0_full.json"
            row = json.loads(path.read_text())
            row["scores"][0] += .01
            row["score_array_sha256"] = candidate.replay.digest(json.dumps(row["scores"], separators=(",", ":")).encode())
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(RuntimeError, "full chunked scores differ"):
                ns["terminal_result"](self.terminal_row(), owner, self.manifest)


if __name__ == "__main__":
    unittest.main()
