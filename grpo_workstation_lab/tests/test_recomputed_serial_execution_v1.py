"""CPU control faults; fabricated ownership/prerequisites never qualify GPUs."""

import copy
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.multiprocessing.reductions import StorageWeakRef

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB / "orchestration"))
import qat_recomputed_serial_execution_v1 as control
import recomputed_serial_execution_v1 as parent
import qat_recomputed_serial_worker_v1 as worker
import qat_recomputed_serial_update_v1 as learner
import gemma_tiled_kernel_probe_v1 as kernel
import natural17_learner_replay_v6 as natural
import prepare_qat_rollouts as prepare
import grpo_workstation_lab.tests.test_qat_recomputed_serial_update_v1 as learner_fixtures


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


class ExecutionControls(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.lab = Path(temporary.name) / "lab"
        self.out = self.lab / "experiments/RECOMPUTEDSERIALGPU1"
        self.out.mkdir(parents=True, mode=0o700)
        self.path = self.out / "manifest.json"
        for module in (control, parent):
            context = patch.object(module, "LAB", self.lab)
            context.start()
            self.addCleanup(context.stop)
        self.manifest = control.draft()
        self.save()
        unit = "grpo-lab-recomputedserialgpu1.service"
        self.owner = {"unit": unit, "main_pid": 111, "main_pid_start_ticks": 10,
            "invocation_id": "a" * 32, "control_group": "/user.test/" + unit,
            "manifest_sha256": control.sha(self.path), "unit_start_cursor": "fixture_cursor"}
        self.fields = {"ActiveState": "active", "MainPID": "111", "InvocationID": "a" * 32,
            "ControlGroup": self.owner["control_group"], "MemorySwapCurrent": "0"}
        self.assertFalse(torch.cuda.is_initialized())

    def save(self):
        self.manifest["control_sha256"] = control.control_sha(self.manifest)
        write(self.path, self.manifest)

    def test_draft_rejects_launch_and_command_source_resource_drift(self):
        control.validate(self.path)
        with patch.object(parent, "call") as operations:
            with self.assertRaisesRegex(ValueError, "Missing real inputs"):
                parent.launch(self.path)
            operations.assert_not_called()
        original = copy.deepcopy(self.manifest)
        self.manifest["learner_command"].append("--unreviewed")
        self.save()
        with self.assertRaisesRegex(ValueError, "commands differ"):
            control.validate(self.path)
        self.manifest = copy.deepcopy(original)
        self.manifest["resource_request"]["physical_gpu_indices"] = [0, 1, 5]
        self.save()
        with self.assertRaisesRegex(ValueError, "contract differs"):
            control.validate(self.path)
        self.manifest = original
        self.manifest["package_source_sha256"][str(control.WORKER.relative_to(control.ROOT))] = "0" * 64
        self.save()
        with self.assertRaisesRegex(ValueError, "Package source changed"):
            control.validate(self.path)

    def test_ready_publication_is_invisible_until_complete_and_never_overwrites(self):
        path = self.out / "concurrent_ready.json"
        writing, release = threading.Event(), threading.Event()
        failures = []
        def delayed_dump(value, stream, **kwargs):
            stream.write('{"phase":')
            stream.flush()
            writing.set()
            if not release.wait(5):
                raise RuntimeError("CPU publication fixture did not release")
            stream.write('"ready"}')
        def publish():
            try:
                parent.create(path, {"phase": "ready"})
            except Exception as error:
                failures.append(error)
        with patch.object(parent.json, "dump", side_effect=delayed_dump):
            thread = threading.Thread(target=publish)
            thread.start()
            try:
                self.assertTrue(writing.wait(5))
                self.assertFalse(path.exists(), "A reader can observe incomplete readiness JSON")
            finally:
                release.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertFalse(failures)
        self.assertEqual(control.load(path), {"phase": "ready"})
        with self.assertRaises(FileExistsError):
            parent.create(path, {"phase": "overwritten"})
        self.assertEqual(control.load(path), {"phase": "ready"})

    def test_owned_stop_refuses_invocation_turnover_and_pid_reuse(self):
        for fields, ticks in [(dict(self.fields, InvocationID="b" * 32), 10), (self.fields, 11)]:
            with patch.object(parent, "show", return_value=fields), patch.object(parent, "process", return_value={
                    "ticks": ticks, "cgroup": self.owner["control_group"]}), patch.object(parent, "call") as operations:
                with self.assertRaises(ValueError):
                    parent.stop_owned(self.owner, "fixture", self.out)
                operations.assert_not_called()
        self.assertFalse((self.out / "stop_intent.json").exists())

    def test_selected_compute_rejects_foreign_pid_and_worker_start_reuse(self):
        w = {"rank": 0, "gpu_uuid": control.UUIDS[0], "worker_pid": 222, "worker_start_ticks": 20,
             "invocation_id": "a" * 32, "manifest_sha256": self.owner["manifest_sha256"]}
        write(self.out / "worker_start_rank0.json", w)
        with patch.object(parent, "process", return_value={"ticks": 20, "cpu_ticks": 1, "cgroup": self.owner["control_group"]}):
            parent.check_compute(self.out, self.owner, [(control.UUIDS[0], "222")])
            with self.assertRaisesRegex(ValueError, "unbound"):
                parent.check_compute(self.out, self.owner, [(control.UUIDS[0], "333")])
        with patch.object(parent, "process", return_value={"ticks": 21, "cpu_ticks": 1, "cgroup": self.owner["control_group"]}):
            with self.assertRaisesRegex(ValueError, "PID reuse"):
                parent.check_workers(self.out, self.owner)

    def test_host_swap_disk_and_gpu_reserves_reject_breaches(self):
        row = {"host_memory": {"MemAvailable_kib": 40 * 1024**2}, "disk_free_bytes": 100 * 1024**3}
        free = dict.fromkeys(control.UUIDS, 2048)
        parent.resource_gate(row, self.fields, free)
        for changed, fields, gpu in [
            (row, dict(self.fields, MemorySwapCurrent="1"), free),
            ({**row, "host_memory": {"MemAvailable_kib": 40 * 1024**2 - 1}}, self.fields, free),
            ({**row, "disk_free_bytes": 100 * 1024**3 - 1}, self.fields, free),
            (row, self.fields, {**free, control.UUIDS[2]: 2047})]:
            with self.assertRaisesRegex(ValueError, "reserve breached"):
                parent.resource_gate(changed, fields, gpu)

    def test_executor_timeout_never_calls_learner_or_creates_ready(self):
        self.manifest["package_source_sha256"] = {"benchmarks/task_ids.json": control.sha(control.ROOT / "benchmarks/task_ids.json")}
        with patch.object(control, "validate", return_value=self.manifest), patch.object(parent, "show", return_value=self.fields), \
                patch.object(parent, "process", return_value={"ticks": 10, "cgroup": self.owner["control_group"]}), \
                patch.object(parent, "start_cursor", return_value="fixture_cursor"), patch.object(parent.os, "getpid", return_value=111), \
                patch.dict(os.environ, INVOCATION_ID="a" * 32), patch.object(parent.time, "monotonic", side_effect=[0, 61]), \
                patch.object(parent, "call_worker") as run:
            with self.assertRaisesRegex(ValueError, "Readiness receipt timeout"):
                parent.executor(self.path)
            run.assert_not_called()
        self.assertTrue((self.out / "main_start.json").is_file())
        self.assertFalse((self.out / "parent_ready.json").exists())

    def test_zero_variance_group_never_reserves_gpu_or_starts_controller(self):
        records_path = self.out / "prepared_rollouts.json"
        write(records_path, [{"reward": 0.} for _ in range(6)])
        self.manifest["inputs"]["rollouts"] = str(records_path)
        self.manifest["runtime_contract"]["prepared_sha256"] = control.sha(records_path)
        self.save()
        with patch.object(control, "validate", return_value=self.manifest), patch.object(parent, "call") as operations, \
                patch.object(parent, "show") as units, redirect_stdout(io.StringIO()):
            parent.launch(self.path)
            operations.assert_not_called()
            units.assert_not_called()
        skip = control.load(self.out / "zero_variance_skip.json")
        self.assertFalse(skip["GPU_lease_issued"])
        self.assertFalse(skip["model_loaded"])
        self.assertFalse((self.out / "launch.json").exists())

    def episode_fixture(self, policy_version="base"):
        records, proof = [], {"source_hashes": {}, "verified_episode_sources": [], "summary_checkpoint": control.BASE_SHA}
        task = learner_fixtures.RecomputedSerialUpdate().records()[0]["task_id"]
        for i in range(6):
            directory = self.out / f"raw_fixture_{i}"
            record = {"task_id": task, "rollout_id": f"fixture_{i}", "policy_version": policy_version,
                "policy_base": control.BASE.name, "policy_precision": "quantized", "policy_checkpoint": "b" * 64,
                "base_checkpoint_sha256": control.BASE_SHA, "reward": float(i % 2), "reward_source": "grader:fixture:fixture-image",
                "segments": [{"input_ids": [1, 2, 3], "action_mask": [False, False, True],
                    "old_logprobs": [None, None, -1.5], "resum_segment_index": 0}],
                "request_token_counts": [{"input_tokens": 2, "output_tokens": 1}]}
            identity = {k: record[k] for k in ("task_id", "rollout_id", "policy_version", "policy_base")}
            identity["checkpoint_id"] = record["policy_checkpoint"]
            call = {**identity, "segment_index": 0, "request_kind": "agent", "training_eligible": True,
                "policy_precision": "quantized", "prompt_token_ids": [1, 2], "completion_token_ids": [3],
                "selected_logprobs": [-1.5], "sampling": {"top_k": 0}, "response": {"prompt_token_ids": [1, 2],
                    "choices": [{"logprobs": {"content": [{"token": "token_id:3", "logprob": -1.5}]}}]}}
            request = {**identity, "segment_index": 0, "request_kind": "agent", "input_token_ids": [1, 2],
                "input_tokens": 2, "temperature": 1, "top_p": 1}
            write(directory / "server_config.json", {"scope": "fabricated CPU fixture only"})
            result = {"status": "complete", "instance_id": task, "rollout_id": record["rollout_id"],
                "policy_version": policy_version, "policy_base": control.BASE.name, "policy_checkpoint": record["policy_checkpoint"],
                "capture_training_data": True, "model_calls": 1, "grader_version": "fixture", "grader_image_id": "fixture-image",
                "base_commit": "fixture_commit", "server_config_sha256": control.sha(directory / "server_config.json"),
                "snapshot_sha256": "a" * 64, "snapshot_head": "fixture_head",
                "verification": {"resolved": bool(i % 2), "pytest_exit_code": 0 if i % 2 else 1, "failure_stage": "pytest"}}
            write(directory / "result.json", result)
            write(directory / "training_calls.jsonl", call)
            write(directory / "context_requests.jsonl", request)
            write(directory / "trajectory.json", {"messages": [{"role": "system", "content": "fixture"}, {"role": "user", "content": "fixture"}]})
            for name in ("verification_pytest.log", "verification_setup.log", "agent.patch"):
                (directory / name).write_text("CPU fixture; no genuine verifier\n")
            proof["verified_episode_sources"].append({"run_dir": str(directory)})
            for path in directory.iterdir():
                proof["source_hashes"][str(path.resolve())] = control.sha(path)
            records.append(record)
        return records, proof

    def test_raw_episode_reconstruction_and_nonbase_labels_reject_altered_reward_or_scores(self):
        real_sha = control.sha
        with patch.object(prepare, "task_metadata", return_value={"base_commit": "fixture_commit"}), \
                patch.object(prepare, "snapshot_head", return_value="fixture_head"), \
                patch.object(control, "sha", side_effect=lambda p: "a" * 64 if str(p).endswith(".tgz") else real_sha(p)):
            for policy in ("base", "fixture_resumed_policy"):
                records, proof = self.episode_fixture(policy)
                args = SimpleNamespace(maximum_segment_tokens=32768)
                control.verify_episode_sources(proof, records, args)
                changed = copy.deepcopy(records)
                changed[0]["reward"] = 1.
                with self.assertRaisesRegex(ValueError, "reward identity"):
                    control.verify_episode_sources(proof, changed, args)
                changed = copy.deepcopy(records)
                changed[0]["segments"][0]["old_logprobs"][2] = -1.6
                with self.assertRaisesRegex(ValueError, "Prepared tokens"):
                    control.verify_episode_sources(proof, changed, args)

    def prerequisite_fixture(self):
        directory = self.out / "fabricated_prerequisites"
        directory.mkdir()
        links = {}
        def link(name, value):
            path = directory / (name + ".json")
            write(path, value)
            return {"path": str(path), "sha256": control.sha(path)}
        tiled = {"status": "passed_tiled_primitive_screen", "manifest_sha256": control.sha(kernel.MANIFEST),
            "model_loaded": False, "optimizer_step": False, "cases": []}
        for index, (uuid, case) in enumerate((u, c) for u in kernel.GPU_UUIDS for c in kernel.CASES):
            tensor_path = directory / f"gpu_{index // 2}_{case[0]}.pt"
            tensor_path.write_bytes(b"fabricated control fixture, not tensors")
            tiled["cases"].append({"gpu_uuid": uuid, "case": case, "numerical_pass": True,
                "differences": {k: {"mean_abs": 0., "max_abs": 0.} for k in ("output", "q", "k", "v")},
                "operator_counts": {"aten::_scaled_dot_product_efficient_attention": 4,
                    "aten::_scaled_dot_product_efficient_attention_backward": 2}, "tensor_sha256": control.sha(tensor_path)})
        links["tiled_cuda"] = link("result", tiled)
        reference = control.load(control.ROOT / "grpo_workstation_lab/experiments/NATURAL17RECOMPUTEDREPLAY1/manifest.json")
        case = natural.validate_capture(natural.CAPTURE, reference)
        ranks = []
        for rank in range(6):
            scores = {}
            for label, count in {"full": 183, "first": 1, "sliding_active": 2, "midpoint": 92}.items():
                scores[label] = {"actor": case["server_scores"][:count], "learner": case["server_scores"][:count],
                    "input_ids": case["prompt"] + case["generated"][:count], "action_positions": case["action_positions"][:count],
                    "operator_counts": {"aten::_scaled_dot_product_efficient_attention": 120}}
            ranks.append(link(f"rank{rank}", {"rank": rank, "gpu_uuid": control.UUIDS[rank],
                "source_sha256": self.manifest["learner_source_sha256"], "raw_scores_by_label": scores}))
        parity = {"kind": "qat_bf16_recomputed_policy_parity_v1", "status": "pass", "ranks": ranks,
            "source_sha256": self.manifest["learner_source_sha256"], "base_sha256": control.BASE_SHA,
            "adapter_dtype": "bfloat16", "scope": "initial_base_zero_adapters", "model_values_loaded": True,
            "natural17_sha256": reference["natural17_sha256"]}
        links["natural_policy_parity"] = link("parity", parity)
        links["resources"] = link("resources", {"kind": "qat_recomputed_serial_resources_v1", "status": "reviewed_resource_plan",
            "resource_request": self.manifest["resource_request"]})
        terminal_review = directory / "fake_terminal_review.md"
        terminal_review.write_text("APPROVED_GEMMATILEDKERNEL1_TERMINAL CPU FIXTURE ONLY " + control.sha(kernel.MANIFEST) + " " + links["tiled_cuda"]["sha256"])
        review = {"kind": "qat_recomputed_serial_update_v1_review", "status": "pass",
            "source_sha256": self.manifest["learner_source_sha256"], "package_source_sha256": self.manifest["package_source_sha256"],
            "candidate_control_sha256": self.manifest["control_sha256"], "runtime_contract": self.manifest["runtime_contract"],
            "prerequisite_sha256": {k: v["sha256"] for k, v in links.items()},
            "tiled_terminal_review": {"path": str(terminal_review), "sha256": control.sha(terminal_review)}}
        self.manifest["prerequisites"] = links
        self.manifest["independent_review"] = link("review", review)
        return directory, parity, review

    def test_raw_natural_gate_and_exact_actor_source_even_when_hashes_are_rebound(self):
        directory, parity, review = self.prerequisite_fixture()
        with patch.object(kernel, "OUT", directory), patch.object(kernel, "validate"), patch.object(control, "LAB", LAB):
            control.verify_prerequisites(self.manifest)
            rank_path = Path(parity["ranks"][0]["path"])
            raw = control.load(rank_path)
            raw["raw_scores_by_label"]["full"]["learner"][0] += .11
            write(rank_path, raw)
            parity["ranks"][0]["sha256"] = control.sha(rank_path)
            write(Path(self.manifest["prerequisites"]["natural_policy_parity"]["path"]), parity)
            self.manifest["prerequisites"]["natural_policy_parity"]["sha256"] = control.sha(self.manifest["prerequisites"]["natural_policy_parity"]["path"])
            review["prerequisite_sha256"] = {k: v["sha256"] for k, v in self.manifest["prerequisites"].items()}
            write(Path(self.manifest["independent_review"]["path"]), review)
            self.manifest["independent_review"]["sha256"] = control.sha(self.manifest["independent_review"]["path"])
            with self.assertRaisesRegex(ValueError, "raw-score gate"):
                control.verify_prerequisites(self.manifest)
            raw["raw_scores_by_label"]["full"]["actor"][0] += .11
            write(rank_path, raw)
            parity["ranks"][0]["sha256"] = control.sha(rank_path)
            write(Path(self.manifest["prerequisites"]["natural_policy_parity"]["path"]), parity)
            self.manifest["prerequisites"]["natural_policy_parity"]["sha256"] = control.sha(self.manifest["prerequisites"]["natural_policy_parity"]["path"])
            review["prerequisite_sha256"] = {k: v["sha256"] for k, v in self.manifest["prerequisites"].items()}
            write(Path(self.manifest["independent_review"]["path"]), review)
            self.manifest["independent_review"]["sha256"] = control.sha(self.manifest["independent_review"]["path"])
            with self.assertRaisesRegex(ValueError, "scores/input"):
                control.verify_prerequisites(self.manifest)

    def test_optimizer_mode_requires_actual_target_qualified_32k_backward(self):
        self.manifest["runtime_contract"]["backward_only"] = False
        self.save()
        self.prerequisite_fixture()
        with self.assertRaisesRegex(ValueError, "prerequisites differ"):
            control.verify_prerequisites(self.manifest)

    def test_actual_worker_route_selects_real_bf16_meta_factory_before_mocked_loader(self):
        records = learner_fixtures.RecomputedSerialUpdate().records()
        for record in records:
            record["base_checkpoint_sha256"] = control.BASE_SHA
        rollouts, provenance = self.out / "prepared_rollouts.json", self.out / "prepared_rollouts_provenance.json"
        write(rollouts, records)
        write(provenance, {"schema_version": 1, "kind": "qat_recomputed_serial_preparation_v1", "source_model_sha256": control.BASE_SHA,
            "output_sha256": control.sha(rollouts), "learner_compatible": True, "source_hashes": {str(rollouts): control.sha(rollouts)}})
        self.manifest["inputs"].update(rollouts=str(rollouts), provenance=str(provenance))
        self.manifest["runtime_contract"].update(prepared_sha256=control.sha(rollouts), provenance_sha256=control.sha(provenance))
        self.save()
        self.owner["manifest_sha256"] = control.sha(self.path)
        write(self.out / "monitor_ready.json", {"monitor_owner": self.owner})
        write(self.out / "parent_ready.json", {"owner": self.owner, "manifest_sha256": control.sha(self.path),
            "monitor_ready_sha256": control.sha(self.out / "monitor_ready.json")})
        original_sha, original_init = learner.old.file_sha256, learner.factory.init_policy
        observed = []
        def cutoff(policy, base):
            self.assertTrue(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()))
            self.assertEqual(len(policy.text_model.layers), 60)
            observed.append(policy)
            raise RuntimeError("deliberate loader cutoff; no model values")
        with patch.object(control, "validate", return_value=self.manifest), patch.object(parent, "owner_from_start", return_value=self.owner), \
                patch.object(parent, "own"), patch.object(parent, "process", return_value={"ticks": 10, "cgroup": self.owner["control_group"]}), \
                patch.object(learner, "require_execution_admission", return_value={"source_sha256": self.manifest["learner_source_sha256"]}), \
                patch.object(learner.old, "verify_rank_device_identity", return_value={"gpu_uuid": control.UUIDS[0]}), \
                patch.object(learner.old, "file_sha256", side_effect=lambda p: control.BASE_SHA if Path(p) == control.BASE / "model.safetensors" else original_sha(p)), \
                patch.object(torch.cuda, "set_device"), patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=32 * 1024**3)), \
                patch.object(torch.cuda, "set_per_process_memory_fraction"), patch.object(learner.dist, "init_process_group"), \
                patch.object(learner.dist, "get_world_size", return_value=6), patch.object(learner.dist, "broadcast_object_list"), \
                patch.object(learner.dist, "destroy_process_group"), patch.object(learner.factory, "init_policy", side_effect=cutoff), \
                patch.dict(os.environ, LOCAL_RANK="0", INVOCATION_ID="a" * 32):
            with self.assertRaisesRegex(RuntimeError, "deliberate loader cutoff"):
                worker.execute(self.path)
        self.assertEqual(len(observed), 1)
        self.assertIs(learner.factory.init_policy, original_init)
        self.assertFalse(torch.cuda.is_initialized())

    def test_profiled_scoped_backward_releases_cpu_inputs_with_policy_retained(self):
        fixture = learner_fixtures.RecomputedSerialUpdate()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        policy = fixture.tiny()
        rollout, segment = fixture.segment(policy)
        refs = []
        def observe(layer, args):
            if len(refs) < 2:
                refs.append(StorageWeakRef(args[0].untyped_storage()))
        handles = [layer.register_forward_pre_hook(observe) for layer in policy.text_model.layers]
        original = learner.backward_segment
        try:
            with patch.object(torch.nn.functional, "scaled_dot_product_attention", fixture.fixture.cpu_primitive), \
                    worker.measured_calls(self.out, 0, {"scope": "actual synthetic CPU profiler only"}):
                scalar = learner.backward_segment(policy, rollout, segment, .7, "cpu")
            self.assertIs(type(scalar), float)
            self.assertTrue(refs and all(ref.expired() for ref in refs))
            self.assertEqual(len(policy.text_model.layers), 2)
            self.assertIs(learner.backward_segment, original)
            self.assertFalse(control.load(self.out / "first_backward_trace_rank0.json")["cuda_initialized"])
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters() if p.requires_grad))
            self.assertTrue(any(p.grad.abs().max() > 0 for p in policy.parameters() if p.requires_grad))
        finally:
            for handle in handles:
                handle.remove()

    def test_parent_ready_transaction_and_bad_monitor_receipt_never_release_worker(self):
        for corrupt in (False, True):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                lab, out = root / "lab", root / "lab/experiments/RECOMPUTEDSERIALGPU1"
                out.mkdir(parents=True, mode=0o700)
                (lab / "orchestration").mkdir()
                (root / "fixture.py").write_text("# CPU control fixture\n")
                path, registry = out / "manifest.json", lab / "orchestration/admissions.json"
                manifest = copy.deepcopy(self.manifest)
                manifest["resource_request"] = control.resources(out)
                manifest["command"], manifest["learner_command"] = control.commands(path, manifest)
                manifest["package_source_sha256"] = {"fixture.py": control.sha(root / "fixture.py")}
                records_path = out / "prepared_rollouts.json"
                write(records_path, [{"reward": float(i % 2)} for i in range(6)])
                manifest["inputs"]["rollouts"] = str(records_path)
                manifest["runtime_contract"]["prepared_sha256"] = control.sha(records_path)
                write(path, manifest)
                write(lab / "orchestration/state.json", {"active_lab_jobs": []})
                owner = {**self.owner, "manifest_sha256": control.sha(path)}
                monitor_unit = owner["unit"].removesuffix(".service") + "-monitor.service"
                mine = {"unit": monitor_unit, "main_pid": 222, "main_pid_start_ticks": 20,
                    "invocation_id": "b" * 32, "control_group": "/user.test/" + monitor_unit}
                live, stopped = {owner["unit"]: False, monitor_unit: False}, []
                partitioned = False
                def properties(unit):
                    identity = owner if unit == owner["unit"] else mine
                    return {"ActiveState": "active" if live[unit] else "inactive",
                        "MainPID": str(identity["main_pid"]) if live[unit] else "0",
                        "InvocationID": identity["invocation_id"] if live[unit] else "",
                        "ControlGroup": identity["control_group"] if live[unit] else "",
                        "CPUQuotaPerSecUSec": "1s" if unit == monitor_unit else ("16s" if partitioned else "17s"),
                        "MemoryMax": "1073741824" if unit == monitor_unit else str((160 if partitioned else 161) * 1024**3)}
                def operation(argv, timeout=15):
                    nonlocal partitioned
                    stdout, stderr = "", ""
                    if "lease_run.py" in argv[1]:
                        live[owner["unit"]] = True
                        lease = {"id": manifest["id"], "unit": owner["unit"], "main_pid_at_launch": "111",
                            "gpu_uuids": control.UUIDS, "ports": [29676], "artifact_root": str(out)}
                        write(lab / "orchestration/state.json", {"active_lab_jobs": [lease]})
                        write(out / "launch.json", {"argv": parent.systemd_command(manifest), "returncode": 0, "stdout": "",
                            "stderr": f"Running as unit: {owner['unit']}; invocation ID: {'a' * 32}\n",
                            "source_sha256": {str(path.relative_to(root)): control.sha(path)}})
                        snapshot = out / "runtime_source_snapshot"
                        snapshot.mkdir()
                        (snapshot / "fixture.py").write_bytes((root / "fixture.py").read_bytes())
                        write(out / "main_start.json", owner)
                        stdout = json.dumps(lease)
                    elif argv[0] == "systemd-run":
                        self.assertTrue(partitioned)
                        live[monitor_unit] = True
                        ready_mine = {**mine, "main_pid_start_ticks": 21} if corrupt else mine
                        write(out / "monitor_ready.json", {"owner": owner, "monitor_owner": ready_mine,
                            "manifest_sha256": control.sha(path), "first_telemetry": {"scope": "fabricated CPU fixture"}})
                        stderr = f"Running as unit: {monitor_unit}; invocation ID: {'b' * 32}\n"
                    elif argv[:3] == ["systemctl", "--user", "stop"]:
                        live[argv[3]] = False
                        stopped.append(argv[3])
                    elif argv[:3] == ["systemctl", "--user", "set-property"]:
                        self.assertEqual(argv[3:], ["--runtime", owner["unit"], "CPUQuota=1600%", "MemoryMax=171798691840"])
                        partitioned = True
                    return SimpleNamespace(returncode=0, stdout=stdout, stderr=stderr)
                def proc(pid):
                    identity = owner if pid == 111 else mine
                    return {"ticks": identity["main_pid_start_ticks"], "cgroup": identity["control_group"]}
                with patch.object(parent, "ROOT", root), patch.object(parent, "LAB", lab), patch.object(parent, "ADMISSIONS", registry), \
                        patch.object(control, "validate", return_value=manifest), patch.object(parent, "show", side_effect=properties), \
                        patch.object(parent, "call", side_effect=operation), patch.object(parent, "process", side_effect=proc), \
                        patch.object(parent, "start_cursor", return_value="fixture_cursor"), redirect_stdout(io.StringIO()):
                    if corrupt:
                        with self.assertRaisesRegex(ValueError, "Monitor readiness"):
                            parent.launch(path)
                        self.assertFalse(registry.exists())
                        self.assertFalse((out / "parent_ready.json").exists())
                        self.assertEqual(stopped, [owner["unit"], monitor_unit])
                    else:
                        parent.launch(path)
                        ready = control.load(out / "parent_ready.json")
                        self.assertEqual(ready["admission_registry_sha256"], control.sha(registry))
                        admission = next(iter(control.load(registry)["admissions"].values()))
                        self.assertEqual(admission["invocation_id"], owner["invocation_id"])
                        self.assertEqual(admission["source_sha256"], manifest["learner_source_sha256"])
                        self.assertFalse(stopped)


if __name__ == "__main__":
    unittest.main()
