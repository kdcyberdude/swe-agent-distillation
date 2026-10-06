"""Raw runner schema checks with fabricated CPU episodes and no GPU admission."""

import copy
from contextlib import ExitStack
import json
import shutil
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
sys.path.insert(0, str(LAB / "orchestration"))
import qat_recomputed_serial_execution_v2 as control
import prepare_qat_rollouts as prepare
import prepare_recomputed_serial_rollouts_v1 as producer
import gemma_tiled_kernel_probe_v1 as kernel1
import gemma_tiled_kernel_probe_v2 as kernel2
import grpo_workstation_lab.tests.test_recomputed_serial_execution_v1 as fixtures


class RunnerSchema(unittest.TestCase):
    def test_runner_snapshot_head_without_archive_hash_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            helper = fixtures.ExecutionControls()
            helper.out = Path(directory)
            records, proof = helper.episode_fixture()
            proof["snapshot_sha256"] = "a" * 64
            archive = control.ROOT / "data/snapshots" / f"{records[0]['task_id']}.tgz"
            proof["source_hashes"][str(archive.resolve())] = "a" * 64
            for episode in proof["verified_episode_sources"]:
                path = Path(episode["run_dir"]) / "result.json"
                row = json.loads(path.read_text())
                row.pop("snapshot_sha256")
                path.write_text(json.dumps(row))
                proof["source_hashes"][str(path.resolve())] = control.sha(path)
            original = control.sha
            with patch.object(prepare, "task_metadata", return_value={"base_commit": "fixture_commit"}), \
                    patch.object(prepare, "snapshot_head", return_value="fixture_head"), \
                    patch.object(control, "sha", side_effect=lambda p: "a" * 64 if str(p).endswith(".tgz") else original(p)):
                control.verify_episode_sources(proof, records, SimpleNamespace(maximum_segment_tokens=32768))
            self.assertFalse(torch.cuda.is_initialized())

    def fixture(self, path, stack):
        lab = path / "lab"
        helper = fixtures.ExecutionControls()
        helper.out = lab / "experiments/raw"
        records, proof = helper.episode_fixture()
        (lab / "configs").mkdir()
        shutil.copyfile(control.LAB / "configs/evaluation_contract.json", lab / "configs/evaluation_contract.json")
        archive = control.ROOT / "data/snapshots" / f"{records[0]['task_id']}.tgz"
        alias = "fixture_resumed_policy"
        episodes = []
        for index, episode in enumerate(proof["verified_episode_sources"]):
            directory = Path(episode["run_dir"])
            server = {"model_path": str(control.BASE), "argv": ["--served-model-name", control.BASE.name,
                "--logprobs-mode", "raw_logprobs", "--max-lora-rank", "32", "--no-async-scheduling"]}
            fixtures.write(directory / "server_config.json", server)
            result = control.load(directory / "result.json")
            result.pop("snapshot_sha256")
            result.update(policy_version=alias, model=control.BASE.name, served_model_alias=alias,
                summary_model_alias=control.BASE.name, harness="mini-swe-agent", history_mode="summary",
                prior_attempt_path=None, sampling={"temperature": 1., "top_p": 1., "seed": index},
                context_window=32768, max_output_tokens_per_call=2048,
                server_config_sha256=control.sha(directory / "server_config.json"))
            fixtures.write(directory / "result.json", result)
            for name in ("training_calls.jsonl", "context_requests.jsonl"):
                row = control.load(directory / name)
                row["policy_version"] = alias
                fixtures.write(directory / name, row)
            episodes.append({"run_dir": str(directory), "seed": index, "attempt_index": index,
                "exit_code": 0, "result_sha256": control.sha(directory / "result.json")})
        manifest = {"schema_version": 1, "kind": "qat_recomputed_serial_collection_v1",
            "status": "complete", "group_size": 6, "retry_limit": 0, "base_sha256": control.BASE_SHA,
            "maximum_segment_tokens": 32768, "episodes": episodes, "task_id": records[0]["task_id"],
            "task_number": control.load(control.ROOT / "benchmarks/task_ids.json").index(records[0]["task_id"]) + 1,
            "split_sha256": control.sha(control.LAB / "configs/evaluation_contract.json"),
            "snapshot_sha256": "a" * 64, "snapshot_head": "fixture_head",
            "policy_version": alias, "policy_checkpoint": "b" * 64, "served_model_alias": alias,
            "summary_checkpoint": control.BASE_SHA}
        manifest_path = lab / "experiments/collection.json"
        fixtures.write(manifest_path, manifest)
        real_sha = control.sha
        def sha(path):
            path = Path(path)
            if path == archive:
                return "a" * 64
            if path == control.BASE / "model.safetensors":
                return control.BASE_SHA
            return real_sha(path)
        stack.enter_context(patch.object(control, "sha", side_effect=sha))
        stack.enter_context(patch.object(producer, "LAB", lab))
        # Keep control.LAB actual so the real frozen training partition is used.
        # Only the producer's allowed run-root changes for these synthetic files.
        stack.enter_context(patch.object(prepare, "snapshot_head", return_value="fixture_head"))
        stack.enter_context(patch.object(prepare, "task_metadata", return_value={"base_commit": "fixture_commit"}))
        return manifest_path, manifest, lab

    def test_producer_reconstructs_six_binary_captures_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            path, _, lab = self.fixture(Path(directory), stack)
            # Collection paths are constrained by the producer's own root.
            with patch.object(control, "LAB", lab):
                records, proof = producer.collect(path)
            self.assertEqual(len(records), 6)
            self.assertTrue(proof["informative_update"])
            self.assertEqual(proof["kind"], "qat_recomputed_serial_preparation_v1")
            out = lab / "experiments/prepared"
            producer.write(out, records, proof)
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            self.assertEqual(control.sha(out / "prepared_rollouts.json"), proof["output_sha256"])
            with self.assertRaises(FileExistsError):
                producer.write(out, records, proof)
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})
            self.assertFalse(torch.cuda.is_initialized())

    def test_producer_raw_mode_sampler_and_snapshot_faults(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            path, manifest, lab = self.fixture(Path(directory), stack)
            raw = Path(manifest["episodes"][0]["run_dir"])
            server_path, result_path = raw / "server_config.json", raw / "result.json"
            server, result = control.load(server_path), control.load(result_path)
            for label in ("sample_logprobs", "nonneutral", "archive_conflict"):
                bad_server, bad_result = copy.deepcopy(server), copy.deepcopy(result)
                if label == "sample_logprobs":
                    bad_server["argv"][3] = "processed_logprobs"
                elif label == "nonneutral":
                    bad_result["sampling"]["temperature"] = .7
                else:
                    bad_result["snapshot_sha256"] = "c" * 64
                fixtures.write(server_path, bad_server)
                bad_result["server_config_sha256"] = control.sha(server_path)
                fixtures.write(result_path, bad_result)
                manifest["episodes"][0]["result_sha256"] = control.sha(result_path)
                fixtures.write(path, manifest)
                with patch.object(control, "LAB", lab), self.subTest(label=label), self.assertRaises(ValueError):
                    producer.collect(path)
                fixtures.write(server_path, server)
                fixtures.write(result_path, result)
                manifest["episodes"][0]["result_sha256"] = control.sha(result_path)

    def test_producer_partial_publication_retains_exclusive_claim(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            path, _, lab = self.fixture(Path(directory), stack)
            with patch.object(control, "LAB", lab):
                records, proof = producer.collect(path)
            out = lab / "experiments/partial"
            import os
            original_link = os.link
            count = 0
            def fail_second(source, target):
                nonlocal count
                count += 1
                if count == 2:
                    raise OSError("Injected publication fault")
                original_link(source, target)
            with patch.object(os, "link", side_effect=fail_second), self.assertRaisesRegex(OSError, "publication fault"):
                producer.write(out, records, proof)
            self.assertTrue(out.is_dir())
            self.assertEqual(len(list(out.iterdir())), 1)
            with self.assertRaises(FileExistsError):
                producer.write(out, records, proof)

    def test_superseding_kernel_is_validated_before_any_training_prerequisite(self):
        with patch.object(control, "reviewed_inputs", return_value=({}, {})), \
                patch.object(control, "load", return_value={}), \
                patch.object(kernel2, "validate", side_effect=ValueError("New exact kernel required")) as new, \
                patch.object(kernel1, "validate", side_effect=AssertionError("Stale kernel selected")) as old:
            with self.assertRaisesRegex(ValueError, "New exact kernel required"):
                control.verify_prerequisites({"runtime_contract": {}, "prerequisites": {}})
            new.assert_called_once_with({}, execute=True)
            old.assert_not_called()


if __name__ == "__main__":
    unittest.main()
