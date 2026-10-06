"""Captured sampler/alias faults and correct versioned source/worker routing."""

from contextlib import ExitStack
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import qat_recomputed_serial_execution_v3 as control
import prepare_recomputed_serial_rollouts_v2 as producer
import qat_recomputed_serial_update_v2 as learner
import qat_recomputed_serial_worker_v3 as worker
import recomputed_serial_execution_v3 as parent
import grpo_workstation_lab.tests.test_recomputed_serial_inputs_v2 as old


class RawBehavior(unittest.TestCase):
    def fixture(self, root, stack):
        helper = old.RunnerSchema()
        path, manifest, lab = helper.fixture(root, stack)
        stack.enter_context(patch.object(producer, "LAB", lab))
        # Bind v3's hashes to the same fabricated archive/base bytes as v2's
        # reader fixture; no source or actual checkpoint is changed.
        stack.enter_context(patch.object(control, "sha", side_effect=old.control.sha))
        for index, episode in enumerate(manifest["episodes"]):
            directory = Path(episode["run_dir"])
            call = old.control.load(directory / "training_calls.jsonl")
            call.update(served_model=manifest["served_model_alias"])
            call["response"]["model"] = manifest["served_model_alias"]
            call["sampling"].update(temperature=1., top_p=1., seed=index, max_tokens=2048)
            old.fixtures.write(directory / "training_calls.jsonl", call)
            request = old.control.load(directory / "context_requests.jsonl")
            request.update(served_model=manifest["served_model_alias"], seed=index, max_tokens=2048)
            old.fixtures.write(directory / "context_requests.jsonl", request)
        return path, manifest, lab

    def test_actual_actor_metadata_reconstruction_and_mismatched_sampler_alias_rejected(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            path, manifest, lab = self.fixture(Path(temporary), stack)
            with patch.object(control, "LAB", lab):
                records, proof = producer.collect(path)
            self.assertEqual(len(records), 6)
            self.assertTrue(proof["learner_compatible"])
            call_path = Path(manifest["episodes"][0]["run_dir"]) / "training_calls.jsonl"
            call = control.load(call_path)
            for key, value in {"temperature": .7, "top_p": .5, "seed": 999, "max_tokens": 4096}.items():
                bad = copy.deepcopy(call)
                bad["sampling"][key] = value
                old.fixtures.write(call_path, bad)
                with patch.object(control, "LAB", lab), self.subTest(key=key), self.assertRaisesRegex(ValueError, "Raw actor sampling"):
                    producer.collect(path)
            for bad in (dict(call, served_model="wrong_alias"),
                        dict(call, response={**call["response"], "model": "wrong_alias"})):
                old.fixtures.write(call_path, bad)
                with patch.object(control, "LAB", lab), self.assertRaisesRegex(ValueError, "Raw actor sampling"):
                    producer.collect(path)
            self.assertFalse(torch.cuda.is_initialized())

    def test_new_reader_uses_original_archive_schema_without_recursive_binding(self):
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            path, _, lab = self.fixture(Path(temporary), stack)
            with patch.object(control, "LAB", lab):
                records, proof = producer.collect(path)
                control.verify_episode_sources(proof, records, control.argparse.Namespace(maximum_segment_tokens=32768))

    def test_measured_calls_wrap_new_learner_and_restore_bindings(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            original = learner.backward_segment
            with worker.measured_calls(out, 0, {"scope": "CPU fixture"}):
                self.assertIsNot(learner.backward_segment, original)
                # No CUDA or learner update runs: inspect the actual installed
                # wrapper and its captured original function/module identity.
                cells = dict(zip(learner.backward_segment.__code__.co_freevars,
                    [cell.cell_contents for cell in learner.backward_segment.__closure__]))
                self.assertIs(cells["original_backward"], original)
            self.assertIs(learner.backward_segment, original)
            self.assertIs(parent.contract, control)
            self.assertEqual(parent.ADMISSIONS, learner.ADMISSIONS)


if __name__ == "__main__":
    unittest.main()
