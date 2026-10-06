"""Actual worker construction cutoff and CPU-fabricated trace receipt faults."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import natural17_learner_replay_v6 as base
import qat_chunked_replay_binding_v1 as candidate
import qat_full_update as updater
from qat_chunked_activations_policy_v1 import make_chunked_activations_policy


class FakeTrace:
    def __init__(self, counts):
        self.counts = counts

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def key_averages(self):
        return [SimpleNamespace(key=k, count=v) for k, v in self.counts.items()]


class ChunkedReplayBinding(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_replay_worker_selects_factory_before_weight_loader(self):
        replay = base.replay
        names = ("RUN_MANIFEST", "INPUT", "CAPTURE_DIR", "INPUT_SHA", "ACTION_SHA",
                 "validate_code_pins", "validate_capture")
        saved = {name: getattr(replay, name) for name in names}
        original_factory, original_sha = updater.resum.make_policy, replay.file_sha
        captured = []

        def cutoff(policy, model):
            self.assertEqual(model, replay.BASE)
            self.assertTrue(all(p.is_meta for p in policy.parameters()))
            captured.append(candidate.facts(policy))
            raise RuntimeError("CPU_WEIGHT_LOADER_CUTOFF")

        def safe_sha(path):
            return replay.BASE_SHA if Path(path) == replay.BASE / "model.safetensors" else original_sha(path)

        try:
            with tempfile.TemporaryDirectory() as directory, \
                    patch.dict(os.environ, {"QAT_LAB_GPU_LEASE": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                        "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5", "LOCAL_RANK": "0"}), \
                    patch.object(base, "OUT", Path(directory)), \
                    patch.object(replay, "file_sha", side_effect=safe_sha), \
                    patch.object(replay, "memory_gate"), \
                    patch.object(replay, "init_qat_fsdp2_policy", side_effect=cutoff), \
                    patch.object(updater, "verify_rank_device_identity", return_value={"gpu_uuid": replay.UUIDS[0]}), \
                    patch.object(torch.cuda, "set_device"), \
                    patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(total_memory=32 * 1024**3)), \
                    patch.object(torch.cuda, "set_per_process_memory_fraction"), \
                    patch.object(torch.distributed, "init_process_group"), \
                    patch.object(torch.distributed, "get_world_size", return_value=6), \
                    patch.object(torch.distributed, "broadcast_object_list"), \
                    patch.object(torch.distributed, "destroy_process_group") as destroy, \
                    candidate.bind_policy_factory(updater.resum):
                with self.assertRaisesRegex(RuntimeError, "CPU_WEIGHT_LOADER_CUTOFF"):
                    base.run(Path(directory))
                destroy.assert_called_once()
        finally:
            for name, value in saved.items():
                setattr(replay, name, value)
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["module_counts"], {"q": 60, "v": 50, "q_norm": 60, "mlp": 60})
        self.assertIs(updater.resum.make_policy, original_factory)
        self.assertFalse(torch.cuda.is_initialized())

    def test_wrong_factory_request_and_exception_restore_original(self):
        original = updater.resum.make_policy
        with self.assertRaisesRegex(ValueError, "exact original"):
            with candidate.bind_policy_factory(updater.resum):
                updater.resum.make_policy(base.replay.BASE, rank=16)
        self.assertIs(updater.resum.make_policy, original)

    def inputs(self):
        case = base.validate_capture()
        ids = case["prompt"] + case["generated"]
        pairs = [(ids, case["action_positions"])]
        for label in candidate.LABELS[1:]:
            count = base.replay.PREFIX_ACTION_INDICES[label] + 1
            pairs.append((ids[:base.replay.PROMPT_COUNT + count], case["action_positions"][:count]))
        pid = os.getpid()
        ticks = int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19])
        identity = {"rank": 0, "gpu_uuid": base.replay.UUIDS[0], "invocation_id": "a" * 32,
                    "manifest_sha256": "b" * 64, "worker_pid": pid, "worker_start_ticks": ticks}
        return case, pairs, identity

    def test_four_receipts_preserve_vectors_and_truthful_binding_metadata(self):
        case, pairs, identity = self.inputs()
        policy = make_chunked_activations_policy(base.replay.BASE)
        original = lambda p, ids, positions, r: [-.125] * len(positions)
        counts = {"aten::_scaled_dot_product_efficient_attention": 120}
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"INVOCATION_ID": identity["invocation_id"]}), \
                patch.object(torch.profiler, "profile", side_effect=lambda **kw: FakeTrace(counts)):
            path = Path(directory)
            score = candidate.make_scorer(original, case, identity, path)
            with torch.no_grad():
                for label, (ids, positions) in zip(candidate.LABELS, pairs):
                    result = score(policy, torch.tensor(ids), torch.tensor(positions), updater.resum)
                    row = json.loads((path / f"chunked_rank_0_{label}.json").read_text())
                    self.assertEqual(row["scores"], result)
                    self.assertEqual(row["action_positions"], positions)
                    self.assertEqual(row["operator_counts"], counts)
                    self.assertEqual(row["selected_attention_backend"], candidate.BACKEND)
                    self.assertFalse(row["optimizer_step"])
                with self.assertRaisesRegex(ValueError, "extra scoring"):
                    score(policy, torch.tensor(pairs[0][0]), torch.tensor(pairs[0][1]), updater.resum)
        self.assertFalse(torch.cuda.is_initialized())

    def test_input_dispatch_vector_and_worker_faults_cannot_write_receipt(self):
        case, pairs, identity = self.inputs()
        policy = make_chunked_activations_policy(base.replay.BASE)
        ids, positions = map(torch.tensor, pairs[0])
        cases = (
            (True, {"aten::_scaled_dot_product_efficient_attention": 120}, [-.125] * 183),
            (False, {}, [-.125] * 183),
            (False, {"aten::_scaled_dot_product_efficient_attention": 120,
                     "aten::_scaled_dot_product_attention_math": 1}, [-.125] * 183),
            (False, {"aten::_scaled_dot_product_efficient_attention": 120}, [float("nan")] * 183),
        )
        for tamper, counts, values in cases:
            with self.subTest(tamper=tamper, counts=counts), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(os.environ, {"INVOCATION_ID": identity["invocation_id"]}), \
                    patch.object(torch.profiler, "profile", return_value=FakeTrace(counts)):
                source = Mock(return_value=values)
                score = candidate.make_scorer(source, case, identity, Path(directory))
                bad = ids.clone()
                if tamper:
                    bad[-1] += 1
                with torch.no_grad(), self.assertRaises(ValueError):
                    score(policy, bad, positions, updater.resum)
                self.assertEqual(list(Path(directory).iterdir()), [])
                if tamper:
                    source.assert_not_called()
        with patch.dict(os.environ, {"INVOCATION_ID": identity["invocation_id"]}):
            with self.assertRaisesRegex(ValueError, "Worker identity"):
                candidate.make_scorer(Mock(), case, {**identity, "worker_start_ticks": -1}, Path("unused"))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
