"""Rebind existing control faults to the new package; all scores are fixtures."""

import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import grpo_workstation_lab.tests.test_natural17_chunked_replay_v1 as old
import natural17_recomputed_replay_v1 as candidate
import natural17_recomputed_replay_exec_v1 as executor
import natural17_recomputed_replay_monitor_v1 as monitor
import qat_recomputed_replay_binding_v1 as binding
from qat_recomputed_qv_norm_policy_v1 import make_recomputed_qv_norm_policy
from lease_run import snapshot_code

scope = dict(old.__dict__)
scope.update(candidate=candidate, executor=executor, monitor=monitor, binding=binding,
             make_chunked_activations_policy=make_recomputed_qv_norm_policy)


def clone(function):
    value = FunctionType(function.__code__, scope, function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


_fixture = clone(old.ChunkedReplayPackage.fixture)


class RecomputedReplayPackage(old.ChunkedReplayPackage):
    setUpClass = classmethod(clone(old.ChunkedReplayPackage.setUpClass.__func__))

    def fixture(self, root, *, numerical_failure=False):
        ns, owner = _fixture(self, root, numerical_failure=numerical_failure)
        for rank in range(6):
            for label in candidate.LABELS:
                path = root / f"chunked_rank_{rank}_{label}.json"
                row = json.loads(path.read_text())
                row.update(nested_checkpoint_module_counts=binding.CHECKPOINT_COUNTS,
                           checkpoint_scoring_mode="no_grad; nested backward not exercised")
                path.write_text(json.dumps(row))
        return ns, owner

    def test_nested_metadata_absence_old_types_and_false_backward_scope_reject(self):
        old_policy = old.make_chunked_activations_policy(candidate.replay.BASE)
        with self.assertRaisesRegex(ValueError, "Nested checkpoint factory selection"):
            binding.facts(old_policy)
        for change in ({"nested_checkpoint_module_counts": {}},
                       {"checkpoint_scoring_mode": "backward_qualified"}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                ns, owner = self.fixture(root)
                path = root / "chunked_rank_0_full.json"
                row = json.loads(path.read_text())
                row.update(change)
                path.write_text(json.dumps(row))
                with self.assertRaisesRegex(RuntimeError, "nested checkpoint selection or scope"):
                    ns["terminal_result"](self.terminal_row(), owner, self.manifest)

    def test_new_entry_snapshots_and_single_construction_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            sources = snapshot_code(candidate.MANIFEST, candidate.MANIFEST.read_bytes(),
                                    self.manifest["command"], Path(directory))
            for name in monitor.ENTRY_SOURCE_NAMES:
                self.assertEqual(sources[name], self.manifest["code_sha256"][name])
        original = old.updater.resum.make_policy
        with binding.bind_policy_factory(old.updater.resum):
            policy = old.updater.resum.make_policy(candidate.replay.BASE)
            self.assertEqual(binding.facts(policy)["nested_checkpoint_module_counts"], binding.CHECKPOINT_COUNTS)
            with self.assertRaisesRegex(ValueError, "exact original"):
                old.updater.resum.make_policy(candidate.replay.BASE)
        self.assertIs(old.updater.resum.make_policy, original)


# Run the original eight integration/fault checks against these new modules and
# manifest. Their fixtures remain fabricated; this is not a GPU execution.
for name, function in old.ChunkedReplayPackage.__dict__.items():
    if name.startswith("test_"):
        setattr(RecomputedReplayPackage, name, clone(function))


if __name__ == "__main__":
    unittest.main()
