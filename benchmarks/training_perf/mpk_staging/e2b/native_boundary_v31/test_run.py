"""Frozen command/configuration checks; no model or CUDA imports."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'e2b_admission_v1'))
from run import ART, command, read_spec, sha


class Tests(unittest.TestCase):
    def setUp(self):
        self.path = ART / 'e2b_native_boundary_candidate_v31/spec.json'
        self.spec = json.loads(self.path.read_text())

    def test_actual_frozen_spec_and_exact_resources(self):
        spec = read_spec(self.path, sha(self.path))
        cmd = command(spec, self.path, sha(self.path))
        self.assertEqual(cmd[cmd.index('--gpus') + 1], 'device=' + spec['uuid'])
        self.assertEqual(cmd[cmd.index('--memory') + 1], '32g')
        self.assertEqual(cmd[cmd.index('--cpus') + 1], '8')
        self.assertIn('VLLM_ENABLE_V1_MULTIPROCESSING=0', cmd)
        self.assertEqual(spec['responses'], 9)
        self.assertNotIn('torch', sys.modules)

    def test_wrong_model_gpu_caps_or_source_hash_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'spec.json'
            changes = [('uuid', 'GPU-other'), ('responses', 10), ('timeout_seconds', 1200), ('source_sha256', {self.spec['input']: '0' * 64})]
            for name, value in changes:
                bad = copy.deepcopy(self.spec); bad[name] = value
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError): read_spec(path, sha(path))


if __name__ == '__main__': unittest.main()
