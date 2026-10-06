"""Two CPU-only closure namespace checks; original terminal/lease code reused."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_actual_persistent_grid4_component_v1 as c


class CPU(unittest.TestCase):
    def setUp(self): self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')

    def test_actual_new_config_and_dynamic_saved_owner_only(self):
        previous = c.previous; ident, name, digest = c.PRESETS['persistent']; out = LAB / 'experiments' / ident
        packet = LAB / 'reports' / (name + '_CPU_candidate.json'); config = LAB / 'configs' / (name + '.json')
        original_load, original_sha = previous.load, previous.owned.sha
        manifest = original_load(config)
        manifest['source_sha256'].update({str(path.relative_to(previous.ROOT)): original_sha(path) for path in (packet, config)})
        entry = manifest['command'].index(str(previous.ROOT / 'benchmarks/.venv/bin/torchrun'))
        allowed = [manifest['command'][entry:], [str(previous.ROOT / 'benchmarks/.venv/bin/python'), *manifest['command'][entry:]]]
        owner = {'unit': manifest['unit'], 'main_pid': 100, 'main_start_ticks': 200, 'invocation_id': 'a' * 32,
            'control_group': '/' + manifest['unit'], 'cmdline': allowed[0], 'allowed_cmdlines': allowed}
        admission = {'root_authorized_once': True, 'manifest_sha256': 'c' * 64, 'CPU_candidate_sha256': digest, 'optimizer_steps': 0}
        def headers(path):
            return {'manifest.json': manifest, 'parent_owned_v1.json': owner, 'parent_admission_v1.json': admission}[path.name] if path.parent == out else original_load(path)
        with patch.dict(c.immutable_inputs.__globals__, load=headers), \
                patch.object(previous.owned, 'sha', side_effect=lambda path: 'c' * 64 if path == out / 'manifest.json' else original_sha(path)):
            self.assertEqual(c.immutable_inputs('persistent')[2]['main_start_ticks'], 200)
            owner['cmdline'] = ['changed-owner']
            with self.assertRaisesRegex(RuntimeError, 'dynamic owner'): c.immutable_inputs('persistent')

    def test_original_close_code_and_read_free_default(self):
        self.assertIs(c.close.__code__, c.previous.close.__code__)
        self.assertIs(c.close.__globals__['classify'], c.previous.classify)
        self.assertIs(c.close.__globals__['end_exact_lease'], c.previous.end_exact_lease)
        self.assertIs(c.close.__globals__['immutable_inputs'], c.immutable_inputs)
        output = io.StringIO()
        with patch.object(sys, 'argv', ['CPU_dry', 'persistent']), \
                patch.object(c.previous.owned, 'Ops', side_effect=AssertionError('No resource query')), contextlib.redirect_stdout(output):
            c.main()
        row = json.loads(output.getvalue()); self.assertTrue(row['CPU_dry_only']); self.assertEqual(row['preset'][0], c.PRESETS['persistent'][0])

if __name__ == '__main__': unittest.main()
