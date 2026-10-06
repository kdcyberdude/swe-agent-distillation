"""CPU-only effective coordinator and pre-import guard checks."""
import dis
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import hardware_attention_calibration_six_v1 as probe


class Check(unittest.TestCase):
    def test_geometry_and_preimport(self):
        self.assertNotIn('torch', sys.modules)
        p = probe.plan()
        self.assertEqual(p['fixed_world_size'], 6)
        self.assertEqual([(e-s, e-k) for _, _, _, s, e, k, _ in probe.CASES],
            [(1024, 8192), (575, 8767), (1024, 2047), (575, 1598)])
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'wrong'}, clear=False):
            with self.assertRaises(ValueError): probe.measure(0)
        self.assertNotIn('torch', sys.modules)

    def test_defaults_and_globals(self):
        import builtins
        for name in ('main', 'worker'):
            fn = getattr(probe, name)
            self.assertEqual(inspect.signature(fn), inspect.signature(getattr(probe.previous, name)))
            loaded = {x.argval for x in dis.get_instructions(fn) if x.opname == 'LOAD_GLOBAL'}
            self.assertFalse(loaded - fn.__globals__.keys() - vars(builtins).keys())
            self.assertEqual(Path(fn.__globals__['__file__']).resolve(), Path(probe.__file__).resolve())
        self.assertIs(probe.worker.__globals__['_scope']['measure'], probe.measure)

    def test_real_main_child_protocol(self):
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / 'measurements'
            observed = []
            def fake_run(command, *, env, check):
                observed.append((command, env))
                for rank in range(6):
                    (output / f'rank{rank}.json').write_text(json.dumps({'physical_index': rank, 'results': [
                        {'trials': [{'start': {'monotonic_ns': 10}, 'end': {'monotonic_ns': 20}}]*3}]*4}))
            with patch.object(probe.main.__globals__['subprocess'], 'run', fake_run):
                result = probe.main(['--execute', '--output', str(output)])
            command, env = observed[0]
            self.assertIn('--master-port=29848', command)
            self.assertIn(str(Path(probe.__file__).resolve()), command)
            self.assertEqual(env['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
            self.assertEqual(result['kind'], 'hardware_attention_calibration_six_complete_v1')
            self.assertNotIn('torch', sys.modules)

    def test_inherited_worker_fields_and_dry_main(self):
        self.assertEqual(probe.main([])['kind'], 'hardware_attention_calibration_six_v1')
        events = []
        fake = SimpleNamespace(distributed=SimpleNamespace(
            init_process_group=lambda *a, **k: events.append('init'),
            barrier=lambda: events.append('barrier'),
            destroy_process_group=lambda: events.append('destroy')))
        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, {'torch': fake}), \
                patch.dict(os.environ, {'RANK': '0', 'LOCAL_RANK': '0', 'WORLD_SIZE': '6',
                    'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, clear=False), \
                patch.dict(probe.worker.__globals__['_scope'], {'measure': lambda rank: {**probe.plan(), 'physical_index': rank}}):
            probe.worker(Path(td))
            row = json.loads((Path(td) / 'rank0.json').read_text())
            self.assertEqual(row['kind'], 'hardware_attention_calibration_six_worker_v1')
            self.assertEqual(events, ['init', 'barrier', 'destroy'])
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__': unittest.main()
