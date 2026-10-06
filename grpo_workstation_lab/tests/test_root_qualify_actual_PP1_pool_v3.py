"""Command-prefix correction only; reuse the immutable V2 qualification checks."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import root_qualify_actual_PP1_pool_v2 as original
import root_qualify_actual_PP1_pool_v3 as candidate


class CommandCorrection(unittest.TestCase):
    def test_only_command_prefix_constant_changes_and_main_dispatches_it(self):
        before, after = original.restart_commands.__code__, candidate.restart_commands.__code__
        self.assertEqual(before.co_code, after.co_code)
        self.assertEqual(after.co_consts, tuple('/usr/bin/python3' if item == 'benchmarks/.venv/bin/python'
            else item for item in before.co_consts))
        for name in ('prepare', 'run', 'main'):
            self.assertIs(getattr(candidate, name).__code__, getattr(original, name).__code__)
        self.assertIs(candidate.main.__globals__['restart_commands'], candidate.restart_commands)
        self.assertIs(candidate.qualify, original.qualify)
        self.assertIs(candidate.qualify.__globals__['scope'], original.previous.scope)
        self.assertIs(candidate.updated, original.updated)
        self.assertIs(candidate.previous.pool, original.previous.pool)

    def test_all_four_commands_differ_only_at_root_python_prefix(self):
        args = SimpleNamespace(actors=['RESUMHEADPP1P2' + letter for letter in 'ABC'], frozen='RESUMFROZENP3')
        config = original.load(LAB / 'experiments/RESUMHEADPP1P1A/manifest.json')['current_head_capture']
        before, after = original.restart_commands(args, config), candidate.restart_commands(args, config)
        self.assertEqual(len(after), 4)
        for old, new in zip(before, after):
            self.assertEqual(new[0], '/usr/bin/python3')
            self.assertEqual(new[1:], old[1:])
        self.assertEqual(sys.executable, '/usr/bin/python3')
        self.assertTrue(hasattr(os, 'pidfd_open'))
        self.assertEqual(os.environ['PYTHONPATH'], str(ROOT / 'benchmarks/.venv/lib/python3.12/site-packages'))
        import torch
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
