"""CPU fake-Path boundary only; no actual cgroup/proc/systemd access."""
import hashlib
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import qatservicev90_cgroup_retirement_race_ops_v1 as candidate


class FakeRoot:
    def __init__(self, steps): self.steps, self.scans = steps, 0
    def exists(self):
        self.current = self.steps[self.scans]; self.scans += 1
        return self.current is not None
    def rglob(self, pattern): return ()
    def __truediv__(self, child):
        root = self
        class Procs:
            def read_text(self):
                if isinstance(root.current, Exception): raise root.current
                return root.current
        return Procs()


class CPU(unittest.TestCase):
    def setUp(self): self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
    def scope(self, root):
        class Prefix:
            def __truediv__(self, name): return root
        return patch.dict(candidate.original.Ops.cgroup_pids.__globals__, Path=lambda value: Prefix())
    def terminal(self, root):
        owner = {'unit': 'fixed.service', 'invocation_id': 'a' * 32,
            'main_pid': 123, 'main_start_ticks': 456, 'control_group': '/fixed.service'}
        row = {'ActiveState': 'inactive', 'InvocationID': owner['invocation_id'],
            'MainPID': '0', 'ControlGroup': owner['control_group']}
        class HeaderFixture(candidate.RetirementRaceOps):
            def show(self, unit): return row
            def start_ticks(self, pid): return None
        with self.scope(root): return candidate.original.terminal_owned(HeaderFixture(), owner)

    def test_original_exists_read_race_and_fresh_absence_passes_original_terminal(self):
        root = FakeRoot([FileNotFoundError('retired after exists')])
        with self.scope(root), self.assertRaises(FileNotFoundError):
            candidate.original.Ops().cgroup_pids('/fixed.service')
        root = FakeRoot([FileNotFoundError('retired after exists'), None])
        result = self.terminal(root)
        self.assertEqual(root.scans, 2)
        self.assertEqual(result, {'unit': 'fixed.service', 'state': 'inactive', 'invocation_id': 'a' * 32, 'main_pid': 0})

    def test_fresh_nonempty_membership_never_becomes_empty(self):
        root = FakeRoot([FileNotFoundError('child disappeared'), '765\n766\n'])
        with self.scope(root):
            self.assertEqual(candidate.RetirementRaceOps().cgroup_pids('/fixed.service'), {765, 766})
        with self.assertRaises(RuntimeError):
            self.terminal(FakeRoot([FileNotFoundError('child disappeared'), '765\n']))

    def test_repeated_disappearance_retries_via_RuntimeError_other_errors_preserved(self):
        root = FakeRoot([FileNotFoundError('one'), FileNotFoundError('two')])
        with self.scope(root), self.assertRaises(RuntimeError) as failure:
            candidate.RetirementRaceOps().cgroup_pids('/fixed.service')
        self.assertIsInstance(failure.exception.__cause__, FileNotFoundError)
        self.assertEqual(root.scans, 2)
        for value, error in [(PermissionError('denied'), PermissionError), ('not-a-pid', ValueError)]:
            root = FakeRoot([value])
            with self.scope(root), self.assertRaises(error):
                candidate.RetirementRaceOps().cgroup_pids('/fixed.service')
            self.assertEqual(root.scans, 1)

    def test_only_explicit_subclass_opt_in_original_lifecycle_unchanged(self):
        self.assertEqual(hashlib.sha256(Path(candidate.original.__file__).read_bytes()).hexdigest(),
            '27d9ab0d14b77b0dd7fc879fc676b6a8e0c00822cb34136f9813dbb36a6babc7')
        self.assertEqual(set(candidate.RetirementRaceOps.__dict__) - {'__module__', '__doc__'}, {'cgroup_pids'})
        for name in ('show', 'start_ticks', 'terminate_exact_pid', 'cmdline', 'run'):
            self.assertIs(getattr(candidate.RetirementRaceOps, name), getattr(candidate.original.Ops, name))
        self.assertIs(candidate.original.terminal_owned.__globals__['Ops'], candidate.original.Ops)


if __name__ == '__main__': unittest.main()
