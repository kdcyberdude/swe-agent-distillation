"""Exact owner waiting and preserved failure checks; no GPU/lease actions."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'orchestration'))
import run_ROOT_CURRENT_update_fresh_controlled_arm_v1 as controller

class CPU(unittest.TestCase):
    def test_active_then_natural_GC_invocation_empty(self):
        owner={'unit':'fixture.service','main_pid':123,'invocation_id':'a'*32}
        results=[SimpleNamespace(stdout='ActiveState=active\nMainPID=123\nInvocationID='+owner['invocation_id']+'\n'),
            SimpleNamespace(stdout='ActiveState=inactive\nMainPID=0\nInvocationID=\n')]
        with patch.object(controller.subprocess,'run',side_effect=results) as run,patch.object(controller.time,'sleep') as sleep:
            controller.wait_natural(owner)
        self.assertEqual(run.call_count,2);sleep.assert_called_once_with(30)
    def test_failed_or_reused_unit_refused_without_successor(self):
        owner={'unit':'fixture.service','main_pid':123,'invocation_id':'a'*32}
        for stdout in ('ActiveState=failed\nMainPID=0\nInvocationID=\n','ActiveState=active\nMainPID=456\nInvocationID='+owner['invocation_id']+'\n'):
            with patch.object(controller.subprocess,'run',return_value=SimpleNamespace(stdout=stdout)),self.assertRaises(RuntimeError):controller.wait_natural(owner)
    def test_failed_phase_preserves_execution_and_logs_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'fixture.json'
            def run(argv,stdout,stderr,env):stderr.write('fixture failure\n');return SimpleNamespace(returncode=1)
            with patch.object(controller.subprocess,'run',side_effect=run) as call,self.assertRaisesRegex(RuntimeError,'preserved'):controller.command_once(['/CPU_fixture'],path)
            self.assertEqual(call.call_count,1);row=json.loads(path.read_text());self.assertEqual(row['returncode'],1)
            self.assertEqual(Path(row['stderr']['path']).read_text(),'fixture failure\n')

if __name__=='__main__':unittest.main()
