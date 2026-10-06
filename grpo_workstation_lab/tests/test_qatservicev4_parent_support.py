"""CPU fault matrix for V4 launch-return and stop ownership."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/orchestration'))
import qatservicev4_parent_support as parent


class FakeOps:
    def __init__(self, unit, command, *, returned='a'*32, current='a'*32,
                 timeout=False):
        self.unit, self.command = unit, command
        self.returned, self.current = returned, current
        self.timeout, self.active = timeout, True
        self.stops = []

    def run(self, command, *, timeout):
        if command[:3] == ['systemctl', '--user', 'stop']:
            self.stops.append(command[3]); self.active = False
            return subprocess.CompletedProcess(command, 0, '', '')
        if self.timeout:
            raise subprocess.TimeoutExpired(command, timeout)
        stderr = f'Running as unit: {self.unit}; invocation ID: {self.returned}\n'
        return subprocess.CompletedProcess(command, 0, '', stderr)

    def show(self, unit):
        return {'ActiveState':'active' if self.active else 'inactive',
                'InvocationID':self.current,
                'MainPID':'1234' if self.active else '0',
                'ControlGroup':f'/user.slice/user-1000.slice/user@1000.service/app.slice/{unit}' if self.active else ''}

    def cmdline(self, pid): return self.command


class ParentTests(unittest.TestCase):
    def launch(self, root, ops):
        with patch.object(parent, 'OUT', root):
            return parent.launch_one(ops, ops.unit, ['systemd-run','--user'], [ops.command], 1)

    def test_success_returned_a_current_a_binds_and_stops(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); ops=FakeOps(parent.TELEMETRY,['python','telemetry.py','--execute'])
            owner=self.launch(root,ops)
            self.assertEqual(owner['invocation_id'],'a'*32)
            self.assertEqual(owner['returned_sha256'],parent.sha(root/'parent_support_telemetry_returned.json'))
            with patch.object(parent,'OUT',root):
                self.assertEqual(parent.stop(ops)[parent.TELEMETRY], 'stopped_exact')
                self.assertEqual(parent.stop(ops)[parent.TELEMETRY], 'stopped_exact')
            self.assertEqual(ops.stops,[parent.TELEMETRY])

    def test_success_returned_a_current_b_never_claimed_or_stopped(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);ops=FakeOps(parent.TELEMETRY,['python','telemetry.py','--execute'],current='b'*32)
            with self.assertRaisesRegex(RuntimeError,'ownership unresolved'):
                self.launch(root,ops)
            self.assertEqual(ops.stops,[])
            self.assertFalse((root/'parent_support_telemetry_owned.json').exists())
            self.assertTrue((root/'parent_support_unresolved.json').exists())
            with patch.object(parent,'OUT',root),self.assertRaises(RuntimeError):parent.stop(ops)
            self.assertFalse((root/'parent_support_stop_v4.json').exists())

    def test_timeout_after_a_current_b_never_stops_later_invocation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);ops=FakeOps(parent.TELEMETRY,['python','telemetry.py','--execute'],current='b'*32,timeout=True)
            with self.assertRaisesRegex(RuntimeError,'ownership unresolved'):
                self.launch(root,ops)
            self.assertEqual(ops.stops,[])
            self.assertFalse((root/'parent_support_telemetry_owned.json').exists())
            self.assertFalse((root/'parent_support_telemetry_returned.json').exists())
            self.assertTrue((root/'parent_support_unresolved.json').exists())

    def test_timeout_after_a_current_a_stays_unresolved_without_return(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);ops=FakeOps(parent.TELEMETRY,['python','telemetry.py','--execute'],timeout=True)
            with self.assertRaisesRegex(RuntimeError,'ownership unresolved'):
                self.launch(root,ops)
            self.assertEqual(ops.stops,[])
            self.assertTrue((root/'parent_support_unresolved.json').exists())

    def test_repeated_stop_detects_turnover_after_first_proof(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);ops=FakeOps(parent.TELEMETRY,['python','telemetry.py','--execute'])
            self.launch(root,ops)
            with patch.object(parent,'OUT',root):
                parent.stop(ops)
                ops.current='b'*32
                with self.assertRaisesRegex(RuntimeError,'terminal proof absent'):
                    parent.stop(ops)
            self.assertEqual(ops.stops,[parent.TELEMETRY])

    def test_missing_return_receipt_blocks_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);ops=FakeOps(parent.TELEMETRY,['python','telemetry.py','--execute'])
            self.launch(root,ops)
            (root/'parent_support_telemetry_returned.json').unlink()
            with patch.object(parent,'OUT',root),self.assertRaisesRegex(RuntimeError,'lacks launch return'):
                parent.stop(ops)
            self.assertTrue(ops.active)

    def test_service_lease_inner_invocation_and_pid_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            manifest=json.loads(parent.MANIFEST.read_text());req=manifest['resource_request']
            inner={'argv':parent.systemd_command(manifest),'returncode':0,
                   'stderr':f'Running as unit: {parent.SERVICE}; invocation ID: '+ 'a'*32,
                   'source_sha256':{str(parent.MANIFEST.relative_to(ROOT)):parent.sha(parent.MANIFEST)}}
            (root/'launch.json').write_text(json.dumps(inner))
            lease={'id':'QATSERVICEV2','unit':parent.SERVICE,'artifact_root':str(parent.OUT),
                   'gpu_uuids':req['gpu_uuids'],'ports':req['ports'],
                   'timeout_seconds':req['timeout_seconds'],'main_pid_at_launch':'1234'}
            attempt=root/'parent_service_attempt.json';parent.create(attempt,{'unit':parent.SERVICE})
            result=subprocess.CompletedProcess(['lease_run'],0,json.dumps(lease),'')
            with patch.object(parent,'OUT',root):
                # The test artifact substitutes OUT, so use its own path in the lease receipt.
                lease['artifact_root']=str(root)
                result.stdout=json.dumps(lease)
                receipt=parent._service_launch_return(result,attempt)
                self.assertEqual(receipt['invocation_id'],'a'*32)
                self.assertEqual(receipt['main_pid_at_launch'],1234)
                inner['stderr']=f'Running as unit: {parent.SERVICE}; invocation ID: '+ 'b'*32
                (root/'launch.json').write_text(json.dumps(inner))
                self.assertEqual(parent._service_launch_return(result,attempt)['invocation_id'],'b'*32)
                lease['main_pid_at_launch']='0';result.stdout=json.dumps(lease)
                with self.assertRaisesRegex(RuntimeError,'receipts differ'):
                    parent._service_launch_return(result,attempt)

    def test_returned_unit_name_and_duplicate_invocation_fail(self):
        with self.assertRaisesRegex(RuntimeError,'one exact invocation'):
            parent._returned_invocation(parent.TELEMETRY,
                'Running as unit: other.service; invocation ID: '+'a'*32)
        with self.assertRaisesRegex(RuntimeError,'one exact invocation'):
            parent._returned_invocation(parent.TELEMETRY,
                ('Running as unit: '+parent.TELEMETRY+'; invocation ID: '+'a'*32+'\n')*2)


if __name__ == '__main__': unittest.main()
