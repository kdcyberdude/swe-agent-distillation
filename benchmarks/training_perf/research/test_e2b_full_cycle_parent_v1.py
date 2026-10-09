"""CPU lifecycle seams only; no actor, learner, HTTP or Docker launch."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import e2b_full_cycle_parent_v1 as parent


def fields(source):
    return {'kind': 'e2b_cycle_runtime_witness_v1', 'worker_pid': 123,
        'CUDA_VISIBLE_DEVICES': parent.UUIDS[0], 'base_model_path': str(parent.ROOT/'models/gemma-4-E2B-it'),
        'realized_head_dtype': 'torch.float32', 'realized_soft_cap': 30., 'realized_scale': 1.,
        'realized_logits_as_input': False, 'top_hf_head_dtype': 'float32', 'text_hf_head_dtype': 'float32',
        'language_hf_head_dtype': 'float32', 'head_weight_dtype': 'torch.bfloat16', 'head_weight_shape': [262144, 1536],
        'classic_runner': True, 'enforce_eager': True, 'async_scheduling': False, 'max_model_len': 32768,
        'processor_source': str(source), 'processor_source_sha256': parent.sha(source)}


def container(intent):
    return {'Id': 'a'*64, 'Name': '/'+intent['name'],
        'Config': {'Image': 'gemma-swe-sandbox:public', 'Labels': {parent.LABEL: intent['token'],
                   'codex.e2b_collector_pid': str(intent['collector_pid'])}},
        'Mounts': [{'Source': intent['workspace'], 'Destination': '/workspace'}],
        'HostConfig': {'Memory': 8*2**30, 'NanoCpus': 2*10**9, 'PidsLimit': 256, 'CpusetCpus': '12,13', 'Privileged': False}}


class ParentTests(unittest.TestCase):
    def test_failed_density_stops_before_process_or_sensing(self):
        with tempfile.TemporaryDirectory() as tmp:
            proof = Path(tmp)/'failed.json'
            proof.write_text(json.dumps({'status': 'density_pilot_rejected'}))
            packet = {'identity': {}, 'cycle_id': 'c', 'density_qualification': {'path': str(proof), 'sha256': parent.sha(proof)}}
            with patch.object(parent.subprocess, 'Popen') as spawn, patch.object(parent.owner, 'sample') as sense, \
                    self.assertRaisesRegex(ValueError, 'qualify before a learner load'):
                parent.Parent(packet, Path(tmp)/'unused').run()
            spawn.assert_not_called()
            sense.assert_not_called()
            self.assertFalse((Path(tmp)/'unused').exists())

    def test_requested_float32_does_not_replace_realized_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'processor.py'
            source.write_text('retained source')
            actual = fields(source)
            parent.head_gate(actual, {str(source): parent.sha(source)})
            actual['realized_head_dtype'] = 'torch.bfloat16'
            with self.assertRaisesRegex(ValueError, 'Realized E2B'):
                parent.head_gate(actual, {str(source): parent.sha(source)})

    def test_final_drain_does_not_accept_remaining_owned_descendant(self):
        with patch.object(parent.owner, 'stop_owned', return_value=[]), \
                patch.object(parent.owner, 'tree', return_value={os.getpid(): {}, -1: {}}), \
                patch.object(parent.time, 'monotonic', side_effect=[0, 3]), \
                self.assertRaisesRegex(ValueError, 'Owned descendant remains'):
            parent.drain_owned([])

    def test_workspace_scope_and_labels_are_required_for_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory, workspace = Path(tmp)/'receipts', Path(tmp)/'attempt'
            directory.mkdir()
            command = ['docker', 'run', '-d', '--name', 'minisweagent-1234abcd', '--memory=8g', '--cpus=2',
                '--pids-limit=256', '--mount', f'type=bind,src={workspace}/workspace,dst=/workspace', 'gemma-swe-sandbox:public']
            intent, modified = parent.docker_intent(command, directory, 'b'*32, 0, workspace)
            self.assertIn('--cidfile', modified)
            self.assertIn('--cpuset-cpus=12,13', modified)
            self.assertEqual(parent.container_owned(container(intent), intent), 'a'*64)
            for mutate in ('label', 'workspace'):
                value = container(intent)
                if mutate == 'label':
                    value['Config']['Labels'][parent.LABEL] = 'foreign'
                else:
                    value['Mounts'][0]['Source'] = str(Path(tmp)/'foreign')
                calls = []
                def fake(args, **kwargs):
                    calls.append(args)
                    return subprocess.CompletedProcess(args, 0, json.dumps([value]), '')
                with self.subTest(mutate=mutate), self.assertRaisesRegex(ValueError, 'refuse removal'):
                    parent.cleanup_containers(directory, 'b'*32, fake)
                self.assertTrue(all('rm' not in args for args in calls))

    def test_owned_resource_violation_is_removed_then_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory, workspace = Path(tmp)/'receipts', Path(tmp)/'attempt'
            directory.mkdir()
            command = ['docker', 'run', '-d', '--name', 'minisweagent-1234abcd', '--memory=8g', '--cpus=2',
                '--pids-limit=256', '--mount', f'type=bind,src={workspace}/workspace,dst=/workspace', 'gemma-swe-sandbox:public']
            intent, _ = parent.docker_intent(command, directory, 'b'*32, 0, workspace)
            for key, wrong in (('Memory', 0), ('CpusetCpus', '')):
                value, calls = container(intent), []
                value['HostConfig'][key] = wrong
                def fake(args, **kwargs):
                    calls.append(args)
                    if len(calls) == 1:
                        return subprocess.CompletedProcess(args, 0, json.dumps([value]), '')
                    if 'rm' in args:
                        return subprocess.CompletedProcess(args, 0, '', '')
                    return subprocess.CompletedProcess(args, 1, '', 'No such container')
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'removed after resource/recipe violation'):
                    parent.cleanup_containers(directory, 'b'*32, fake)
                self.assertEqual(calls[1], [parent.DOCKER, 'rm', '-f', 'a'*64])

    def test_exact_owned_cleanup_requires_final_absence(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory, workspace = Path(tmp)/'receipts', Path(tmp)/'attempt'
            directory.mkdir()
            command = ['docker', 'run', '-d', '--name', 'minisweagent-1234abcd', '--memory=8g', '--cpus=2',
                '--pids-limit=256', '--mount', f'type=bind,src={workspace}/workspace,dst=/workspace', 'gemma-swe-sandbox:public']
            intent, _ = parent.docker_intent(command, directory, 'b'*32, 0, workspace)
            Path(intent['cidfile']).write_text('a'*64)
            calls = []
            def fake(args, **kwargs):
                calls.append(args)
                if len(calls) == 1:
                    return subprocess.CompletedProcess(args, 0, json.dumps([container(intent)]), '')
                if 'rm' in args:
                    return subprocess.CompletedProcess(args, 0, 'a'*64, '')
                return subprocess.CompletedProcess(args, 1, '', 'No such container')
            result = parent.cleanup_containers(directory, 'b'*32, fake)
            self.assertTrue(result[0]['removed'])
            self.assertEqual(calls[1], [parent.DOCKER, 'rm', '-f', 'a'*64])

    def test_descendant_timeout_cleanup_keeps_foreign_process_alive(self):
        with tempfile.TemporaryDirectory() as tmp:
            childfile = Path(tmp)/'child-pid'
            code = "import os,time,signal,pathlib; p=os.fork(); " \
                "pathlib.Path(os.environ['CHILD_FILE']).write_text(str(p)) if p else None; " \
                "os.setsid() if p==0 else None; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(10)"
            foreign = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(10)'], start_new_session=True)
            process = subprocess.Popen([sys.executable, '-c', code], env={**os.environ, 'CHILD_FILE': str(childfile)}, start_new_session=True)
            try:
                deadline = time.monotonic()+2
                while not childfile.exists() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(childfile.exists())
                child = int(childfile.read_text())
                controller = parent.Parent({}, tmp)
                controller.gate = lambda: None
                with self.assertRaisesRegex(ValueError, 'child deadline exceeded'):
                    controller.wait(process, .05, 'bounded')
                self.assertIsNotNone(process.poll())
                stat = Path(f'/proc/{child}/stat')
                self.assertTrue(not stat.exists() or stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z')
                self.assertIsNone(foreign.poll())
            finally:
                if process.poll() is None:
                    parent.stop_process(process)
                foreign.terminate()
                foreign.wait(timeout=2)

    def test_spawn_inherits_actual_lease_fd_until_child_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'lease'
            lock = path.open('a')
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            descriptor = lock.fileno()
            controller = parent.Parent({}, tmp)
            controller.gate = lambda: None
            controller.fds = (descriptor,)
            process = controller.spawn([sys.executable, '-c', 'import time;time.sleep(5)'],
                sorted(os.sched_getaffinity(0)), None, 'fd-child')
            lock.close()
            try:
                with path.open('a') as probe, self.assertRaises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX|fcntl.LOCK_NB)
            finally:
                parent.stop_process(process)
            with path.open('a') as probe:
                fcntl.flock(probe, fcntl.LOCK_EX|fcntl.LOCK_NB)


if __name__ == '__main__':
    unittest.main()
