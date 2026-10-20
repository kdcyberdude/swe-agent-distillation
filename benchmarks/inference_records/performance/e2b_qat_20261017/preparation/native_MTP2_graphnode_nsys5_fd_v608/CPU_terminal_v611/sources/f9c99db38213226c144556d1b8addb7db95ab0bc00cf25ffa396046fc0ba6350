import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inference_adk_qat_fd_run as worker


class DescriptorAdmissionTests(unittest.TestCase):
    def test_fixed_bound_preserves_hard_limit_and_all768_lanes(self):
        with patch.object(worker.resource, 'getrlimit', side_effect=[(1024, 1048576), (4096, 1048576)]), \
             patch.object(worker.resource, 'setrlimit') as setter:
            proof = worker.admit(dict(batch_size_per_gpu=128))
        setter.assert_called_once_with(worker.resource.RLIMIT_NOFILE, (4096, 1048576))
        self.assertEqual((proof['actor_lanes'], proof['descriptor_demand_bound']), (768, 2560))

    def test_unavailable_hard_limit_or_oversized_demand_fails_before_mutation(self):
        with patch.object(worker.resource, 'getrlimit', return_value=(1024, 2048)), \
             patch.object(worker.resource, 'setrlimit') as setter:
            with self.assertRaises(ValueError):
                worker.admit(dict(batch_size_per_gpu=128))
            with self.assertRaises(ValueError):
                worker.admit(dict(batch_size_per_gpu=1024))
            setter.assert_not_called()

    def test_real_subprocess_reproduces_old_EMFILE_and_admits_declared_bound(self):
        code = '''import errno,json,os,resource
from pathlib import Path
from inference_adk_qat_fd_run import admit
resource.setrlimit(resource.RLIMIT_NOFILE,(1024,4096))
baseline=len(list(Path('/proc/self/fd').iterdir()))
opened=[]
try:
    for i in range(2560):opened.append(os.open('/dev/null',os.O_RDONLY))
except OSError as error:
    assert error.errno==errno.EMFILE
else:raise AssertionError('Old limit unexpectedly admitted the descriptor bound')
finally:
    for fd in opened:os.close(fd)
proof=admit(dict(batch_size_per_gpu=128));opened=[]
try:
    for i in range(proof['descriptor_demand_bound']):opened.append(os.open('/dev/null',os.O_RDONLY))
finally:
    for fd in opened:os.close(fd)
assert len(list(Path('/proc/self/fd').iterdir()))==baseline
assert resource.getrlimit(resource.RLIMIT_NOFILE)==(4096,4096)
print(json.dumps(proof))
'''
        env = dict(os.environ, PYTHONPATH=str(Path(worker.__file__).resolve().parent))
        result = subprocess.run([sys.executable, '-c', code], env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10, check=True)
        self.assertEqual(json.loads(result.stdout)['descriptor_demand_bound'], 2560)

    def test_original_arguments_and_exception_are_forwarded_after_admission(self):
        failure = RuntimeError('original runner failure')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = root/'spec.json'
            spec.write_text('{"batch_size_per_gpu":128}')
            argv = ['fd-wrapper', '--spec', str(spec), '--output', str(root/'worker')]
            def original(module, *, run_name):
                self.assertEqual(sys.argv, argv)
                self.assertEqual((module, run_name), ('inference_adk_qat_shared_git_adk', '__main__'))
                self.assertEqual(json.loads((root/'descriptor_admission.json').read_text()), {'admitted': True})
                raise failure
            with patch.object(sys, 'argv', argv), patch.object(worker, 'admit', return_value={'admitted': True}), \
                 patch.object(worker.runpy, 'run_module', side_effect=original):
                with self.assertRaises(RuntimeError) as caught:
                    worker.main()
            self.assertIs(caught.exception, failure)


if __name__ == '__main__':
    unittest.main()
