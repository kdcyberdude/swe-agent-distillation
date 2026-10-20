"""Exercise fresh entry dispatch, original deadlines and evidence rejection on CPU."""
import argparse
import ast
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import inference_adk_qat_fork_run as fork
import inference_adk_qat_native_rpc as entry

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'


class Transport(unittest.TestCase):
    def fixture(self):
        prep = BASE / 'preparation/native_RPC_client_v684'
        prototype = prep / 'closed_CPU_v700.json'
        scale = BASE / 'runs_native_RPC_scale768_CPU_v704/worker/completion.json'
        helper = Path(json.loads(prototype.read_text())['CPU_report']['original_source'])
        return dict(prepared=str(helper.parent), prepared_sources_sha256={'fork_worker.py': entry.sha(helper)},
            native_rpc_transport=dict(prototype_report=str(prototype), prototype_report_sha256=entry.sha(prototype),
                scale_report=str(scale), scale_report_sha256=entry.sha(scale), fork_source_sha256=entry.sha(fork.__file__)))

    def test_original_command_tail_deadline_and_full_AST(self):
        tree, _ = entry.fork_tree('/qualified/client', entry.sha(fork.__file__))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'episode_command')
        namespace = dict(vars(fork))
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<real-derived-command>', 'exec'), namespace)
        for task in [dict(instance_id='fastapi_5077'), dict(instance_id='fastapi_5077', episode_key='fastapi_5077.3')]:
            with patch.object(fork.time, 'monotonic', return_value=100.25):
                old = fork.episode_command(Path('/unchanged/helper'), Path('/long/fork/directory'), task, 12.5)
                new = namespace['episode_command'](Path('/unchanged/helper'), Path('/long/fork/directory'), task, 12.5)
            self.assertEqual(new, ['/qualified/client', *old[2:]])
            self.assertEqual(new[-1], '112.75')
        function.body[0].value.elts[:1] = ast.parse('[sys.executable, str(helper)]', mode='eval').body.elts
        self.assertEqual(ast.dump(tree, include_attributes=False), ast.dump(ast.parse(Path(fork.__file__).read_text()), include_attributes=False))

    def test_actual_fresh_runpy_main_namespace_uses_native_command(self):
        spec = self.fixture()
        original = runpy.run_module
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'no-model-output'
            observed = []
            def run(args):
                closure = fork.inspect.getclosurevars(fork.qat.observe_campaign)
                globals_ = closure.globals['with_fork_parent'].__globals__
                observed.append(globals_['episode_command']('/helper', output, {'instance_id': 'fastapi_5077'}, 2))
                self.assertEqual(args.output, output)
            with patch.object(sys, 'argv', ['fork', '--spec', '/unused-spec', '--output', str(output)]), \
                 patch.object(fork.qat, 'run', side_effect=run), patch.object(fork.qat, 'observe_campaign'):
                with entry.transport(spec) as proof:
                    result = runpy.run_module('inference_adk_qat_fork_run', run_name='__main__')
                self.assertEqual(result['__name__'], '__main__')
                self.assertEqual(observed[0][0], proof['binary'])
                self.assertFalse(output.exists())
        self.assertIs(runpy.run_module, original)

    def test_restores_runpy_on_failure_and_delegates_other_modules(self):
        delegated = []
        def original(*args, **kwargs):
            delegated.append((args, kwargs))
            return 'original-result'
        with patch.object(runpy, 'run_module', original):
            with self.assertRaisesRegex(RuntimeError, 'test failure'):
                with entry.transport(self.fixture()):
                    self.assertEqual(runpy.run_module('other.module', run_name='other'), 'original-result')
                    with self.assertRaises(ValueError):
                        runpy.run_module('inference_adk_qat_fork_run', run_name='incorrect')
                    raise RuntimeError('test failure')
            self.assertIs(runpy.run_module, original)
        self.assertEqual(delegated, [(('other.module',), dict(init_globals=None, run_name='other', alter_sys=False))])

    def test_stale_report_source_and_helper_rejected_before_dispatch(self):
        for name in ('prototype_report_sha256', 'scale_report_sha256', 'fork_source_sha256', 'helper'):
            with self.subTest(name=name):
                spec = self.fixture()
                if name == 'helper':
                    spec['prepared_sources_sha256']['fork_worker.py'] = '0' * 64
                else:
                    spec['native_rpc_transport'][name] = '0' * 64
                original = runpy.run_module
                with self.assertRaises(ValueError):
                    with entry.transport(spec):
                        self.fail('Invalid evidence admitted')
                self.assertIs(runpy.run_module, original)

    def test_changed_executable_rejected_before_dispatch(self):
        spec = self.fixture()
        real_sha = entry.sha
        binary = entry.validate(spec)
        with patch.object(entry, 'sha', side_effect=lambda path: '0' * 64 if Path(path) == binary else real_sha(path)):
            with self.assertRaisesRegex(ValueError, 'executable'):
                with entry.transport(spec):
                    self.fail('Changed executable admitted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    temporary = args.output / 'fixtures'
    temporary.mkdir()
    tempfile.tempdir = str(temporary)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Transport))
    (args.output / 'completion.json').write_text(json.dumps(dict(passed=result.wasSuccessful(), tests=result.testsRun,
        errors=len(result.errors), failures=len(result.failures), GPU_initialized=False), indent=2) + '\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
