from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_adk_setup_stages import observe_setup, STAGES


class StageTests(unittest.TestCase):
    def fixtures(self):
        calls = []
        result = object()
        def native(*args, **kwargs):
            calls.append((args, kwargs))
            return result
        return SimpleNamespace(**{name: native for name in STAGES}), SimpleNamespace(start=native), calls, result

    def test_native_arguments_results_and_first_call_bound(self):
        runner, manager, calls, result = self.fixtures()
        originals = dict(vars(runner)); start = manager.start
        log = io.StringIO()
        with redirect_stderr(log), observe_setup(Path('episode'), manager, runner):
            self.assertIs(manager.start(3, flag=True), result)
            for name in STAGES:
                self.assertIs(getattr(runner, name)(1, selected=name), result)
            self.assertIs(runner.extract_snapshot(9), result)
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        stages = [r for r in rows if r['type'] == 'setup_stage']
        self.assertEqual(len(stages), 8)
        self.assertEqual(len(calls), 9)
        self.assertEqual(calls[0], ((3,), {'flag': True}))
        self.assertTrue(all(r['start_ns'] <= r['end_ns'] and r['outcome'] == 'complete' for r in stages))
        self.assertEqual(vars(runner), originals)
        self.assertIs(manager.start, start)

    def test_exception_identity_and_restoration(self):
        runner, manager, _, _ = self.fixtures()
        failure = RuntimeError('native failure')
        def native(*args, **kwargs):
            raise failure
        runner.extract_snapshot = native
        originals = dict(vars(runner))
        log = io.StringIO()
        with self.assertRaises(RuntimeError) as caught:
            with redirect_stderr(log), observe_setup(Path('episode'), manager, runner):
                runner.extract_snapshot()
        self.assertIs(caught.exception, failure)
        self.assertEqual(vars(runner), originals)
        self.assertEqual(json.loads(log.getvalue().splitlines()[-1])['outcome'], 'RuntimeError')

    def test_manager_class_descriptor_is_restored(self):
        runner, _, _, result = self.fixtures()
        class Manager:
            def start(self): return result
        manager = Manager()
        with redirect_stderr(io.StringIO()), observe_setup(Path('episode'), manager, runner):
            self.assertIs(manager.start(), result)
        self.assertNotIn('start', vars(manager))
        self.assertIs(manager.start(), result)

    def test_actual_setup_gate_excludes_wait_and_releases_after_baseline(self):
        runner, manager, _, _ = self.fixtures()
        module = ModuleType('swegemma.harness'); module.agent_runner = runner
        package = ModuleType('swegemma'); package.__path__ = []
        path = Path(__file__).resolve().parents[1] / 'official_adk/setup_admission.py'
        gate = runpy.run_path(str(path))['limit_setup']
        log = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            episode = Path(directory) / 'episodes' / 'fixture'
            episode.mkdir(parents=True)
            with patch.dict(sys.modules, {'swegemma': package, 'swegemma.harness': module}):
                with redirect_stderr(log), observe_setup(episode, manager, runner), gate(episode, 16):
                    manager.start()
                    runner.setup_container_wheels()
                    runner.setup_baseline_commit()
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        acquired = next(r for r in rows if r.get('event') == 'acquired')
        released = next(r for r in rows if r.get('event') == 'released')
        wheels = next(r for r in rows if r.get('stage') == 'setup_container_wheels')
        baseline = next(r for r in rows if r.get('stage') == 'setup_baseline_commit')
        self.assertGreaterEqual(wheels['start_ns'], acquired['monotonic_ns'])
        self.assertLessEqual(baseline['end_ns'], released['monotonic_ns'])
