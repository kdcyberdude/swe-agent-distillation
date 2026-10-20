"""Exercise scheduling against a delayed real window, cancellation and late starts."""
import ast
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import inference_adk_qat_profile_window as profile


class Stop:
    def __init__(self, now=100):
        self.now = now
        self.stopped = False
        self.on_wait = lambda: None

    def is_set(self):
        return self.stopped

    def wait(self, seconds):
        self.now += seconds
        self.on_wait()
        return self.stopped


class ProfileWindow(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        (self.directory / 'performance').mkdir()
        self.path = self.directory / 'performance/window.json'
        self.window = dict(campaign_start_monotonic=160, start_monotonic=640, warmup_seconds=480)
        self.stop = Stop()
        self.calls = []

    def save(self):
        self.path.write_text(json.dumps(self.window))

    def run_profile(self, request=None):
        profile.profile_window(dict(port=22428, measurement_warmup_seconds=480),
            self.directory, self.stop, 120, clock=lambda: self.stop.now,
            request=request or (lambda port: self.calls.append((port, self.stop.now)) or 200))
        return json.loads((self.directory / 'kernel_profile_request.json').read_text())

    def test_delayed_setup_and_partial_json_use_actual_measurement_start(self):
        self.path.write_text('{')
        def publish():
            if self.stop.now >= 160:
                self.save()
        self.stop.on_wait = publish
        result = self.run_profile()
        self.assertEqual(self.calls, [(22428, 660)])
        self.assertEqual(result['requested_at'], 640 + profile.OFFSET_SECONDS)
        self.assertEqual(result['status'], 200)
        self.assertEqual(result['planned_end_monotonic'], 760)
        self.run_profile()
        self.assertEqual(len(self.calls), 1)

    def test_cancel_before_window_or_during_wait_never_posts(self):
        for stage in ('before', 'during'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as temporary:
                directory = self.directory
                self.directory = Path(temporary)
                (self.directory / 'performance').mkdir()
                (self.directory / 'performance/window.json').write_text(json.dumps(self.window))
                self.stop = Stop()
                if stage == 'before':
                    self.stop.stopped = True
                else:
                    self.stop.on_wait = lambda: setattr(self.stop, 'stopped', True)
                self.assertIn('stopped', self.run_profile()['error'])
                self.directory = directory
        self.assertEqual(self.calls, [])

    def test_missing_window_times_out(self):
        self.assertIn('Timed out', self.run_profile()['error'])
        self.assertLessEqual(self.stop.now, 401)
        self.assertEqual(self.calls, [])

    def test_late_closed_or_changed_window_never_posts(self):
        for kind in ('late', 'closed', 'changed'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                directory, path = self.directory, self.path
                self.directory = Path(temporary)
                (self.directory / 'performance').mkdir()
                self.path = self.directory / 'performance/window.json'
                self.stop = Stop(now=663 if kind == 'late' else 100)
                window = dict(self.window)
                if kind == 'closed':
                    window['end_monotonic'] = 760
                self.path.write_text(json.dumps(window))
                if kind == 'changed':
                    self.stop.on_wait = lambda: self.path.write_text(json.dumps(dict(window, start_monotonic=641)))
                self.assertIn('error', self.run_profile())
                self.directory, self.path = directory, path
        self.assertEqual(self.calls, [])

    def test_invalid_or_mismatched_clocks_never_post(self):
        for value in (float('nan'), float('inf'), -1, True, 641):
            with self.subTest(start=value), tempfile.TemporaryDirectory() as temporary:
                directory = self.directory
                self.directory = Path(temporary)
                (self.directory / 'performance').mkdir()
                (self.directory / 'performance/window.json').write_text(json.dumps(dict(self.window, start_monotonic=value)))
                self.assertIn('error', self.run_profile())
                self.directory = directory
        self.assertEqual(self.calls, [])

    def test_http_failure_retained_and_never_retried(self):
        self.save()
        def fail(port):
            self.calls.append(port)
            raise OSError('test unreachable')
        self.assertIn('test unreachable', self.run_profile(request=fail)['error'])
        self.run_profile()
        self.assertEqual(self.calls, [22428])

    def test_native_http_endpoint_method_and_timeout(self):
        reply = MagicMock()
        reply.__enter__.return_value.status = 200
        with patch.object(profile, 'urlopen', return_value=reply) as opening:
            self.assertEqual(profile.post(22428), 200)
        request = opening.call_args.args[0]
        self.assertEqual(request.full_url, 'http://127.0.0.1:22428/start_profile')
        self.assertEqual(request.get_method(), 'POST')
        self.assertEqual(opening.call_args.kwargs, dict(timeout=10))

    def test_actual_controller_inverse_and_late_observer_binding(self):
        path = Path(profile.__file__).with_name('inference_adk_qat_run.py')
        source = path.read_text()
        tree = profile.controller_tree(source)
        derived = tree.body[0]
        original = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'run')
        def nested(run):
            campaign = next(node for node in run.body if isinstance(node, ast.FunctionDef) and node.name == 'campaign')
            return next(node for node in campaign.body if isinstance(node, ast.FunctionDef) and node.name == 'profile')
        nested(derived).body = nested(original).body
        self.assertEqual(ast.dump(derived, include_attributes=False), ast.dump(original, include_attributes=False))
        qat = types.ModuleType('stub_native_qat')
        qat.__file__ = str(path)
        exec('def run(): pass', vars(qat))
        proof = profile.install(qat, profile.sha(path))
        self.assertTrue(proof['exact_original_AST_inverse'])
        qat.observe_campaign = object()
        self.assertIs(qat.run.__globals__, vars(qat))
        self.assertIs(qat.run.__globals__['observe_campaign'], qat.observe_campaign)
        with self.assertRaisesRegex(ValueError, 'timer changed'):
            profile.controller_tree(source.replace('+ 45)', '+ 46)'))
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            profile.install(qat, '0' * 64)


if __name__ == '__main__':
    unittest.main()
