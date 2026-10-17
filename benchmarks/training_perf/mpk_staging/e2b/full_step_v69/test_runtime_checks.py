"""CPU equivalence of alias checks and separation of launch/export timing."""
from contextlib import nullcontext
import json
from pathlib import Path
import random
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from bridge import Binding, validate_bindings
from runtime_factory_v1.factory import RuntimeBundle

ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')


class Tests(unittest.TestCase):
    def binding(self, name, start, length, writable):
        return Binding(name, start, start, length*2, 0, (length,), (1,), 2,
            'torch.bfloat16', writable)

    def quadratic(self, bindings):
        values = list(bindings.values())
        for value in values:
            value.validate()
        for i, a in enumerate(values):
            for b in values[i+1:]:
                if (a.writable or b.writable) and a.pointer < b.end and b.pointer < a.end:
                    raise ValueError('overlap')

    def test_alias_scan_matches_original_on_generated_intervals(self):
        rng = random.Random(60)
        for case in range(1500):
            bindings = {str(i): self.binding(str(i), 1000+2*rng.randrange(500),
                rng.randrange(1, 40), bool(rng.randrange(2))) for i in range(rng.randrange(32))}
            rejected = []
            for check in (self.quadratic, validate_bindings):
                try:
                    check(bindings)
                    rejected.append(False)
                except ValueError:
                    rejected.append(True)
            self.assertEqual(rejected[0], rejected[1], f'case {case}')

    def test_containment_readonly_overlap_and_touching_ends(self):
        readonly = self.binding('outer', 1000, 100, False)
        inner = self.binding('inner', 1100, 2, False)
        writable = self.binding('write', 1200, 3, True)
        validate_bindings(dict(outer=readonly, inner=inner, write=writable))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_bindings(dict(outer=readonly, inner=self.binding('write', 1100, 2, True)))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_bindings(dict(write=self.binding('outer', 1000, 100, True), inner=inner))

    def test_invalid_storage_still_rejected_before_alias_scan(self):
        b = self.binding('invalid', 1000, 1, False)
        from dataclasses import replace
        with self.assertRaisesRegex(ValueError, 'pointer/capacity mismatch'):
            validate_bindings(dict(invalid=replace(b, storage_bytes=1)))

    def test_export_follows_completed_launch_bound_and_original_profiler_is_restored(self):
        with tempfile.TemporaryDirectory(dir=ART) as directory:
            events = []
            profiler = torch.tensor([1, 2, 3], dtype=torch.uint64)
            class Runtime:
                profiler_tensor = profiler
                trace_name = str(Path(directory)/'trace')
                def __call__(self, **kwargs):
                    self_check.assertIsNone(self.profiler_tensor)
                    events.append('launch')
            self_check = self
            runtime = Runtime()
            bundle = RuntimeBundle(runtime, None, None, {},
                SimpleNamespace(synchronize=lambda:events.append('synchronize')), {}, profiler,
                dict(queue_label='CPU-test', output_dir=directory, num_workers=1,
                    num_local_schedulers=4, num_remote_schedulers=0,
                    profiler_events_per_block=1, source_sha256={}))
            exporters = ModuleType('mirage.mpk.profiler_persistent')
            def export(name):
                def run(actual, path):
                    self.assertIs(actual, profiler)
                    self.assertIs(runtime.profiler_tensor, profiler)
                    self.assertTrue(Path(str(runtime.trace_name)+'.profiler.json').exists())
                    events.append(name)
                return run
            exporters.export_to_csv = export('csv')
            exporters.export_to_perfetto_trace = export('perfetto')
            ticks = iter((1000, 2000, 3000, 4000))
            def clock():
                events.append('clock')
                return next(ticks)
            with patch.dict('os.environ', ADK_MPK_ADMITTED='CPU-test'), \
                 patch.dict('sys.modules', {'mirage.mpk.profiler_persistent':exporters}), \
                 patch.object(torch.cuda, 'stream', lambda stream:nullcontext()), \
                 patch('time.monotonic_ns', clock):
                bundle.run_onepass()
                self.assertEqual(events, ['clock', 'launch', 'synchronize', 'clock', 'perfetto', 'csv'])
                metadata = json.loads(Path(str(runtime.trace_name)+'.profiler.json').read_text())
                self.assertEqual(metadata['launch_started_monotonic_ns'], 1000)
                self.assertEqual(metadata['launch_completed_monotonic_ns'], 2000)
                bundle.run_onepass()
            self.assertEqual(events[-4:], ['clock', 'launch', 'synchronize', 'clock'])
            self.assertEqual(bundle.last_launch_wall_ns, 1000)
            self.assertIs(runtime.profiler_tensor, profiler)

    def test_launch_failure_restores_profiler(self):
        profiler = object()
        class Runtime:
            profiler_tensor = profiler
            def __call__(self, **kwargs):
                raise RuntimeError('launch failed')
        runtime = Runtime()
        bundle = RuntimeBundle(runtime, None, None, {}, SimpleNamespace(), {}, profiler,
            dict(queue_label='CPU-test'))
        with patch.dict('os.environ', ADK_MPK_ADMITTED='CPU-test'), \
             patch.object(torch.cuda, 'stream', lambda stream:nullcontext()):
            with self.assertRaisesRegex(RuntimeError, 'launch failed'):
                bundle.run_onepass()
        self.assertIs(runtime.profiler_tensor, profiler)


if __name__ == '__main__':
    unittest.main()
