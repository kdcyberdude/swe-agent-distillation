"""Synthetic CPU regression fixtures only; never GPU execution evidence."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

PATH = Path(__file__).with_name('trace_audit.py')
SPEC = importlib.util.spec_from_file_location('resident_trace_audit_v15', PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='synthetic_cpu_lifetime_', dir=ART)
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.write('receipt.json', {'finished_utc': 'synthetic', 'exit_code': 0, 'timed_out': False})
        self.write('completion.json', {'completed': True, 'tokens_exact': 335})
        self.write('host.json', {'host_launches': 1})
        self.write('result.json', {'host_model_launches': 1, 'token_ids': [42] * 335,
                                 'completed_model_steps': 334,
                                 'device_END_trace': [[100 + i, i, 1000 + i, 42] for i in range(335)]})
        with sqlite3.connect(self.root / 'trace.sqlite') as db:
            db.execute('CREATE TABLE StringIds(id INTEGER,value TEXT)')
            db.executemany('INSERT INTO StringIds VALUES (?,?)', [(1, 'worker_kernel(mirage::runtime::RuntimeConfig)'), (2, 'scheduler_kernel(mirage::runtime::RuntimeConfig)')])
            db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,demangledName INTEGER,deviceId INTEGER,streamId INTEGER,globalPid INTEGER)')
            db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?)', [(0, 1000, 1, 0, 1, 7), (10, 990, 2, 0, 2, 7)])

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value))

    def audit(self):
        return MODULE.audit(*(self.root / n for n in ('receipt.json', 'trace.sqlite', 'result.json', 'host.json')))

    def test_actual_compiled_global_split_kernel_names(self):
        self.assertTrue(self.audit()['passed'])

    def test_failed_parent_rejected_before_worker_reads(self):
        self.write('receipt.json', {'finished_utc': 'synthetic', 'exit_code': 1})
        (self.root / 'result.json').unlink()
        with self.assertRaisesRegex(ValueError, 'failed/timed-out'):
            self.audit()

    def test_small_overlap_rejects_long_individual_lifetimes(self):
        with sqlite3.connect(self.root / 'trace.sqlite') as db:
            db.execute('UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=990,end=1990 WHERE demangledName=2')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.audit()

    def test_repeated_worker_launch_is_not_resident_one_launch(self):
        with sqlite3.connect(self.root / 'trace.sqlite') as db:
            db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (0,1000,1,0,1,7)')
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            self.audit()


if __name__ == '__main__':
    unittest.main()
