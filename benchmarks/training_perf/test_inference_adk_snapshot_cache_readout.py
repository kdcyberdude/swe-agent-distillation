"""Cache selection attribution must preserve native boundaries and partial work."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_adk_setup_stage_readout import NAMES
from inference_adk_snapshot_cache_readout import selections


def fixture():
    rows = [dict(type='setup_stage_header', source_sha256='observer', stages=NAMES)]
    for i, name in enumerate(NAMES):
        if name == 'extract_snapshot':
            rows.append(dict(type='native_snapshot_copy', event='private_copy',
                             instance_id='task_1', manifest_sha256='cache'))
        rows.append(dict(type='setup_stage', stage=name, episode='task_1--r1-lane1',
                         start_ns=i*10, end_ns=i*10+5, outcome='complete',
                         resource_deltas={'cpu_seconds': 0.1}))
    return rows


class CacheReadoutTests(unittest.TestCase):
    def test_private_and_native_fallback(self):
        rows = fixture()
        self.assertEqual(selections(rows, 'observer', 'cache')['selection']['event'], 'private_copy')
        rows[3]['event'] = 'native_fallback'; del rows[3]['manifest_sha256']
        self.assertEqual(selections(rows, 'observer', 'cache')['selection']['event'], 'native_fallback')

    def test_missing_duplicate_wrong_task_or_manifest(self):
        original = fixture()
        cases = []
        rows = copy.deepcopy(original); del rows[3]; cases.append(rows)
        rows = copy.deepcopy(original); rows.insert(3, rows[3].copy()); cases.append(rows)
        rows = copy.deepcopy(original); rows[3]['instance_id'] = 'other'; cases.append(rows)
        rows = copy.deepcopy(original); rows[3]['manifest_sha256'] = 'other'; cases.append(rows)
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                selections(rows, 'observer', 'cache')

    def test_wrong_position_and_changed_observer(self):
        rows = fixture(); event = rows.pop(3); rows.insert(1, event)
        with self.assertRaises(ValueError): selections(rows, 'observer', 'cache')
        with self.assertRaises(ValueError): selections(fixture(), 'changed', 'cache')

    def test_partial_exception_and_truncated_setup_remain_visible(self):
        rows = fixture()[:5]; del rows[3]; rows[-1]['outcome'] = 'CancelledError'
        result = selections(rows, 'observer', 'cache')
        self.assertIsNone(result['selection'])
        self.assertEqual(result['extraction']['outcome'], 'CancelledError')
        result = selections(fixture()[:4], 'observer', 'cache')
        self.assertIsNone(result['extraction'])
        self.assertEqual(len(result['unpaired_selections']), 1)
        self.assertIsNone(selections([], 'observer', 'cache'))


if __name__ == '__main__':
    unittest.main()
