import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'openscience_workstation_lab/adapters'))
import agentic_fp8_repeat5090_v1 as run


class RepeatControls(unittest.TestCase):
    def test_frozen_seed_and_task_accounting(self):
        original = json.loads((run.LAB / 'configs/agentic_repeat_contract_v1.json').read_text())
        current = json.loads(run.CONTRACT.read_text())
        for old, new in zip(original['tasks'], current['tasks']):
            self.assertEqual((old['task_number'], old['instance_id']), (new['task_number'], new['instance_id']))
            self.assertEqual([x['seed'] for x in old['attempts']], [x['seed'] for x in new['attempts']])
            result = json.loads((ROOT / new['baseline_result_path']).read_text())
            self.assertEqual(result['status'], 'complete')
            self.assertIs(result['verification']['resolved'], False)
        seeds = [x['seed'] for row in current['tasks'] for x in row['attempts']]
        self.assertEqual(len(seeds), 240)
        self.assertEqual(len(set(seeds)), 240)

    def test_actual_bounds_and_independent_gpu_group(self):
        for slot in (1, 20, 21, 240):
            value, path = run.specification(slot)
            args = value['runner_argv']
            self.assertEqual(args[args.index('--context')+1], '32768')
            self.assertEqual(args[args.index('--seed')+1], str(value['seed']))
            self.assertEqual(value['resource_request']['physical_gpu_indices'], [0, 1, 5])
            self.assertEqual(value['resource_request']['ports'], [8037])
            self.assertEqual(value['server_argv'][value['server_argv'].index('--max-model-len')+1], '32768')
            self.assertEqual(json.loads(path.read_text()), value)

    def test_execute_refuses_unreviewed_before_runtime(self):
        with patch.object(run.task, 'execute', side_effect=AssertionError('runtime touched')):
            with self.assertRaises((KeyError, RuntimeError)):
                run.execute(1)

    def test_copied_executor_has_only_GPU_selection_change(self):
        old = (run.LAB / 'adapters/agentic_fp8_first_task_v4.py').read_text()
        new = (run.LAB / 'adapters/agentic_fp8_first_task5090_v1.py').read_text()
        self.assertEqual(new, old.replace('CUDA_VISIBLE_DEVICES="2,3,4"', 'CUDA_VISIBLE_DEVICES="0,1,5"'))


if __name__ == '__main__':
    unittest.main()
