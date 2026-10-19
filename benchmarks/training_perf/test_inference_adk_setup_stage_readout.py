import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_adk_setup_stage_readout import NAMES, validate


def rows():
    return [dict(type='setup_stage_header', source_sha256='fixture', stages=NAMES),
        dict(type='setup_admission', event='acquired', monotonic_ns=12),
        *[dict(type='setup_stage', stage=name, start_ns=2*i+10, end_ns=2*i+11,
            outcome='complete', resource_deltas=dict(cpu_seconds=.1, input_blocks=0, output_blocks=0))
            for i,name in enumerate(NAMES)],
        dict(type='setup_admission', event='released', held=True, monotonic_ns=30)]


class StageReadoutTests(unittest.TestCase):
    def test_gate_conserves_seven_gated_stages_and_residual(self):
        value = validate(rows(), 'fixture')
        gate = value['complete_quiescent_gate']
        self.assertEqual(gate['stage_ns'], 7)
        self.assertEqual(gate['residual_ns'], 11)

    def test_partial_setup_retains_stages_without_complete_gate_credit(self):
        value = validate(rows()[:5], 'fixture')
        self.assertEqual(len(value['stages']), 3)
        self.assertIsNone(value['complete_quiescent_gate'])
        self.assertIsNone(validate([], 'fixture'))

    def test_bad_header_order_overlap_and_resource_fail(self):
        for change in ('source','duplicate','missing','overlap','negative','nan'):
            with self.subTest(change=change):
                values = copy.deepcopy(rows())
                if change == 'source': values[0]['source_sha256'] = 'wrong'
                elif change == 'duplicate': values.insert(3, values[2])
                elif change == 'missing': del values[2]
                elif change == 'overlap': values[3]['start_ns'] = 9
                elif change == 'negative': values[3]['resource_deltas']['cpu_seconds'] = -.1
                else: values[3]['resource_deltas']['cpu_seconds'] = float('nan')
                with self.assertRaises(ValueError): validate(values, 'fixture')

    def test_completion_after_release_is_not_a_quiescent_gate(self):
        values = rows(); values[-1]['monotonic_ns'] = 24
        self.assertIsNone(validate(values, 'fixture')['complete_quiescent_gate'])
