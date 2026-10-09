"""Focused stdlib negative checks of actual-q audit and physical energy scope."""
import copy
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

import e2b_offpolicy_cycle_readout_v1 as reader


def fixture(informative):
    core = reader.load(reader.CORE, '_e2b_readout_test_core')
    records = [{'task_id': 'same_train_task', 'rollout_id': f'call{i}', 'reward': float(i%2) if informative else 0.,
                'segments': [{'input_ids': [4, 5, 6], 'action_mask': [False, True, True],
                              'old_logprobs': [None, -1., -2.], 'resum_segment_index': 0}]} for i in range(6)]
    helpers = reader.objective_helpers()
    objects = [SimpleNamespace(**{k: v for k,v in r.items() if k!='segments'},
              segments=[SimpleNamespace(**r['segments'][0], action_count=2)]) for r in records]
    advantages = helpers.rollout_advantages(objects); counts, intervals = helpers.compaction_denominators(objects)
    rows = []
    for obj in objects:
        segment = obj.segments[0]; q = [-1., -2.]; p = [reader.f32(x+.01) for x in q]
        delta = [reader.f32(x-y) for x,y in zip(p,q)]; ratio = [reader.f32(reader.math.exp(x)) for x in delta]
        rows.append(core._basis._segment_diagnostic(p,q,delta,ratio, rollout=obj,segment=segment,
            advantage=advantages[(obj.task_id,obj.rollout_id)], denominator=counts[(obj.task_id,obj.rollout_id,0)],intervals=intervals))
    audit = {'optimization_protocol': reader.PROTOCOL, 'original_correspondence_gate_enforced': False,
             'pre_update_action_contract_passed': True, 'action_tokens': 12, 'per_call': rows,
             'mean_abs_logprob_error': .01, 'max_abs_logprob_error': .011, 'original_correspondence_passed': True,
             'actual_loss_diagnostics': {'status': 'actual_objective_inputs_verified', 'per_call': copy.deepcopy(rows)}
                 if informative else {'status': 'zero_variance_skip_no_backward'}}
    return records, audit


class Proof(unittest.TestCase):
    def test_actual_q_hash_is_f32_source_encoding(self):
        values = [-.125, -.2]
        expected = reader.hashlib.sha256(struct.pack('<ff', *values)).hexdigest()
        self.assertEqual(reader.actual_q_hash(values), expected)
        self.assertNotEqual(reader.actual_q_hash(values), reader.actual_q_hash(values[::-1]))

    def test_informative_group_requires_actual_loss_coverage(self):
        records, audit = fixture(True)
        result = reader.audit_calls(records, audit, 1)
        self.assertEqual(result['training']['action_tokens'], 12)
        self.assertFalse(result['zero_variance_no_step'])
        for change in ('missing', 'wrongq', 'clamped', 'weight', 'legacy'):
            broken = copy.deepcopy(audit); row = broken['actual_loss_diagnostics']['per_call'][0]
            if change == 'missing': broken['actual_loss_diagnostics']['per_call'].pop()
            if change == 'wrongq': row['behavior_q_f32_le_sha256'] = '0'*64
            if change == 'clamped': row['signed_log_ratio']['max'] = 20.
            if change == 'weight': row['compaction_action_count'] += 1
            if change == 'legacy': broken['original_correspondence_gate_enforced'] = True
            with self.subTest(change=change), self.assertRaises(ValueError): reader.audit_calls(records, broken, 1)

    def test_real_equal_rewards_are_honest_zero_step_not_backward(self):
        records, audit = fixture(False); result = reader.audit_calls(records, audit, 0)
        self.assertTrue(result['zero_variance_no_step']); self.assertIsNone(result['training'])
        with self.assertRaises(ValueError): reader.audit_calls(records, audit, 1)
        audit['actual_loss_diagnostics']['status'] = 'actual_objective_inputs_verified'
        with self.assertRaises(ValueError): reader.audit_calls(records, audit, 0)

    def test_failed_original_budget_cannot_be_reported_passed(self):
        records, audit = fixture(True); audit['max_abs_logprob_error'] = .11
        with self.assertRaisesRegex(ValueError, 'diagnostic'): reader.audit_calls(records, audit, 1)
        audit['original_correspondence_passed'] = False
        self.assertFalse(reader.audit_calls(records, audit, 1)['original_current_group_correspondence_passed'])

    def test_energy_resets_and_missing_intervals_remain_null(self):
        original = reader.load(reader.HERE/'e2b_full_cycle_parent_v3.py', '_readout_energy_test')
        energy = reader.load(reader.HERE.parent/'energy.py', '_readout_energy_contract')
        board = object.__new__(energy.BoardEnergy); board.handles = {'only_owned_board': None}
        phase = object.__new__(original.PhaseEnergy)
        phase.sampler,phase.uuids,phase.errors = board, ('only_owned_board',), []
        for values, expected in (([1000,3000],2.),([3000,1000],None),([1000,None],None),([1000,500,3000],None)):
            events = [{'index':i,'counter_snapshot':{'monotonic_seconds':float(i+1),
                       'millijoules':{'only_owned_board':value}}} for i,value in enumerate(values)]
            result = phase.interval(events)
            self.assertEqual(result['joules'],expected)
            self.assertEqual(result['counter_coverage_complete'],expected is not None)
        self.assertNotIn('torch',sys.modules)
        self.assertNotIn('pynvml',sys.modules)


if __name__ == '__main__': unittest.main(verbosity=2)
