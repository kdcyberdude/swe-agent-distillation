import dataclasses
import json
from pathlib import Path
import unittest

from adapter import HybridStep, Proposal, StateHandles, Verification
from tasks import contract

LAYERS=tuple(i for i in range(64) if i%4!=3)


def transaction(request='requestA', computed=25000):
    base={i:StateHandles(('baseconv',request,i),('basessm',request,i)) for i in LAYERS}
    states={i:tuple(StateHandles(('conv',request,i,j),('ssm',request,i,j)) for j in range(5)) for i in LAYERS}
    return HybridStep(request,7,computed,10,Proposal((11,12,13,14)),base,states,LAYERS)


def verified(a):
    return Verification(a,(11,12,13,14)[:a]+(99,), 'a'*64,42)


class HybridTests(unittest.TestCase):
    def test_every_rejection_boundary_restores_exact_state_column(self):
        for a in range(5):
            with self.subTest(accepted=a):
                tx=transaction(); plan=tx.prepare(verified(a))
                self.assertEqual(plan.consumed_token_ids,(10,)+(11,12,13,14)[:a])
                self.assertEqual(plan.consumed_positions,tuple(range(25000,25001+a)))
                self.assertEqual(plan.native_num_accepted_tokens,a+1)
                self.assertEqual(plan.next_pending_token_id,99)
                self.assertEqual(plan.invalid_target_KV_positions,tuple(range(25001+a,25005)))
                state=tx.commit(plan,request_id='requestA',version=7,draft_KV_reconciled=True)
                for i in LAYERS:self.assertIs(state[i],tx.checkpoints[i][a])

    def test_cancellation_restores_base_and_rejects_late_commit(self):
        tx=transaction(); plan=tx.prepare(verified(2)); state=tx.cancel()
        self.assertEqual(state,tx.base_states)
        with self.assertRaises(ValueError):tx.commit(plan,request_id='requestA',version=7,draft_KV_reconciled=True)

    def test_independent_requests_have_no_cross_request_state(self):
        a,b=transaction('A'),transaction('B'); plan=a.prepare(verified(1))
        with self.assertRaises(ValueError):b.commit(plan,request_id='A',version=7,draft_KV_reconciled=True)
        self.assertNotEqual(a.base_states,b.base_states)
        self.assertFalse(b.closed)

    def test_unresolved_draft_slots_or_stale_version_cannot_commit(self):
        tx=transaction(); plan=tx.prepare(verified(0))
        with self.assertRaises(ValueError):tx.commit(plan,request_id='requestA',version=7)
        with self.assertRaises(ValueError):tx.commit(plan,request_id='requestA',version=6,draft_KV_reconciled=True)

    def test_changed_sampler_result_or_plan_rejected(self):
        tx=transaction()
        with self.assertRaises(ValueError):tx.prepare(dataclasses.replace(verified(2),sampled_token_ids=(11,777,99)))
        with self.assertRaises(ValueError):tx.prepare(dataclasses.replace(verified(2),sampling_seed=0))
        plan=tx.prepare(verified(1))
        with self.assertRaises(ValueError):tx.commit(dataclasses.replace(plan,next_pending_token_id=88),request_id='requestA',version=7,draft_KV_reconciled=True)

    def test_32K_overflow_and_generic_lookahead_rejected(self):
        with self.assertRaises(ValueError):transaction(computed=32764)
        with self.assertRaises(ValueError):transaction(computed=32763).prepare(verified(4))
        with self.assertRaises(ValueError):Proposal((11,12,13,14),method='ngram').validate()
        with self.assertRaises(ValueError):Proposal((11,12,13,14),trained_layer_indices=(0,1,2,3)).validate()

    def test_actual_checkpoint_and_original_frozen_quality_contract(self):
        root=Path(__file__).resolve().parents[4]
        quality=json.loads((root/'benchmarks/training_perf/research/inference_mirage_qwen_functional_20261016_v2.json').read_text())
        config=json.loads((Path(quality['engine_config']['model'])/'config.json').read_text())
        policy=json.loads(Path(quality['policy']).read_text()); out=contract(config,quality,policy)
        self.assertEqual(out['linear_layers'],list(LAYERS))
        self.assertEqual(out['state']['temporal_shape'],[48,128,128])
        self.assertEqual(out['state']['conv_shape_SD'],[7,10240])
        self.assertTrue(all(not t['registry_implemented'] for t in out['tasks']))
        changed=json.loads(json.dumps(config));changed['quantization_config']['modules_to_not_convert'].remove('mtp.fc')
        with self.assertRaises(ValueError):contract(changed,quality,policy)
        bad=json.loads(json.dumps(policy));bad['Qwen_sampling']['reasoning_effort']='medium'
        with self.assertRaises(ValueError):contract(config,quality,bad)


if __name__=='__main__':unittest.main()
