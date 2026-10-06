"""Focused CPU objective/export/restore and honest mismatch-admission controls."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch
LAB=Path(__file__).resolve().parents[1];sys.path.insert(0,str(LAB/'adapters'));sys.path.insert(0,str(LAB.parent))
import qatrecomputed_engineering_update_v26 as update
import k6_engineering_restore_only_v26 as restore
import qat_recomputed_serial_update_v25 as canonical
import grpo_workstation_lab.tests.test_qat_recomputed_serial_update_v1 as fixture_module


class EngineeringChecks(unittest.TestCase):
    def test_unchanged_math_and_topology_and_isolated_types(self):
        for name in ('_update','backward_segment','save_adapter','save_rank_state','restore_resume','parallel_segment_schedule'):
            self.assertIs(getattr(update,name).__code__,getattr(canonical,name).__code__,name)
        self.assertIs(update._update.__globals__['audit_rollout_parity'],update.audit_rollout_parity)
        self.assertEqual(update.CONTRACT['mode'],'engineering_diagnostic_only')
        self.assertIs(update.CONTRACT['canonical_matched_policy_qualified'],False)
        self.assertNotEqual(update.ADMISSIONS,canonical.ADMISSIONS)
        policy=update.factory.make_policy(update.BASE)
        self.assertEqual(len(policy.state_dict()),1053)
        self.assertEqual(sum(p.requires_grad for p in policy.parameters()),220)
        self.assertEqual(sum(hasattr(m,'_actor_eager_norm_stem') for m in policy.modules()),421)
        self.assertEqual(sum(hasattr(m,'_actor_native_marlin_spec') for m in policy.modules()),410)
        self.assertFalse(torch.cuda.is_initialized())

    def test_typed_engineering_decision_and_capacity_cannot_borrow_canonical_pass(self):
        from argparse import Namespace
        prepared=LAB/'experiments/K6MATCHEDCASTINPUTSCPU1/prepared/prepared_rollouts.json'
        provenance=prepared.with_name('prepared_rollouts_provenance.json')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            args=Namespace(base=update.BASE,rollouts=prepared,provenance=provenance,
                output=path/'updated',resume=None,policy_version='base',next_policy_version='engineering26-p1',
                base_sha256=restore.controls.CHECKPOINT_SHA,maximum_segment_tokens=32768,
                learning_rate=1e-5,backward_only=False)
            decision={'kind':'genuine_K6_engineering_decision_v26','engineering_cycle_authorized':True,
                'canonical_matched_policy_qualified':False,'finite_initial_mismatch_recorded_and_accepted':True,
                'runtime_contract':update.runtime_contract(args)}
            capacity={'kind':'genuine_K6_engineering_backward32k_prerequisite_v26','status':'pass',
                'actual_full_model_backward':True,'combined_tokens':32768,'ranks':list(range(6)),
                'optimizer_steps':0,'policy_factory':'qat_bf16_recomputed_policy_v25'}
            decision_path=path/'decision.json';capacity_path=path/'capacity.json'
            decision_path.write_text(json.dumps(decision));capacity_path.write_text(json.dumps(capacity))
            link=lambda p:{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            record={'source_sha256':{'CPU_fixture':'a'*64},'prerequisites':{
                'genuine_behavior_provenance':link(provenance),'engineering_decision':link(decision_path),
                'backward32k':link(capacity_path)}}
            previous=update._ACTIVE_ENGINEERING
            try:
                with patch.object(update,'_typed_admission_base',return_value=record):
                    update.require_execution_admission(args)
                    decision['canonical_matched_policy_qualified']=True;decision_path.write_text(json.dumps(decision))
                    with self.assertRaises(ValueError):update.require_execution_admission(args)
                    decision['canonical_matched_policy_qualified']=False;decision_path.write_text(json.dumps(decision))
                    capacity['actual_full_model_backward']=False;capacity_path.write_text(json.dumps(capacity))
                    with self.assertRaises(ValueError):update.require_execution_admission(args)
            finally:update._ACTIVE_ENGINEERING=previous
        self.assertIn('genuine_K6_engineering_admissions_v26',update._typed_admission_base.__code__.co_consts)
        self.assertIn('genuine_K6_engineering_update_v26_review',update._typed_admission_base.__code__.co_consts)
        self.assertNotIn('recomputed_serial_learner_admissions_v1',update._typed_admission_base.__code__.co_consts)

    def test_clipped_ratio_statistics_and_nonfinite_rejection(self):
        old=torch.zeros(7);new=torch.tensor([-21.,-1.,0.,.25,21.,-.3,.3]);adv=torch.tensor([1.,1.,1.,1.,-1.,-1.,-1.])
        drift,counts,extrema=update.ratio_statistics(new,old,adv)
        self.assertEqual(counts[:2].tolist(),[1.,1.]);self.assertEqual(int(counts[-1]),2)
        self.assertEqual(extrema[:2].tolist(),[-21.,21.])
        with self.assertRaisesRegex(RuntimeError,'Nonfinite'):update.ratio_statistics(new*float('nan'),old,adv)
        with self.assertRaisesRegex(RuntimeError,'Recorded'):update.ratio_statistics(new,old,adv,torch.ones(7))

    def test_exact_signed_objective_gradients_and_real_BF16_export_CPU_resume(self):
        fixture=fixture_module.RecomputedSerialUpdate();fixture.setUp()
        try:
            policy=fixture.tiny(zero_b=True);reference=copy.deepcopy(policy)
            rollout,segment=fixture.segment(policy,length=17)
            for advantage in (.7,-.7):
                policy.zero_grad(set_to_none=True);reference.zero_grad(set_to_none=True)
                with patch.object(torch.nn.functional,'scaled_dot_product_attention',fixture.fixture.cpu_primitive):
                    scalar=update.backward_segment(policy,rollout,segment,advantage,'cpu')
                    with update.old.activation_storage_context('cpu'):
                        loss=update.old.episode_segment_loss(reference,rollout,segment,advantage,'cpu')
                    (loss*6).backward()
                self.assertEqual(scalar,loss.item())
                for (name,p),(other,q) in zip(policy.named_parameters(),reference.named_parameters()):
                    self.assertEqual(name,other)
                    if p.requires_grad:self.assertTrue(torch.equal(p.grad,q.grad))
                    else:self.assertIsNone(p.grad)
            optimizer=torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad),lr=1e-5)
            optimizer.step();update.old.assert_frozen_base(policy)
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory);checksum=update.save_adapter(policy,path,update.BASE)
                update.save_rank_state(optimizer,path,0,'cpu');rng=torch.get_rng_state().clone()
                saved_summary=restore.state_summary(optimizer.state_dict())
                resumed=fixture.tiny(zero_b=True)
                resumed_optimizer=torch.optim.AdamW((p for p in resumed.parameters() if p.requires_grad),lr=1e-5)
                torch.manual_seed(9832);update.restore_resume(resumed,resumed_optimizer,path,0,'cpu')
                self.assertTrue(torch.equal(torch.get_rng_state(),rng))
                self.assertEqual(restore.state_summary(resumed_optimizer.state_dict()),saved_summary)
                self.assertEqual(update.adapter_checksum(update.old.resum.adapter_state(resumed)),checksum)
                self.assertEqual({float(v['step']) for v in resumed_optimizer.state.values()},{1.})
        finally:fixture.doCleanups()
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_full44754_raw_audit_restore_accepts_honest_fail_rejects_tamper(self):
        prepared=LAB/'experiments/K6MATCHEDCASTINPUTSCPU1/prepared/prepared_rollouts.json'
        rollouts=update.validate_rollouts(prepared,'base',restore.controls.CHECKPOINT_SHA,32768)
        advantages=update.old.resum.rollout_advantages(rollouts)
        self.assertEqual([r.reward for r in rollouts],[1.,1.,0.,1.,1.,1.])
        flat=[(r,s,advantages[(r.task_id,r.rollout_id)]) for r in rollouts for s in r.segments]
        source={'CPU_fixture':'a'*64};runtime={'prepared_sha256':hashlib.sha256(prepared.read_bytes()).hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            links={};pins={};all_current=[];all_old=[];all_adv=[]
            for rank in range(6):
                rows=[]
                for r,s,a in flat[rank::6]:
                    positions=[i for i,on in enumerate(s.action_mask) if on]
                    old=torch.tensor([s.old_logprobs[i] for i in positions],dtype=torch.float32);current=old+.25
                    ratio=(current-old).clamp(-20,20).exp()
                    rows.append({'rollout_id':r.rollout_id,'segment_index':next(i for i,t in enumerate(r.segments) if t is s),
                        'positions':positions,'behavior_logprobs':old.tolist(),'current_logprobs':current.tolist(),
                        'clamped_ratios':ratio.tolist(),'advantage':a})
                    all_current.append(current);all_old.append(old);all_adv.append(torch.full_like(old,a))
                p=Path(directory)/f'audit-rank{rank}.json';p.write_text(json.dumps({'kind':'genuine_K6_engineering_initial_action_audit_rank_v26',
                    'rank':rank,'source_sha256':source,'runtime_contract':runtime,'canonical_matched_policy_qualified':False,'raw_segments':rows}))
                sha=hashlib.sha256(p.read_bytes()).hexdigest();links[str(rank)]={'path':str(p),'sha256':sha};pins[str(p)]=sha
            drift,counts,extrema=update.ratio_statistics(torch.cat(all_current),torch.cat(all_old),torch.cat(all_adv))
            names=('log_ratio_below_minus20','log_ratio_above20','ratio_below_point8','ratio_above1point2','positive_advantage_actions','negative_advantage_actions','positive_below_point8','positive_above1point2','negative_below_point8','negative_above1point2','active_PPO_clipped_actions')
            metrics={n:int(v) for n,v in zip(names,counts)};metrics.update({n+'_fraction':v/44754 for n,v in list(metrics.items())})
            parity={'kind':'genuine_K6_engineering_initial_action_audit_v26','actions':44754,'segments':130,'mean_limit':.02,'max_limit':.1,'finite_scores':True,'canonical_matched_policy_qualified':False,'mean_abs_error':float(drift.abs().double().mean()),'max_abs_error':float(drift.abs().max()),'strict_mean_passed':False,'strict_max_passed':False,'strict_actor_learner_parity_passed':False,'audit_receipts':links,'ratio_statistics':metrics,'mean_signed_log_ratio':float(drift.double().mean()),'minimum_signed_log_ratio':float(extrema[0]),'maximum_signed_log_ratio':float(extrema[1]),'minimum_clamped_ratio':float(extrema[2]),'maximum_clamped_ratio':float(extrema[3])}
            metadata={'adapter_sha256':'b'*64,'runtime_contract':runtime}
            report={'rank':0,'optimizer_steps':1,'adapter_sha256':'b'*64,'source_sha256':source,'contract':update.CONTRACT,'parity':parity}
            # Actual pins helper supports repository relative paths only; fixture resolver verifies exact bytes.
            def pinned(path,pins):
                p=Path(path);self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),pins[str(p)]);return p
            with patch.object(restore.controls,'pinned',pinned):
                restore.require_engineering_report(report,metadata,source,pins,rollouts)
                bad=copy.deepcopy(report);bad['parity']['strict_actor_learner_parity_passed']=True
                with self.assertRaises(ValueError):restore.require_engineering_report(bad,metadata,source,pins,rollouts)
                bad=copy.deepcopy(report);bad['parity']['ratio_statistics']['active_PPO_clipped_actions']-=1
                with self.assertRaises(ValueError):restore.require_engineering_report(bad,metadata,source,pins,rollouts)
            self.assertEqual(sum(s.action_count for r in rollouts for s in r.segments),44754)
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main(verbosity=2)
