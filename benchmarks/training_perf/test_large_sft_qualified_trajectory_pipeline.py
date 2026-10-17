import hashlib
import math

import pytest
import torch

from benchmarks.training_perf import large_sft_qualified_trajectory_pipeline as candidate


def test_composed_worker_inverse_preserves_every_training_and_resource_operation():
    original=candidate.parent.source();source=candidate.source()
    for old,new,count in reversed(candidate.REPLACEMENTS):
        assert count==1 and source.count(new)==1
        source=source.replace(new,old,1)
    assert source==original
    assert candidate.rank_main.__globals__['materialize'] is candidate.parent.canonical.materialize
    assert candidate.main.__globals__['rank_main'] is candidate.rank_main
    assert candidate.main.__globals__['validate_plan'] is candidate.validate_plan
    for guard in ("assert bool(torch.isfinite(loss))","assert p.grad is not None and bool(torch.isfinite(p.grad).all())",
        "assert math.isfinite(norm) and norm>0","p.grad.mul_(min(1.,1./norm))","optimizer=torch.optim.AdamW(parameters,lr=1e-5)"):
        assert guard in candidate.source()


def test_bad_trajectory_is_retained_and_nonfinite_still_rejected():
    values=dict(norm=7.,reference=2.,repetition=0,report={},
        plan=dict(first_gradient_reference=2.25,quality_qualification_user_decision={'path':'decision','sha256':'pinned'}))
    candidate.record_trajectory(values)
    assert values['report']['gradient_trajectory_diagnostics'][0]['original_gate_passed'] is False
    assert values['report']['gradient_trajectory_diagnostics'][0]['relative_error']==2.5
    for norm in (math.nan,math.inf,0.):
        with pytest.raises(AssertionError):candidate.record_trajectory({**values,'norm':norm})


def test_actual_BF16_Adam_updates_and_nonfinite_moments_are_hard_gates():
    p=torch.nn.Parameter(torch.tensor([1.,0.],dtype=torch.bfloat16));optimizer=torch.optim.AdamW([p],lr=1e-5)
    digest=lambda:hashlib.sha256(p.detach().view(torch.uint8).numpy().tobytes()).hexdigest()
    before=digest();p.grad=torch.tensor([0.,1.],dtype=torch.bfloat16);optimizer.step()
    values=dict(torch=torch,parameters=[p],optimizer=optimizer,repetition=0,report={},
        digest=digest,before_update_digest=before)
    candidate.record_optimizer(values)
    assert values['report']['optimizer_update_evidence'][0]['actual_adapter_bytes_changed']
    with pytest.raises(AssertionError,match='did not change'):
        candidate.record_optimizer({**values,'before_update_digest':digest()})
    optimizer.state[p]['exp_avg'][0]=math.nan
    with pytest.raises(AssertionError,match='Nonfinite Adam moment'):candidate.record_optimizer(values)


def test_protocol_requires_pinned_explicit_decision_and_all_fixed_requirements(monkeypatch):
    monkeypatch.setattr(candidate.parent,'validate_plan',lambda plan:plan)
    monkeypatch.setattr(candidate.base,'sha',lambda path:'pin')
    decision=dict(schema='large_sft_quality_qualification_user_decision_v1',user_answer=candidate.ANSWER,
        historical_failed_gates_not_rewritten=True,prospective_policy=dict.fromkeys(candidate.POLICY_KEYS,True))
    monkeypatch.setattr(candidate.base,'read',lambda path:decision)
    plan=dict(quality_qualification_user_decision=dict(path='decision',sha256='pin'),trajectory_diagnostics_only=True)
    assert candidate.validate_plan(plan) is plan
    decision['prospective_policy'][candidate.POLICY_KEYS[0]]=False
    with pytest.raises(AssertionError):candidate.validate_plan(plan)


def test_readout_retains_trajectory_failures_but_rejects_changed_work_and_nonfinite_loss(monkeypatch):
    from benchmarks.training_perf.test_large_sft_token_pipeline_loss_readout import losses_fixture
    plan,results=losses_fixture()
    plan.update(expected_checkpoint_layer_scalar_sha256='scales',first_gradient_reference=2.25,
        quality_qualification_user_decision=dict(path='decision',sha256='pin'))
    monkeypatch.setattr(candidate,'validate_plan',lambda plan:plan)
    for result in results:
        result.update(checkpoint_layer_scalars=dict(layers=60,all_checkpoint_scalar_bytes=True,sha256='scales'),
            quality_qualification_user_decision=plan['quality_qualification_user_decision'])
        for repetition,row in enumerate(result['rows']):
            row['adapter_grad_norm']=7.
            candidate.record_trajectory(dict(norm=7.,reference=row['reference_grad_norm'],repetition=repetition,
                plan=plan,report=result))
        result['optimizer_update_evidence']=[dict(repetition=i,parameters=220,
            finite_adapters_and_Adam_moments=True,actual_adapter_bytes_changed=True,
            before_sha256=f'before{i}',after_sha256=f'after{i}') for i in range(3)]
    results[5]['rows'][2]['global_loss_contributions'][0]=1.5
    report=candidate.validate_results(plan,results)
    assert report['gradient_trajectory_diagnostics'][0]['original_gate_passed'] is False
    assert report['masked_document_loss_trajectory_diagnostics'][12]['original_gate_passed'] is False
    assert report['measured_loop_seconds']==125
    results[5]['rows'][2]['global_loss_contributions'][0]=math.nan
    with pytest.raises(AssertionError):candidate.validate_results(plan,results)
    results[5]['rows'][2]['global_loss_contributions'][0]=1.5
    results[2]['rows'][1]['documents'][0]['execution']['layers'][0]['value_cache']['closed']=False
    with pytest.raises(AssertionError):candidate.validate_results(plan,results)
