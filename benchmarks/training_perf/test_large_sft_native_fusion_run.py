from types import SimpleNamespace
import pytest

from benchmarks.training_perf import large_sft_native_fusion_run as worker


def test_composed_worker_preserves_full_source_inverse_and_matched_norm_gate(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK','2')
    run = worker.make_run(dict(norm_native_reductions=False,capture_actual_linear_VJP=False,
        saved_decoders_per_group={str(i):1 for i in range(6)}),SimpleNamespace(),object())
    assert run.sft600_source_inverse_verified


def test_work_attribution_changes_only_executing_backward_rank_and_records_it(tmp_path,monkeypatch):
    original = {layer:[10**14,10**14] for layer in range(60)}
    def configure(self,*args):self.prepared_work = original
    monkeypatch.setattr(worker.parent.parent,'configure_large',configure)
    bridge = SimpleNamespace(rank=2,output=tmp_path,
        plan={'operation':{'actual_tokens':[32140,32101,32212,32142,32078,32157]}})
    worker.configure_large(bridge,None,None,32212,47,None)
    assert bridge.prepared_work[5][1] < original[5][1]
    assert bridge.prepared_work[4] == original[4]
    assert bridge.prepared_work[5][0] == original[5][0]
    assert (tmp_path/'rank2.heterogeneous-useful-work.json').exists()


def test_prepared_worker_cannot_run_without_closed_operation_admission(monkeypatch):
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:plan)
    plan = dict(native_mask_softmax_pack_and_delta=True,capture_actual_linear_VJP=False,
        updates=2,reference_gradient_norms=worker.GRADIENTS,prepared_only=True)
    with pytest.raises(AssertionError):worker.validate_plan(plan)


@pytest.mark.parametrize('field,value',[('plan_path','/tmp/old-control.plan.json'),
                                      ('queue_directory','/tmp/jobs/old-control')])
def test_cloned_control_paths_are_rejected_before_controller_or_model_start(monkeypatch,field,value):
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:plan)
    plan = dict(native_mask_softmax_pack_and_delta=True,capture_actual_linear_VJP=False,
        updates=2,reference_gradient_norms=worker.GRADIENTS,prepared_only=False,
        native_fusion_dispatch_conditions={'closed':True},job_label='new-pilot',
        plan_path='/tmp/new-pilot.plan.json',queue_directory='/tmp/jobs/new-pilot')
    plan[field] = value
    with pytest.raises(AssertionError,match='identify this job'):worker.validate_plan(plan)
