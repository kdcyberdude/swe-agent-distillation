import pytest

import inference_adk_31b_prefill_single_history as controller

from inference_adk_31b_prefill_single_history import prefill_signature,validate_steps


def row(prefill=False):
    return dict(phase='mixed6',total_tokens=2,scheduled={'x-0-a':1,'y-0-a':1},token_budget=1024,pipeline_batches=7,
        prefill_guard_enabled=True,isolated=False,used_single_request_schedule=prefill,
        token_state_before={'x-0-a':dict(computed=0 if prefill else 2,prompt=2),'y-0-a':dict(computed=2,prompt=2)},
        scheduled_prefill_ids=['x-0-a'] if prefill else [])


@pytest.mark.parametrize('fault',[None,'mixed_prefill','false_metadata','no_batch'])
def test_actual_before_token_state_rejects_mixed_prefill_or_missing_decode_batch(fault):
    value=row(fault=='mixed_prefill')
    if fault=='false_metadata':value['token_state_before']['x-0-a']['computed']=0
    if fault=='no_batch':value['scheduled']={'x-0-a':1};value['total_tokens']=1
    if fault:
        with pytest.raises(ValueError):validate_steps([value])
    else:assert validate_steps([value])['maximum_decode_only_requests']==2


def test_prefill_signature_joins_API_identity_and_checks_contiguous_chunks():
    rows=[]
    for start,size in ((0,1024),(1024,5)):
        rows.append(dict(phase='mixed6',scheduled={'cmpl-a-0-id':size},total_tokens=size,
            token_state_before={'cmpl-a-0-id':dict(computed=start,prompt=1029)}))
    assert prefill_signature(rows,'mixed6','cmpl-a')==[(0,1024),(1024,5)]
    rows[-1]['token_state_before']['cmpl-a-0-id']['computed']=1023
    with pytest.raises(ValueError,match='contiguous'):prefill_signature(rows,'mixed6','cmpl-a')


@pytest.mark.parametrize('failure',[False,True])
def test_private_process_bindings_restored_after_success_or_failure(tmp_path,monkeypatch,failure):
    source=tmp_path/'scheduler.py';source.write_text('# source pin\n')
    originals=controller.mixed.configure,controller.mixed.screen
    def run(*args):
        assert controller.mixed.configure is controller.configure and controller.mixed.screen is controller.screen
        if failure:raise RuntimeError('failed screen')
        return 'bounded'
    monkeypatch.setattr(controller.mixed,'run',run)
    spec=dict(prefill_single_module=str(source),prefill_single_module_sha256=controller.mixed.sha(source),scheduler_module=str(source))
    if failure:
        with pytest.raises(RuntimeError):controller.run(None,spec)
    else:assert controller.run(None,spec)=='bounded'
    assert (controller.mixed.configure,controller.mixed.screen)==originals
