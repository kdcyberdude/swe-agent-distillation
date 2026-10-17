from types import FunctionType,SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_token_pipeline_launch_v2 as candidate
from benchmarks.training_perf import large_sft_global_native_pack_pipeline as optimized


@pytest.mark.parametrize('original',[candidate.parent.main,optimized.main])
def test_actual_cli_preserves_a_queue_pinned_symlink_plan_path(tmp_path,monkeypatch,original):
    target=tmp_path/'disk';target.mkdir();alias=tmp_path/'repo_results';alias.symlink_to(target,target_is_directory=True)
    plan=alias/'pilot.plan.json';plan.write_text('{}\n');output=tmp_path/'worker';calls=[]
    def controller(plan_path,output):
        if plan_path!=EXPECTED_ALIAS:raise AssertionError('Plan path changed before source/lease verification')
        CALLS.append((plan_path,output))
    base=SimpleNamespace(controller=controller,EXPECTED_ALIAS=plan.absolute(),CALLS=calls)
    monkeypatch.setattr('sys.argv',['worker','--plan',str(plan),'--output',str(output)])
    old=FunctionType(original.__code__,{**original.__globals__,'base':base},'main')
    with pytest.raises(AssertionError,match='Plan path changed'):old()
    assert not calls
    fixed=candidate.normalized_main(original,candidate.__file__)
    assert fixed.__globals__['rank_main'] is original.__globals__['rank_main']
    assert fixed.__globals__['validate_plan'] is original.__globals__['validate_plan']
    execute=FunctionType(fixed.__code__,{**fixed.__globals__,'base':base},'main');execute()
    assert calls==[(plan.absolute(),output)] and plan.absolute()!=plan.resolve()
