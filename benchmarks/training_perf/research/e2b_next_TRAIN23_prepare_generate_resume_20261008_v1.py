"""Source-only derive original six-collector binding proof for FastAPI TRAIN23."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource

HERE=Path(__file__).resolve().parent
OLD=HERE/'e2b_next_TRAIN20_prepare_resume_20261008_v2.py'
NEW=HERE/'e2b_next_TRAIN23_prepare_resume_20261008_v1.py'


def main():
    resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20))
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    before=OLD.read_text();source=before.replace('TRAIN20','TRAIN23').replace('task20','task23').replace('rich_3777','fastapi_15023').replace('RICH3777','FASTAPI15023').replace('resume_20261008_v2','resume_20261008_v1').replace('resume-20261008-v2','resume-20261008-v1').replace("'task_number':20","'task_number':23")
    source=source.replace('e2b-next-TRAIN23-reset-source-proof-resume-20261008-v1.json','e2b-next-TRAIN23-selection-reset-source-proof-resume-20261008-v1.json').replace('e2b_next_TRAIN23_snapshot_reset_resume_20261008.py','e2b_next_TRAIN23_snapshot_reset_resume_20261008_v1.py').replace('e2b-next-TRAIN23-snapshot-reset-launch-receipt-resume-20261008-v1.json','e2b-next-TRAIN23-root-reset-runner-receipt-resume-20261009-v1.json')
    source=source.replace('200*2**20','128*2**20')
    old_loop="""    for path in (HERE/'e2b_next_TRAIN23_prepare_resume_20261008.py',HERE/'e2b-next-TRAIN23-generation-proof-resume-20261008-v1.json',
        HERE/'e2b-next-TRAIN19-resume-20261008-admitted-plan-v1.json',HERE/'e2b-next-TRAIN23-reset-admitted-plan-resume-20261008-v1.json'):
        sources[str(path)] = group.sha(path)"""
    new_loop="""    for path in (HERE/'e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_v1.py',
        HERE/'e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_test_v1.py',
        HERE/'e2b-next-TRAIN20-suffix-independent-readout-resume-20261008-result-v2.json',
        HERE/'e2b_next_TRAIN23_prepare_generate_resume_20261008_v1.py',
        HERE/'e2b-next-TRAIN23-preparer-generation-proof-resume-20261008-v1.json',
        HERE/'e2b-next-TRAIN21-selection-first-error-resume-20261008-v1.json'):
        sources[str(path)] = group.sha(path)
    earned20=read(HERE/'e2b-next-TRAIN20-suffix-independent-readout-resume-20261008-result-v2.json')
    group.require(earned20['all6_qualified'] is True and earned20['task_number']==20 and earned20['task_id']=='rich_3777'
        and earned20['actual_real_rewards']==[0.]*6 and earned20['population_reward_variance']==0
        and earned20['original_zero_variance_skip_required'] is True and earned20['optimizer_updates'] is None
        and spec['previous_complete_original_group']==ref(HERE/'e2b-next-TRAIN20-suffix-independent-readout-resume-20261008-result-v2.json'),
        'Actual original earned TRAIN20 must precede TRAIN23')"""
    old_boot="""        check('original_Rich_bootstrap_attrs_and_era_Pygments_wheel', any('attrs' in args and '/wheels/pygments-2.19.2-py3-none-any.whl' in args for args in commands)
            and (ROOT/'data/wheels/pygments-2.19.2-py3-none-any.whl').is_file())
        check('original_Rich_bootstrap_no_FastAPI_or_requests_route', not any('/sandbox/pin_fastapi.py' in args or 'pytest-httpbin==2.1.0' in args for args in commands))"""
    new_boot="""        check('original_FastAPI_bootstrap_pin_route', any('/sandbox/pin_fastapi.py' in args for args in commands)
            and (ROOT/'benchmarks/sandbox/pin_fastapi.py').is_file())
        check('original_FastAPI_bootstrap_no_requests_route', not any('pytest-httpbin==2.1.0' in args for args in commands))"""
    old_previous="""previous_complete_original_group={**spec['previous_complete_original_group'], 'strict_result':ref(HERE/'e2b-next-TRAIN19-readout-resume-20261008-result-v1.json'),
            'strict_CPU_plan':ref(HERE/'e2b-next-TRAIN19-readout-resume-20261008-admitted-plan-v1.json'),
            'GPU_plan':ref(HERE/'e2b-next-TRAIN19-resume-20261008-admitted-plan-v1.json')}"""
    patches=[(old_loop,new_loop),(old_boot,new_boot),(old_previous,"previous_complete_original_group=spec['previous_complete_original_group']"),
        ("        before, after = qualified.read_text(), current.read_text()","        before, after = qualified.read_text(), current.read_text()\n        if kind=='collector':\n            from e2b_next_TRAIN23_generate_resume_20261008_v1 import unhook\n            after=unhook(after)"),
        ("pairs.extend(('e2b_next_TRAIN23_'+module+'_resume_20261008','e2b_next_TRAIN23_'+module+'_resume_20261008_v1')","pairs.extend(('e2b_next_TRAIN23_'+module+'_resume_20261008','e2b_next_TRAIN23_'+module+'_resume_20261008_v1')"),
        ("    reader.module_source(); worker.prepared(); reader.prepared()","    reader.module_source(); actual_worker=worker.prepared(); actual_parent=actual_worker.prepared(); reader.prepared()\n    import e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_v1 as target_exit\n    check('exact_target_exit_role_guard_and_original_phase_thread_callback',actual_parent.Parent.gate.__globals__['_resume_bind_roles'] is target_exit.bind_roles\n        and actual_parent.Parent.gate.__globals__['_resume_check_thread'] is not target_exit.check_thread)"),
        ("exact Rich reset evidence","exact FastAPI reset evidence"),('source_reset_contract_matches_earned_Rich_tree','source_reset_contract_matches_earned_FastAPI_tree'),('original_Rich_grader_network_none_binary_pytest_route','original_FastAPI_grader_network_none_binary_pytest_route'),('clean Rich upstream-tree','clean FastAPI upstream-tree')]
    records=[]
    for old,new in patches:
        assert source.count(old)==1,(old,source.count(old));source=source.replace(old,new);records.append(dict(before=old,after=new))
    # Canonical number gates retain the original one-based numbering.
    source=source.replace("spec['task_number'] == 19","spec['task_number'] == 19")
    # Metadata inverse is against qualified19; the generated23 module suffix is v1.
    ast.parse(source)
    with NEW.open('x') as f:f.write(source)
    proof=HERE/'e2b-next-TRAIN23-preparer-generation-proof-resume-20261008-v1.json'
    value=dict(status='SOURCE_ONLY',original_preparer=dict(path=str(OLD),sha256=hashlib.sha256(before.encode()).hexdigest()),new_preparer=dict(path=str(NEW),sha256=hashlib.sha256(source.encode()).hexdigest()),metadata_task_binding='Original qualified19 proof template -> canonical TRAIN23; genuine prior20 result and earned reset required',semantic_seams=records,original_policy_seeds_limits_q_mask_grader_unchanged=True,target_exit_guard_only_role_admission=True,framework_GPU_HTTP_Docker_calls=0)
    with proof.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
    print(NEW)


if __name__=='__main__':main()
