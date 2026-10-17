import copy
import json

import pytest

import inference_adk_e2b_uni_canary as canary


@pytest.mark.parametrize('change',[None,'seed','memory','eager','backend','UUID','evidence'])
def test_only_native_executor_changes_and_failed_control_stays_binding(tmp_path,change):
    base=dict(overrides=dict(port=1,gpu_memory_utilization=.8,vllm_extra_args=['--seed','42','--enforce-eager']),
              image_id='CPU_fixture',serving_gpu_uuids=['CPU_UUID'],prepared_sources_sha256={},reference_sha256={},
              requests='CPU_fixture',identity_bundle='CPU_fixture',identity_source_sha256='CPU_fixture')
    path=tmp_path/'base.json';path.write_text(json.dumps(base));audit=tmp_path/'closed.json'
    evidence=dict(completed=True,actual_native_worker_UUID_PID_DP_rank_verified=True,completed_responses=6,zero_preemptions=True,
                  native_correct_candidate_incorrect=[dict(repeat=0,index=408),dict(repeat=0,index=85)])
    if change=='evidence':evidence['actual_native_worker_UUID_PID_DP_rank_verified']=False
    audit.write_text(json.dumps(evidence));spec=copy.deepcopy(base);spec['overrides']['port']=2
    spec['overrides']['vllm_extra_args']+=['--distributed-executor-backend','uni']
    spec.update(executor_control_base=str(path),executor_control_base_sha256=canary.sha(path),executor_control_audit=str(audit),executor_control_audit_sha256=canary.sha(audit))
    if change=='seed':spec['overrides']['vllm_extra_args'][1]='0'
    if change=='memory':spec['overrides']['gpu_memory_utilization']=.9
    if change=='eager':spec['overrides']['vllm_extra_args'].remove('--enforce-eager')
    if change=='backend':spec['overrides']['vllm_extra_args'][-1]='mp'
    if change=='UUID':spec['serving_gpu_uuids']=['other']
    prior=copy.deepcopy(spec)
    if change:
        with pytest.raises(ValueError):canary.contract(spec)
    else:canary.contract(spec)
    assert spec==prior
