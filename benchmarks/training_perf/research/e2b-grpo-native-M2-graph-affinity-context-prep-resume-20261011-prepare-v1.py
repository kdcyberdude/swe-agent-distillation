"""Held source preparation; inherited graph2 numerical/cohort fields unchanged."""
import copy
import hashlib
import json
from pathlib import Path
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-graph-affinity-context-prep-resume-20261011-'
G='e2b-grpo-native-M2-graph-prep-resume-20261011-'

def ref(path):
    raw=path.read_bytes();assert 0<len(raw)<=2**21
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def build():
    path=H/(G+'preparation-v1.json');prior=ref(path)
    assert prior['sha256']=='9f96eeb20d2e6a0f54fee44db427a74006e247039a85fa38f8543b47c8640136'
    prep=copy.deepcopy(json.loads(path.read_bytes()))
    own={name:ref(H/(P+name)) for name in ('worker-v1.py','assemble-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md')}
    source={**prep['source_sha256'],prior['path']:prior['sha256'],**{r['path']:r['sha256'] for r in own.values()}}
    predecessors=[H/'e2b-grpo-native-M2-graph-assembly-resume-20261011-assemble-v1.py',
        H/'e2b-grpo-native-M2-graph-assembly-resume-20261011-proof-v1.py',
        H/'e2b-grpo-native-M2-graph-root-review-resume-20261011-issue-v1.py',
        H/'e2b-grpo-native-M2-passive-root-resume-20261011-issue-v2.py']
    for p in predecessors:r=ref(p);source[r['path']]=r['sha256']
    prep.update(owned=own,source_sha256=source,source_count=len(source),source_preparation_predecessor=prior,
        dispatch_allowed=False,actual_affinity_context_earned=False,affinity_policy_relaxed=False,
        affinity_failure_contract=dict(filename='affinity-failure-context.json',bytes_max=16384,once_only=True,
            roles=['coordinator_thread','owned_actor_thread'],PID_TID_start_ticks=True,
            allowed_observed_masks=True,stage_status_and_stack=True,unchanged_primary_rejection=True,
            process_stat_bytes_max=4096,diagnostic_only=True),
        remaining_holds=['Independent focused source/assembly review','Fresh root identity/owner/lease/source/cost/port authority',
            'One bounded graph2 concurrent rerun to locate the rejecting thread; all native math/cohort/caps unchanged',
            'Actual graph/M2/q/RNG/cleanup and any performance/numerical/full-cycle qualification'])
    prep['queue_proposal']['command'][1]=str(H/(P+'worker-v1.py'))
    prep['queue_proposal']['label']='e2b_grpo_original_K6_native_graph2_affinity_context_concurrent_resume_20261011_gpu0_v1'
    prep['root_assembly_template'].update(status='HELD_FRESH_ROOT_REVIEW_AUTHORITY_REQUIRED',inherited_provider=str(H/(P+'assemble-v1.py')))
    return prep

if __name__=='__main__':print('DEFAULT_OFF_AFFINITY_CONTEXT_SOURCE_PREPARATION')
