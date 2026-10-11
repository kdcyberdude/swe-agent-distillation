"""Source/held authority only; no timing or diagnostic record is manufactured."""
import copy
import hashlib
import json
from pathlib import Path
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'
OLD=H/'e2b-grpo-original-K6-native-M2-prep-resume-20261011-preparation-v1.json'
OLD_SHA='fb272f0585f8745a804453019612dbb55bb7ae8e3d335324fff23769b0cb39dc'

def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def build():
    raw=OLD.read_bytes();assert hashlib.sha256(raw).hexdigest()==OLD_SHA
    prep=copy.deepcopy(json.loads(raw));sources=prep['source_sha256']
    for path in [OLD,H/'e2b-grpo-original-K6-native-M2-prep-resume-20261011-proof-v1.json']+[H/(P+s) for s in
        ('provider-v1.py','runtime-v1.py','controller-v1.py','worker-v1.py','assemble-v1.py','prepare-v1.py','proof-v1.py','cost-v1.json','guide-v1.md')]:sources[str(path)]=pin(path)['sha256']
    prep.update(schema='e2b_native_M2_passive_observer_source_preparation_v1',source_count=len(sources),observer_mode='passive_host_metadata',
        diagnostic_source_preparation=pin(OLD),actual_diagnostic_qualification=None)
    prep['root_plan_skeleton'].update(observer_mode='passive_host_metadata',request_schedule=None,diagnostic_prerequisite=None)
    prep['queue_proposal'].update(label='e2b_grpo_original_K6_passive_native_schedule_screen_resume_20261011_gpu0_v1',
        command=[str(H.parents[2]/'benchmarks/.venv/bin/python'),str(H/(P+'worker-v1.py')),'--run','--plan','<exact separately assembled passive plan>',
            '--plan-sha','<SHA>','--output','{output}'])
    prep['root_assembly_template'].update(entry=str(H/(P+'assemble-v1.py')),decision_schema='e2b_native_M2_passive_root_assembly_decision_v1',
        additional_decision_and_dispatch_keys=['diagnostic_prerequisite','request_schedule'],
        diagnostic_schema='e2b_original_K6_native_M2_root_diagnostic_qualification_v1',
        diagnostic_required=['passed','source_review_passed','C0_exit_code','leases_released','owned_cleanup_complete',
            'original_request_pair_only','native_q_RNG_commit_validation_passed','actual_M2_progress_passed',
            'native_sampler_arithmetic_changed','B1_fusion_installed','source_preparation','provider_sha256','request_readout'])
    prep['holds']=['Exact actual root-closed diagnostic M2 qualification plus source/assembly independent reviews',
        'Fresh current identity/owner/port/lease/source root authority and distinct serial or concurrent passive plan',
        'Actual passive original requests/row mapping/commits/API selected-q/cleanup/KV fit',
        'Matched native eager serial/M2 timing and energy; no graph1 or observer diagnostic comparison',
        'Full original K6/tool/reward/genuine learner cycle and training quality; no promotion from this screen']
    prep['measurement_scope']='Passive host metadata sampler wrapper and post-request native API token/q collection; timing includes their residual overhead. No diagnostic contraction FLOPs count as useful work.'
    return prep

if __name__=='__main__':
    with (H/(P+'preparation-v1.json')).open('x') as stream:json.dump(build(),stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
