"""Create-only held profile preparation; no actual admission or actor execution."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-grpo-current-native-graph-profile-next-resume-20261011-'
ROOT = HERE.parents[2]

def pin(path):
    raw = path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def build():
    actor_preparation = HERE/'e2b-grpo-private-expand-actor-resume-20261011-preparation-v1.json'
    original_ref = pin(actor_preparation); original = json.loads(actor_preparation.read_bytes())
    actor_sources = {**original['source_sha256'],str(actor_preparation):original_ref['sha256']}
    assert len(actor_sources) == 127
    added_paths = [HERE/(PREFIX + s) for s in ('worker-v1.py','prepare-v1.py','source-proof-v1.py','guide-v1.md')]
    added_paths += [HERE/'e2b-grpo-private-expand-actor-readout-prep-resume-20261011-profile-source-v1.py']
    installed = ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
    added_paths += [installed/p for p in ('vllm/config/profiler.py','vllm/profiler/__init__.py',
                    'vllm/profiler/wrapper.py','vllm/profiler/utils.py','torch/profiler/profiler.py')]
    added = {str(p):pin(p)['sha256'] for p in added_paths}
    assert all(actor_sources[p] == d for p,d in added.items() if p in actor_sources)
    sources = {**actor_sources,**added}
    for p in actor_sources: added.pop(p,None)
    limits = dict(CPU_threads=3,actor_threads=2,parent_threads=1,aggregate_RSS_GiB=50,GPU_added_MiB=30000,
                  original_arm_external_seconds=240,queue_external_seconds=270,raw_trace_bytes=128*2**20,
                  artifact_bytes=256*2**20,source_admission_read_bytes=64*2**20,metadata_read_bytes=8*2**20)
    return dict(schema='e2b_current_native_graph_profile_source_preparation_v1',source_preparation_passed=True,
        dispatch_admitted=False,default_off=True,arm='native',original_actor_preparation=original_ref,
        original_actor_source_sha256=actor_sources,added_profile_source_sha256=added,source_sha256=sources,
        closed_native_actor_readout=pin(HERE/'e2b-grpo-private-expand-actor-closed-readout-resume-20261011-readout-v1.json'),
        limits=limits,profile_configuration=dict(profiler='torch',ignore_frontend=True,delay_iterations=8,max_iterations=16,
            torch_profiler_with_stack=False,torch_profiler_with_flops=False,torch_profiler_with_memory=False,
            torch_profiler_use_gzip=False,torch_profiler_dump_cuda_time_total=False,torch_profiler_record_shapes=True),
        exact_protected_contract='Original exact127 actor plan/source map validated unchanged by actual current_gate; fresh native-only profile source/cost admission is separate',
        profile_root_permit_required_keys=['schema','root_authorized_once','dispatch_admitted','default_off','arm','cost_limits',
            'permit','output','boot_id','UUID','allocated_cores','issued_monotonic_ns','profile_preparation','profile_source_sha256',
            'independent_review','root_source_admission','root_cost','actor_plan','current_actor_authority','fresh_dispatch',
            'performance_qualified','quality_qualified','whole_cycle_qualified','automatic_promotion'],
        future_root_permit=dict(schema='e2b_current_native_graph_profile_root_permit_v1',root_authorized_once=True,
            dispatch_admitted=True,default_off=False,arm='native',cost_limits=limits,
            permit=str(HERE/(PREFIX+'root-permit-v1.json')),
            output=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_grpo_current_native_graph_profile_original_request_resume_20261011_gpu0_v1/worker'),
            boot_id='ROOT_FRESH_BOOT',UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',allocated_cores='ROOT_EXACT_THREE_CORES',
            issued_monotonic_ns='ROOT_FRESH_WITHIN60S_AT_ENTRY',profile_preparation='ROOT_PIN_THIS_PREPARATION',
            profile_source_sha256='ROOT_EXACT_SOURCE_MAP_PLUS_PREPARATION_SELF',
            independent_review='ROOT_PIN_FULL_PUBLISHED_MAP_REVIEW',root_source_admission='ROOT_FRESH_EXTERNAL_SOURCE_CLOSURE',
            root_cost='ROOT_PIN_EXACT_LIMITS_BEFORE_CAPTURE',actor_plan='ROOT_PIN_FRESH_ORIGINAL127_PLAN',
            current_actor_authority='ROOT_PIN_FRESH_ORIGINAL_ACTOR_AUTHORITY',fresh_dispatch='ROOT_EXACT_AUTHORITY_DISPATCH_REF',
            performance_qualified=False,quality_qualified=False,whole_cycle_qualified=False,automatic_promotion=False),
        future_absolute_command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'worker-v1.py')),'--run',
            '--permit',str(HERE/(PREFIX+'root-permit-v1.json')),'--permit-sha','ROOT_EXACT_PERMIT_SHA','--output',
            str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_grpo_current_native_graph_profile_original_request_resume_20261011_gpu0_v1/worker')],
        holds=['fresh root current authority/owner/leases/boot/source/cost/permit and queue','actual installed profiler/native export/calibration',
               'trace/hash/content/correlation/attribution via separate decoder permit','fit and export overshoot','any comparison/numerical/quality/GRPO cycle'],
        artifact_scope='sampled live/end stat caps, no hard allocation/peak/trace-fit claim; failure retains existing original cleanup and partial logs',
        no_actor_service_GPU_framework_payload_header_DSO_execution=True)

if __name__ == '__main__':
    out = HERE/(PREFIX+'preparation-v1.json')
    value = build()
    with out.open('x') as stream: json.dump(value,stream,indent=2,sort_keys=True);stream.write('\n')
    print(json.dumps(pin(out)))
