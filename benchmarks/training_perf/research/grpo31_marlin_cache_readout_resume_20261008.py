"""Default-off independent stdlib readout of one current31B cache diagnostic.

Byte/finite/source/lifetime gates support an affected-operation regression only.
Nested synchronized phase timings are descriptive, not an admitted comparison.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import threading
import time
import e2b_fused_norm_sft_readout_resume_20261008 as retained

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
require, sha = retained.require, retained.stats.sha


def read(path):
    return retained.stats.read(Path(path))
ARMS = ('mirror', 'gpu_only', 'gpu_only_host_input')
STAGES = ('cold', 'warm', 'GPU_evicted', 'other_layer_then_return')
UUID = 'GPU-1738707b-dfa6-96df-839a-a291d4272011'


def pinned(pin):
    require(sha(Path(pin['path'])) == pin['sha256'], 'Pinned preparation changed')
    return read(pin['path'])


def archived(jobpath, job, path):
    digest = job['source_sha256'][path]
    source = jobpath / 'sources' / digest
    require(sha(source) == digest, 'Archived executed source differs')
    return read(source), digest


def timing(value):
    require(set(value) == {'synchronized_wall_ms', 'CUDA_event_ms'}
        and all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in value.values()), 'Invalid diagnostic interval')
    return value


def case_contract(case, index, plan, controls):
    kind = plan['kinds'][index // 12]; arm = ARMS[index % 12 // 4]; stage_index = index % 4; stage = STAGES[stage_index]
    n = 20480 if kind == 'qkv' else 43008; packed_bytes = n * 5376 * 9 // 16
    require((case['kind'], case['arm'], case['stage']) == (kind, arm, stage), 'Fixed24-case ordering differs')
    require(case['input_shape'] == [1, 1024, 5376] and case['input_stride'] == [1024*5376,5376,1]
        and case['group_shape'] == [n, 5376] and case['full_output_shape'] == [1,1024,n], 'Original1024-row geometry differs')
    prefix = 'model.language_model.layers.5.'
    stems = [prefix+x for x in (('self_attn.q_proj','self_attn.k_proj','self_attn.k_proj')
        if kind == 'qkv' else ('mlp.gate_proj','mlp.up_proj'))]
    key = '5.' + kind
    require(case['group_stems'] == stems and case['full_output_bytes_exact_to_default_cold'] is True
        and case['full_output_sha256'] == controls[key]['output_sha256']
        and case['prepared_q_scales_sha256'] == controls[key]['prepared']
        and len(case['prepared_q_scales_sha256']) == 2
        and all(isinstance(x,str) and len(x)==64 for x in case['prepared_q_scales_sha256']), 'Full represented output/packed proof differs')
    before, after = case['cache_before'], case['cache_after']
    require(after['native_forward_calls'] == stage_index+1 and after['native_repack_calls'] == (1,1,2,4)[stage_index]
        and after['native_forward_calls'] == before['native_forward_calls']+1, 'Current native call/repack coverage differs')
    # Current _current_layer clears prepared CPU mirrors when GPU cache is None.
    # Consequently GPU-only eviction repacks in EVERY arm; input-layout cache
    # alone survives that same-layer GPU release.
    require(after['GPU_current_layer_bytes'] == packed_bytes and after['GPU_peak_layer_bytes'] == packed_bytes
        and after['GPU_projection_entries'] == 1 and after['GPU_active_layers'] == {'0':5}
        and after['GPU_layer_transitions'] == (0,0,0,2)[stage_index]
        and after['CPU_limit_bytes'] == after['GPU_layer_limit_bytes'] == 306561024,
        'Current one-layer GPU cache differs')
    require(after['CPU_cache_scope'] == 'one_current_layer' and after['CPU_input_layout_scope'] == 'one_current_layer'
        and after['CPU_prepared_mirror_enabled'] is (arm=='mirror')
        and after['CPU_input_layout_cache_enabled'] is (arm=='gpu_only_host_input'), 'Before-use cache recipe differs')
    require(after['CPU_prepared_bytes'] == (packed_bytes if arm=='mirror' else 0)
        and after['CPU_peak_prepared_bytes'] == (packed_bytes if arm=='mirror' else 0)
        and after['CPU_projection_entries'] == (1 if arm=='mirror' else 0)
        and after['CPU_layer_evictions'] == ((0,0,1,3)[stage_index] if arm=='mirror' else 0), 'Current mirror lifecycle differs')
    if arm=='gpu_only_host_input':
        require(after['CPU_input_layout_bytes'] == after['CPU_input_peak_layout_bytes'] == packed_bytes
            and after['CPU_input_layout_entries'] == 1 and after['CPU_input_layout_layer'] == 5
            and after['CPU_input_layout_hits'] == (0,0,1,1)[stage_index]
            and after['CPU_input_layout_misses'] == (1,1,1,3)[stage_index]
            and after['CPU_input_layer_evictions'] == (0,0,0,2)[stage_index], 'Input-layout cache hit/eviction semantics differ')
    else:
        require(all(after[x]==0 for x in ('CPU_input_layout_bytes','CPU_input_peak_layout_bytes','CPU_input_layout_entries',
            'CPU_input_layout_hits','CPU_input_layout_misses','CPU_input_layer_evictions'))
            and after['CPU_input_layout_layer'] is None, 'Disabled input cache retained data')
    require(after['no_CPU_mirror_device_index'] == (None if arm=='mirror' else 0), 'Rank device binding differs')
    if stage=='GPU_evicted':require(before['GPU_current_layer_bytes']==0, 'GPU eviction absent')
    if stage=='other_layer_then_return':
        require(before['GPU_active_layers']=={'0':0} and before['native_repack_calls']==3, 'Other-layer transition absent')
        timing(case['transition_complete'])
    else:require(case['transition_complete'] is None, 'Unexpected other-layer phase')
    subcalls = case['preparation_subcalls']
    require(len(subcalls)==1 and subcalls[0]['layer']==5 and subcalls[0]['group_shape']==[n,5376]
        and subcalls[0]['before']==before
        and subcalls[0]['after']['native_repack_calls']==after['native_repack_calls'], 'Unique source preparation interval missing')
    sub = timing({key:subcalls[0][key] for key in ('synchronized_wall_ms','CUDA_event_ms')}); complete=timing(case['complete_forward'])
    require(complete['synchronized_wall_ms'] >= sub['synchronized_wall_ms'], 'Nested complete/preparation interval inconsistent')
    return {'kind':kind,'arm':arm,'stage':stage,'complete_forward':complete,'preparation_subcall':sub,
        'other_layer_transition':case['transition_complete'],'prepared_logical_bytes':packed_bytes,
        'diagnostic_unattributed_wall_ms':complete['synchronized_wall_ms']-sub['synchronized_wall_ms']}


def analyze(prespec):
    jobpath=Path(prespec['job']);manifest=pinned(prespec['manifest']);preparation=pinned(prespec['preparation'])
    job, launch, receipt, result = [read(jobpath/name) for name in ('job.json','launch.json','receipt.json','worker/result.json')]
    require(jobpath.name==job['label']==receipt['label']==manifest['label'] and all(job[key]==value for key,value in manifest.items()),
        'Exact diagnostic manifest/job differs')
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=180, 'Incomplete/cost/resource-failed diagnostic')
    actual=[value.replace('{output}',str(jobpath/'worker')) for value in job['command']]
    require(receipt['command']==launch['command']==actual and receipt['gpus']==launch['gpus']==job['gpus']==[5]
        and job['kind']=='diagnostic' and job['diagnostic_timing'] is True and job['environment']=={}
        and job['cpu_threads']==job['worker_threads']==2 and job['max_ram_gib']==16
        and job['timeout_seconds']==180 and job['max_gpu_memory_mib']=={'5':8192}, 'Exact actual diagnostic resources/argv differ')
    require(launch['source_sha256']==job['source_sha256'] and launch['uuids']==[UUID]
        and launch['environment']['CUDA_VISIBLE_DEVICES']==UUID and len(set(launch['cores']))==len(launch['cores'])==2,
        'Executed source/allocation identity differs')
    plan_path=prespec['admitted_plan']['path'];plan,digest=archived(jobpath,job,plan_path)
    require(digest==prespec['admitted_plan']['sha256'] and plan['dispatch_admitted'] is True and plan['default_off'] is False
        and set(plan)-set(preparation)=={'root_source_admission'}
        and plan['root_source_admission']==prespec['root_source_admission'], 'Explicit v2 source admission differs')
    for key,value in preparation.items():
        if key not in ('dispatch_admitted','default_off','source_sha256'):require(plan[key]==value,'Protected cache preparation changed: '+key)
    require(all(plan['source_sha256'].get(path)==value for path,value in preparation['source_sha256'].items())
        and job['source_sha256']==dict(plan['source_sha256'],**{plan_path:digest})
        and plan['source_sha256'][plan['worker']]==plan['worker_sha256'], 'Exact executed v2 closure differs')
    for path,expected in job['source_sha256'].items():
        require(sha(jobpath/'sources'/expected)==expected,'Archived source digest differs: '+path)
    _, peer_sha=archived(jobpath,job,plan['root_source_admission']['path'])
    require(peer_sha==plan['root_source_admission']['sha256'],'Root source review pin differs')
    executed=read(jobpath/'worker/executed-plan.json');require(executed==plan,'Worker executed plan differs')
    require(job['command']==[str(ROOT/'benchmarks/.venv/bin/python'),plan['worker'],'--run','--plan',plan_path,'--output','{output}'],
        'Original diagnostic worker argv differs')
    require(result['schema']=='grpo31_current_marlin_cache_diagnostic_v1' and result['status']=='CURRENT_SOURCE_CACHE_DIAGNOSTIC_COMPLETED'
        and result['plan_sha256']==digest and result['worker_sha256']==plan['worker_sha256']
        and result['physical_GPU']==5 and result['UUID']==UUID and result['GPU_capability']==[12,0]
        and result['source_sha256']==plan['source_sha256'] and result['diagnostic_timing'] is True
        and result['all24_full_output_and_prepared_bytes_exact'] is True and len(result['cases'])==24,
        'Completed output/source/board proof differs')
    for key in ('full_model_loaded','policy_density_qualified','whole_cycle_measured','training_quality_qualified',
        'performance_comparison_admitted','automatic_promotion','hardware_limit_proven'):require(result[key] is False,'Diagnostic scope promoted')
    require(result['optimizer_steps']==result['new_rollouts']==0,'Unexpected training/rollout')
    resources=result['resources']
    require(resources['CPU_affinity']==launch['cores'] and resources['torch_threads']==2
        and 0<resources['wall_seconds']<=160 and 0<resources['peak_RSS_bytes']<=16*1024**3
        and 0<resources['peak_allocated_GPU_bytes']<=6*1024**3
        and resources['peak_allocated_GPU_bytes']<=resources['peak_reserved_GPU_bytes']<=8*1024**3, 'Worker cost/resource cap differs')
    proof=result['control_proof'];proofpath=jobpath/'worker/native-control.safetensors'
    require(proof['path']==str(proofpath) and proof['sha256']==sha(proofpath),'Native proof output identity differs')
    header,steps=retained.joint.tensor_file(proofpath)
    require(set(header)==set(proof['tensors'])=={'5.qkv','5.gate_up'} and steps=={},'Unexpected control proof inventory')
    payloads=retained.tensor_payload_hashes(proofpath,header)
    for key,n in (('5.qkv',20480),('5.gate_up',43008)):
        require(header[key]['dtype']=='BF16' and header[key]['shape']==[1,1024,n]
            and payloads[key]==proof['tensors'][key]['output_sha256'], 'Native finite represented payload hash/shape differs')
    phases=[case_contract(case,index,plan,proof['tensors']) for index,case in enumerate(result['cases'])]
    for kind in plan['kinds']:
        values=[case for case in result['cases'] if case['kind']==kind]
        require(len({case['input_sha256'] for case in values})==1 and len({case['full_output_sha256'] for case in values})==1,
            'Same represented operand/output changed across arm/stage')
    return {'schema':'grpo31_current_marlin_cache_independent_readout_v1','status':'CURRENT_SOURCE_CACHE_STAGE_BYTE_AND_RESOURCE_GATES_PASS',
        'created_utc':datetime.now(timezone.utc).isoformat(),'all24_output_prepared_bytes_source_stage_finite_resource_gates_pass':True,
        'eligible_for_current_original_fullcall_cache_regression_preparation':True,'automatic_promotion':False,
        'policy_density_qualified':False,'training_quality_qualified':False,'whole_cycle_measured':False,
        'performance_comparison_admitted':False,'hardware_limit_proven':False,'job':str(jobpath),'GPU_UUID':UUID,'GPU_capability':[12,0],
        'worker_resources':resources,'phase_diagnostics':phases,'raw_cases':result['cases'],'native_proof':proof,
        'evidence_sha256':{str(jobpath/name):sha(jobpath/name) for name in ('job.json','launch.json','receipt.json','worker/result.json','worker/executed-plan.json','worker/native-control.safetensors')},
        'limits':['Retained genuine learner norm rows repeat to M1024; not original full hidden trajectory/actor decode or all-action density.',
            'Current mirror GPUeviction repacks because _current_layer clears CPUprepared mirror when GPUcache absent; hostinputlayout survives same-layer release only.',
            'Synchronized nested observer stages are diagnostic only and include instrumentation; concurrent host/PCIe/thermal activity prevents admitted speed comparison.',
            'Complete interval includes preparation subcall: never sum inclusive wall/event intervals; residual wall is unattributed, not native GEMM time.',
            'Harness transition assignment retains other-layer prepared tuple outside native dictionary cache; measured peak includes this observer-held data, not a production one-layer peak.',
            'Logical q/scales bytes and cache counters are not actual DRAM/PCIe traffic or physical utilization.',
            'Same-source native byte equality qualifies these cache stages only; original surrogate derivative/objective and quality/whole-cycle gates remain separate.']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print(json.dumps({'status':'prepared_only','GPU_calls':0,'payload_reads':0,'framework_imports':[]}));return
    require(args.plan and args.output and not args.output.exists(),'Fresh sealed CPU readout/output required')
    plan=read(args.plan);require(plan['schema']=='grpo31_current_marlin_cache_readout_preparation_v1'
        and plan['dispatch_admitted'] is True and sha(Path(__file__))==plan['reader_sha256'],'Readout not root-admitted')
    for path,digest in plan['source_sha256'].items():require(sha(Path(path))==digest,'Frozen reader source changed')
    os.environ['CUDA_VISIBLE_DEVICES']='';os.sched_setaffinity(0,{46,47});began=time.monotonic();done=threading.Event()
    def guard():
        while not done.wait(.1):
            if time.monotonic()-began>110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>2*1024**3:os._exit(86)
    watcher=threading.Thread(target=guard,daemon=True);watcher.start()
    result=analyze(plan);done.set();watcher.join(timeout=1)
    require('torch'not in sys.modules and'numpy'not in sys.modules,'Framework entered stdlib readout')
    result['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,'framework_imports':[]}
    result['reader_plan_sha256']=sha(args.plan)
    with args.output.open('x')as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':result['status'],'output':str(args.output),'CPU_resources':result['CPU_resources']}))


if __name__=='__main__':main()
