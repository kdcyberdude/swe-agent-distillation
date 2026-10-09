"""Default-off CPU qualification of the actual atomic warm-cache loader pair."""
import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

import analyze_sft_quality_pair_v2 as stats
import sft31_row_only_cached6_pair_rank_resume_20261009_v1 as gpu

HERE, ROOT, require, read, sha, write = gpu.HERE, gpu.ROOT, gpu.require, gpu.read, gpu.sha, gpu.write
STEM = 'sft31-row-only-cached6-pair-readout-resume-20261009-'
VERSION = 'v2'
PREP, BOUND, AP = (HERE/(STEM+x+'-'+VERSION+'.json') for x in ('preparation','bound-preparation','admitted-plan'))
RESULT = HERE/(STEM+'result-'+VERSION+'.json')
PAIR = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_row_only_cached6_matched_pair_resume_20261009_v1'
ARMS = ('candidate','control')
IDENTITY = ('workload','measurement_scope','model','model_config_sha256','world_size','uuids','lora_rank','lora_alpha',
            'precision','attention','activation_storage','checkpoint_cache','native_prepared_cache','native_host_input_cache',
            'softmax','assignment','example_order','inputs_sha256','input_helper_sha256','checkpoint_header_sha256','checkpoint_bytes','torch','transformers')


def adapter(function, before, after):
    source = inspect.getsource(function)
    require(source.count(before)==1, 'Unique storage-layout adapter seam')
    changed = source.replace(before,after,1)
    require(changed.replace(after,before,1)==source, 'Full statistical helper source inverse')
    namespace = dict(function.__globals__)
    exec(compile(changed,__file__+':storage_layout_only','exec'),namespace)
    return namespace[function.__name__]


protocol = adapter(stats.derive_protocol, 'item["path"] / "sources"', 'item["archive_root"] / "sources"')
export = adapter(stats.verify_export, 'item["path"]/"worker"', 'item["worker_path"]')


def closed(receipt, *, label=None):
    require(receipt.get('exit_code')==0 and receipt.get('timed_out') is False and not receipt.get('resource_violation')
            and receipt.get('reason')=='completed' and receipt.get('finished_utc') and 0<receipt.get('wall_seconds',0)<=2700,
            'Actual normally closed outer receipt required')
    if label is not None: require(receipt['label']==label and receipt['gpus']==list(range(6)), 'Exact actual outer receipt allocation')


def outer(binding):
    require(set(binding)=={'job','admitted_plan','manifest'} and Path(binding['job'])==PAIR
            and Path(binding['admitted_plan'])==gpu.AP, 'Exact prospective atomic GPU job/AP')
    plan = gpu.admission(gpu.AP)
    job, launch, receipt = [read(PAIR/n) for n in ('job.json','launch.json','receipt.json')]
    manifest = Path(binding['manifest'])
    require(job==read(manifest) and sha(PAIR/'job.json')==launch['job_sha256'], 'Actual MF/job/launch binding')
    require(job['source_sha256']==launch['source_sha256']=={**plan['source_sha256'],str(gpu.AP):sha(gpu.AP)}, 'Actual outer source closure')
    for name,digest in job['source_sha256'].items():
        require(sha(name)==sha(PAIR/'sources'/digest)==digest, 'Current and archived actual source pin: '+name)
    command = [x.replace('{output}',str(PAIR/'worker')) for x in job['command']]
    require(launch['command']==receipt['command']==command and job['label']==plan['job_label']
            and job['kind']=='performance' and job['diagnostic_timing'] is False and job['gpus']==launch['gpus']==list(range(6))
            and launch['uuids']==plan['GPU_UUIDs'] and job['cpu_threads']==24 and job['worker_threads']==4
            and job['max_ram_gib']==208 and job['timeout_seconds']==2700 and job['max_gpu_memory_mib']==plan['budget']['GPU_memory_MiB']
            and job['default_off'] is False and job['dispatch_allowed'] is True and job.get('hold_reason') is None,
            'Exact all-six outer launch/resource/admission contract')
    require(launch['environment']['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
            and all(launch['environment'][k]=='4' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
            and len(launch['cores'])==24, 'Exact original CPU/math/GPU environment')
    closed(receipt,label=plan['job_label'])
    summary=read(PAIR/'worker/result.json')
    require(summary['status']=='MATCHED_WARM_CHECKPOINT_CACHED6_LOADER_ONLY_PAIR_COMPLETED_PENDING_CPU_QUALIFICATION'
            and summary['order']==list(ARMS) and summary['both_checkpoint_residency_verified'] is True
            and summary['same_six_update_schedule'] is True and summary['FSDP_owner_optimization'] is False
            and summary['training_quality_qualified'] is summary['performance_promotion'] is summary['physics_ceiling'] is False
            and 0<summary['controller_seconds']<=2620 and 0<summary['peak_tree_RSS_bytes']<=208*2**30
            and all(0<=summary['peak_board_increment_MiB'][str(i)]<=plan['budget']['GPU_memory_MiB'][str(i)] for i in range(6)),
            'Actual complete pair result and retained resource counters')
    return plan,job,launch,receipt,summary


def conditioning(value, plan):
    require(set(value)=={'before','after','bytes_read','wall_seconds','scope'} and value['bytes_read']==plan['checkpoint_identity']['bytes']
            and 0<value['wall_seconds']<=60 and value['after']['all_pages_resident'] is True
            and value['after']['bytes']==plan['checkpoint_identity']['bytes']
            and value['after']['resident_pages']==value['after']['pages'], 'Actual immutable fully resident warm-cache conditioning')


def witness(value, boot, inner, launch, plan, rank):
    wanted={str(ROOT/'grpo_workstation_lab/orchestration/lease.lock'):'READ',
            **{str(ROOT/'grpo_workstation_lab/orchestration/gpu-leases'/f'{u}.lock'):'WRITE' for u in plan['GPU_UUIDs']}}
    require(value['schema']=='e2b_queue_ancestor_lease_witness_v1' and value['source_closure_exact'] is True
            and value['launch_PID']==inner['pid'] and value['rank_PID']==boot['pid'] and value['boot_id']==inner['boot_id']==launch['boot_id']
            and value['conflict_probes_blocked']==7 and value['duplicate_lease_acquisition'] is False
            and set(value['lease_descriptors'])==set(wanted)
            and all(v['mode']==wanted[p] and 'FLOCK' in v['lock'] and v['mode'] in v['lock'].split() for p,v in value['lease_descriptors'].items()),
            'Actual seven canonical direct-ancestor lease witness')
    chain=value['ancestry'];require(chain[0]['pid']==boot['pid'] and chain[0]['ppid']==inner['pid']
            and chain[0]['start_ticks']==boot['proc_start_ticks'] and chain[0]['pgrp']==chain[0]['session']==boot['pgid']==boot['pid']
            and any(r['pid']==inner['pid'] and r['ppid']==launch['pid'] and r['start_ticks']==value['launch_start_ticks'] for r in chain),
            'Retained direct torchrun rank ancestry belongs to actual outer controller')
    require(value['outer_launch_sha256']==sha(PAIR/'launch.json') and value['outer_job_sha256']==sha(PAIR/'job.json')
            and value['inner_launch_sha256']==sha(Path(inner['command'][-1])/'launch.json'), 'Exact witness metadata SHA joins')
    interpreter=Path(inner['command'][0]).open().readline().strip().removeprefix('#!')
    require(value['launch_argv']==[interpreter,*inner['command']], 'Exact retained torchrun shebang/argv witness')


def child(arm, plan, job, launch):
    require(arm in ARMS, 'Exact declared child arm')
    path=PAIR/'worker'/arm
    inner, receipt, config, warm, result, quality = [read(path/n) for n in ('launch.json','receipt.json','config.json','checkpoint-conditioning.json','result.json','quality.json')]
    command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(HERE/'sft31_row_only_cached6_pair_rank_resume_20261009_v1.py'),
             '--run','--plan',str(gpu.AP),'--mode',arm,'--output',str(path)]
    require(inner['command']==receipt['command']==command and inner['controller_pid']==launch['pid'] and inner['cores']==launch['cores']
            and inner['uuids']==plan['GPU_UUIDs'] and inner['outer_plan_sha256']==receipt['plan_SHA256']==sha(gpu.AP)
            and config['mode']==receipt['mode']==arm and config['outer_job']==str(PAIR) and config['outer_plan_sha256']==sha(gpu.AP)
            and config['uuids']==plan['GPU_UUIDs'] and receipt['exit_code']==0 and 0<receipt['whole_child_wall_seconds']<=1235,
            'Exact completed original child arm/argv/controller')
    require(receipt['started_utc']==inner['started_utc'] and receipt['checkpoint_conditioning']==warm
            and datetime.fromisoformat(receipt['finished_utc'])>datetime.fromisoformat(receipt['started_utc']), 'Actual child receipt clocks/conditioning')
    conditioning(warm,plan)
    require(result['world_size']==6 and result['uuids']==plan['GPU_UUIDs'] and result['trajectory'] is result['full_adapter_export'] is True
            and result['diagnostic_timing'] is False and result['profiled_repetition'] is None
            and result['native_prepared_cache']=='gpu_only' and result['native_host_input_cache']=='layer'
            and quality==result['heldout_quality'] and set(quality)=={'initial','update6'}
            and all(q['inputs_sha256']==plan['original_quality_policy']['fixture_sha256'] for q in quality.values()), 'Original complete native cached6 and fresh heldout score')
    actual=[x.replace('{output}',str(path)) for x in plan['worker_arguments_by_arm'][arm]]
    item={'path':PAIR,'archive_root':PAIR,'worker_path':path,'job':{**job,'command':actual},'result':result,'quality':quality}
    verified_protocol=protocol(item);state_proofs=export(item);stats.verify_quality(quality)
    training=read(PAIR/'sources'/job['source_sha256'][stats.argument(actual,'inputs')])
    heldout=read(PAIR/'sources'/job['source_sha256'][stats.argument(actual,'quality-inputs')])
    require(all(not {e['source'][key] for batch in training['batches'] for e in batch['examples']}
                & {e['source'][key] for e in heldout['examples']} for key in ('instance_id','repo')), 'Archived heldout tasks/repositories never train')
    runtimes=[]
    for rank in range(6):
        startup, runtime, boot = [read(path/n) for n in (f'lease-startup-rank{rank}.json',f'packed-retention-rank{rank}.json',f'rank{rank}.boot.json')]
        require(runtime['mode']==startup['mode']==arm and runtime['rank']==startup['rank']==boot['rank']==rank
                and runtime['completed'] is True and runtime['endpoint_updates']==startup['endpoint_updates']==6
                and runtime['entry_sha256']==startup['entry_sha256']==sha(gpu.__file__) and runtime['plan_sha256']==startup['plan_sha256']==sha(gpu.AP)
                and runtime['source_sha256']==plan['source_sha256'] and runtime['stats'] is None
                and runtime['original_native_methods_restored'] is runtime['fresh_initial_and_final_NLL'] is True
                and runtime['final_flags']==[False]*5 and runtime['Torch_threads']==4
                and runtime['original_native_final_cache']['GPU_peak_layer_bytes']<=306561024
                and runtime['actual_UUID'].removeprefix('GPU-').lower()==plan['GPU_UUIDs'][rank].removeprefix('GPU-').lower()
                and runtime['allocator_cap_bytes']==(plan['budget']['GPU_memory_MiB'][str(rank)]-1024)*2**20
                and 0<runtime['peak_reserved_bytes']<=runtime['allocator_cap_bytes'] and 0<runtime['peak_RSS_bytes']<=208*2**30,
                'Exact six-rank original cache/math/allocator/restoration contract')
        expected=Path(plan['selected_worker_snapshot']).read_text()
        if arm=='candidate': expected=gpu.initializer_only_source(expected)
        require(runtime['executed_SFT_source_sha256']==hashlib.sha256(expected.encode()).hexdigest()
                and runtime['original_selected_control_source_exact'] is (arm=='control'), 'Actual executed source initializer-only inverse')
        require(runtime['queue_ancestor_lease_witness']==startup['queue_ancestor_lease_witness'] and boot['token']==config['token'], 'Actual runtime/startup/boot identity')
        witness(runtime['queue_ancestor_lease_witness'],boot,inner,launch,plan,rank)
        if arm=='candidate':
            initialized=read(path/f'row-only-initializer-rank{rank}.json')
            require(initialized['initializer_only'] is True and initialized['managed_frozen_projections']==410 and initialized['seed']==7
                    and initialized['earned_full_state_proof']==plan['earned_initializer_state_proof']
                    and initialized['loader_source_sha256']==plan['source_sha256'][str(HERE/'sft31_row_first_loader_facade_resume_20261009_v1.py')], 'Actual row-only initializer preserved410 owners/seed/state proof')
        state=read(path/f'rank{rank}.training-state.json');header,_=stats.safetensors_header(path/f'rank{rank}.gradients.safetensors')
        require(len(state['parameter_names'])==220 and len(state['tensors'])==880 and set(header)=={f'parameter_{i}' for i in range(220)}
                and all(header[f'parameter_{i}']['shape']==state['tensors'][f'parameter_{i}']['local_shape']
                        and {'BF16':'torch.bfloat16','F32':'torch.float32'}[header[f'parameter_{i}']['dtype']]==state['tensors'][f'parameter_{i}']['dtype'] for i in range(220)), 'Full original adapter/Adam/gradient coverage')
        require(read(path/f'rank{rank}.json')['rows']==result['per_rank'][rank]['rows'], 'Rank rows and aggregate retained result agree')
        runtimes.append(runtime)
    require(len({r['queue_ancestor_lease_witness']['rank_PID'] for r in runtimes})==6
            and len({r['queue_ancestor_lease_witness']['launch_PID'] for r in runtimes})==1
            and all(r['queue_ancestor_lease_witness']['lease_descriptors']==runtimes[0]['queue_ancestor_lease_witness']['lease_descriptors'] for r in runtimes), 'One direct six-rank lease owner per arm')
    return dict(result=result,quality=quality,receipt=receipt,protocol=verified_protocol,exports=state_proofs,runtimes=runtimes)


def quality_pair(a,b):
    bound=stats.bootstrap(a['per_repo'],b['per_repo'],samples=10000,seed=7);delta=b['nll']-a['nll']
    return dict(delta_nats_per_token=delta,repo_bootstrap=bound,original95_pass=delta<=.01 and bound['upper95_nats_per_token']<=.01)


def analyze(binding, host_work):
    plan,job,launch,receipt,summary=outer(binding)
    items={a:child(a,plan,job,launch) for a in ARMS}
    require(summary['arm_receipts']==[items[a]['receipt'] for a in ARMS], 'Outer and actual child receipts agree')
    require(datetime.fromisoformat(items['candidate']['receipt']['finished_utc'])<=datetime.fromisoformat(items['control']['receipt']['started_utc']), 'Atomic ordered nonoverlapping comparison')
    policy=plan['original_quality_policy'];require(policy['margin_nats_per_token']==.01 and policy['paired_repository_bootstrap']==read(gpu.PREP)['original_quality_policy']['paired_repository_bootstrap'], 'Unchanged prespecified original95/.01 gate')
    historical=read(plan['historical_selected6_reference']['quality']['path']);historical_result=read(plan['historical_selected6_reference']['result']['path'])
    for value in plan['historical_selected6_reference'].values():require(sha(value['path'])==value['sha256'], 'Original historical metadata pin')
    stats.verify_quality(historical)
    require(historical==historical_result['heldout_quality'] and read(plan['historical_selected6_reference']['receipt']['path'])['exit_code']==0, 'Original retained historical selected6 reference')
    for arm,item in items.items():
        require(all(item['result'][k]==historical_result[k] for k in IDENTITY if k not in ('measurement_scope','uuids'))
                and [r['initial_adapter_sha256'] for r in item['result']['per_rank']]==[r['initial_adapter_sha256'] for r in historical_result['per_rank']], 'Original represented initialization/objective/math identity')
    a,b=[items[x]['result'] for x in ('control','candidate')]
    require(all(a[k]==b[k] for k in IDENTITY) and items['control']['protocol']==items['candidate']['protocol'], 'Matching original6 objective/masks/hardware/quality cohort')
    comparisons={'fresh_control_vs_historical':quality_pair(historical['update6']['score'],items['control']['quality']['update6']['score']),
                 'candidate_vs_fresh_control':quality_pair(items['control']['quality']['update6']['score'],items['candidate']['quality']['update6']['score']),
                 'candidate_vs_historical':quality_pair(historical['update6']['score'],items['candidate']['quality']['update6']['score'])}
    passed=all(x['original95_pass'] for x in comparisons.values())
    worker_bytes=sum(p.stat().st_size for p in (PAIR/'worker').rglob('*') if p.is_file())
    total_bytes=sum(p.stat().st_size for p in PAIR.rglob('*') if p.is_file())
    require(worker_bytes<=2*2**30, 'Actual final worker artifact highwater2GiB')
    loops={a:items[a]['result']['measured_loop'] for a in ARMS}
    require(all(x['updates']==6 and x['input_tokens']==58910 and x['target_tokens']==2365 for x in loops.values()), 'Exact comparable original6 denominators')
    whole={a:items[a]['receipt']['whole_child_wall_seconds'] for a in ARMS}
    require(set(host_work)=={'path','sha256'} and sha(host_work['path'])==host_work['sha256'], 'Pinned root concurrent-host-work assessment required')
    contention=read(host_work['path'])
    return dict(schema='sft31_loader_only_matched_original_cached6_readout_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        status='PILOT_NLL_NONINFERIORITY_SUPPORTED' if passed else 'QUALITY_FAILED_ORIGINAL95_MARGIN_RETAINED',
        quality_qualified=passed,training_quality_qualified=passed,numerical_qualified=False,broader_quality_qualified=False,
        performance_qualified=False,performance_qualification_status='PROVISIONAL_REQUIRES_ROOT_HOST_CONTENTION_ASSESSMENT',
        concurrent_host_work=dict(evidence=host_work,assessment=contention,scope='Known host work is retained; no measured duration is mechanically subtracted. Exclusive GPU lease alone does not establish isolated whole-job attribution.'),
        initializer_exact_state_proof_reused=plan['earned_initializer_state_proof'],automatic_promotion=False,physics_limit=False,
        operation=binding,arms={a:dict(job=str(PAIR),worker=str(PAIR/'worker'/a),receipt=items[a]['receipt']) for a in ARMS},
        performance={a:loops[a] for a in ('control','candidate')},actual_whole_queue_wall=whole,
        whole_child_wall_seconds=whole,outer_pair_wall_seconds=receipt['wall_seconds'],outer_pair_receipt=receipt,
        checkpoint_conditioning={a:items[a]['receipt']['checkpoint_conditioning'] for a in ARMS},
        complete_child_board_energy={a:items[a]['receipt']['complete_child_board_energy'] for a in ARMS},
        stage_energy={a:stats.stage_energy(items[a]['result'],items[a]['quality']) for a in ARMS},
        improvement=dict(loop_throughput_pct=100*(loops['candidate']['input_tokens_per_second']/loops['control']['input_tokens_per_second']-1),
                         whole_child_time_reduction_pct=100*(1-whole['candidate']/whole['control']),
                         loop_energy_reduction_pct=100*(1-loops['candidate']['joules']/loops['control']['joules']) if all(x['joules'] is not None for x in loops.values()) else None),
        original95_quality_comparisons=comparisons,original_protocol=items['control']['protocol'],
        initial_NLL={a:items[a]['quality']['initial']['score']['nll'] for a in ARMS},full_export_proofs={a:items[a]['exports'] for a in ARMS},
        initial_adapter_identity_verified=True,heldout_never_trained=True,
        equivalent_quality_observation=stats.observed_target(items['control']['quality']['initial']['score']['nll'],items['control']['quality']['update6']['score']['nll'],
            items['candidate']['quality']['update6']['score']['nll'],.01,loops['control'],loops['candidate'],candidate_initial=items['candidate']['quality']['initial']['score']['nll']),
        final_artifact_highwater=dict(worker_bytes=worker_bytes,whole_job_directory_bytes=total_bytes,source_archive_bytes=sum(p.stat().st_size for p in (PAIR/'sources').iterdir() if p.is_file()),
                                     scope='Final completed directory measurement, not runtime maximum; source archive and outer logs/receipts included separately from2GiB worker cap.'),
        limits='One candidate-first/control-second warm-checkpoint six-update pair. Comparable fresh baseline only; historical838s is cost evidence. Whole-child includes launch/export/cleanup, excludes checkpoint conditioning; outerpair includes both children and conditioning. Board energy covers selected boards including graphics/idle, excludes CPU/RAM/PSU. Initial/update6 observations do not locate minimum crossing. No whole-training numerical, multi-seed, broader quality or hardware-ceiling inference.')


def admission(path):
    prep,plan=read(BOUND),read(path)
    require(Path(path)==AP and set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True, 'Explicit immutable bound CPU admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256')), 'Protected actual outputs/schedule/quality')
    root=plan['root_source_admission'];require(set(root)=={'path','sha256'} and sha(root['path'])==root['sha256'], 'Actual CPU root review')
    require(plan['source_sha256']=={**prep['source_sha256'],str(BOUND):sha(BOUND),root['path']:root['sha256']}, 'Exact bound CPU source closure')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Actual CPU source changed: '+path)
    for path,digest in plan['actual_outputs'].items():require(sha(path)==digest,'Actual closed output changed: '+path)
    return plan


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.plan==AP and args.output==RESULT and not RESULT.exists() and len(os.sched_getaffinity(0))==1
            and not os.environ.get('CUDA_VISIBLE_DEVICES') and all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')), 'Actual one-core CPU-only append-only readout')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded180s CPU readout')));signal.alarm(180)
    began=time.monotonic();plan=admission(args.plan);result=analyze(plan['operation'],plan['concurrent_host_work'])
    result['CPU_resources']=dict(affinity=sorted(os.sched_getaffinity(0)),math_threads=1,seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0)
    require(result['CPU_resources']['peak_RSS_bytes']<=2**30 and not any(x in sys.modules for x in ('torch','vllm','transformers')), 'Bounded no-framework CPU readout')
    result['evidence_SHA256']={**plan['source_sha256'],**plan['actual_outputs'],str(AP):sha(AP)}
    require(len(json.dumps(result))<2*2**20, 'Compact dashboard readout metadata')
    write(RESULT,result);signal.alarm(0);print(result['status'])


if __name__=='__main__':main()
