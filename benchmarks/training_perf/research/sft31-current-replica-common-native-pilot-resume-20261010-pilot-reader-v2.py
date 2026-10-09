"""Default-off metadata-only closed terminal scorer and original pilot readout."""
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='sft31-current-replica-common-native-pilot-resume-20261010-'
PREP=HERE/(PREFIX+'pilot-reader-preparation-v2.json')
EVIDENCE={};READ_BYTES=0
AP=HERE/(PREFIX+'pilot-reader-root-CPU-admission-v2.json')


def require(ok,message):
    if not ok:raise ValueError(message)


def small_text(path):
    global READ_BYTES
    path=Path(path);size=path.stat().st_size
    require(size<=4*2**20 and READ_BYTES+size<=16*2**20,'Bounded small metadata/source reads; no tensor payload')
    data=path.read_bytes();READ_BYTES+=len(data)
    require(READ_BYTES<=16*2**20,'Actual16MiB metadata/source read ceiling')
    return data.decode()


def sha(path):return hashlib.sha256(small_text(path).encode()).hexdigest()


def read(path):
    path=Path(path);require(path.suffix=='.json','JSON metadata only')
    body=small_text(path);EVIDENCE[str(path)]=hashlib.sha256(body.encode()).hexdigest()
    return json.loads(body)


def pinned(item):
    require(sha(item['path'])==item['sha256'],'Pinned metadata changed: '+item['path'])
    return read(item['path'])


def original_functions(source,names):
    tree=ast.parse(small_text(source));nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    require({n.name for n in nodes}==set(names),'Original stdlib functions available')
    scope={'json':json,'hashlib':hashlib,'math':math,'random':random}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source)+':unchanged_stdlib_functions','exec'),scope)
    return scope


def decision(native,candidate,bound):
    delta=candidate['nll']-native['nll'];upper=bound['upper95_nats_per_token']
    require(math.isfinite(delta) and math.isfinite(upper),'Finite actual paired pilot result')
    point_pass=delta<=.01;upper_pass=upper<=.01
    return {'point_delta_nats_per_target_token':delta,'margin_nats_per_target_token':.01,
            'point_pass':point_pass,'upper95_pass':upper_pass,'bootstrap':bound,
            'status':'FRESH_TERMINAL_PILOT_SUPPORTED' if point_pass and upper_pass else
                     'PILOT_POINT_NONINFERIORITY_FAILED' if not point_pass else 'PILOT_INCONCLUSIVE_UPPER95_EXCEEDS_MARGIN',
            'fresh_pilot_training_quality_qualified':point_pass and upper_pass}


def terminal_provenance(plan):
    binding=plan['root_pilot_admission'];closure=pinned(binding['candidate_closure']);candidate=pinned(binding['candidate_integrity'])
    default=pinned(plan['current_default_integrity'])
    require(plan['terminal_adapters']['candidate'] is None
            and closure['schema']=='root_actual_replica_original6_runtime_closure_v1'
            and closure['status']=='CLOSED_REPLICA32_RAW_ORIGINAL6_RUNTIME_AND_TERMINALS_FINITE_ALL_QUALIFICATION_HELD'
            and closure['closure_passed'] is True and closure['actual_CUDA_fixture_eligible'] is True
            and closure['qualification'] and all(v is False for v in closure['qualification'].values())
            and all(closure['gates'][key] is True for key in plan['candidate_prerequisites']['required_closure_gates']),
            'Actual candidate six-update source/initial220/Adam6/finite/cleanup closure; no quality inheritance')
    root=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/plan['candidate_prerequisites']['job_label']
    require(candidate['runtime_closure']==binding['candidate_closure']
            and candidate['terminal']['path']==str(root/'worker/candidate/adapters.full.safetensors')
            and closure['result']['path']==str(root/'worker/candidate/result.json')
            and closure['outer_receipt']['path']==str(root/'receipt.json')
            and default['status']=='CURRENT_QUALIFIED_DEFAULT6_TERMINAL_FULL_HASH220_FINITE_PASS_NO_QUALITY_SCORE'
            and default['qualified_anchor']==plan['current_qualified_anchor']
            and default['terminal']==plan['terminal_adapters']['control'],
            'Exact selected current-default and fresh replica6 terminal provenance')
    for integrity in (default,candidate):
        require(integrity['tensor_count']==220 and set(integrity['tensors'])==set(plan['terminal_geometry'])
                and integrity['fresh_NLL'] is None and integrity['single_full_file_pass'] is True
                and integrity['logical_terminal_bytes']==integrity['terminal']['bytes']
                and len(integrity['terminal']['sha256'])==64
                and all(tensor['shape']==plan['terminal_geometry'][name] and tensor['dtype']=='BF16' and tensor['finite'] is True
                        and len(tensor['represented_sha256'])==64 for name,tensor in integrity['tensors'].items()),
                'Independent actual full named220 finite terminal witnesses; no inherited NLL or payload reopen')
    return {**plan,'terminal_adapters':{'control':default['terminal'],'candidate':candidate['terminal']}}


def analyze(prep):
    plan=pinned(prep['scorer_AP']);manifest=pinned(prep['scorer_manifest']);admitted=pinned(prep['scorer_actual_admission'])
    require(admitted['status']=='ACTUAL_FROZEN_V2_WORKER_AND_CONTROLLER_ADMISSION_FUNCTIONS_PASS' and admitted['passed'] is True
            and admitted['AP']==prep['scorer_AP'] and admitted['MF']==prep['scorer_manifest'] and admitted['framework_GPU_calls']==0
            and all(admitted['root_review'][key]==plan['root_source_admission'][key] for key in ('path','sha256')),
            'Actual root worker/controller admission function/source-review gate')
    jobdir=Path(prep['job']);job=read(jobdir/'job.json');launch=read(jobdir/'launch.json');receipt=pinned(prep['scorer_outer_receipt'])
    sources={**plan['source_sha256'],prep['scorer_AP']['path']:prep['scorer_AP']['sha256']}
    command=[part.replace('{output}',str(jobdir/'worker')) for part in manifest['command']]
    require(job['source_sha256']==launch['source_sha256']==manifest['source_sha256']==sources
            and sha(jobdir/'job.json')==launch['job_sha256'] and launch['command']==receipt['command']==command
            and job['command']==manifest['command'] and job['label']==plan['job_label']==receipt['label'],'Actual source-bound outer command/job/receipt')
    require(job['kind']=='diagnostic' and job['diagnostic_timing'] is True and job['gpus']==launch['gpus']==list(range(6))
            and launch['uuids']==plan['GPU_UUIDs'] and launch['environment']['CUDA_VISIBLE_DEVICES'].split(',')==plan['GPU_UUIDs']
            and len(launch['cores'])==24 and job['cpu_threads']==24 and job['worker_threads']==4 and job['max_ram_gib']==208
            and job['timeout_seconds']==720 and job['max_gpu_memory_mib']==plan['budget']['GPU_memory_MiB'],'Exact all0-5 allocation/resource scope')
    require(launch['started_utc']<receipt['finished_utc'] and 0<receipt['wall_seconds']<=720,'Actual closed outer interval')
    if receipt['exit_code']!=0 or receipt['timed_out']:
        partial=[]
        for rank in range(6):
            path=jobdir/'worker/candidate'/f'common-native-saved-quality-rank{rank}.json'
            if path.exists():
                row=read(path);partial.append({k:row.get(k) for k in ('rank','status','error','final_allocated_bytes','allocator_baseline_restored')})
        return {'status':'UNQUALIFIED_CLOSED_SCORER_FAILURE','exit_code':receipt['exit_code'],'timed_out':receipt['timed_out'],
                'reason':receipt.get('reason'),'partial_rank_failures':partial,'fresh_pilot_training_quality_qualified':False}
    require(receipt['timed_out'] is False,'Completed scorer without timeout')
    # The selected executable/AP archives are small pinned sources; no bulk archive or tensor checks.
    for item in (prep['scorer_AP'],plan['worker'],plan['controller']):
        require(sha(item['path'])==sha(jobdir/'sources'/item['sha256'])==item['sha256'],'Actual frozen executable/AP archive')
    plan=terminal_provenance(plan)
    outer=pinned(prep['scorer_controller_result']);child=jobdir/'worker/candidate';inner=read(child/'launch.json');inner_receipt=read(child/'receipt.json');config=read(child/'config.json')
    child_command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',plan['worker']['path'],
                   '--run','--plan',prep['scorer_AP']['path'],'--mode','candidate','--output',str(child)]
    require(inner['controller_pid']==launch['pid'] and inner['command']==inner_receipt['command']==child_command
            and inner['outer_plan_sha256']==inner_receipt['plan_SHA256']==prep['scorer_AP']['sha256']
            and inner['uuids']==plan['GPU_UUIDs'] and len(inner['cores'])==24 and inner_receipt['exit_code']==0
            and 0<inner_receipt['whole_child_wall_seconds']<=630 and inner_receipt['started_utc']<inner_receipt['finished_utc']
            and config['mode']=='candidate' and config['outer_job']==str(jobdir) and config['outer_plan_sha256']==prep['scorer_AP']['sha256'],
            'Actual single shared scorer child command and completion')
    require(outer['status']=='SHARED_NATIVE_TERMINAL_ONLY_SCORER_COMPLETED_PENDING_CPU_PILOT_QUALIFICATION'
            and outer['training_updates']==0 and outer['optimizer_constructed'] is False and outer['backward_calls']==0
            and outer['terminal_state_order']==['control','candidate'] and outer['physical_forward_calls']==96
            and outer['peak_tree_RSS_bytes']<=208*2**30
            and all(outer['peak_board_increment_MiB'][str(rank)]<=plan['budget']['GPU_memory_MiB'][str(rank)] for rank in range(6)),
            'Actual forward-only resources and state scope')
    wanted={str(ROOT/'grpo_workstation_lab/orchestration/lease.lock'):'READ',
            **{str(ROOT/'grpo_workstation_lab/orchestration/gpu-leases'/f'{uuid}.lock'):'WRITE' for uuid in plan['GPU_UUIDs']}}
    ranks=[]
    for rank in range(6):
        row=read(child/f'common-native-saved-quality-rank{rank}.json');boot=read(child/f'rank{rank}.boot.json');lease=row['actual_ancestor_lease']
        require(row['rank']==boot['rank']==rank and row['actual_UUID']==plan['GPU_UUIDs'][rank] and row['capability']==plan['capabilities'][rank]
                and row['source_sha256']==plan['source_sha256'] and row['plan_sha256']==prep['scorer_AP']['sha256']
                and row['status']=='TERMINAL_ONLY_COMMON_NATIVE_SCORE_COMPLETED_PENDING_CPU_PILOT_QUALIFICATION'
                and row['allocator_baseline_restored'] is True and row['final_allocated_bytes']==row['initial_allocated_bytes']
                and row['peak_allocated_bytes']<=(plan['budget']['GPU_memory_MiB'][str(rank)]-1024)*2**20
                and row['managed_native_projections']==410 and row['LoRA_tensors']==220 and row['head_tied'] is True
                and row['training_updates']==row['backward_calls']==0 and row['optimizer_constructed'] is False,'Actual rank completion/source/UUID/native topology/strict cleanup')
        require(boot['token']==config['token'] and boot['pid']==lease['rank_PID'] and boot['proc_start_ticks']==lease['ancestry'][0]['start_ticks']
                and lease['launch_PID']==inner['pid'] and lease['boot_id']==inner['boot_id']==launch['boot_id']
                and lease['source_closure_exact'] is True and lease['duplicate_lease_acquisition'] is False and lease['conflict_probes_blocked']==7
                and lease['outer_launch_sha256']==sha(jobdir/'launch.json') and lease['outer_job_sha256']==sha(jobdir/'job.json')
                and lease['inner_launch_sha256']==sha(child/'launch.json')
                and set(lease['lease_descriptors'])==set(wanted)
                and all(lease['lease_descriptors'][path]['mode']==mode for path,mode in wanted.items())
                and any(item['pid']==launch['pid'] for item in lease['ancestry']),'Actual six-rank boot and inherited ancestor/OFD lease evidence')
        ranks.append(row)
    functions=original_functions(prep['original_scorer']['path'],('token_digest','validate_fixture','aggregate_nll'))
    fixture=pinned(plan['fixture']);functions['validate_fixture'](fixture);scores={};shape_contract=None
    for label in ('control','candidate'):
        quality=read(child/f'common-native-{label}.json');items=quality['per_rank'];require(len(items)==6 and [x['rank'] for x in items]==list(range(6)), 'Complete ordered rank NLL contributions')
        require(quality['adapter']==plan['terminal_adapters'][label] and quality['fixture']==plan['fixture'] and quality['training_updates']==0
                and quality['optimizer_constructed'] is False and quality['quality_qualified'] is False,'Exact saved state/fixture score scope')
        maps=[]
        for rank,item in enumerate(items):
            joins=item['loaded_adapter_local_joins'];require(len(joins)==220 and len({x['name'] for x in joins})==220
                and item['adapter']==plan['terminal_adapters'][label] and item['no_training_updates'] is True and item['scorer_state_restored'] is True
                and item['forward_rows']==len(item['records'])==8 and ranks[rank]['scoring_states'][label]['local_join_count']==220
                and ranks[rank]['scoring_states'][label]['score_state_restored'] is True,'Actual220 named copied adapter witnesses and unchanged score state')
            names={x['name']:x for x in joins};maps.append(names)
            for name,x in names.items():
                shape=x['global_shape'];chunk=(shape[0]+5)//6;begin=min(shape[0],rank*chunk);end=min(shape[0],begin+chunk)
                require(name.endswith(('lora_A.weight','lora_B.weight')) and x['row_range']==[begin,end]
                        and x['local_shape']==[end-begin,*shape[1:]] and len(x['local_sha256'])==64,'Actual logical-to-local copied adapter coverage')
        contract={name:maps[0][name]['global_shape'] for name in maps[0]}
        require(contract==plan['terminal_geometry'] and all(set(mapping)==set(contract) and all(mapping[name]['global_shape']==contract[name] for name in contract) for mapping in maps),'Exact expected220 global logical adapter geometry on all ranks')
        if shape_contract is None:shape_contract=contract
        else:require(contract==shape_contract,'Both terminal adapter families have identical global named geometry')
        aggregate=functions['aggregate_nll']([x for item in items for x in item['records']],fixture,world_size=6)
        require(aggregate==quality['score'] and (aggregate['real_examples'],aggregate['physical_forward_calls'],aggregate['padding_forward_calls'],aggregate['input_tokens'],aggregate['target_tokens'],len(aggregate['per_repo']))==(44,48,4,74311,2850,23),'Exact original aggregate/masks/per-example finite NLL/groups')
        scores[label]=aggregate
    bootstrap=original_functions(prep['original_bootstrap']['path'],('percentile','bootstrap'))['bootstrap']
    bound=bootstrap(scores['control']['per_repo'],scores['candidate']['per_repo'],samples=10000,seed=7)
    return {**decision(scores['control'],scores['candidate'],bound),'scores':scores,
            'actual_source_lease_cleanup_and_220_copy_join_passed':True,'original_training_state_join':plan['root_pilot_admission']['candidate_closure'],
            'candidate_terminal_integrity':plan['root_pilot_admission']['candidate_integrity'],
            'current_default_terminal_integrity':plan['current_default_integrity'],'terminal_adapters':plan['terminal_adapters'],
            'training_updates_during_scoring':0,'shared_original_factory_backend':plan['original_factory_attention_backend']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    require(args.output==HERE/(PREFIX+'pilot-reader-result-v2.json') and not args.output.exists(),'New exact pilot output; frozen results retained')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Whole metadata CPU90s')));signal.alarm(90);began=time.monotonic()
    result={'schema':'current_default_replica_terminal_common_native_pilot_v2','fresh_pilot_training_quality_qualified':False,
            'numerical_qualified':False,'implementation_repeatability_qualified':False,'broader_quality_qualified':False,
            'performance_qualified':False,'automatic_promotion':False,'hardware_limit':False,'sustained_stability_qualified':False,
            'initial_quality_score':'not measured; terminal-only saved adapters','time_to_equivalent_quality':None,'framework_imports':0,'GPU_calls':0}
    try:
        prep=read(PREP);plan=read(args.plan)
        require(args.plan==AP and set(plan)==set(prep)|{'root_admitted','controlled_GPU_job_closed','root_CPU_binding'}
                and plan['default_off'] is False and plan['dispatch_allowed'] is True and plan['root_admitted'] is True
                and plan['controlled_GPU_job_closed'] is True
                and all(plan[key]==value for key,value in prep.items() if key not in ('default_off','dispatch_allowed','source_sha256')),
                'Exact root-admitted held metadata CPU plan; unknown future evidence resolved separately')
        binding=plan['root_CPU_binding'];require(set(binding)==set(prep['future_binding_paths']),'All five actual scorer provenance bindings')
        for key,expected in prep['future_binding_paths'].items():
            item=binding[key]
            require(key=='scorer_controller_result' and item is None or isinstance(item,dict)
                    and set(item)=={'path','bytes','sha256'} and item['path']==expected and 0<item['bytes']<=4*2**20
                    and len(item['sha256'])==64,'Exact actual small future evidence pin; missing result allowed only for a failed scorer')
        additions={str(PREP):sha(PREP),**{item['path']:item['sha256'] for item in binding.values() if item is not None}}
        require(plan['source_sha256']=={**prep['source_sha256'],**additions},'Exact CPU source/resolved scorer evidence closure')
        require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES','')=='','Disjoint CPU45 and no CUDA allocation')
        for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Frozen pilot reader/source policy changed')
        result.update(analyze({**prep,**binding}))
    except BaseException as error:
        result.update(status='UNQUALIFIED_METADATA_OR_PILOT_CONTRACT_FAILURE',error=type(error).__name__+': '+str(error),fresh_pilot_training_quality_qualified=False)
        raise
    finally:
        result.update(refresh_utc=datetime.now(timezone.utc).isoformat(),CPU_seconds=time.monotonic()-began,evidence_SHA256=EVIDENCE,metadata_source_bytes_read=READ_BYTES,
                      limits='Fresh single-pair terminal holdout pilot only; no inherited pilot, absolute operation numerics, multiple seeds, initial NLL, quality crossing, TTQ, sustained speed or physics proof.')
        body=json.dumps(result,indent=2,allow_nan=False)+'\n';require(len(body.encode())<=2**20,'Bounded1MiB pilot result')
        with args.output.open('x') as stream:stream.write(body)
        signal.alarm(0)


if __name__=='__main__':main()
