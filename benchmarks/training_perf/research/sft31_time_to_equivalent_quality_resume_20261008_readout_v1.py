"""Held full-state/source/lease reader for the prespecified selected6/mapped8 endpoints."""
import argparse
from datetime import datetime
import hashlib
import importlib.util
import inspect
import os
from pathlib import Path
import resource
import signal
import sys
import time

import sft31_time_to_equivalent_quality_resume_20261008_worker_v1 as worker
import sft31_packed_gpu_retention_readout_resume_20261008 as prior
import analyze_sft_quality_pair_v2 as stats

HERE, ROOT, require, read, sha, write = worker.HERE, worker.ROOT, worker.require, worker.read, worker.sha, worker.write
STEM=worker.STEM+'readout-'
PREP, ADMITTED=HERE/(STEM+'preparation-v1.json'), HERE/(STEM+'admitted-plan-v1.json')
_path=HERE/'sft31-native-packed-backward-resume-20261008-host-layout-six-update-readout-v2.py'
_spec=importlib.util.spec_from_file_location('frozen_six_endpoint_reader_contracts',_path)
six=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(six)


def expected_binding(arm):
    require(arm in worker.ENDPOINTS,'Exact prespecified arm')
    return dict(preparation=str(worker.PREP),admitted_plan=str(worker.ADMITTED),
        manifest=str(HERE/(worker.STEM+arm+'-manifest-v1.json')),
        job=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/worker.LABELS[arm]))


def endpoint_updates(arm):return worker.ENDPOINTS[arm]


def endpoint_runtime(runtime,plan,arm,rank):
    n=endpoint_updates(arm)
    require(runtime['completed'] is True and runtime['endpoint_updates']==n and runtime['rank']==rank
        and runtime['entry_sha256']==sha(worker.__file__) and runtime['original_native_methods_restored'] is True
        and runtime['fresh_initial_and_final_NLL'] is True,'Actual endpoint/source/original method restoration')
    require(0<runtime['peak_RSS_bytes']<=208*2**30,'Original host RAM bound')
    source=Path(plan['selected_worker_snapshot']).read_text()
    expected=source if arm=='control' else worker.instrument_source(source)
    require(runtime['executed_SFT_source_sha256']==hashlib.sha256(expected.encode()).hexdigest()
        and runtime['original_selected_control_source_exact'] is (arm=='control'),'Exact original control or declared candidate source')
    if arm=='control':
        require(runtime['stats'] is None and runtime['original_native_final_cache']['GPU_peak_layer_bytes']<=306561024,
            'Genuine original one-layer selected control; no hot7 facade or inserted update clear')
    else:
        value=runtime['stats'];worker.mapped.require_hot_operation(plan);worker.mapped.require_layout_data_gate(plan)
        require(value['retention_enabled'] is value['methods_restored'] is value['held_empty'] is value['versions_unchanged'] is True
            and value['configuration']=='hot7' and value['hot_layers']==list(range(53,60))
            and value['hot_byte_cap']==value['maximum_held_bytes']==value['maximum_union_packed_bytes']==1960132608
            and value['maximum_native_current_layer_bytes']<=306561024
            and value['maximum_extra_vs_current_layer_bytes']==1653571584
            and value['actual_preparation_misses']==452*(n+1) and value['cross_layer_hits']==24*(n+1)
            and value['logical_H2D_input_bytes']==31111299072*(n+1)
            and value['explicit_update_clears']==n+1 and value['passed_backward_layer_releases']==59*(n+1),
            'Original mapped/hot7 lifetime counts and unchanged memory caps at exact endpoint')
        require(value['fresh_initial_NLL'] is True and 'initial_NLL_reference' not in value
            and value['common_native_quality_cache_events']==[dict(completed_training_traversals=i,
                original_native_cache_methods_for_scoring=True,all_caches_empty_after_scoring=True,
                training_cache_methods_restored=True,evaluation_not_in_training_cache_counters=True) for i in (1,n+1)],
            'Both freshly executed original scorer boundaries excluded from training cache counters')
        mapped=value['mapped_CPU_input_layouts']
        require(value['CPU_input_storage']=='mapped_native_layout' and mapped['methods_restored'] is mapped['CPU_cache_empty']
            is mapped['all_mapping_owners_released'] is mapped['versions_unchanged'] is mapped['current_layer_scope'] is True
            and mapped['maximum_mapped_payload_bytes']<=306561024 and mapped['maximum_CPU_cache_bytes']<=306561024
            and mapped['mapping_opens']==mapped['mapping_layer_releases']==226+112*(n-1)
            and mapped['mapping_hits']==4*(n-1) and mapped['unreleased_mapping_paths']==[], 'Exact one-layer mapped owners/releases/immutable guards')
    board=runtime['complete_child_board_energy']
    require(board['method']=='NVML cumulative GPU board energy' and 0<board['seconds']<=1200
        and set(board['per_gpu_joules'])=={plan['GPU_UUIDs'][rank]},'Actual bounded before-framework/after-export board interval')
    return True


PAIR_ROUTES=(
    ("'workload','measurement_scope','model'","'workload','model'",1),
    ('range(2)','range(7)',2),
    ("len(rows) == 2 and [(x['repetition'],x['warmup'],x['optimizer_step']) for x in rows] == [(0,True,1),(1,False,1)]",
     "len(rows) == endpoint_updates(arm)+1 and [(x['repetition'],x['warmup'],x['optimizer_step']) for x in rows] == [(i,i==0,max(1,i)) for i in range(endpoint_updates(arm)+1)]",1),
    ("runtime['stats']['methods_restored'] is True and runtime['stats']['explicit_update_clears'] == 2\n                    and runtime['stats']['retention_enabled'] is (arm == 'retain')", "endpoint_runtime(runtime,plan,arm,rank)",1),
    (" and runtime['stats']['maximum_live_packed_bytes'] <= 306561024"," and runtime['original_native_methods_restored'] is True",1),
    ("struct.unpack('<f',stream.read(4))[0] == 1.","struct.unpack('<f',stream.read(4))[0] == float(endpoint_updates(arm))",1),
    ('ONE_COMPLETE_UPDATE_PAIR_ASSESSED','PRESPECIFIED_SELECTED6_MAPPED8_ENDPOINTS_ASSESSED',1),
    ("mf['timeout_seconds'] == 360","mf['timeout_seconds'] == 1230",1),
    ("result['profiled_repetition'] == 1 and result['diagnostic_timing'] is True","result['profiled_repetition'] is None and result['diagnostic_timing'] is False",1),
    ("rows[1]['profiled'] is (rank == 2)","all(row['profiled'] is False for row in rows)",1),
    ('Profiled complete-update screen is diagnostic. Native SDPA nondeterminism may change hashes.',
     'Unequal update budgets; hashes are diagnostics and no numerical cause is inferred.',1),
)


def protocol(item,n):
    routes=(
        ('argument(command,"repeats") != "6"','argument(command,"repeats") != str(endpoint)',1),
        ('"measured_batch_indices":list(range(6))','"measured_batch_indices":[i%6 for i in range(endpoint)]',1),
        ('len(result["aggregate"]) != 6','len(result["aggregate"]) != endpoint',1),
        ('len(observed["rows"]) != 7','len(observed["rows"]) != endpoint+1',1),
        ('else repetition-1','else (repetition-1)%6',1),
        ('for b in batches','for b in [batches[i%6] for i in range(endpoint)]',3),
        ('"updates":6','"updates":endpoint',1),
        ('batches[index]','batches[index%6]',4),
        ('hashes[index]','hashes[index%6]',2),
        ('"batch_index":index,','"batch_index":index%6,',2),
    )
    namespace={**vars(stats),'endpoint':n}
    verify,_=worker.routed(stats.derive_protocol,routes,namespace)
    return verify(item)


def verify_export(item,n):
    routes=(('step != 6','step != endpoint',1),('"all_exported_Adam_steps":6','"all_exported_Adam_steps":endpoint',1))
    verify,_=worker.routed(stats.verify_export,routes,{**vars(stats),'endpoint':n})
    return verify(item)


def bootstrap_with_selection_guard(a,b):
    old='        "upper95_nats_per_token": percentile(draws, .95),'
    new=old+'\n        "upper97_5_nats_per_token": percentile(draws, .975),'
    bootstrap,_=worker.routed(stats.v1.bootstrap,((old,new,1),),dict(vars(stats.v1)))
    return bootstrap(a,b,samples=10000,seed=7)


def pair(bindings):
    prior.worker=worker
    prior.actual_job=worker.routed(six.RAW_ACTUAL_JOB,six.ACTUAL_JOB_ROUTES,vars(prior))[0]
    prior.expected_binding=expected_binding
    original_pair=worker.routed(six.RAW_PAIR,PAIR_ROUTES,{**vars(prior),'endpoint_updates':endpoint_updates,'endpoint_runtime':endpoint_runtime})[0]
    result=original_pair(bindings)
    ancestor=worker.routed(six.ancestor_contract,(),{**vars(six),'worker':worker,'prior':prior})[0]
    items={};quality={};protocols={};exports={}
    for arm in worker.ENDPOINTS:
        plan,mf,job,receipt=prior.actual_job(bindings[arm]);n=endpoint_updates(arm)
        launch=read(job/'launch.json');witnesses=[]
        for rank in range(6):
            startup=read(job/f'worker/lease-startup-rank{rank}.json');runtime=result['arms'][arm]['ranks'][rank]['runtime']
            value=startup['queue_ancestor_lease_witness']
            require(runtime['queue_ancestor_lease_witness']==value and runtime['source_sha256']==plan['source_sha256']
                and startup['endpoint_updates']==n,'Actual startup/runtime/root closure and exact endpoint')
            ancestor(value,startup,rank,arm,plan,mf,job,launch);witnesses.append(value)
        require(len({v['rank_PID'] for v in witnesses})==6 and len({(v['launch_PID'],v['launch_start_ticks'],v['boot_id']) for v in witnesses})==1
            and all(v['lease_descriptors']==witnesses[0]['lease_descriptors'] for v in witnesses),'All6 one actual queue owner/seven distinct ancestor locks')
        q=read(job/'worker/quality.json')
        require(q==result['arms'][arm]['result']['heldout_quality'] and set(q)=={'initial','update'+str(n)}
            and all(v['inputs_sha256']==plan['original_quality_policy']['fixture_sha256'] for v in q.values()),'Fresh initial and exact terminal44-example heldout score')
        stats.verify_quality(q)
        policy=plan['original_quality_policy']
        require(policy['margin_nats_per_token']==.01 and policy['paired_repository_bootstrap']['draws']==10000
            and policy['paired_repository_bootstrap']['seed']==7 and policy['paired_repository_bootstrap']['one_sided_upper_quantile']==.95,'Original per-check bootstrap and margin')
        item=dict(path=job,job=mf,launch=launch,receipt=receipt,result=result['arms'][arm]['result'],quality=q)
        actual=[s.replace('{output}',str(job/'worker')) for s in plan['worker_arguments_by_arm'][arm]]
        protocols[arm]=protocol({**item,'job':{**mf,'command':actual}},n)
        exports[arm]=verify_export(item,n);items[arm]=item;quality[arm]=q
    require(datetime.fromisoformat(items['control']['receipt']['finished_utc'])<=datetime.fromisoformat(items['retain']['launch']['started_utc']), 'Exclusive ordered pair; no concurrent performance arm')
    identity=('torch','transformers','model','precision','model_config_sha256','checkpoint_header_sha256','checkpoint_bytes','lora_rank','lora_alpha','attention','activation_storage','softmax','assignment','native_prepared_cache','native_host_input_cache','checkpoint_cache')
    historical=read(plan['historical_selected6_reference']['quality']['path'])
    historical_result=read(plan['historical_selected6_reference']['result']['path'])
    for p in plan['historical_selected6_reference'].values():require(sha(p['path'])==p['sha256'],'Original selected historical metadata pin')
    stats.verify_quality(historical)
    require(historical==historical_result['heldout_quality'] and read(plan['historical_selected6_reference']['receipt']['path'])['exit_code']==0,
        'Historical original selected score belongs to its retained C0 result')
    for item in items.values():
        require(all(item['result'][k]==historical_result[k] for k in identity)
            and [r['initial_adapter_sha256'] for r in item['result']['per_rank']]==[r['initial_adapter_sha256'] for r in historical_result['per_rank']], 'Original represented initial/base/math identity')
    references={'fresh_selected6':quality['control']['update6']['score'],'historical_selected6':historical['update6']['score']}
    candidate=quality['retain']['update8']['score'];comparisons={}
    for name,a in references.items():
        require(len(a['per_repo'])==len(candidate['per_repo'])==23 and a['target_tokens']==candidate['target_tokens']==2850,'Original23 repositories/2850 real targets')
        bound=bootstrap_with_selection_guard(a['per_repo'],candidate['per_repo']);delta=candidate['nll']-a['nll']
        comparisons[name]=dict(delta=delta,repo_bootstrap=bound,original95_pass=delta<=.01 and bound['upper95_nats_per_token']<=.01,
            checkpoint_selection97_5_pass=delta<=.01 and bound['upper97_5_nats_per_token']<=.01)
    a=references['historical_selected6'];b=references['fresh_selected6']
    control_bound=stats.bootstrap(a['per_repo'],b['per_repo'],samples=10000,seed=7)
    control_pass=b['nll']-a['nll']<=.01 and control_bound['upper95_nats_per_token']<=.01
    passed=control_pass and all(v['original95_pass'] and v['checkpoint_selection97_5_pass'] for v in comparisons.values())
    result.update(quality_qualified=passed,automatic_promotion=False,terminal_endpoint_updates=worker.ENDPOINTS,
        original_six_milestone_reclassified=False,original_endpoint_comparisons=comparisons,
        fresh_selected_control_historical=dict(delta=b['nll']-a['nll'],repo_bootstrap=control_bound,original95_pass=control_pass),
        prespecified_checkpoint_selection=dict(checkpoints=[8,10],two_look_quantile=.975,original_per_check_quantile=.95,
            statistic_change='Only add upper97.5 of the same original10K/seed7 draws; preserve upper95. Stricter checkpoint-selection guard; no guaranteed finite-sample coverage claim.'),
        conditional10_decision='NOT_NEEDED_UPDATE8_QUALIFIED' if passed else 'HELD_REQUIRES_NEW_APPEND_ONLY_ROOT_ADMISSION_AND_ACTUAL_UPDATE8_BINDING',
        original_protocols=protocols,full_export_proofs=exports,
        initial_NLL={k:v['initial']['score']['nll'] for k,v in quality.items()},
        actual_training_loop={k:v['result']['measured_loop'] for k,v in items.items()},
        actual_whole_queue_wall={k:v['receipt']['wall_seconds'] for k,v in items.items()},
        stage_energy={k:stats.stage_energy(v['result'],v['quality']) for k,v in items.items()},
        complete_child_board_intervals={k:[r['runtime']['complete_child_board_energy'] for r in result['arms'][k]['ranks']] for k in items},
        limits='Unchanged original source/inputs/initial state; explicit6 versus8 update budgets verified separately. Original per-check95 and stricter two-checkpoint97.5 gates retained. Board intervals/setup/score/export/queue wall scopes separate. No global automatic promotion or physical-limit claim.',
        crossing_scope='Observed independently initialized terminal8 only; no interpolation,8-to10 interval, predicted convergence, multiple-training-seed or global automatic promotion.')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0}');return
    require(args.plan.resolve()==ADMITTED and sorted(os.sched_getaffinity(0))==[47]
        and not os.environ.get('CUDA_VISIBLE_DEVICES') and not args.output.exists(),'OwnedCPU47 append-only reader')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original110s CPU bound')))
    signal.alarm(110);began=time.monotonic();prep,plan=read(PREP),read(args.plan)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan)-set(prep)=={'root_source_admission'},'Explicit CPU root admission')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_allowed','source_sha256','operation','actual_outputs'):
            require(plan[key]==value,'Protected CPU field: '+key)
    require(prep['operation'] is prep['actual_outputs'] is None and plan['operation']=={k:expected_binding(k) for k in worker.ENDPOINTS}
        and args.output.resolve()==Path(prep['expected_result']),'Exact future GPU binding/output')
    review=plan['root_source_admission'];require(set(review)=={'path','sha256'} and sha(review['path'])==review['sha256'],'CPU root review pin')
    gpu=read(worker.ADMITTED)
    closure={**prep['source_sha256'],str(PREP):sha(PREP),review['path']:review['sha256'],**gpu['source_sha256'],str(worker.ADMITTED):sha(worker.ADMITTED)}
    outputs={}
    for binding in plan['operation'].values():
        closure[binding['manifest']]=sha(binding['manifest'])
        job=Path(binding['job'])
        for name in ('job.json','launch.json','receipt.json','worker/result.json','worker/quality.json'):
            outputs[str(job/name)]=sha(job/name)
        for rank in range(6):
            for name in (f'worker/lease-startup-rank{rank}.json',f'worker/packed-retention-rank{rank}.json'):
                outputs[str(job/name)]=sha(job/name)
    require(plan['actual_outputs']==outputs and plan['source_sha256']=={**closure,**outputs},'Exact actual output/source closure')
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Exact pinned CPU actual source')
    result=pair(plan['operation'])
    result['CPU_resources']=dict(affinity=[47],math_threads=1,seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,framework_imports=0,GPU_calls=0)
    require(result['CPU_resources']['seconds']<=110 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30,'Original bounded CPU contract')
    write(args.output,result);signal.alarm(0)
    print(result['status'])


if __name__=='__main__':main()
