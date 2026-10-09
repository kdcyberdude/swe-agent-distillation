"""Build the held endpoint packet with small source/scalar seam regressions only."""
import ast
import copy
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

import sft31_time_to_equivalent_quality_resume_20261008_worker_v1 as worker
import sft31_time_to_equivalent_quality_resume_20261008_readout_v1 as reader
from varying_input import BatchSchedule

HERE,ROOT,STEM=worker.HERE,worker.ROOT,worker.STEM


def pin(path):
    path=Path(path);assert path.stat().st_size<=8*2**20
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True);f.write('\n')


def rejection(function,*args):
    try:function(*args)
    except ValueError:return
    raise ValueError('Invalid synthetic contract accepted')


def source_proofs():
    checks=[];base=worker.read(HERE/'sft31-native-packed-backward-resume-20261008-host-layout-six-update-preparation-v1.json')
    source=Path(base['selected_worker_snapshot']).read_text()
    assert pin(base['selected_worker_snapshot'])['sha256']==base['selected_worker_sha256']
    changed=worker.instrument_source(source);ast.parse(changed)
    wrapped='        with _quality_native_cache_context():\n'+'\n'.join('    '+line for line in worker.mapped.QUALITY_SCORE.splitlines())
    inverse=changed.replace(wrapped,worker.mapped.QUALITY_SCORE,1).replace('                    _packed_update_clear()\n','',1)
    assert inverse==source and '_quality_initial_reference_records' not in changed
    tree=ast.parse(Path(worker.__file__).read_text())
    assignment=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='executed' for t in n.targets))
    for mode in ('control','retain'):
        ns=dict(source=source,args=SimpleNamespace(mode=mode),instrument_source=worker.instrument_source)
        exec(compile(ast.Module(body=[assignment],type_ignores=[]),worker.__file__+':actual-execution-source-branch','exec'),ns)
        assert ns['executed']==(source if mode=='control' else changed)
    checks+=['control_actual_executed_source_branch_is_original_bytes_no_hot7_or_clear',
        'candidate_only_existing_backward_clear_and_fresh_original_initial_final_NLL_scope_exact_inverse']
    raw=inspect.getsource(worker.mapped.hot7_context)
    routes=(("stats['explicit_update_clears'] in (1,7)","stats['explicit_update_clears'] in (1,9)",1),
        ("stats['initial_NLL_reference'] = _INITIAL_REFERENCE_RECEIPT","stats['fresh_initial_NLL'] = True",1))
    fn,context_sha=worker.routed(worker.mapped.hot7_context,routes,dict(vars(worker.mapped)))
    assert fn.__wrapped__.__globals__['_ACTIVE_QUALITY_CONTEXT'] is None
    actual=raw
    for before,after,count in routes:assert actual.count(before)==count;actual=actual.replace(before,after)
    for before,after,count in reversed(routes):assert actual.count(after)==count;actual=actual.replace(after,before)
    assert actual==raw
    scope=next(n for n in ast.walk(ast.parse(raw.replace(routes[0][0],routes[0][1]).replace(routes[1][0],routes[1][1]))) if isinstance(n,ast.FunctionDef) and n.name=='quality_scope')
    def fixture(traversal,events,occupied=False,fail=False):
        native=SimpleNamespace(_GPU_CACHE={0:1} if occupied else {},_CPU_CACHE={},_CPU_INPUT_LAYOUT_CACHE={},_CPU_INPUT_LAYOUT_LAYER=None,_METRICS={'GPU_peak_layer_bytes':123})
        norms=SimpleNamespace()
        def clear():native._GPU_CACHE.clear();native._CPU_CACHE.clear();native._CPU_INPUT_LAYOUT_CACHE.clear();native._CPU_INPUT_LAYOUT_LAYER=None
        original=(lambda:None,lambda:None,lambda:None,clear,lambda:None)
        active=(lambda:None,lambda:None,lambda:None,clear,lambda:None)
        native._cpu_input_layout,native._native_prepared,native.cache_readout,native.clear_native_marlin_caches,norms.clear_native_marlin_gpu_cache=active
        ns=dict(contextmanager=contextmanager,prior=worker.original,native=native,norms=norms,stats={'explicit_update_clears':traversal},quality_events=events,native_peak=[0],original_quality_methods=original)
        exec(compile(ast.unparse(scope),worker.__file__+':actual-fresh-score-boundary','exec'),ns)
        try:
            with ns['quality_scope']():
                assert (native._cpu_input_layout,native._native_prepared,native.cache_readout,native.clear_native_marlin_caches,norms.clear_native_marlin_gpu_cache)==original
                if fail:raise RuntimeError('Synthetic score failure')
        finally:
            if events:assert (native._cpu_input_layout,native._native_prepared,native.cache_readout,native.clear_native_marlin_caches,norms.clear_native_marlin_gpu_cache)==active
    events=[];fixture(1,events);fixture(9,events)
    for traversal,events_,occupied in ((0,[],False),(8,[events[0]],False),(9,[],False),(1,[],True)):
        rejection(fixture,traversal,events_,occupied)
    exception=[]
    try:fixture(1,exception,fail=True)
    except RuntimeError:pass
    else:raise ValueError('Score exception suppressed')
    assert exception[0]['training_cache_methods_restored'] and exception[0]['all_caches_empty_after_scoring']
    checks+=['actual_source_fresh_initial1_terminal9_original_methods_and_cleanup',
        'midloop_occupied_missing_initial_boundary_rejected_and_exception_restored',
        'actual_context_decorator_wrapped_namespace_contains_the_quality_context_binding']
    _,pair_sha=worker.routed(reader.six.RAW_PAIR,reader.PAIR_ROUTES,{**vars(reader.prior),'endpoint_updates':reader.endpoint_updates,'endpoint_runtime':reader.endpoint_runtime})
    checks+=['full220_parameters660_Adam_and_update1_gradient_reader_original_source_inverse',
        'unequal_endpoint_measurement_scope_replaced_by_strict_per_arm_schedule_not_equal_scope']
    return base,checks,dict(original_selected_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        candidate_executed_source_sha256=hashlib.sha256(changed.encode()).hexdigest(),mapped_endpoint_context_sha256=context_sha,
        full_state_reader_source_sha256=pair_sha),events


def scalar_protocol_proof(checks):
    document=dict(format='sft_varying_batches_v1',batches=[])
    for index in range(6):
        examples=[dict(input_ids=[1,2],loss_start=1,target_tokens=1,source={'instance_id':f'scalar_label_{index}_{rank}'}) for rank in range(6)]
        document['batches'].append(dict(batch_index=index,examples=examples,global_input_tokens=12,global_target_tokens=6))
    schedule=BatchSchedule(document)
    with tempfile.TemporaryDirectory(prefix='sft31-equivalent-quality-scalar-source-') as temporary:
        tmp=Path(temporary);(tmp/'sources').mkdir();fixture=tmp/'fixture.json';write(fixture,document)
        digest=pin(fixture)['sha256'];(tmp/'sources'/digest).write_bytes(fixture.read_bytes())
        for n in (6,8):
            rows=[]
            for rank in range(6):
                rank_rows=[]
                for rep in range(n+1):
                    index=schedule.index(rep)
                    rank_rows.append(dict(repetition=rep,warmup=rep==0,batch_index=index,batch_sha256=schedule.hashes[index],
                        global_input_tokens=12,global_target_tokens=6,input_tokens=2,target_tokens=1,
                        optimizer_step=max(1,rep),profiled=False,adapter_grad_norm=1.,nonzero_lora_a_gradient_count=int(rep>=2)))
                rows.append(dict(rank=rank,rows=rank_rows))
            result=dict(inputs_sha256=digest,input_helper_sha256=reader.stats.SCHEDULE_SHA,measurement_scope=schedule.scope(n),
                trajectory=True,full_adapter_export=True,per_rank=rows,
                aggregate=[dict(repetition=rep,batch_index=schedule.index(rep),batch_sha256=schedule.hashes[schedule.index(rep)],input_tokens=12,target_tokens=6) for rep in range(1,n+1)],
                measured_loop=dict(updates=n,input_tokens=12*n,target_tokens=6*n))
            command=['--repeats',str(n),'--model','31b','--assignment','original','--inputs',str(fixture),'--quality-inputs','scalar_heldout','--quality-inputs-sha256','scalar_pin','--trajectory','--export-adapters']
            item=dict(path=tmp,job={'command':command,'gpus':list(range(6)),'source_sha256':{str(fixture):digest,'/varying_input.py':reader.stats.SCHEDULE_SHA,'scalar_heldout':'scalar_pin'}},result=result)
            proof=reader.protocol(item,n);assert proof['scope']==schedule.scope(n) and proof['input_tokens']==12*n
            wrong=copy.deepcopy(item);wrong['result']['per_rank'][0]['rows'][-1]['batch_index']=5 if n==8 else 0
            rejection(reader.protocol,wrong,n)
            wrong=copy.deepcopy(item);wrong['result']['per_rank'][0]['rows'][2]['nonzero_lora_a_gradient_count']=0
            rejection(reader.protocol,wrong,n)
            wrong=copy.deepcopy(item);wrong['job']['command'][1]='10';rejection(reader.protocol,wrong,n)
    checks+=['actual_original_protocol_generated6_8_scalar_fixture_schedule_and_mask_guards',
        'wrong_wrapped_batch_nonzero_A_or_endpoint_rejected_no_actual_training_outputs_simulated']
    a={f'scalar_repo_{i}':dict(target_tokens=1,nll_sum=1.) for i in range(23)}
    extended=reader.bootstrap_with_selection_guard(a,a);old=reader.stats.bootstrap(a,a,samples=10000,seed=7)
    assert {k:v for k,v in extended.items() if k!='upper97_5_nats_per_token'}==old
    assert extended['upper97_5_nats_per_token']==0
    checks+=['same_original_bootstrap_draws95_unchanged_with_added97_5_scalar_guard']


def main():
    began=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20));signal.alarm(110)
    assert sorted(os.sched_getaffinity(0))==[46] and not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    base,checks,inverse,events=source_proofs();scalar_protocol_proof(checks)
    feasibility_path=HERE/'sft31_time_to_equivalent_quality_resume_20261008-feasibility-v1.json'
    feasibility=worker.read(feasibility_path)
    sources={**base['source_sha256'],**feasibility['source_sha256']}
    own=(Path(worker.__file__),Path(reader.__file__),Path(__file__),feasibility_path,
        HERE/'sft31-native-packed-backward-resume-20261008-host-layout-six-update-worker-v1.py',
        HERE/'sft31-native-packed-backward-resume-20261008-host-layout-six-update-readout-v2.py',
        ROOT/'benchmarks/training_perf/training_state.py')
    sources.update({str(p):pin(p)['sha256'] for p in own})
    assert not any(Path(p).name in ('README.md','optimization-stage-status.json','four-recipe-headroom-resume-20261008.md') for p in sources)
    prep=copy.deepcopy(base)
    for key in ('initial_NLL_reference','six_update_cost','six_update_exact_training_ledgers','worker_arguments'):prep.pop(key)
    prep.update(schema='held_original_selected6_mapped8_equivalent_quality_endpoints_v1',default_off=True,dispatch_allowed=False,
        scope='Fresh genuine original selected6 versus mapped/hot7 eight-update terminal; no inserted intermediate score or initial reuse.',
        decision='Observe time and board energy at a prespecified terminal endpoint that meets original selected quality, with fresh selected6 control and dual-reference margins.',
        endpoint_updates=worker.ENDPOINTS,source_sha256=sources,
        worker_arguments_by_arm={'control':feasibility['staged_jobs'][0]['recipe_argv'],
            'retain':feasibility['staged_jobs'][0]['recipe_argv'].copy()},
        endpoint_quality_policy=feasibility['quality'],endpoint_cost=pin(feasibility_path),
        conditional10={'admitted_by_this_stage':False,'source_or_template_route_present':False,
            'condition':feasibility['staged_jobs'][2]['condition'],
            'requires':'New append-only preparation/admission pinned to actual strict stage1 assessment and original selected6 control; no automatic execution.'},
        historical_selected6_reference={name:pin(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_six_varying_quality_cached_v1_r6'/path)
            for name,path in {'job':'job.json','launch':'launch.json','receipt':'receipt.json','result':'worker/result.json','quality':'worker/quality.json'}.items()},
        actual_source_inverse=inverse,original_six_milestone_kept_separate=True,
        complete_board_interval='Actual rank before-framework to after-export BoardEnergy; missing counter =>unknownJ. Per-rank intervals differ; never relabel as queue-whole-worker energy.',
        output_disk_cap_bytes=5*2**30)
    prep['worker_arguments_by_arm']['retain'][prep['worker_arguments_by_arm']['retain'].index('--repeats')+1]='8'
    prep['budget'].update(worker_seconds=1200,queue_seconds=1230)
    prep['original_quality_policy']['checkpoints']=['initial','terminal_endpoint']
    prep['qualification_gates'].update(performance='Exclusive original-selected6 versus mapped8 with explicitly unequal update budgets; actual scope/source/lease/quality required.',
        training_quality='Original per-check95/.01/23repo/10Kseed7 against fresh and historical selected6 plus prespecified two-checkpoint97.5 selection guard. Fresh selected6 itself must pass its historical95 margin.',
        complete_update='Exact per-arm6/8 schedule, original220 gradients/880 local state entries/660Adam and endpoint steps, full exports; mapped9 traversals and original memory/lifetime caps.')
    templates={}
    for arm in worker.ENDPOINTS:
        template=copy.deepcopy(next(v for k,v in base['queue_templates'].items() if '_'+arm+'_' in k))
        template.update(label=worker.LABELS[arm],timeout_seconds=1230,decision=prep['decision'],
            command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(Path(worker.__file__)),
                '--run','--plan',str(worker.ADMITTED),'--mode',arm,'--output','{output}'])
        templates[template['label']]=template
    prep['queue_templates']=templates
    admitted=copy.deepcopy(prep);admitted.update(default_off=False,dispatch_allowed=True,root_source_admission={'path':'root-owned-prospective','sha256':'prospective'})
    worker.plan_structure(prep,admitted)
    for key,value in [('endpoint_updates',{'control':6,'retain':10}),('worker_arguments_by_arm',{}),('original_quality_policy',{}),('budget',{})]:
        bad=copy.deepcopy(admitted);bad[key]=value;rejection(worker.plan_structure,prep,bad)
    checks+=['actual_root_plan_structural_positive_and_endpoint_argv_quality_resource_negative_guards']
    proof_path=HERE/(STEM+'CPU-proof-v1.json')
    proof=dict(schema='held_endpoint_actual_source_scalar_CPU_proof_v1',status='PASS',checks=checks,
        source_inverse=inverse,scorer_boundary_fixture=events,framework_GPU_Docker_network_calls=0,
        actual_training_or_quality_outcomes_simulated=False,old_dense_fixture_model_or_array_hashes_repeated=False,
        source_manifest_inherited_from=pin(HERE/'sft31-native-packed-backward-resume-20261008-host-layout-six-update-preparation-v1.json'),
        CPU=dict(affinity=[46],math_threads=1,AS_RSS_cap_bytes=128*2**20,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    write(proof_path,proof);prep['source_sha256'][str(proof_path)]=pin(proof_path)['sha256'];write(worker.PREP,prep)
    for arm,template in zip(worker.ENDPOINTS,templates.values()):
        write(HERE/(STEM+arm+'-manifest-preparation-v1.json'),dict(status='HELD',dispatch_allowed=False,preparation=pin(worker.PREP),
            prospective_manifest=template,root_changes='Only default_off true->false and source closure from admitted plan plus its AP pin; all other non-source fields byte unchanged.'))
    cpu=dict(schema='held_endpoint_source_full_state_lease_quality_CPU_readout_v1',default_off=True,dispatch_allowed=False,
        operation=None,actual_outputs=None,source_sha256={**prep['source_sha256'],str(worker.PREP):pin(worker.PREP)['sha256']},
        decision=prep['decision'],expected_result=str(HERE/(reader.STEM+'result-v1.json')),
        budget=dict(CPU=47,threads=1,RAM_GiB=2,worker_seconds=110,external_seconds=120),
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(reader.__file__)),'--run','--plan',str(reader.ADMITTED),
            '--output',str(HERE/(reader.STEM+'result-v1.json'))],
        root_latebinding='After both C0: operation exact expected_binding per arm; actual_outputs pins5 receipt/result/quality JSON plus12 startup/runtime JSON per job. CPU source closure=held sources+CPUprep+CPUreview+actualGPUsourceunion+GPUAP+MFs+actual_outputs.',
        expensive_reference_reads='Reuse previously earned semantic/numerical/layout data proof; no new F64, numerical fixture, initial-NLL inheritance or seed.' )
    write(reader.PREP,cpu)
    readiness=dict(schema='held_endpoint_root_admission_instructions_v1',status='HELD_READY_FOR_ROOT_REVIEW',
        GPU_preparation=pin(worker.PREP),CPU_preparation=pin(reader.PREP),worker=pin(worker.__file__),reader=pin(reader.__file__),CPU_proof=pin(proof_path),
        cost=feasibility['cost'],source_count=len(prep['source_sha256']),GPU_caps=prep['budget'],
        root_GPU_admission=dict(protected_fields='All preparation fields except default_off,dispatch_allowed,source_sha256,layout_validation_gate remain byte-identical.',
            shared_validation='Reuse exact earned gate and closure from original six-updateAP; frozen layout manifest/data policy unchanged. No full derived-data revalidation during timing.',
            source_formula='GPUAP sources = prep.sources + prep pin + own root review pin + mapped.layout_validation_closure(actual_gate). MF source inventory=GPUAP.sources+GPUAP pin; fixture pins already contained.',
            command_flags='Only template default_off true->false; dispatch_allowed stays true; source_sha256 filled from admitted GPUAP+its pin. Templates otherwise byte-identical.'),
        next10_not_executable_or_queued=True,quality_rule_changed_only_by_extra_stricter_selection_guard=True,
        schema_fields_reason={'endpoint_updates':'Bind each exact repeat/schedule/export/cache count.',
            'worker_arguments_by_arm':'Preserve original selected6 control while explicitly cycling candidate8.',
            'historical_selected6_reference':'Protect the existing selected quality endpoint instead of comparing only freshhot7.',
            'actual_outputs':'Late-bind actual C0/source/score/runtime evidence before CPU admission.',
            'complete_child_board_energy':'Measure broader actual energy with honest endpoints; do not replace loop or queue scopes.'})
    write(HERE/(STEM+'ready-v1.json'),readiness)
    assert not any(name in sys.modules for name in ('torch','numpy','triton','safetensors'))
    assert proof['CPU']['peak_RSS_bytes']<=128*2**20
    signal.alarm(0);print(json.dumps(readiness))


if __name__=='__main__':main()
