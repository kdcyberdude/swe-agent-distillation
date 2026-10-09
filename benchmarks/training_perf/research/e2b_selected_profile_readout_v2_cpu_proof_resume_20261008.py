"""Tiny raw-Chrome provenance/admission guard proof; no real trace or tensors."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'e2b_selected_profile_readout_v2_resume_20261008.py'
spec=importlib.util.spec_from_file_location('_selected_raw_reader_proof',SOURCE)
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
began=time.monotonic();checks=[]
def passed(name,fn):fn();checks.append({'name':name,'pass':True})
def rejected(name,fn):
    try:fn()
    except (ValueError,KeyError,TypeError,IndexError):checks.append({'name':name,'pass':True});return
    raise AssertionError('Invalid synthetic evidence accepted: '+name)

def event(name,start,end,external=None,thread=11,category='cpu_op',shapes=None):
    return {'name':name,'cat':category,'pid':1,'thread':thread,'start_us':start,'end_us':end,
        'duration_us':end-start,'external_id':external,'sequence_nr':1,'fwd_thread':1,
        'input_shapes':[[1,5,8]] if shapes is None else shapes,'input_types':['c10::BFloat16'],
        'input_strides':[[40,8,1]]}
def kernel(external,start=12,end=18):
    return {**event('kernel_symbol_is_not_source',start,end,external,2,'kernel'),
        'device':2,'stream':7,'reported_bytes':None}

with tempfile.TemporaryDirectory(prefix='selected-profile-reader-proof-') as tmp:
    root=Path(tmp);source=root/'model.py';source.write_text('def forward(value):\n    return value\n')
    digest=r.sha(source);label=r.PREFIX+'layer.norm/Gemma4RMSNorm'
    meta={'shape':[1,5,8],'stride':[40,8,1],'dtype':'torch.bfloat16','device':'cuda:2','requires_grad':True}
    companion={'schema':'e2b_selected_raw_source_attribution_v1','observer_methods_restored':True,
        'tensor_values_captured':0,'tensor_references_retained_by_observer':0,
        'FunctionEvent_decoding':False,'key_averages_table':False,'export_stacks':False,
        'module_calls':[{'ordinal':0,'label':label,'input_metadata':[meta],'grad_enabled':True}],
        'module_sources':{label:{'module':'layer.norm','class':'Gemma4RMSNorm','scalar_attributes':{'eps':1e-6},
            'parameters':[],'forward_source':{'actual_callable':{'file':str(source),'first_line':1,'function':'forward',
                'qualname':'forward','file_sha256':digest},'unwrapped_callable':None}}}}
    rows=[event(label,0,100,10,category='user_annotation'),event('aten::mul',10,20,20)]
    def assess(cpu=None,gpu=None,comp=None):return r.attribution(rows if cpu is None else cpu,
        [kernel(20)] if gpu is None else gpu,companion if comp is None else comp,[str(source)],{str(source):digest})
    good=assess()
    passed('unique_same_OS_contained_module_actual_callable_and_operator_shape',lambda:r.require(
        good['coverage']['gate_passed'] and good['groups'][0]['module_class']=='Gemma4RMSNorm'
        and good['groups'][0]['operator_input_types']==['c10::BFloat16'],'valid'))
    passed('dtype_and_module_input_metadata_kept_separate',lambda:r.require(
        'dtype_scope' in good['groups'][0] and good['groups'][0]['module_input_metadata_variants'][0]['input_metadata'][0]==meta,'dtype'))
    bad=[*rows,event('aten::mul',10,20,20)]
    passed('ambiguous_ExternalID_stays_unresolved',lambda:r.require(
        assess(cpu=bad)['coverage']['gate_passed'] is False and len(assess(cpu=bad)['unresolved_target_kernels'])==1,'ambiguous'))
    passed('unknown_kernel_cost_in_conservative_denominator',lambda:r.require(
        assess(gpu=[kernel(20),kernel(999,22,28)])['coverage']['conservative_fraction_with_all_unknown_kernel_time']==.5,'unknown'))
    foreign=copy.deepcopy(rows);foreign[1]['thread']=12
    passed('different_OS_thread_parent_rejected',lambda:r.require(assess(cpu=foreign)['coverage']['gate_passed'] is False,'thread'))
    partial=copy.deepcopy(rows);partial[0]['end_us']=15
    passed('overlap_without_full_containment_rejected',lambda:r.require(assess(cpu=partial)['coverage']['gate_passed'] is False,'interval'))
    absent=copy.deepcopy(rows);absent[1]['input_shapes']=[]
    passed('missing_operator_represented_shapes_unqualified',lambda:r.require(assess(cpu=absent)['coverage']['gate_passed'] is False,'shapes'))
    wrong=copy.deepcopy(companion);wrong['module_sources'][label]['forward_source']['actual_callable']['file_sha256']='0'*64
    passed('actual_callable_wrong_source_pin_unqualified',lambda:r.require(assess(comp=wrong)['coverage']['gate_passed'] is False,'pin'))
    wrong=copy.deepcopy(companion);wrong['module_calls'][0]['ordinal']=2
    rejected('registry_ordinal_gap',lambda:assess(comp=wrong))
    wrong=copy.deepcopy(companion);wrong['tensor_values_captured']=1
    rejected('captured_tensor_values_refused',lambda:assess(comp=wrong))
    backward=[rows[0],event('MulBackward0',40,90,30),event('aten::mul',55,60,20)]
    passed('logical_forward_thread_not_assumed_from_sequence_alone',lambda:r.require(
        assess(cpu=backward,gpu=[kernel(20,56,59)])['coverage']['gate_passed'] is False,'forward identity'))
    replay=[event('MulBackward0',0,100,30),event(label,40,80,10,category='user_annotation'),event('aten::mul',55,60,20)]
    passed('nearer_inner_module_proves_checkpoint_replay',lambda:r.require(
        assess(cpu=replay,gpu=[kernel(20,56,59)])['groups'][0]['source_phase']=='checkpoint_replay_forward','replay'))
    custom=[rows[0],event('custom_launch',10,20,20,shapes=[])]
    passed('norm_custom_without_operator_shapes_not_excluded_as_nontarget',lambda:r.require(
        assess(cpu=custom)['coverage']['known_target_kernel_sum_us']==6
        and assess(cpu=custom)['coverage']['gate_passed'] is False,'custom'))
    nccl=[rows[0],event('nccl:all_reduce',101,120,20)]
    passed('uniquely_known_non_target_retained_separately',lambda:r.require(
        assess(cpu=nccl)['known_non_target_kernel_cost']['nccl:all_reduce']['sum_us']==6,'non-target'))
    main_frame={**event('main',0,100,55,category='python_function'),'pinned_python_source':{'path':str(root/'e2b_fused_norm_fake.py'),'definition_line':1,'function':'main'}}
    main_rows=[main_frame,event('nccl:all_reduce',10,20,20)]
    passed('outer_norm_main_is_not_norm_operator_context',lambda:r.require(
        'nccl:all_reduce' in assess(cpu=main_rows)['known_non_target_kernel_cost'],'main'))
    main_rows=[main_frame,event('aten::mul',10,20,20)]
    passed('outer_driver_main_is_not_arithmetic_owner_provenance',lambda:r.require(
        assess(cpu=main_rows)['coverage']['gate_passed'] is False,'driver'))
    passed('overlapping_kernel_sum_not_union',lambda:r.require(
        assess(gpu=[kernel(20),kernel(20,15,21)])['device_time']['raw_kernel_sum_us']==12
        and assess(gpu=[kernel(20),kernel(20,15,21)])['device_time']['kernel_union_us']==9,'union'))
    text={'traceEvents':[{'name':'aten::mm','cat':'cpu_op','ph':'X','pid':1,'tid':11,'ts':10,'dur':10,
        'args':{'External id':20,'Input Dims':[[1,5,8]],'Input type':['c10::BFloat16'],'Input Strides':[[40,8,1]]}},
        {'name':'mma','cat':'kernel','ph':'X','pid':0,'tid':7,'ts':12,'dur':6,
            'args':{'External id':20,'device':2,'stream':7}}]}
    trace=root/'synthetic.trace.json';trace.write_text(json.dumps(text))
    cpu,gpu=r.compact_trace(r.trace_events(trace),[str(source)])
    passed('bounded_stream_preserves_raw_ID_shapes_dtype_stride',lambda:r.require(
        len(cpu)==len(gpu)==1 and cpu[0]['input_types']==['c10::BFloat16'] and cpu[0]['input_strides']==[[40,8,1]],'stream'))
    broken=root/'broken.json';broken.write_text('{"traceEvents":[{"name":"partial"')
    rejected('incomplete_Chrome_record',lambda:list(r.trace_events(broken)))

    identity={key:'same' for key in r.IDENTITY};identity.update(world_size=6,campaign_mutations=0,diagnostic_timing=True)
    observed={**identity,'per_rank':[]};reference={**identity,'per_rank':[]}
    for rank in range(6):
        sequence=[]
        for index in range(7):
            row={key:1 for key in r.ROW_KEYS};row.update(repetition=index,warmup=index==0,
                gradient_sha256='gradient'+str(index),global_loss_contribution=.2,adapter_grad_norm=.1,
                profiled=rank==2 and index==1);sequence.append(row)
        common={'rank':rank,'initial_adapter_sha256':'initial','parameter_names':[str(i) for i in range(100)]}
        observed['per_rank'].append({**common,'rows':copy.deepcopy(sequence[:2])})
        reference['per_rank'].append({**common,'rows':copy.deepcopy(sequence)})
    passed('all12_current_selected_first_two_rows_exact',lambda:r.exact_rows(observed,reference))
    for name,change in [('gradient',lambda x:x['per_rank'][3]['rows'][1].update(gradient_sha256='changed')),
        ('loss',lambda x:x['per_rank'][2]['rows'][1].update(global_loss_contribution=.3)),
        ('initial',lambda x:x['per_rank'][4].update(initial_adapter_sha256='wrong')),
        ('model',lambda x:x.update(precision='wrong')),('missing_rank',lambda x:x['per_rank'].pop()),
        ('extra_step',lambda x:x['per_rank'][1]['rows'].append(copy.deepcopy(x['per_rank'][1]['rows'][1]))),
        ('profile_wrongrank',lambda x:x['per_rank'][0]['rows'][1].update(profiled=True))]:
        bad=copy.deepcopy(observed);change(bad);rejected('trajectory_'+name,lambda bad=bad:r.exact_rows(bad,reference))
    # Exercise receipt gate before archive/source/trace reads with tiny synthetic files.
    path=root/r.LABEL;path.mkdir();job={'label':r.LABEL};launch={'job_sha256':''}
    receipt={'label':r.LABEL,'reason':'completed','exit_code':0,'timed_out':False,'resource_violation':None,'wall_seconds':180.001}
    (path/'job.json').write_text(json.dumps(job));launch['job_sha256']=r.sha(path/'job.json')
    (path/'launch.json').write_text(json.dumps(launch));(path/'receipt.json').write_text(json.dumps(receipt))
    recipe={'expected':{'manifest_sha256':launch['job_sha256']}}
    rejected('strict180s_overrun_rejects_before_trace_source_reads',lambda:r.admission(path,recipe))
    receipt.update(wall_seconds=10,resource_violation='RAM');(path/'receipt.json').write_text(json.dumps(receipt))
    rejected('resource_failure_before_trace',lambda:r.admission(path,recipe))


# Full synthetic actual-v2 launch/admission graph, still before trace parsing.
# Large inherited source archives and old-control I/O are explicitly mocked;
# actual reviewed preparation/manifest/plan/root metadata and original SFT text
# are tiny real source inputs. No actual new profile runtime/trace/result is read.
with tempfile.TemporaryDirectory(prefix='selected-profile-v2-admit-proof-') as tmp:
    path=Path(tmp)/r.LABEL;worker=path/'worker';sources=path/'sources';worker.mkdir(parents=True);sources.mkdir()
    manifest_path=HERE/'e2b-selected-profile-resume-20261008-manifest-v2.json'
    plan_path=HERE/'e2b-selected-profile-resume-20261008-admitted-plan-v2.json'
    preparation=HERE/'e2b-selected-profile-resume-20261008-preparation-v1.json'
    job=r.read(manifest_path);plan=r.read(plan_path);digest=r.sha(plan_path)
    (path/'job.json').write_bytes(manifest_path.read_bytes())
    original=Path(plan['sft_worker']).read_text();(worker/'executed-sft-source-fork.py').write_text(r.fork_source(original))
    (worker/'rank2.trace.json').write_text('{"traceEvents":[]}\n');(worker/'rank2.source-attribution.json').write_text('{}\n')
    real={digest:plan_path,r.ROOT_ADMISSION_SHA:Path(r.ROOT_ADMISSION),r.ROOT_PEER_SHA:Path(r.ROOT_PEER),
        job['source_sha256'][plan['sft_worker']]:Path(plan['sft_worker'])}
    mocked={}
    for name,value in job['source_sha256'].items():
        file=sources/value
        if value in real:file.write_bytes(real[value].read_bytes())
        else:file.write_bytes(b'tiny synthetic inherited archive placeholder');mocked[str(file)]=value
    command=[v.replace('{output}',str(worker)) for v in job['command']]
    launch={'job_sha256':r.sha(path/'job.json'),'source_sha256':job['source_sha256'],'command':command,
        'gpus':list(range(6)),'decision':job['decision'],'cores':list(range(26)),'uuids':plan['uuids'],
        'environment':{'CUDA_VISIBLE_DEVICES':','.join(plan['uuids']),'CUDA_DEVICE_ORDER':'PCI_BUS_ID',
            'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4'}}
    receipt={'label':r.LABEL,'reason':'completed','exit_code':0,'timed_out':False,'resource_violation':None,
        'wall_seconds':20.,'command':command,'gpus':list(range(6)),'decision':job['decision']}
    (path/'launch.json').write_text(json.dumps(launch));(path/'receipt.json').write_text(json.dumps(receipt))
    reference_path=Path(plan['repeatability']['reference_job']);fake_sha='qualified_original_reference'
    common={key:'same' for key in r.IDENTITY};common.update(world_size=6,campaign_mutations=0,diagnostic_timing=True)
    result={**common,'per_rank':[]};reference={**common,'per_rank':[]}
    for rank in range(6):
        sequence=[]
        for index in range(7):
            row={key:1 for key in r.ROW_KEYS};row.update(repetition=index,warmup=index==0,gradient_sha256='g'+str(index),
                global_loss_contribution=.2,adapter_grad_norm=.1,profiled=rank==2 and index==1);sequence.append(row)
        identity={'rank':rank,'initial_adapter_sha256':'initial','parameter_names':[str(i) for i in range(100)]}
        result['per_rank'].append({**identity,'rows':copy.deepcopy(sequence[:2])})
        reference['per_rank'].append({**identity,'rows':copy.deepcopy(sequence)})
        profile={'schema':'e2b_selected_source_profile_runtime_v1','rank':rank,'completed':True,
            'plan_sha256':digest,'entry_sha256':r.WORKER_SHA,'original_SFT_source_sha256':job['source_sha256'][plan['sft_worker']],
            'executed_source_fork_sha256':plan['executed_source_fork_sha256'],'selected_norm_arm':'fused','selected_compact_pointer':True,
            'profile_rank':2,'profile_repetition':1,'record_shapes':True,'with_stack':True,
            'forward_annotation_registries':1 if rank==2 else 0,'all_observer_methods_restored':True,'norm_loader_restored':True,
            'patched_nested_loader_count':2,'all_nested_loaders_restored':True,'backward_hooks':0,'observer_tensor_clones':0,
            'observer_tensor_references':0,'FunctionEvent_decoding':False,'key_averages_table':False,'export_stacks':False,
            'PM_counter_sampling':False,'automatic_promotion':False,'performance_evidence':False,'quality_evidence':False,
            'PM_separate_dependency':plan['PM_separate_dependency'],'worker_wall_seconds':15.}
        norm={'schema':'e2b_fused_norm_SFT_runtime_v1','rank':rank,'completed':True,'plan_sha256':digest,
            'entry_sha256':job['source_sha256'][plan['norm_entry']],'kernel_sha256':job['source_sha256'][plan['norm_kernel']],
            'norm_arm':'fused','candidate_active':True,'original_norm_method_restored':True,'original_composition_delegations':1,
            'calls':{'forward_1536_scale1':4,'backward_1536_scale1':2}}
        argv=[str(worker) if v=='{output}' else v for v in plan['sft_arguments']]
        pointer={'rank':rank,'arm':'pointer','completed':True,'plan_sha256':digest,'actual_original_SFT_argv':argv,
            'QK_calls':28 if rank in (2,3,4) else 0,'dP_calls':28 if rank in (2,3,4) else 0}
        compact={'rank':rank,'arm':'compact','completed':True,'plan_sha256':digest,'actual_original_SFT_argv':argv,
            'backward_calls':28 if rank in (2,3,4) else 0}
        composition={'schema':'e2b_compact_pointer_composition_runtime_v1','rank':rank,'arm':'compact','completed':True,
            'plan_sha256':digest,'entry_source_sha256':job['source_sha256'][plan['composition_entry']],
            'original_SFT_delegations':1,'compact_backward_enabled':True,'pointer_products_enabled_in_both_arms':True}
        for filename,value in [(f'selected-profile-runtime-rank{rank}.json',profile),(f'fused-norm-runtime-rank{rank}.json',norm),
            (f'pointer-product-runtime-rank{rank}.json',pointer),(f'compact-runtime-rank{rank}.json',compact),
            (f'compact-pointer-runtime-rank{rank}.json',composition)]:
            (worker/filename).write_text(json.dumps(value))
    (worker/'result.json').write_text(json.dumps(result))
    recipe={'expected':{'manifest_sha256':r.MANIFEST_SHA,'GPU_plan_sha256':r.PLAN_SHA,'GPU_command':job['command'],
        'GPU_worker':str(HERE/'e2b_selected_profile_resume_20261008.py')},'profile_preparation':str(preparation),
        'reference':{'job':str(reference_path),'result_sha256':fake_sha}}
    prior_sha,prior_read=r.sha,r.read
    altered_plan={};altered_root={}
    def synthetic_sha(file):
        file=str(file)
        if file==str(reference_path/'worker/result.json'):return fake_sha
        if file in mocked:
            r.require(Path(file).read_bytes()==b'tiny synthetic inherited archive placeholder','Synthetic archive substitution')
            return mocked[file]
        return prior_sha(file)
    def synthetic_read(file):
        file=Path(file)
        if file==reference_path/'worker/result.json':return copy.deepcopy(reference)
        if file==reference_path/'receipt.json':return {'reason':'completed','exit_code':0,'timed_out':False,'resource_violation':None}
        if file==sources/digest and altered_plan:return copy.deepcopy(altered_plan)
        if file==sources/r.ROOT_ADMISSION_SHA and altered_root:return copy.deepcopy(altered_root)
        return prior_read(file)
    r.sha,r.read=synthetic_sha,synthetic_read
    try:
        passed('full_synthetic_actual_v2_launch_contract_before_trace',lambda:r.require(
            len(r.admission(path,recipe)['witnesses'])==6,'full graph'))
        altered_plan.update(plan);altered_plan['default_off']=True
        rejected('admitted_defaultoff_must_explicitly_false',lambda:r.admission(path,recipe));altered_plan.clear()
        altered_plan.update(plan);altered_plan['root_source_admission_sha256']='changed'
        rejected('wrong_root_source_admission_pin',lambda:r.admission(path,recipe));altered_plan.clear()
        altered_plan.update(plan);altered_plan['new_unreviewed_field']='hidden'
        rejected('extra_root_plan_metadata_not_silently_accepted',lambda:r.admission(path,recipe));altered_plan.clear()
        altered_root.update(prior_read(sources/r.ROOT_ADMISSION_SHA));altered_root['performance_evidence']=True
        rejected('root_diagnostic_scope_cannot_be_performance',lambda:r.admission(path,recipe));altered_root.clear()
        altered_root.update(prior_read(sources/r.ROOT_ADMISSION_SHA));altered_root['independent_source_review_sha256']='wrong'
        rejected('root_peer_metadata_pin_mismatch',lambda:r.admission(path,recipe));altered_root.clear()
        profile_file=worker/'selected-profile-runtime-rank2.json';profile_value=prior_read(profile_file)
        bad=copy.deepcopy(profile_value);bad['all_nested_loaders_restored']=False;profile_file.write_text(json.dumps(bad))
        rejected('actual_runtime_loader_restoration_failure',lambda:r.admission(path,recipe));profile_file.write_text(json.dumps(profile_value))
        bad=copy.deepcopy(result);bad['per_rank'][2]['rows'][1]['gradient_sha256']='changed';(worker/'result.json').write_text(json.dumps(bad))
        rejected('full_admission_selected_gradient_mismatch',lambda:r.admission(path,recipe));(worker/'result.json').write_text(json.dumps(result))
        source_file=Path(next(iter(mocked)));backup=source_file.read_bytes();source_file.write_bytes(b'changed')
        rejected('inherited_archive_substitution',lambda:r.admission(path,recipe));source_file.write_bytes(backup)
    finally:r.sha,r.read=prior_sha,prior_read


source=SOURCE.read_text();tree=ast.parse(source)
passed('no_framework_imports',lambda:r.require(not any(isinstance(node,(ast.Import,ast.ImportFrom))
    and ('torch' in ast.unparse(node) or 'numpy' in ast.unparse(node)) for node in ast.walk(tree)),'imports'))
passed('defaultoff_no_trace_framework_output',lambda:r.require(json.loads(subprocess.check_output(
    [sys.executable,str(SOURCE)],text=True))['actual_trace_reads']==0,'default'))
with tempfile.TemporaryDirectory() as tmp:
    plan=Path(tmp)/'held.json';output=Path(tmp)/'never.json'
    plan.write_text(json.dumps({'schema':'e2b_selected_profile_readout_preparation_v2','dispatch_admitted':False}))
    process=subprocess.run([sys.executable,str(SOURCE),'--run','--plan',str(plan),'--output',str(output)],capture_output=True,text=True)
    passed('held_cpuplan_rejects_before_actual_trace',lambda:r.require(process.returncode!=0 and not output.exists(),'held'))
passed('coverage_threshold95_unchanged',lambda:r.require(r.COVERAGE==.95,'threshold'))
passed('no_GPU_or_framework_imported',lambda:r.require('torch' not in sys.modules and 'numpy' not in sys.modules,'runtime'))
report={'schema':'e2b_selected_profile_readout_CPU_proof_v2','status':'PASS','reader_sha256':r.sha(SOURCE),
    'proof_source_sha256':r.sha(__file__),'checks':checks,'checks_passed':len(checks),
    'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,'framework_imports':0,
        'actual_trace_reads':0,'actual_tensor_payload_reads':0},
    'limits':['Tiny synthetic source/trace/companion/trajectory plus actual-v2 full launch/admission graph; inherited large archive hashes/control I/O mocked explicitly; no actual new profile read.',
        'No FunctionEvent registry means unsupported backward owner/thread joins stay unresolved; threshold unchanged.']}
output=HERE/'e2b-selected-profile-readout-resume-20261008-cpu-proof-v2.json'
output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps({'status':'PASS','checks':len(checks),'path':str(output),'sha256':r.sha(output),'CPU_resources':report['CPU_resources']}))
