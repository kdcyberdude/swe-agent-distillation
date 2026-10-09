"""Default-off raw-Chrome source/shape attribution of selected E2B SFT.

Admission precedes trace reading. Missing/ambiguous joins remain in a conservative
95% denominator; profile durations never establish throughput or DRAM traffic.
"""
import argparse
import ast
from collections import defaultdict
from datetime import datetime,timezone
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import resource
import threading
import time

from e2b_pointer_profile_readout_v2_resume_20261008 import (
    argument,read,require,sha,trace_events,compact_trace,intervals_union,python_frame_bindings)
from e2b_norm_capture_readout_resume_20261008 import ROW_KEYS,IDENTITY
from e2b_pointer_profile_v2_resume_20261008 import PATCHES,DIAGNOSTIC_TABLE,fork_source

HERE=Path(__file__).resolve().parent
LABEL='e2b_selected_source_profile_resume_20261008_v2'
PLAN_SHA='156ffcfb2b21301ff4ffed6307e385a7908df6e0de65eca551b4197a0b0e743d'
MANIFEST_SHA='655ad45cf9a10600da5f9a92531754724f08d8a15eee5cae56c443abf1728d43'
WORKER_SHA='868999e84256b0d2d9dd156c7e35f29de71a246cec199306d75472c776b828b1'
PREPARATION_SHA='209691c080af52490629bf60180faa804b3849785c64b2e2d89052453ed46e69'
ROOT_ADMISSION_SHA='d7870014cdd5856530a31009102c4222135c7bcd48e643422658f8cd14ed1b16'
ROOT_ADMISSION=str(HERE/'e2b-selected-profile-resume-20261008-root-source-admission-v1.json')
ROOT_PEER=str(HERE/'e2b-selected-profile-resume-20261008-independent-source-review-v1.json')
ROOT_PEER_SHA='cb7b10abb6a717816852d5b7a81ecbc9aef57f740c6450bb6d191e4e667e92d8'
COVERAGE=.95
TARGETS={'aten::mul','aten::pow','aten::copy_','aten::_to_copy','aten::clone','aten::contiguous',
    'aten::mm','aten::bmm','aten::addmm','aten::linear','aten::mean','aten::sum','aten::rsqrt',
    'aten::reciprocal','aten::div','aten::rms_norm','aten::native_layer_norm'}
PREFIX='E2B/selected/module/'


def exact_rows(result,reference):
    require(all(result[key]==reference[key] for key in IDENTITY) and result['world_size']==6
            and result['campaign_mutations']==0 and result['diagnostic_timing'] is True,
            'Selected model/math/input/runtime identity differs')
    require([row['rank'] for row in result['per_rank']]==list(range(6)),'All six ranks required')
    repeated=[]
    for rank,actual in enumerate(result['per_rank']):
        control=reference['per_rank'][rank]
        require(actual['initial_adapter_sha256']==control['initial_adapter_sha256']
                and actual['parameter_names']==control['parameter_names'] and len(actual['parameter_names'])==100
                and len(actual['rows'])==2 and len(control['rows'])==7,'Initial state/parameter/schedule differs')
        for index,(row,old) in enumerate(zip(actual['rows'],control['rows'][:2])):
            require(all(row[key]==old[key] for key in ROW_KEYS) and row['repetition']==index
                    and row['profiled'] is (rank==2 and index==1)
                    and math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm']>0,
                    'All12 original warmup/update1 loss/gradient/input/optimizer witnesses differ')
        repeated.append({'rank':rank,'all_two_rows_exact':True,'profiled_rows':[row['profiled'] for row in actual['rows']]})
    return repeated


def admission(path,recipe):
    job,launch,receipt=[read(path/name) for name in ('job.json','launch.json','receipt.json')]
    expected=recipe['expected']
    require(path.name==job['label']==receipt['label']==LABEL
            and sha(path/'job.json')==expected['manifest_sha256']==launch['job_sha256'], 'Wrong exact profile manifest')
    require(receipt['reason']=='completed' and receipt['exit_code']==0 and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=180,
            'Original180s profile receipt failed; no exploratory override admitted')
    actual=[value.replace('{output}',str(path/'worker')) for value in job['command']]
    require(job['command']==expected['GPU_command'] and launch['command']==receipt['command']==actual
            and job['decision']==launch['decision']==receipt['decision']
            and job['source_sha256']==launch['source_sha256'],'Exact launch argv/source closure differs')
    require(job['kind']=='diagnostic' and job['diagnostic_timing'] is True
            and job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
            and len(launch['cores'])==len(set(launch['cores']))==26,'Exclusive six-GPU diagnostic/resource scope differs')
    planpath=argument(job['command'],'plan');digest=job['source_sha256'][planpath]
    require(digest==expected['GPU_plan_sha256'],'Unreviewed actual profile plan')
    for name,value in job['source_sha256'].items():require(sha(path/'sources'/value)==value,'Archived source changed: '+name)
    plan=read(path/'sources'/digest);prep=read(recipe['profile_preparation'])
    require(sha(recipe['profile_preparation'])==PREPARATION_SHA and plan['dispatch_admitted'] is True
            and prep['default_off'] is True and plan['default_off'] is False,
            'Original profile preparation/admission differs')
    for key,value in prep.items():
        if key not in {'dispatch_admitted','source_sha256','hold_reason','default_off'}:require(plan[key]==value,'Frozen profile scope differs: '+key)
    require(all(plan['source_sha256'].get(name)==value for name,value in prep['source_sha256'].items())
            and job['source_sha256']=={**plan['source_sha256'],planpath:digest}
            and job['source_sha256'][expected['GPU_worker']]==WORKER_SHA,'Archive/worker/preparation source closure differs')
    require(set(plan)-set(prep)=={'root_source_admission','root_source_admission_sha256'}
            and plan['root_source_admission']==ROOT_ADMISSION
            and plan['root_source_admission_sha256']==ROOT_ADMISSION_SHA
            and job['source_sha256'][ROOT_ADMISSION]==ROOT_ADMISSION_SHA
            and job['source_sha256'][ROOT_PEER]==ROOT_PEER_SHA,'Exact root admission additions/archive binding differs')
    root_review=read(path/'sources'/ROOT_ADMISSION_SHA)
    require(root_review['schema']=='e2b_selected_source_profile_root_admission_v1'
            and root_review['status']=='ADMITTED_BOUNDED_DIAGNOSTIC_ONLY'
            and root_review['preparation_sha256']==PREPARATION_SHA
            and root_review['independent_source_review']==ROOT_PEER
            and root_review['independent_source_review_sha256']==ROOT_PEER_SHA
            and all(root_review[key] is False for key in ('performance_evidence','quality_evidence',
                'actual_trace_or_future_outcome_read','hardware_limit_proven')),
            'Root source admission metadata/independent peer identity differs')
    for key in ('cpu_threads','worker_threads','max_ram_gib','timeout_seconds','max_gpu_memory_mib'):
        require(job[key]==prep['resources'][key],'Original profile resource cap differs: '+key)
    require(launch['uuids']==plan['uuids'] and launch['environment']['CUDA_VISIBLE_DEVICES'].split(',')==plan['uuids']
            and launch['environment']['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
            and all(launch['environment'][key]=='4' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),
            'Actual ordered UUID/math-thread environment differs')
    original=(path/'sources'/job['source_sha256'][plan['sft_worker']]).read_text();fork=fork_source(original)
    require(hashlib.sha256(fork.encode()).hexdigest()==plan['executed_source_fork_sha256']
            and (path/'worker/executed-sft-source-fork.py').read_text()==fork,'Actual original SFT fork/snapshot differs')
    restored=fork
    for old,new in reversed(PATCHES):require(restored.count(new)==1,'Unique inverse seam required');restored=restored.replace(new,old,1)
    anchor='            prof.export_chrome_trace(str(args.output / f"rank{rank}.trace.json"))\n'
    require(restored.count(anchor)==1,'Original Chrome export seam differs');restored=restored.replace(anchor,anchor+DIAGNOSTIC_TABLE,1)
    require(restored==original and ast.dump(ast.parse(restored),include_attributes=False)==ast.dump(ast.parse(original),include_attributes=False),
            'Instrumented SFT arithmetic AST differs')
    reference_path=Path(plan['repeatability']['reference_job'])
    require(str(reference_path)==recipe['reference']['job']
            and sha(reference_path/'worker/result.json')==recipe['reference']['result_sha256'],
            'Current selectedNorm6 reference result binding changed')
    rr=read(reference_path/'receipt.json');require(rr['reason']=='completed' and rr['exit_code']==0
        and rr['timed_out'] is False and not rr.get('resource_violation'),'Reference trajectory incomplete')
    result=read(path/'worker/result.json');reference=read(reference_path/'worker/result.json')
    repeated=exact_rows(result,reference);argv=[str(path/'worker') if value=='{output}' else value for value in plan['sft_arguments']]
    witnesses=[]
    for rank in range(6):
        profile=read(path/f'worker/selected-profile-runtime-rank{rank}.json')
        norm=read(path/f'worker/fused-norm-runtime-rank{rank}.json')
        pointer=read(path/f'worker/pointer-product-runtime-rank{rank}.json')
        compact=read(path/f'worker/compact-runtime-rank{rank}.json')
        composition=read(path/f'worker/compact-pointer-runtime-rank{rank}.json')
        require(profile['schema']=='e2b_selected_source_profile_runtime_v1' and profile['rank']==rank
                and profile['completed'] is True and profile['plan_sha256']==digest
                and profile['entry_sha256']==WORKER_SHA
                and profile['original_SFT_source_sha256']==job['source_sha256'][plan['sft_worker']]
                and profile['executed_source_fork_sha256']==plan['executed_source_fork_sha256']
                and profile['selected_norm_arm']=='fused' and profile['selected_compact_pointer'] is True
                and profile['profile_rank']==2 and profile['profile_repetition']==1
                and profile['record_shapes'] is True and profile['with_stack'] is True
                and profile['forward_annotation_registries']==(1 if rank==2 else 0)
                and profile['all_observer_methods_restored'] is True and profile['norm_loader_restored'] is True
                and profile['patched_nested_loader_count']==2 and profile['all_nested_loaders_restored'] is True
                and profile['backward_hooks']==profile['observer_tensor_clones']==profile['observer_tensor_references']==0
                and all(profile[key] is False for key in ('FunctionEvent_decoding','key_averages_table','export_stacks','PM_counter_sampling',
                    'automatic_promotion','performance_evidence','quality_evidence'))
                and profile['PM_separate_dependency']==plan['PM_separate_dependency']
                and 0<profile['worker_wall_seconds']<=170,'Actual source-profile/restoration/resource witness differs')
        # Seven-pass reference counters must not be compared to this two-pass capture.
        require(norm['schema']=='e2b_fused_norm_SFT_runtime_v1' and norm['rank']==rank and norm['completed'] is True
                and norm['plan_sha256']==digest and norm['entry_sha256']==job['source_sha256'][plan['norm_entry']]
                and norm['kernel_sha256']==job['source_sha256'][plan['norm_kernel']]
                and norm['norm_arm']=='fused' and norm['candidate_active'] is True
                and norm['original_norm_method_restored'] is True and norm['original_composition_delegations']==1
                and any(name.startswith('forward_') and value>0 for name,value in norm['calls'].items())
                and any(name.startswith('backward_') and value>0 for name,value in norm['calls'].items()),
                'Selected Norm source/runtime/candidate call scope differs')
        for value,arm in ((pointer,'pointer'),(compact,'compact')):
            require(value['rank']==rank and value['arm']==arm and value['completed'] is True
                    and value['plan_sha256']==digest and value['actual_original_SFT_argv']==argv,
                    'Selected compact/pointer actual argv/runtime differs')
        require((pointer['QK_calls']>0 and pointer['dP_calls']>0 and compact['backward_calls']>0) if rank in (2,3,4)
                else pointer['QK_calls']==pointer['dP_calls']==compact['backward_calls']==0,'Actual rank operator coverage differs')
        require(composition['schema']=='e2b_compact_pointer_composition_runtime_v1' and composition['rank']==rank
                and composition['arm']=='compact' and composition['completed'] is True and composition['plan_sha256']==digest
                and composition['entry_source_sha256']==job['source_sha256'][plan['composition_entry']]
                and composition['original_SFT_delegations']==1 and composition['compact_backward_enabled'] is True
                and composition['pointer_products_enabled_in_both_arms'] is True,'Actual composition witness differs')
        witnesses.append({'profile':profile,'norm':norm,'pointer':pointer,'compact':compact,'composition':composition})
    traces=sorted(file.name for file in (path/'worker').glob('rank*.trace.json'))
    require(traces==['rank2.trace.json'] and (path/'worker/rank2.trace.json').stat().st_size<=512*2**20
            and (path/'worker/rank2.source-attribution.json').stat().st_size<=128*2**20,'Unique bounded source trace/companion required')
    return {'job':job,'launch':launch,'receipt':receipt,'plan':plan,'result':result,'reference':reference_path,
        'repeated':repeated,'witnesses':witnesses}


def ancestor_index(cpu):
    threads=defaultdict(list)
    for index,row in enumerate(cpu):threads[(row['pid'],row['thread'])].append((index,row))
    result={}
    for rows in threads.values():
        active={};ends=[]
        for index,row in sorted(rows,key=lambda item:(item[1]['start_us'],-item[1]['end_us'],item[0])):
            while ends and ends[0][0]<row['start_us']:
                _,old=heapq.heappop(ends);active.pop(old,None)
            result[index]=sorted((candidate for candidate in active.values()
                if candidate['end_us']>=row['end_us']),key=lambda parent:parent['end_us']-parent['start_us'])
            if 'user_annotation' in row['cat'] or 'pinned_python_source' in row or 'Backward' in row['name']:
                require(len(active)<256,'Raw scope nesting exceeds bound')
                active[index]=row;heapq.heappush(ends,(row['end_us'],index))
    return result


def companion_metadata(companion,source_paths,source_pins):
    require(companion['schema']=='e2b_selected_raw_source_attribution_v1'
            and companion['observer_methods_restored'] is True
            and companion['tensor_values_captured']==companion['tensor_references_retained_by_observer']==0
            and all(companion[key] is False for key in ('FunctionEvent_decoding','key_averages_table','export_stacks')),
            'Actual passive source registry differs')
    calls=companion['module_calls'];sources=companion['module_sources'];bindings=python_frame_bindings(source_paths)
    require(len(calls)<=8192 and [row['ordinal'] for row in calls]==list(range(len(calls))),'Bounded scalar call registry differs')
    metadata=defaultdict(list)
    for call in calls:
        label=call['label'];require(label.startswith(PREFIX) and label in sources and type(call['grad_enabled']) is bool,
            'Unrecorded module/grad scope')
        for tensor in call['input_metadata']:
            require(isinstance(tensor['shape'],list) and isinstance(tensor['stride'],list)
                and len(tensor['shape'])==len(tensor['stride'])
                and all(type(n) is int and n>=0 for n in tensor['shape']+tensor['stride'])
                and isinstance(tensor['dtype'],str) and isinstance(tensor['device'],str),'Non-scalar or invalid input metadata')
        value={'input_metadata':call['input_metadata'],'grad_enabled':call['grad_enabled']}
        if value not in metadata[label]:metadata[label].append(value)
    verified={}
    for label,source in sources.items():
        require(label==PREFIX+source['module']+'/'+source['class'],'Companion label/class identity differs')
        accepted=[]
        for kind,value in source['forward_source'].items():
            if value is None:continue
            file=value['file'];name=f"{file}({value['first_line']}): {value['function']}"
            if file in source_pins and value['file_sha256']==source_pins[file] and name in bindings:
                accepted.append({'kind':kind,**value})
        if accepted:verified[label]=accepted
    return metadata,verified


def attribution(cpu,gpu,companion,source_paths,source_pins):
    metadata,verified=companion_metadata(companion,source_paths,source_pins)
    require(len(cpu)<=600000 and len(gpu)<=250000,'Compact retained event budget exceeded')
    ancestors=ancestor_index(cpu);by_id=defaultdict(list)
    for index,row in enumerate(cpu):
        if row['external_id'] is not None:by_id[row['external_id']].append((index,row))
    groups={};unresolved=[];unknown=[];non_targets=defaultdict(list);copies=defaultdict(list)
    target=proven=unknown_us=0.
    for kernel in gpu:
        if kernel['cat']!='kernel':copies[kernel['cat']+'/'+kernel['name']].append(kernel);continue
        candidates=by_id[kernel['external_id']]
        if len(candidates)!=1:
            possible=any(row['name'] in TARGETS for _,row in candidates)
            if possible:target+=kernel['duration_us'];unresolved.append({'kernel':kernel,'reason':'ambiguous_CPU_ExternalID'})
            else:unknown_us+=kernel['duration_us'];unknown.append({'kernel':kernel,'reason':'missing_or_ambiguous_CPU_ExternalID'})
            continue
        index,operation=candidates[0]
        parents=ancestors[index]
        norm_context=any(row['name'].startswith(PREFIX) and row['name'].endswith('/Gemma4RMSNorm')
            or 'pinned_python_source' in row and '/e2b_fused_norm_' in row['pinned_python_source']['path']
                and row['pinned_python_source']['function'] in {'forward','backward'}
            for row in [operation,*parents])
        if operation['name'] not in TARGETS and not norm_context:
            non_targets[operation['name']].append(kernel);continue
        target+=kernel['duration_us']
        modules=[row for row in parents if row['name'].startswith(PREFIX)]
        backward=[row for row in parents if 'Backward' in row['name']]
        module=modules[0] if modules else None
        direct=module is not None and (not backward or module['start_us']>=backward[0]['start_us']
                    and module['end_us']<=backward[0]['end_us'])
        frames=[row['pinned_python_source'] for row in parents if 'pinned_python_source' in row
            and row['pinned_python_source']['function'] in {'forward','backward','_backward','_attend',
                'packed_scores','packed_gradient','query_gradient','kv_gradient'}]
        # A generic engine frame or outer backward node is not owner evidence.
        if backward and not direct:
            frames=[frame for frame in frames if frame['function'] in {'backward','_backward'}]
        reason=None
        if module and not direct and not frames:reason='true_backward_forward_thread_identity_not_independently_observed'
        elif direct and (module['name'] not in verified or not metadata[module['name']]):reason='module_actual_callable_not_pinned_or_missing_scalar_registry'
        elif not direct and not frames:reason='no_unique_owner_source_scope'
        if not isinstance(operation['input_shapes'],list) or not operation['input_shapes']:
            reason='operator_represented_input_shapes_missing'
        if reason:
            unresolved.append({'kernel':kernel,'CPU_operation':operation,'reason':reason});continue
        proof={'module_label':module['name'] if direct else None,
            'module_class':module['name'].rsplit('/',1)[-1] if direct else None,
            'source_phase':'checkpoint_replay_forward' if direct and backward else 'forward' if direct else 'backward' if backward else 'source_scoped_operation',
            'pinned_source_frames':frames,'actual_module_callable':verified.get(module['name'],[]) if direct else [],
            'module_input_metadata_variants':metadata.get(module['name'],[]) if direct else [],
            'operator_input_shapes':operation['input_shapes'],'operator_input_types':operation['input_types'],
            'operator_input_strides':operation['input_strides'],'route':'unique_ExternalID_same_OS_thread_contained_raw_source',
            'dtype_scope':'Actual raw CPU operator Input type; passive module inputs do not establish internal dtype.'}
        proven+=kernel['duration_us'];key=json.dumps({'CPU_operation':operation['name'],**proof},sort_keys=True)
        if key not in groups:groups[key]={'CPU_operation':operation['name'],**proof,'kernels':[]}
        groups[key]['kernels'].append(kernel)
    for group in groups.values():
        rows=group['kernels'];group.update(kernel_count=len(rows),kernel_sum_us=math.fsum(row['duration_us'] for row in rows),
            kernel_union_us=intervals_union([(row['start_us'],row['end_us']) for row in rows]))
    denominator=target+unknown_us;known=proven/target if target else 0.;conservative=proven/denominator if denominator else 0.
    intervals=[(row['start_us'],row['end_us']) for row in gpu if row['cat']=='kernel']
    return {'coverage':{'threshold':COVERAGE,'known_target_kernel_sum_us':target,'proven_target_kernel_sum_us':proven,
        'known_target_provenance_fraction':known,'unmapped_or_ambiguous_unknown_kernel_sum_us':unknown_us,
        'conservative_fraction_with_all_unknown_kernel_time':conservative,
        'gate_passed':target>0 and known>=COVERAGE and conservative>=COVERAGE,
        'rule':'95% unique target duration AND95% with ALL unmapped/ambiguous kernel duration added; no unknown removal.'},
        'groups':sorted(groups.values(),key=lambda row:row['kernel_sum_us'],reverse=True),
        'unresolved_target_kernels':unresolved,'unknown_external_ID_kernels':unknown,
        'known_non_target_kernel_cost':{name:{'count':len(rows),'sum_us':math.fsum(row['duration_us'] for row in rows)} for name,rows in non_targets.items()},
        'device_time':{'kernel_count':len(intervals),'kernel_union_us':intervals_union(intervals),
            'raw_kernel_sum_us':math.fsum(row['duration_us'] for row in gpu if row['cat']=='kernel'),'diagnostic_only':True},
        'memory_copy_and_memset':{name:{'count':len(rows),'sum_us':math.fsum(row['duration_us'] for row in rows),
            'union_us':intervals_union([(row['start_us'],row['end_us']) for row in rows]),
            'reported_bytes':[row['reported_bytes'] for row in rows],'PCIe_wire_bandwidth_inferred':False} for name,rows in copies.items()},
        'module_registry':{'calls':len(companion['module_calls']),'labels':len(metadata),'verified_actual_callable_labels':len(verified)},
        'thread_identity':{'FunctionEvent_available':False,'logical_to_OS_thread_identity_assumed':False,
            'true_backward_to_forward_join':'Unqualified unless separately observed forward-thread identity; no sequence-only guess.'}}


def analyze(path,recipe):
    item=admission(path,recipe);plan=item['plan'];worker=path/'worker'
    trace=worker/'rank2.trace.json';companion_file=worker/'rank2.source-attribution.json'
    source_paths=[name for name in plan['source_sha256'] if name.endswith('.py')
        and ('/torch/' not in name or name.endswith('/torch/nn/modules/linear.py'))]
    # Original paths establish recorded namespaces; immutable archive was already verified.
    for name in source_paths:require(sha(name)==plan['source_sha256'][name],'Current source namespace bytes changed')
    cpu,gpu=compact_trace(trace_events(trace),source_paths)
    require(cpu and gpu and all(row['device']==2 for row in gpu),'Only rank2 physicalGPU2 raw activities allowed')
    companion=read(companion_file)
    require(companion['raw_chrome_trace']==trace.name and companion['raw_chrome_bytes']==trace.stat().st_size,
            'Companion trace extent differs')
    result=attribution(cpu,gpu,companion,source_paths,plan['source_sha256'])
    result.update(schema='e2b_selected_profile_readout_v2',created_utc=datetime.now(timezone.utc).isoformat(),
        status='DIAGNOSTIC_SOURCE_ATTRIBUTION_COMPLETE' if result['coverage']['gate_passed'] else 'DIAGNOSTIC_SOURCE_ATTRIBUTION_INCOMPLETE',
        profile_job=str(path),profile_receipt=item['receipt'],profile_budget_gate_passed=True,
        original_reader_v1_source_review_blocker='DEFAULT_OFF_TRANSITION_MISMATCH_RETAINED_BEFORE_TRACE',
        all12_selectedNorm_reference_rows_exact=True,same_implementation_repeatability=item['repeated'],
        runtime_witnesses=item['witnesses'],source_sha256=item['job']['source_sha256'],
        trace_events_retained={'CPU':len(cpu),'GPU':len(gpu)},
        evidence_sha256={str(file):sha(file) for file in [Path(__file__),Path(recipe['profile_preparation']),path/'job.json',
            path/'launch.json',path/'receipt.json',worker/'result.json',trace,companion_file,item['reference']/'worker/result.json']},
        automatic_promotion=False,training_speedup_inferred=False,admitted_performance_evidence=False,
        admitted_quality_evidence=False,hardware_limit_proven=False,
        original_profile_failures={'cost_180s':'FAIL_RETAINED_182.17760563000047','coverage_95percent':'FAIL_RETAINED_81.111percent'},
        limits=['Only measured source/shape hypotheses for a bounded affected-operation or critical-rank screen.',
            'Raw shapes/stack profiler affects lifetime/scheduling; kernel sums/scopes are not whole-step or unbiased throughput.',
            'Internal dtypes/strides are only raw operator metadata; module input metadata is separate.',
            'No FunctionEvent target registry; no logical forward thread equals OS-thread assumption; unresolved source remains visible.',
            'Custom kernels without a unique target CPU operation AND represented shape are unknown, never inferred from kernel names.',
            'PM is a separately prepared source-bound job; this trace establishes no actual DRAM/PCIe wire bytes.'])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:print(json.dumps({'status':'prepared_only','GPU_calls':0,'actual_trace_reads':0,'framework_imports':0}));return
    require(args.plan and args.output,'Declare root-admitted CPU recipe and fresh output')
    recipe=read(args.plan);require(recipe['schema']=='e2b_selected_profile_readout_preparation_v2'
        and recipe['dispatch_admitted'] is True,'Selected profile CPU readout has no root admission')
    require(recipe['expected']['GPU_plan_sha256']==PLAN_SHA and recipe['expected']['manifest_sha256']==MANIFEST_SHA
        and Path(recipe['job']).name==LABEL and recipe['coverage_threshold']==COVERAGE,'Frozen profile evidence/coverage identity differs')
    require(len(os.sched_getaffinity(0))==2,'Exactly two inherited CPU cores required')
    began,stop=time.monotonic(),threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic()-began>170 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>2*2**30:os._exit(86)
    watcher=threading.Thread(target=guard,daemon=True);watcher.start()
    try:
        for name,digest in recipe['source_sha256'].items():require(sha(name)==digest,'Frozen reader/prespec source changed')
        result=analyze(Path(recipe['job']),recipe);result['CPU_plan_sha256']=sha(args.plan)
        result['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),'threads':2,'wall_seconds':time.monotonic()-began,
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'RAM_cap_GiB':2,
            'worker_timeout_seconds':170,'framework_imports':0,'GPU_calls':0,'models_loaded':0}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps({'status':result['status'],'path':str(args.output),'sha256':sha(args.output),'CPU_resources':result['CPU_resources']}))
    finally:stop.set();watcher.join(timeout=1)


if __name__=='__main__':main()
