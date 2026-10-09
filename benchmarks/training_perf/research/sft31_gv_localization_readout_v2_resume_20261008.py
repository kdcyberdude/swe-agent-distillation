"""Default-off independent scalar attribution; fixed ideal-reference gates stay."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

from sft31_gv_localization_operation_v2_resume_20261008 import HERE,ROOT,KEYS,COORDINATES,ARMS,BUDGET,TARGET,require,read,sha
from sft31_pivot_gq_gang_readout_resume_20261008 import header


def expected_shapes():
    shapes={}
    for arm in ARMS:
        shapes[arm+'_gV_shared_F32']=('F32',[4,512])
        shapes[arm+'_gV_selected_BF16']=('BF16',[4,512])
        shapes[arm+'_gV_per_head_F32']=('F32',[8,4,512])
        shapes[arm+'_gV_tile_partials_F32']=('F32',[8,64,4,512])
    for arm in ('control','tc'):
        shapes[arm+'_P_F32']=('F32',[8,2047,2047])
        shapes[arm+'_scores_selected_F32']=('F32',[8,2047,4])
        shapes[arm+'_P_components_BF16']=('BF16',[3,8,2047,4])
    for gang in range(2):
        for name in ('row_max','denominator','centered_delta'):shapes[f'gang{gang}_{name}_F32']=('F32',[4,2047])
    return shapes


def value(bits):
    import numpy as np
    return (bits.astype(np.uint32)<<16).view(np.float32).astype(np.float64)


def arrays(path,expected):
    import numpy as np
    entries,base=header(path);require(set(entries)==set(expected),'Exact proof tensor set required')
    result={};intervals=[]
    for name,(dtype,shape) in expected.items():
        e=entries[name];left,right=e['data_offsets'];width=2 if dtype=='BF16' else 4
        require(e['dtype']==dtype and e['shape']==shape and type(left) is type(right) is int
            and 0<=left<right and right-left==math.prod(shape)*width,'Exact proof tensor header required: '+name)
        x=np.memmap(path,mode='r',dtype='<u2' if dtype=='BF16' else '<f4',offset=base+left,shape=shape)
        if name.endswith('_scores_selected_F32'):
            for slot,key in enumerate(KEYS):require(bool(np.isfinite(x[:,key:,slot]).all()),'Allowed selected scores nonfinite')
        else:
            flat=x.reshape(-1)
            for first in range(0,x.size,2**20):
                block=flat[first:first+2**20]
                require(not bool(np.any((block&0x7f80)==0x7f80)) if dtype=='BF16' else bool(np.isfinite(block).all()),'Proof nonfinite: '+name)
        result[name]=x;intervals.append((left,right))
    intervals.sort();require(intervals[0][0]==0 and all(a[1]==b[0] for a,b in zip(intervals,intervals[1:]))
        and base+intervals[-1][1]==Path(path).stat().st_size,'Full proof interval/file coverage')
    return result,entries


def admission(plan):
    require(plan['dispatch_allowed'] is True and plan['default_off'] is False,'Root CPU admission required')
    require(plan['CPU_budget']=={'threads':1,'RAM_GiB':2,'seconds':120},'Fixed CPU budget')
    for name,digest in plan['source_sha256'].items():require(sha(name)==digest,'Reader/policy source changed')
    binding=plan['operation'];require(binding is not None,'Exact root GPU binding required')
    for name in ('preparation','admitted_plan','manifest'):
        require(sha(binding[name]['path'])==binding[name]['sha256'],'Root-bound '+name+' changed')
    prep=read(binding['preparation']['path']);op=read(binding['admitted_plan']['path']);manifest=read(binding['manifest']['path'])
    job=Path(binding['job']);launch,receipt=read(job/'launch.json'),read(job/'receipt.json')
    require(read(job/'job.json')==manifest and sha(job/'job.json')==binding['manifest']['sha256']==launch['job_sha256']
        and manifest['label']==job.name==receipt['label']==plan['expected_job_label'],'Actual job/manifest label changed')
    worker=HERE/'sft31_gv_localization_operation_v2_resume_20261008.py'
    argv=[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--plan',binding['admitted_plan']['path'],'--output','{output}','--run']
    require(manifest['command']==argv and launch['command']==receipt['command']==[x.replace('{output}',str(job/'worker')) for x in argv],'Executed argv changed')
    require(manifest['kind']=='diagnostic' and manifest['diagnostic_timing'] is True and manifest['gpus']==launch['gpus']==receipt['gpus']==[1]
        and manifest['cpu_threads']==manifest['worker_threads']==1 and manifest['max_ram_gib']==8 and manifest['timeout_seconds']==180
        and manifest['max_gpu_memory_mib']=={'1':4096} and manifest['environment']=={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},'Exact isolated resource/scope contract')
    require(receipt['reason']=='completed' and receipt['exit_code'] in (0,1) and not receipt['timed_out'] and not receipt.get('resource_violation')
        and 0<receipt['wall_seconds']<=180,'GPU receipt/resource/cost failed')
    require(op['dispatch_allowed'] is True and op['default_off'] is False and prep['dispatch_allowed'] is False and prep['default_off'] is True,'Explicit operation admission')
    for name,expected in prep.items():
        if name not in ('dispatch_allowed','default_off','source_sha256'):require(op[name]==expected,'Protected original field: '+name)
    require(set(op)-set(prep)=={'preparation','preparation_sha256','root_source_admission'} and op['preparation']==binding['preparation']['path']
        and op['preparation_sha256']==binding['preparation']['sha256'],'Exact operation root additions')
    root=op['root_source_admission'];require(set(root)=={'path','sha256'} and sha(root['path'])==root['sha256'],'Exact root source review')
    expected={**prep['source_sha256'],binding['preparation']['path']:binding['preparation']['sha256'],root['path']:root['sha256']}
    require(op['source_sha256']==expected and manifest['source_sha256']==launch['source_sha256']==
        {**expected,binding['admitted_plan']['path']:binding['admitted_plan']['sha256']},'Exact actual archived source closure')
    for digest in set(manifest['source_sha256'].values()):require(sha(job/'sources'/digest)==digest,'Actual archive digest changed')
    require(read(job/'worker/executed-plan.json')==op and op['target']==TARGET and op['budget']==BUDGET and op['keys']==KEYS
        and op['coordinates']==COORDINATES and op['arms']==ARMS,'Fixed executed math/selector route')
    runtime=read(job/'worker/gv-localization.json')
    require(runtime['schema']=='sft31_gV_localization_operation_v1' and runtime['plan_sha256']==binding['admitted_plan']['sha256']
        and runtime['worker_sha256']==expected[str(worker)] and runtime['target']==TARGET
        and runtime['actual_UUID'].removeprefix('GPU-').lower()==TARGET['UUID'].removeprefix('GPU-').lower()
        and runtime['CPU_affinity']==launch['cores'] and len(launch['cores'])==1
        and runtime['Torch_threads']==runtime['Torch_interop_threads']==1 and runtime['flags_restored'] is True,'Actual target/runtime/thread identity')
    require(launch['environment']['CUDA_VISIBLE_DEVICES']==TARGET['UUID'] and launch['environment']['CUBLAS_WORKSPACE_CONFIG']==':4096:8','Actual GPU environment')
    lease=ROOT/'grpo_workstation_lab/orchestration'
    require(len(runtime['inherited_leases'])==len(set(runtime['inherited_leases']))==2 and set(runtime['lease_FD_paths'].values())==
        {str(lease/'lease.lock'),str(lease/'gpu-leases'/(TARGET['UUID']+'.lock'))},'Actual inherited global/GPU1 lease paths')
    require(runtime['arms']==ARMS and runtime['keys']==KEYS and runtime['coordinates']==COORDINATES and runtime['cohort']==op['cohort']
        and all(runtime[n] is False for n in ('complete_VJP_qualified','training_quality_qualified','performance_comparison','promotion',
            'hybrid_accuracy_assessed','GPU6_context_created','actual_native_SDPA_instruction_identity_claimed')),'Narrow unqualified scope required')
    require(0<runtime['wall_seconds']<=170 and runtime['peak_RSS_bytes']<=8*2**30
        and 0<runtime['max_allocator_allocated_bytes']<=runtime['max_allocator_reserved_bytes']<=3.5*2**30,'Actual resource bounds')
    require(set(runtime['source_snapshots'])==set(expected),'Complete runtime source inventory')
    for name,digest in expected.items():
        entry=runtime['source_snapshots'][name];path=Path(entry['path']).resolve()
        require(path.is_relative_to((job/'worker').resolve()) and entry['sha256']==digest and sha(path)==digest,'Runtime source snapshot changed')
    for field in ('fixture_sha256','reference_sha256'):
        for name,digest in op[field].items():require(sha(name)==digest,'Retained represented input/reference changed')
    for name in ('Q','K','V','gO'):
        old=op['case']['actual_operand_layouts'][name];actual=runtime['inputs'][name]
        require(actual['shape']==old['shape'] and actual['stride']==old['stride'] and actual['storage_offset']==old['storage_offset']
            and actual['restored_bytes_exact'] is True,'Actual represented input layout changed')
    require(runtime['gangs']==[{'gang':gang,'heads':heads,'private_parts_bytes':4194304,
        'probability_bytes':67043344,'original_gradient_arithmetic_retained':True}
        for gang,heads in enumerate(op['cohort']['reverse_head_gangs'])],'Exact gang/workspace ledger')
    require(len(runtime['compiled'])==20 and [(x['gang'],x['kernel']) for x in runtime['compiled']]==
        [(gang,kernel) for gang in range(2) for repeat in range(2) for kernel in range(5)],'Actual compiled invocation coverage')
    for entry in runtime['compiled']:
        require(entry['registers']>0 and not entry['PTX_atomic_instructions'] and 'ptx' in entry['asm'] and 'cubin' in entry['asm'],'Compiled resource/reduction artifacts')
        for artifact in entry['asm'].values():
            path=Path(artifact['path']).resolve();require(path.is_relative_to((job/'worker').resolve())
                and sha(path)==artifact['sha256'] and path.stat().st_size==artifact['bytes'],'Compiled artifact changed')
        if entry['kernel'] in (1,2):require(entry['BF16_MMA_instructions'],'Compiled score/gradient BF16 MMA absent')
    return job,op,runtime,receipt


def assess(plan):
    import numpy as np
    job,op,runtime,receipt=admission(plan)
    result={'schema':'sft31_gV_probability_contraction_independent_readout_v1','status':'BASELINE_OR_FINITE_FAILURE_RETAINED',
        'GPU_receipt':receipt,'original_fixed_failures_retained':True,'gV_global_RMS_anchor':op['reference_global_RMS']['gV_reference64'],
        'policy':op['policy'],'keys':KEYS,'coordinates':COORDINATES,'baseline_reproduction':runtime['baseline_reproduction'],
        'complete_VJP_qualified':False,'training_quality_qualified':False,'performance_comparison':False,'promotion':False,
        'native_SDPA_instruction_identity_claimed':False,'scalar_pass_is_full_original_cohort_pass':False}
    proof=runtime['proof'];path=Path(proof['path']).resolve();require(path.is_relative_to((job/'worker').resolve()) and sha(path)==proof['sha256'],'Actual proof pin/path')
    raw,entries=arrays(path,expected_shapes())
    require(set(runtime['proof']['tensors'])==set(raw),'Actual proof metadata tensor coverage')
    for name,x in raw.items():
        expected=runtime['proof']['tensors'][name]
        require(expected=={'shape':list(x.shape),'dtype':'torch.bfloat16' if entries[name]['dtype']=='BF16' else 'torch.float32',
            'payload_sha256':hashlib.sha256(memoryview(x)).hexdigest()},'Actual proof payload bytes differ')
    old_entries,old_base=header(op['retained_TC_proof']['path'])
    for gang in range(2):
        for name in ('row_max','denominator','centered_delta'):
            key=f'gang{gang}_{name}_F32';e=old_entries[key]
            require(e['dtype']=='F32' and e['shape']==[4,2047],'Retained original TC statistics header')
            old=np.memmap(op['retained_TC_proof']['path'],mode='r',dtype='<f4',offset=old_base+e['data_offsets'][0],shape=e['shape'])
            require(np.array_equal(raw[key].view(np.uint32),old.view(np.uint32)),'Independent original TC statistics bytes differ')
    original_arms=['explicit_uncentered_F32_normalized_probability_control','value_centered_three_BF16_one_wide_operand']
    reproduced={}
    for arm,oldarm in zip(('control','tc'),original_arms):
        e=old_entries[oldarm+'_gV'];require(e['dtype']=='BF16' and e['shape']==[1,1,2047,512],'Retained original gV header')
        old=np.memmap(op['retained_TC_proof']['path'],mode='r',dtype='<u2',offset=old_base+e['data_offsets'][0],shape=e['shape'])
        reproduced[arm]=bool(np.array_equal(raw[arm+'_gV_selected_BF16'],old[0,0,KEYS]))
    require(reproduced=={x['arm']:x['all4_selected_key_rows_BF16_bytes_exact'] for x in runtime['baseline_reproduction']},'Independent original-arm byte verdict differs')
    result['independent_baseline_rows_bytes_exact']=reproduced
    if not all(reproduced.values()) or runtime['status']!='SCALAR_BASELINE_REPRODUCTION_PASS' or not runtime['finite']:return result
    require(receipt['exit_code']==0,'Reproduced baseline worker exit must be0')
    for arm in ('control','tc'):
        p=raw[arm+'_P_F32'];require(bool(np.all(p[:,0,0]==1)),'Singleton exact probability')
        require(bool(np.all(p>=0)),'Actual probability must be nonnegative')
        for row in range(2047):require(bool(np.all(p[:,row,row+1:]==0)),'Forbidden causal probability nonzero')
    for arm in ARMS:
        for key in (568,996):require(bool(np.all(raw[arm+'_gV_tile_partials_F32'][:,0,KEYS.index(key)]==0)),'Causally masked exact-zero partial failed')
    from sft31_full_kv_readout_resume_20261008 import metrics
    ref_entries,ref_base=header(op['case']['full_KV_reference']);e=ref_entries['gV_reference64']
    require(e['dtype']=='F64' and e['shape']==[1,4,2047,512],'Original ideal-reference header')
    references=np.memmap(op['case']['full_KV_reference'],mode='r',dtype='<f8',offset=ref_base+e['data_offsets'][0],shape=e['shape'])
    reference=references[0,1,KEYS];require(bool(np.isfinite(reference).all()),'Cached selected reference finite');fixed={}
    for arm in ARMS:
        report,_,_=metrics(reference[None],value(raw[arm+'_gV_selected_BF16'])[None],op['reference_global_RMS']['gV_reference64'],op['policy'])
        for field in ('largest32_absolute_errors','largest32_error_rows'):
            for outlier in report.get(field,[]):outlier['key']=KEYS[outlier['key']];outlier['KV_head']=1
        report['all_KV_heads_keys_features_assessed']=False
        report['assessed_original_keys']=KEYS;report['all_group_keys_features_assessed']=False
        report['localization_only_not_full_original_cohort_qualification']=True;fixed[arm]=report
    input_entries,input_base=header(op['case']['arrays']);e=input_entries['attention.gO'];require(e['dtype']=='BF16' and e['shape']==[1,2047,32,512],'Original represented incoming gradient header')
    go=np.memmap(op['case']['arrays'],mode='r',dtype='<u2',offset=input_base+e['data_offsets'][0],shape=e['shape'])
    scalars=[]
    for key,feature in COORDINATES:
        slot=KEYS.index(key);g=value(go[0,key:,8:16,feature]).T;terms={};details={}
        for arm in ('control','tc'):
            p=raw[arm+'_P_F32'][:,key:,key].astype(np.float64)
            signed=math.fsum((p*g).reshape(-1).tolist());absolute=math.fsum(np.abs(p*g).reshape(-1).tolist())
            components=value(raw[arm+'_P_components_BF16'][:,:,key:,slot])
            reconstructed=components.sum(0);split_sum=math.fsum((reconstructed*g).reshape(-1).tolist())
            terms[arm]=signed;details[arm]={'all_allowed_query_head_terms':int(p.size),'F64_fsum_represented_P_times_BF16_gO':signed,
                'sum_absolute_products':absolute,'cancellation_condition':absolute/abs(signed) if signed else None,
                'recorded_three_BF16_P_reconstructed_fsum':split_sum,'P_split_contribution_error':split_sum-signed,
                'F32_shared_before_BF16':float(raw[arm+'_gV_shared_F32'][slot,feature]),
                'actual_BF16':float(value(raw[arm+'_gV_selected_BF16'][slot:slot+1,feature:feature+1])[0,0]),
                'full_F32_accumulation_and_reduction_error':float(raw[arm+'_gV_shared_F32'][slot,feature])-signed}
        hybrid={arm:{'F32_shared_before_BF16':float(raw[arm+'_gV_shared_F32'][slot,feature]),
            'actual_BF16':float(value(raw[arm+'_gV_selected_BF16'][slot:slot+1,feature:feature+1])[0,0])} for arm in ARMS[2:]}
        scalars.append({'KV_head':1,'key':key,'feature':feature,'ideal_original_FP64_reference':float(reference[slot,feature]),
            'baseline_terms':details,'hybrid_values':hybrid,'probability_path_propagated_difference':terms['tc']-terms['control'],
            'component_probe_is_same_source_elementwise_split_not_proof_of_MMA_instruction_order':True})
    pdiagnostics={};scores={}
    for arm in ('control','tc'):
        p=raw[arm+'_P_F32'];sums=np.sum(p,axis=-1,dtype=np.float64)
        pdiagnostics[arm]={'maximum_abs_represented_probability_row_sum_minus1':float(np.max(np.abs(sums-1))),
            'min_row_sum':float(sums.min()),'max_row_sum':float(sums.max()),'nonnegative':bool(np.all(p>=0))}
    for slot,key in enumerate(KEYS):
        a=raw['control_scores_selected_F32'][:,key:,slot].astype(np.float64);b=raw['tc_scores_selected_F32'][:,key:,slot].astype(np.float64)
        scores[str(key)]={'allowed_elements':int(a.size),'byte_disagreements':int(np.count_nonzero(a!=b)),
            'max_abs_error_control_vs_TC':float(np.max(np.abs(a-b))),'sum_squared_difference':float(np.sum((a-b)**2)),
            'source_shapes_differ_exact_instruction_identity_not_claimed':True}
    result.update(status='BASELINES_REPRODUCED_SCALAR_HYBRIDS_ASSESSED',fixed_reference_selected_row_metrics=fixed,
        scalar_error_decomposition=scalars)
    result['probability_mass_diagnostics']=pdiagnostics;result['selected_score_diagnostics']=scores
    result['interpretation']='ControlP/TC product isolates contraction/reduction; TCP/control product isolates probability path. Both failing or both passing hybrids require staged error/rounding analysis, not a changed tolerance.'
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);p.add_argument('--run',action='store_true');a=p.parse_args()
    if not a.run:print('{"status":"DEFAULT_OFF","GPU_calls":0}');return
    began=time.monotonic();require(len(os.sched_getaffinity(0))==1,'One inherited CPU')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('gV CPU120s')));signal.alarm(120)
    result=assess(read(a.plan));result['CPU_resources']={'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'affinity':sorted(os.sched_getaffinity(0)),'GPU_calls':0,'framework_imports':0}
    require(result['CPU_resources']['seconds']<=120,'CPU cost bound')
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
