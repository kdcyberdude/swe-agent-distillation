"""Default-off fixed-reference readout of one full represented GQA backward group."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
from sft31_pivot_gq_gang_readout_resume_20261008 import require,read,sha,argument,header,fixed_metrics,HERE,ROOT
from sft31_full_kv_readout_resume_20261008 import reference_proof,metrics
from sft31_centered_tc_operation_resume_20261008 import ARMS,FIELDS


def expected_shapes():
    r={}
    for arm in ARMS:
        r[arm+'_gQ']=('BF16',[1,8,2047,512])
        for name in ('gK','gV'): r[arm+'_'+name]=('BF16',[1,1,2047,512])
    for gang in range(2):
        for name in ('row_max','denominator','centered_delta'): r[f'gang{gang}_{name}_F32']=('F32',[4,2047])
    return r


def proof(path):
    import numpy as np
    entries,base=header(path); expected=expected_shapes(); require(set(entries)==set(expected),'Full output set differs')
    result={}; intervals=[]
    for name,(dtype,shape) in expected.items():
        e=entries[name]; left,right=e['data_offsets']; width=2 if dtype=='BF16' else 4
        require(e['dtype']==dtype and e['shape']==shape and type(left) is type(right) is int
            and 0<=left<right and right-left==math.prod(shape)*width,'Output tensor header differs: '+name)
        a=np.memmap(path,mode='r',dtype='<u2' if dtype=='BF16' else '<f4',offset=base+left,shape=shape)
        for first in range(0,a.size,2**20):
            p=a.reshape(-1)[first:first+2**20]
            require(not bool(np.any((p&0x7f80)==0x7f80)) if dtype=='BF16' else bool(np.isfinite(p).all()),'Nonfinite output: '+name)
        result[name]={'array':a,'dtype':dtype,'shape':shape,'bytes_sha256':hashlib.sha256(memoryview(a)).hexdigest()}
        intervals.append((left,right))
    ordered=sorted(intervals)
    require(ordered[0][0]==0 and all(a[1]==b[0] for a,b in zip(ordered,ordered[1:]))
        and base+ordered[-1][1]==Path(path).stat().st_size,'Output interval/file coverage differs')
    return result


def admission(job,prespec):
    path=Path(job).resolve(); expected=prespec['actual_GPU_job']
    require(str(path)==expected['path'] and sha(path/'job.json')==expected['manifest_sha256'],'Actual job/manifest differs')
    manifest,launch,receipt=[read(path/n) for n in ('job.json','launch.json','receipt.json')]
    gpu=prespec['target']['physical_GPU']; uuid=prespec['target']['UUID']
    require(launch['job_sha256']==sha(path/'job.json') and manifest['source_sha256']==launch['source_sha256'],'Launched source differs')
    require(manifest['kind']=='diagnostic' and manifest['diagnostic_timing'] is True
        and manifest['gpus']==launch['gpus']==receipt['gpus']==[gpu] and manifest['cpu_threads']==manifest['worker_threads']==2
        and manifest['max_ram_gib']==8 and manifest['timeout_seconds']==180
        and manifest['max_gpu_memory_mib']=={str(gpu):4096},'Diagnostic resources differ')
    entry=str(HERE/'sft31_centered_tc_operation_resume_20261008.py'); command=manifest['command']
    require(len(command)==7 and command[:2]==[str(ROOT/'benchmarks/.venv/bin/python'),entry]
        and command[-1]=='--run' and argument(command,'--output')=='{output}','Exact worker CLI differs')
    require([x.replace('{output}',str(path/'worker')) for x in command]==launch['command']==receipt['command'],'Executed CLI differs')
    for n,d in manifest['source_sha256'].items(): require(sha(path/'sources'/d)==d,'Archived source changed: '+n)
    pp=argument(command,'--plan'); digest=manifest['source_sha256'][pp]
    require(pp==expected['admitted_plan_path'] and digest==expected['admitted_plan_sha256'],'Actual root plan differs')
    plan=read(path/'sources'/digest)
    require(plan['dispatch_allowed'] is True and plan['preparation']==prespec['operation_preparation']
        and plan['preparation_sha256']==prespec['operation_preparation_sha256'],'Prospective preparation differs')
    require(sha(plan['preparation'])==plan['preparation_sha256'],'Frozen operation preparation changed')
    prep=read(plan['preparation'])
    for n in FIELDS: require(plan[n]==prep[n],'Original prospective contract changed: '+n)
    require(plan['target']==prespec['target'] and plan['policy']==prespec['policy']
        and plan['reference_global_RMS']==prespec['reference_global_RMS'] and plan['cohort']==prespec['cohort'],'Frozen numerical scope changed')
    require(all(plan['source_sha256'].get(n)==d for n,d in prep['source_sha256'].items())
        and all(manifest['source_sha256'].get(n)==d for n,d in plan['source_sha256'].items()),'Source closure omitted/replaced pin')
    require(receipt['reason']=='completed' and receipt['exit_code']==0 and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=180,'Receipt/cost failed')
    require(launch['environment']['CUDA_VISIBLE_DEVICES']==uuid and launch['environment']['CUBLAS_WORKSPACE_CONFIG']==':4096:8','UUID/environment differs')
    worker=path/'worker'; require(sha(worker/'executed-plan.json')==digest,'Executed plan changed'); runtime=read(worker/'centered-tc.json')
    require(runtime['schema']=='sft31_centered_TC_operation_result_v1' and runtime['status']=='completed'
        and runtime['plan_sha256']==digest and runtime['worker_sha256']==plan['source_sha256'][entry]
        and runtime['kernel_sha256']==plan['source_sha256'][str(HERE/'sft31_centered_tc_kernel_resume_20261008.py')]
        and runtime['target']==plan['target'] and runtime['actual_UUID'].removeprefix('GPU-').lower()==uuid.removeprefix('GPU-').lower()
        and runtime['CPU_affinity']==launch['cores'] and len(runtime['CPU_affinity'])==2 and len(runtime['inherited_leases'])==2
        and runtime['Torch_threads']==2 and runtime['Torch_interop_threads']==1 and runtime['flags_restored'] is True
        and runtime['cohort']==plan['cohort'] and runtime['algorithm']==plan['algorithm']
        and runtime['complete_VJP_qualified'] is False and runtime['training_quality']=='UNMEASURED'
        and runtime['promotion'] is False and runtime['performance_comparison'] is False
        and runtime['actual_native_SDPA_or_CUTLASS_instructions_observed'] is False,'Runtime identity/math scope differs')
    require(0<runtime['wall_seconds']<=170 and runtime['peak_RSS_bytes']<=8*2**30
        and 0<runtime['max_allocator_allocated_bytes']<=runtime['max_allocator_reserved_bytes']<=3.5*2**30,'Worker resource bound failed')
    require(set(runtime['source_snapshots'])==set(plan['source_sha256']),'Snapshot closure differs')
    for n,d in plan['source_sha256'].items():
        p=runtime['source_snapshots'][n]; q=Path(p['snapshot']).resolve()
        require(q.is_relative_to(worker.resolve()) and p['sha256']==d and sha(q)==d,'Snapshot changed')
    for inventory in ('fixture_sha256','reference_sha256'):
        for n,d in plan[inventory].items(): require(sha(n)==d,'Original fixture/reference changed')
    from sft31_attention_tail_audit_v1 import tensor
    for n in ('Q','K','V','gO'):
        original=plan['case']['actual_operand_layouts'][n]; live=runtime['inputs'][n]
        require(live['shape']==original['shape'] and live['stride']==original['stride']
            and live['storage_offset']==original['storage_offset'] and live['restored_bytes_exact'] is True,'Actual represented input/layout differs')
        captured=tensor(Path(plan['case']['arrays']),'attention.'+n)
        require(live['represented_bytes_sha256']==hashlib.sha256(memoryview(captured)).hexdigest(),'Actual represented payload hash differs')
    a=plan['reference_admission']; require(sha(a['path'])==a['sha256'],'Reference admission changed')
    ref=read(a['path']); require(ref['reference_conditional_checks_pass'] is True
        and ref['reference_global_RMS']==plan['reference_global_RMS'] and ref['complete_VJP_qualified'] is False,'Reference contract differs')
    return path,plan,runtime,receipt


def analyze(job,prespec):
    import numpy as np
    from sft31_attention_tail_audit_v1 import values,tensor
    path,plan,runtime,receipt=admission(job,prespec); case=plan['case']; rows=plan['cohort']['gQ_rows']; heads=plan['cohort']['query_heads']
    require(heads==list(range(8,16)) and plan['cohort']['KV_head']==1,'Full original GQA group differs')
    refs=reference_proof(Path(case['full_KV_reference']),2047)
    with np.load(case['FP64_proof']) as f:
        original=f['reference64']; require(math.sqrt(float(np.mean(original**2)))==prespec['gQ_global_RMS_anchor'],'Original gQ RMS anchor changed')
        require(rows==f['rows'].tolist(),'Original fixed gQ rows changed')
        gq_ref=original[[f['heads'].tolist().index(h) for h in heads]]
    require([s['repeat'] for s in runtime['stages']]==[0,1],'Two repeats required')
    results=[]; masks={}; previous=None
    for stage in runtime['stages']:
        pp=Path(stage['proof']).resolve(); require(pp.is_relative_to((path/'worker').resolve()) and sha(pp)==stage['proof_sha256'],'Proof path/hash differs')
        info=proof(pp); arrays={n:d['array'] for n,d in info.items()}; hashes={n:d['bytes_sha256'] for n,d in info.items()}
        require(set(stage['tensor_metadata'])==set(info) and all(stage['tensor_metadata'][n]=={'shape':d['shape'],
            'dtype':'torch.bfloat16' if d['dtype']=='BF16' else 'torch.float32','bytes_sha256':d['bytes_sha256']} for n,d in info.items()),'Full tensor metadata differs')
        require(stage['finite'] is True and stage['singleton_gQ_zero'] is True,'Semantic/finite witness differs')
        if previous is not None: require(hashes==previous,'Same implementation repeat bytes differ')
        previous=hashes
        for g in range(2):
            require(np.all(arrays[f'gang{g}_denominator_F32']>0) and np.all(arrays[f'gang{g}_denominator_F32'][:,0]==1)
                and np.all(arrays[f'gang{g}_centered_delta_F32'][:,0]==0),'Online probability/singleton statistics differ')
        require(len(stage['gangs'])==2 and all(g['partial_workspace_bytes']==plan['workspace']['private_gK_gV_partial_bytes'] for g in stage['gangs']), 'Bounded private workspace differs')
        if stage['repeat']==0:
            require(len(stage['compiled'])==8,'All four kernels and two gangs compiler evidence required')
            for compiled in stage['compiled']:
                require(not compiled['PTX_atomic_instructions'] and isinstance(compiled['shared_memory_bytes'],int)
                    and compiled['shared_memory_bytes']>=0 and compiled['registers']>0,'Compiler reduction/resource evidence differs')
                if compiled['kernel'] in (1,2): require(compiled['BF16_MMA_instructions'],'Actual score/gradient BF16 MMA absent')
                require('ptx' in compiled['asm'] and 'cubin' in compiled['asm'],'Compiled PTX/CUBIN missing')
                for artifact in compiled['asm'].values():
                    file=Path(artifact['path']).resolve(); require(file.is_relative_to((path/'worker').resolve())
                        and sha(file)==artifact['sha256'] and file.stat().st_size==artifact['bytes'],'Compiler artifact changed')
        assessed={}
        for arm in ARMS:
            require(np.all((arrays[arm+'_gQ'][:,:,0]&0x7fff)==0),'Singleton gQ all-feature zero failed')
            policy={**plan['policy'],'global_RMS_anchor':prespec['gQ_global_RMS_anchor']}
            assessed[arm]={'gQ':fixed_metrics(gq_ref,values(arrays[arm+'_gQ'][0][:,rows]),policy,heads,rows)}
            for o in ('gK','gV'):
                report,ef,rf=metrics(refs[o+'_reference64']['array'][0,1:2],values(arrays[arm+'_'+o][0]),
                    plan['reference_global_RMS'][o+'_reference64'],plan['policy'])
                report['all_group_keys_features_assessed']=True; report['all_KV_heads_assessed']=False
                report['all_KV_heads_keys_features_assessed']=False
                for group in ('largest32_absolute_errors','largest32_error_rows'):
                    for item in report[group]: item['KV_head']=1
                report['first32_element_violations']=[{'KV_head':1,'key':int(k),'feature':int(f),
                    'reference':float(refs[o+'_reference64']['array'][0,1,k,f]),'actual':float(values(arrays[arm+'_'+o][0,0,k:k+1])[0,f])}
                    for _,k,f in np.argwhere(ef)[:32]]
                report['complete_failure_coordinates_retained_in_mask']=True
                assessed[arm][o]=report; masks[f'repeat{stage["repeat"]}_{arm}_{o}_elements']=ef
                masks[f'repeat{stage["repeat"]}_{arm}_{o}_rows']=rf
        disagreements={o:int(np.sum(arrays[ARMS[0]+'_'+o]!=arrays[ARMS[1]+'_'+o])) for o in ('gQ','gK','gV')}
        results.append({'repeat':stage['repeat'],'arms':assessed,'full_array_control_candidate_byte_disagreements':disagreements,
            'all_output_repeat_bytes_exact':True,'finite_full_proof':True,'compiler_metadata':stage['compiled']})
        del arrays,info
    qualified={arm:all(r['arms'][arm][o][gate] for r in results for o in ('gQ','gK','gV')
        for gate in ('element_budget_pass','row_budget_pass')) for arm in ARMS}
    return {'schema':'sft31_centered_TC_independent_readout_v1','status':'FIXED_GROUP_NUMERICAL_GATES_ASSESSED_FAILURES_RETAINED',
        'repeats':results,'arm_fixed_group_qualified':qualified,'candidate_fixed_group_qualified':qualified[ARMS[1]],
        'original_failures_retained':True,'policy':plan['policy'],'gQ_global_RMS_anchor':prespec['gQ_global_RMS_anchor'],
        'reference_global_RMS':plan['reference_global_RMS'],'cohort':plan['cohort'],'complete_VJP_qualified':False,
        'training_quality':'UNMEASURED','performance_comparison':False,'promotion':False,
        'native_SDPA_instruction_order_equivalence_claimed':False,'evidence':{'job':str(path),'GPU_plan_sha256':runtime['plan_sha256'],
            'GPU_wall_seconds':receipt['wall_seconds'],'reader_sha256':sha(__file__)}},masks


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--plan',type=Path); p.add_argument('--job',type=Path)
    p.add_argument('--output',type=Path); p.add_argument('--run',action='store_true'); a=p.parse_args()
    if not a.run: print(json.dumps({'dispatch_allowed':False,'Torch_imported':'torch' in sys.modules,'arrays_read':False})); return
    require(a.plan and a.job and a.output and not a.output.exists() and len(os.sched_getaffinity(0))==2,'Fresh two-core readout required')
    start=time.monotonic(); signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(RuntimeError('Centered CPU120s'))); signal.alarm(120)
    plan=read(a.plan); require(plan['schema']=='sft31_centered_TC_CPU_readout_plan_v1' and plan['dispatch_allowed'] is True,'Root CPU admission required')
    for n,d in plan['source_sha256'].items(): require(sha(n)==d,'Reader/policy source changed')
    result,masks=analyze(a.job,plan)
    import numpy as np
    target=a.output.with_suffix('.failure-masks.npz'); require(not target.exists(),'Fresh masks required')
    with target.open('xb') as f: np.savez(f,**masks)
    result['failure_masks']={'path':str(target),'sha256':sha(target)}
    result['CPU_resources']={'wall_seconds':time.monotonic()-start,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'Torch_imported':'torch' in sys.modules,'GPU_calls':0}
    require(result['CPU_resources']['wall_seconds']<=120 and result['CPU_resources']['peak_RSS_bytes']<=2*2**30
        and not result['CPU_resources']['Torch_imported'],'Readout resource/framework bound failed')
    with a.output.open('x') as f: json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
    signal.alarm(0); print(json.dumps({'status':result['status'],'candidate_fixed_group_qualified':result['candidate_fixed_group_qualified']}))


if __name__=='__main__': main()
