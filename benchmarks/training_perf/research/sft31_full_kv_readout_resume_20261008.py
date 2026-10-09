"""Default-off complete gK/gV check; cached gQ and training gates stay separate."""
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
from sft31_pivot_gq_gang_readout_resume_20261008 import HERE, ROOT, require, read, sha, argument, header
import sft31_causal_singleton_readout_v4_resume_20261008 as retained


def reference_proof(path,length):
    import numpy as np
    entries,base=header(path);require(set(entries)=={'gK_reference64','gV_reference64'},'Reference tensor coverage differs')
    result,intervals={},[]
    for n,e in entries.items():
        left,right=e['data_offsets'];shape=[1,4,length,512]
        require(e['dtype']=='F64' and e['shape']==shape and type(left) is type(right) is int and 0<=left<right
            and right-left==math.prod(shape)*8,'F64 reference contract differs')
        a=np.memmap(path,mode='r',dtype='<f8',offset=base+left,shape=shape)
        require(bool(np.isfinite(a).all()),'F64 reference nonfinite')
        result[n]={'array':a,'bytes_sha256':hashlib.sha256(memoryview(a)).hexdigest()};intervals.append((left,right))
    ordered=sorted(intervals);require(ordered[0][0]==0 and ordered[0][1]==ordered[1][0]
        and base+ordered[-1][1]==Path(path).stat().st_size,'Reference byte intervals differ')
    return result


def admission(job,prespec):
    path=Path(job).resolve();manifest,launch,receipt=[read(path/n) for n in ('job.json','launch.json','receipt.json')]
    if 'actual_GPU_job' in prespec:
        expected=prespec['actual_GPU_job'];require(str(path)==expected['path'] and sha(path/'job.json')==expected['manifest_sha256'],'Wrong FP64 reference job')
    require(sha(path/'job.json')==launch['job_sha256'] and manifest['source_sha256']==launch['source_sha256'],'Reference manifest/source changed')
    require(manifest['kind']=='diagnostic' and manifest['diagnostic_timing'] is True
        and manifest['gpus']==launch['gpus']==receipt['gpus']==[3] and manifest['cpu_threads']==manifest['worker_threads']==2
        and manifest['max_ram_gib']==8 and manifest['timeout_seconds']==180 and manifest['max_gpu_memory_mib']=={'3':4096},'Reference resources differ')
    entry=str(HERE/'sft31_full_kv_reference_resume_20261008.py');command=manifest['command']
    require(len(command)==7 and command[0]==str(ROOT/'benchmarks/.venv/bin/python') and command[1]==entry
        and command[-1]=='--run' and argument(command,'--output')=='{output}','Reference argv differs')
    require([s.replace('{output}',str(path/'worker')) for s in command]==launch['command']==receipt['command'],'Reference executed argv differs')
    for n,d in manifest['source_sha256'].items():require(sha(path/'sources'/d)==d,'Archived reference source differs: '+n)
    plan_path=argument(command,'--plan');digest=manifest['source_sha256'][plan_path];plan=read(path/'sources'/digest)
    if 'actual_GPU_job' in prespec:require(plan_path==expected['admitted_plan_path'] and digest==expected['admitted_plan_sha256'],'Wrong reference operation plan')
    require(plan['schema']=='sft31_full_KV_reference_operation_plan_v1' and plan['dispatch_allowed'] is True
        and plan['preparation']==prespec['operation_preparation'] and plan['preparation_sha256']==prespec['operation_preparation_sha256'],'Reference root admission differs')
    require(sha(plan['preparation'])==prespec['operation_preparation_sha256'],'Reference policy/preparation changed');prep=read(plan['preparation'])
    for n in ('case','target','budget','reference_contract','policy','fixture_sha256','reference_sha256','reference_crosschecks','retained_outputs'):
        require(plan[n]==prep[n],'Prospective reference contract differs: '+n)
    require(all(plan['source_sha256'].get(n)==d for n,d in prep['source_sha256'].items())
        and all(manifest['source_sha256'].get(n)==d for n,d in plan['source_sha256'].items()),'Reference source closure omits/replaces pin')
    require(receipt['reason']=='completed' and receipt['exit_code']==0 and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=180,'Reference cost/receipt failed')
    require(launch['environment']['CUDA_VISIBLE_DEVICES']==plan['target']['UUID']
        and launch['environment']['CUBLAS_WORKSPACE_CONFIG']==':4096:8','Reference UUID/environment differs')
    worker=path/'worker';require(sha(worker/'executed-plan.json')==digest,'Executed reference plan differs');runtime=read(worker/'full-kv-reference.json')
    require(runtime['schema']=='sft31_full_KV_reference_operation_result_v1'
        and runtime['status']=='FP64_SHARED_KV_REFERENCE_READY_FOR_INDEPENDENT_READER' and runtime['plan_sha256']==digest
        and runtime['worker_sha256']==plan['source_sha256'][entry] and runtime['target']==plan['target']
        and runtime['case_rank']==plan['case']['rank'] and runtime['tokens']==plan['case']['tokens']
        and runtime['reference_contract']==plan['reference_contract'] and runtime['reference_crosschecks']==plan['reference_crosschecks']
        and runtime['CPU_affinity']==launch['cores'] and len(runtime['CPU_affinity'])==len(runtime['inherited_leases'])==2
        and runtime['flags_restored'] is True and runtime['new_native_SDPA_calls']==0 and runtime['candidate_errors_assessed'] is False
        and runtime['complete_VJP_qualified'] is False and runtime['training_quality']=='UNMEASURED'
        and runtime['promotion'] is False and runtime['performance_comparison'] is False,'Reference source/runtime/scope differs')
    require(runtime['wall_seconds']<=170 and runtime['peak_RSS_bytes']<=8*2**30
        and 0<runtime['max_allocator_reserved_bytes']<=3.5*2**30,'Reference worker cap failed')
    require(set(runtime['source_snapshots'])==set(plan['source_sha256']),'Reference snapshot closure differs')
    for n,d in plan['source_sha256'].items():
        s=runtime['source_snapshots'][n];q=Path(s['snapshot']).resolve();require(q.is_relative_to(worker.resolve())
            and s['sha256']==d and sha(q)==d,'Reference snapshot changed')
    for inventory in ('fixture_sha256','reference_sha256'):
        for n,d in plan[inventory].items():require(sha(n)==d,'Represented fixture/reference changed')
    return path,plan,runtime,receipt


def metrics(reference,actual,anchor,policy):
    import numpy as np
    from sft31_sdpa_fp64_reference_v1 import rounding
    rounded,bits,spacing=rounding(reference);delta=np.abs(actual-reference)
    budget=policy['bf16_ulp_multiplier']*spacing+policy['global_rms_allowance']*anchor;failed=delta>budget
    rr=np.sqrt(np.mean(reference**2,axis=-1));er=np.sqrt(np.mean((actual-reference)**2,axis=-1));rf=er>policy['row_rmse_multiplier']*rr
    largest=np.argpartition(delta.ravel(),-32)[-32:];largest=sorted(largest,key=lambda i:(-delta.ravel()[i],i))
    outliers=[]
    for index in largest:
        kv,key,feature=np.unravel_index(index,delta.shape)
        outliers.append({'KV_head':int(kv),'key':int(key),'feature':int(feature),'reference':float(reference[kv,key,feature]),
            'actual':float(actual[kv,key,feature]),'absolute_error':float(delta[kv,key,feature]),'budget':float(budget[kv,key,feature]),'violation':bool(failed[kv,key,feature])})
    row_order=np.argsort(er.ravel())[-32:][::-1]
    row_outliers=[{'KV_head':int(i//rr.shape[1]),'key':int(i%rr.shape[1]),'reference_row_RMS':float(rr.ravel()[i]),
        'row_error_RMS':float(er.ravel()[i]),'violation':bool(rf.ravel()[i])} for i in row_order]
    return {'element_budget_pass':not bool(failed.any()),'row_budget_pass':not bool(rf.any()),'element_violations':int(failed.sum()),
        'row_violations':int(rf.sum()),'zero_reference_row_violations':int(np.sum(rf&(rr==0))),
        'reference_global_RMS_anchor':anchor,'all_KV_heads_keys_features_assessed':True,'assessed_elements':int(reference.size),
        'absolute_error_percentiles':dict(zip(('p50','p95','p99','max'),np.quantile(delta,[.5,.95,.99,1]).tolist())),
        'ideal_BF16_rounding_floor':{'element_violations':int((np.abs(rounded-reference)>budget).sum()),
            'row_violations':int((np.sqrt(np.mean((rounded-reference)**2,axis=-1))>policy['row_rmse_multiplier']*rr).sum())},
        'largest32_absolute_errors':outliers,'largest32_error_rows':row_outliers,'policy_changed':False},failed,rf


def analyze(job,prespec):
    import numpy as np
    from sft31_attention_tail_audit_v1 import tensor,values
    path,plan,runtime,receipt=admission(job,prespec);case=plan['case'];length=case['tokens'];rank=case['rank']
    proof=Path(runtime['reference_proof']).resolve();require(proof.is_relative_to((path/'worker').resolve())
        and sha(proof)==runtime['reference_proof_sha256'],'Reference proof changed');info=reference_proof(proof,length)
    require(set(runtime['output_tensor_metadata'])==set(info),'Reference output metadata missing')
    for n,item in info.items():
        require(runtime['output_tensor_metadata'][n]=={'shape':[1,4,length,512],'dtype':'torch.float64','bytes_sha256':item['bytes_sha256']},'Reference serialized bytes differ')
        computed=float(np.sqrt(np.mean(item['array']**2)));anchor=runtime['reference_global_RMS'][n]
        require(math.isfinite(anchor) and anchor>=0 and math.isclose(computed,anchor,rel_tol=32*2**-53,abs_tol=0),'Full reference RMS mismatch')
    expected_coords={(c['output'],c['KV_head'],c['key'],c['feature']) for c in plan['reference_crosschecks']};actual_coords=set()
    require([x['KV_head'] for x in runtime['KV_reports']]==list(range(4)),'SharedKV coverage differs')
    for report in runtime['KV_reports']:
        require(report['probability_mask_and_finite'] is True and report['query0_dS_exact_zero'] is True
            and report['key0_total_gradient_not_forced_zero'] is True and report['tiles']==2*math.ceil(length/64),'Reference math/tile coverage differs')
        for c in report['conditional_final_contraction_checks']:
            coordinate=(c['output'],c['KV_head'],c['key'],c['feature']);actual_coords.add(coordinate)
            require(c['KV_head']==report['KV_head'] and math.isfinite(c['reference64']) and math.isfinite(c['fsum_same_represented_F64_terms'])
                and c['reference64']==float(info[c['output']+'_reference64']['array'][0,c['KV_head'],c['key'],c['feature']]),'Conditional reference coordinate differs')
            operations=c['term_count']+report['tiles']+8;u=2**-53;bound=8*(operations*u/(1-operations*u))*c['sum_absolute_terms']
            require(c['conditional_final_sum_bound']==bound and c['absolute_difference']==abs(c['reference64']-c['fsum_same_represented_F64_terms'])
                and 0<=c['absolute_difference']<=bound,'Conditional final contraction bound failed')
    require(actual_coords==expected_coords,'Frozen independent contraction cohort differs')
    results={};failure_proofs={}
    for arch,declaration in plan['retained_outputs'].items():
        admitted=read(declaration['CPU_admission']['path']);require(sha(declaration['CPU_admission']['path'])==declaration['CPU_admission']['sha256']
            and admitted['schema']=='sft31_causal_singleton_independent_readout_v1' and admitted['source_and_receipt_admitted'] is True
            and admitted['complete_VJP_qualified'] is False,'Prior source/finite/scope admission differs')
        original=read(declaration['CPU_plan']['path']);require(sha(declaration['CPU_plan']['path'])==declaration['CPU_plan']['sha256'],'Prior source prespec changed')
        native_path,native_plan,native_runtime,_=retained.admission(declaration['job'],original)
        require(admitted['evidence']['job']==str(native_path) and admitted['evidence']['plan_sha256']==native_runtime['plan_sha256'],'Retained operation proof lineage differs')
        declared=next(c for c in native_plan['cases'] if c['rank']==rank);observed=next(c for c in native_runtime['cases'] if c['rank']==rank)
        require(all(declared[n]==case[n] for n in ('rank','tokens','arrays','metadata','actual_configuration','actual_operand_layouts','FP64_proof'))
            and [s['mode'] for s in observed['stages']]==['native','native','singleton','singleton'],'Retained represented-input/objective differs')
        stages=[];first={}
        for s in observed['stages']:
            q=Path(s['proof']).resolve();require(q.is_relative_to((native_path/'worker').resolve()) and sha(q)==s['proof_sha256'],'Native/singleton bytes changed')
            if s['mode'] in first:
                require(s['tensor_bytes_sha256']==first[s['mode']],'Same-implementation retained repeat differs');continue
            first[s['mode']]=s['tensor_bytes_sha256'];assessed={}
            for output in ('gK','gV'):
                raw=tensor(q,output);require(raw.shape==(1,4,length,512) and not bool(np.any((raw&0x7f80)==0x7f80)),'Retained BF16 shared-gradient contract differs')
                require(hashlib.sha256(memoryview(raw)).hexdigest()==s['tensor_bytes_sha256'][output],'Retained gradient payload mismatch')
                assessed[output],elements,rows=metrics(info[output+'_reference64']['array'][0],values(raw[0]),runtime['reference_global_RMS'][output+'_reference64'],plan['policy'])
                failure_proofs[arch+'_'+s['mode']+'_'+output+'_element_failures']=elements
                failure_proofs[arch+'_'+s['mode']+'_'+output+'_row_failures']=rows
            stages.append({'mode':s['mode'],'full_gK_gV_FP64':assessed,'original_gQ_and_forward_gate_changed':False})
        results[arch]={'stages':stages,'gK_gV_pass':all(m[k] for s in stages for m in s['full_gK_gV_FP64'].values() for k in ('element_budget_pass','row_budget_pass')),
            'prior_gQ_and_forward_candidate_pass':admitted['candidate_fixed_gQ_forward_gates_pass'],'complete_VJP_qualified':False}
    return {'schema':'sft31_full_KV_FP64_readout_v1','status':'COMPLETE_GKV_REFERENCE_ASSESSED_ORIGINAL_FAILURES_RETAINED','case_rank':rank,'tokens':length,
        'devices':results,'reference_global_RMS':runtime['reference_global_RMS'],'policy':plan['policy'],'reference_conditional_checks_pass':True,
        'all_gK_gV_coordinates_assessed':True,'new_full_gQ_or_forward_FP64_assessed':False,'complete_VJP_qualified':False,
        'training_quality':'UNMEASURED','promotion':False,'performance_comparison':False,'original_failures_and_quality_lineage_retained':True,
        'evidence':{'job':str(path),'GPU_wall_seconds':receipt['wall_seconds'],'GPUplan_sha256':runtime['plan_sha256'],'reader_sha256':sha(__file__)}},failure_proofs


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path);parser.add_argument('--job',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:print(json.dumps({'dispatch_allowed':False,'Torch_imported':'torch' in sys.modules,'arrays_read':False}));return
    require(args.plan and args.job and args.output and not args.output.exists() and len(os.sched_getaffinity(0))==2,'Two cores/admission/fresh output required')
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(RuntimeError('KVreadout120s')));signal.alarm(120)
    prespec=read(args.plan);require(prespec['schema']=='sft31_full_KV_CPU_readout_plan_v1' and prespec['dispatch_allowed'] is True,'CPU root admission required')
    for n,d in prespec['source_sha256'].items():require(sha(n)==d,'Frozen CPU reader changed')
    result,failures=analyze(args.job,prespec)
    import numpy as np
    masks=args.output.with_suffix('.failure-masks.npz');require(not masks.exists(),'Fresh full failure masks required')
    with masks.open('xb') as f:np.savez(f,**failures)
    cost={'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,'Torch_imported':'torch' in sys.modules}
    require(cost['wall_seconds']<=120 and cost['peak_RSS_bytes']<=2*2**30 and not cost['Torch_imported'],'CPU cost/framework bound failed')
    result['CPU_resources']=cost;result['complete_failure_masks']={'path':str(masks),'sha256':sha(masks)}
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    signal.alarm(0);print(json.dumps({'status':result['status'],'CPU_resources':cost}))


if __name__=='__main__':main()
