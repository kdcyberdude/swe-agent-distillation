"""Independent CPU audit of saved triangular QK outputs against saved F64 refs."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

from e2b_global_triangular_qk_operation_resume_20261008_v2 import N,POLICY,UUID,contract,require,sha,read,write


def pinned(link):
    require(sha(link['path'])==link['sha256'],'Actual evidence changed:'+link['path']);return read(link['path'])


def assess(plan):
    import numpy as np
    from e2b_global_triangular_qk_numerics_resume_20261008_v1 import summarize
    b=plan['operation'];prep,actual,mf=[pinned(b[k]) for k in ('preparation','admitted_plan','manifest')]
    require(prep['policy']==POLICY and np.__version__==prep['vendor_versions']['numpy'],'Original policy/pinned NumPy required')
    contract(prep,actual);job=Path(b['job']);queued,launch,receipt=[read(job/n) for n in ('job.json','launch.json','receipt.json')]
    require(queued==mf and sha(job/'job.json')==launch['job_sha256']==b['manifest']['sha256']
        and job.name==mf['label']==receipt['label']==plan['expected_job_label'],'Exact actual job binding differs')
    require(mf['source_sha256']==launch['source_sha256']=={**actual['source_sha256'],b['admitted_plan']['path']:b['admitted_plan']['sha256']},
        'Exact actual archived source closure differs')
    for digest in set(mf['source_sha256'].values()):require(sha(job/'sources'/digest)==digest,'Archived actual source changed')
    command=[str(Path(prep['worker']).parents[3]/'benchmarks/.venv/bin/python'),prep['worker'],'--run','--plan',b['admitted_plan']['path'],'--output','{output}']
    require(mf['command']==command and launch['command']==receipt['command']==[x.replace('{output}',str(job/'worker')) for x in command], 'Exact actual argv differs')
    require(mf['gpus']==launch['gpus']==receipt['gpus']==[1] and launch['uuids']==[UUID] and launch['environment']['CUDA_VISIBLE_DEVICES']==UUID
        and len(launch['cores'])==mf['cpu_threads']==mf['worker_threads']==1 and mf['max_ram_gib']==16
        and mf['max_gpu_memory_mib']=={'1':12288} and mf['timeout_seconds']==180 and mf['environment']=={}
        and all(launch['environment'][key]=='1' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),
        'Actual leased1CPU/G1/16GiB/12GiB/180s envelope differs')
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'] and not receipt.get('resource_violation')
        and 0<receipt['wall_seconds']<=180 and read(job/'worker/executed-plan.json')==actual,'Actual operation failure retained')
    r=pinned(b['operation_result']);fixture=pinned(b['fixture_qualification'])
    require(r['schema']=='e2b_global_triangular_QK_operation_v1' and r['completed'] is True and r['error'] is None
        and r['worker_sha256']==actual['worker_sha256'] and r['plan_sha256']==b['admitted_plan']['sha256']
        and r['UUID']==UUID and r['physical_GPU']==1 and r['CPU_affinity']==launch['cores'] and r['torch_threads']==r['torch_interop_threads']==1
        and r['precision_flags_restored'] is True and 0<r['worker_seconds']<=150
        and r['peak_RSS_bytes']<=16*2**30 and r['peak_reserved_bytes']<=12*2**30
        and r['full_attention_VJP_qualified'] is False and r['automatic_promotion'] is False
        and r['full8_numerical_coverage'] is True and r['numerical_status']=='ALL8_CANDIDATE_ACTIVE_QK_STRICT_PASS', 'Actual runtime/scope differs')
    require(fixture==r['fixture'] and fixture['path']==prep['fixture']['path'] and sha(fixture['path'])==fixture['sha256']
        and fixture['immutable_stat']==prep['fixture']['stat'] and fixture['header']==prep['fixture']['header']
        and fixture['historical_training_source_owner_gap_retained'] is True,'Full operation fixture binding differs')
    require(r['actual_operand_contract']==dict(Q_shape=[8,N,512],Q_stride=[512,4096,1],K_transposed_shape=[8,512,N],K_transposed_stride=[0,1,512]), 'Actual full8 stride/broadcast contract differs')
    for module,link in r['actual_owned_sources'].items():require(actual['source_sha256'].get(link['path'])==link['sha256'],'Unpinned actual imported module:'+module)
    kernel=r['compiled_kernel'];require(kernel['BM']==kernel['BN']==kernel['BK']==64 and kernel['D']==512 and kernel['num_warps']==4 and kernel['num_stages']==2
        and kernel['enable_fp_fusion'] is False and kernel['n_spills']==0,'Actual compiled launch/arithmetic differs')
    require(set(kernel['artifacts'])=={'ptx','cubin'} and kernel['n_regs']>0,'Actual compiled binary pair required')
    for kind,link in kernel['artifacts'].items():require(kind in ('ptx','cubin') and sha(link['path'])==link['sha256'] and Path(link['path']).stat().st_size==link['bytes'],'Actual compiled binary changed')
    retained={Path(link['path']).name:link for link in r['retained_arrays']}
    names={'native-incoming-dScore.safetensors','native-QK-BF16.npy','candidate-QK-BF16.npy',*[f'head{h}-QK-reference64.npy' for h in range(8)]}
    require(set(retained)==names and len(retained)==11 and sum(x['bytes'] for x in retained.values())<=6*2**30,'Complete bounded retained inputs/refs/outputs required')
    for link in retained.values():require(Path(link['path']).parent==job/'worker' and sha(link['path'])==link['sha256'] and Path(link['path']).stat().st_size==link['bytes'],'Saved actual array changed')
    def header(path,dtype,shape):
        with Path(path).open('rb') as stream:
            require(np.lib.format.read_magic(stream)==(1,0),'Original NPY v1 header required')
            found,fortran,dt=np.lib.format.read_array_header_1_0(stream);offset=stream.tell()
        require(list(found)==shape and not fortran and dt==np.dtype(dtype) and offset+math.prod(shape)*dt.itemsize==Path(path).stat().st_size,'Complete C-order saved array required')
        return offset
    offsets={arm:header(retained[arm+'-QK-BF16.npy']['path'],'<u2',[8,N,N]) for arm in ('native','candidate')}
    cases=[]
    require([c['head'] for c in r['cases']]==list(range(8)),'Exact prespecified all8 head order required')
    for head in range(8):
        link=retained[f'head{head}-QK-reference64.npy'];offset=header(link['path'],'<f8',[N,N]);ref=np.memmap(link['path'],mode='r',dtype='<f8',offset=offset,shape=(N,N))
        arrays={arm:np.memmap(retained[arm+'-QK-BF16.npy']['path'],mode='r',dtype='<u2',offset=offsets[arm]+head*N*N*2,shape=(N,N)) for arm in ('native','candidate')}
        metrics={arm:summarize(ref,value) for arm,value in arrays.items()};active_differences=future_nonzero=0
        for row in range(N):
            active_differences+=int(np.count_nonzero(arrays['native'][row,:row+1]!=arrays['candidate'][row,:row+1]))
            future_nonzero+=int(np.count_nonzero(arrays['candidate'][row,row+1:]))
        reported=r['cases'][head]['metrics']
        require(all(metrics[arm]['coordinate_failures']==reported[arm]['coordinate_failures'] and metrics[arm]['each_row_failures']==reported[arm]['each_row_failures']
            and metrics[arm]['error_over_budget_histogram']==reported[arm]['error_over_budget_histogram'] for arm in arrays),'Independent error counts/distribution differ from reported summary')
        cases.append(dict(head=head,metrics=metrics,active_native_candidate_BF16_differences_diagnostic=active_differences,future_positive_zero_failures=future_nonzero))
        del arrays,ref
    passed=all(c['future_positive_zero_failures']==0 and c['metrics']['candidate']['coordinate_and_each_row_gates_pass'] for c in cases)
    return dict(schema='e2b_global_triangular_QK_independent_readout_v1',status='ACTUAL_ALL8_ACTIVE_QK_AND_SOURCE_PASS' if passed else 'ACTUAL_QK_STRICT_FAILURE_RETAINED',
        operation=b,actual_GPU_receipt=receipt,all8_candidate_active_QK_strict_pass=passed,cases=cases,timing=r['timing'],ratio_to_native=r['ratio_to_native'],
        compiled_kernel=kernel,actual_source_inventory=r['actual_owned_sources'],retained_arrays=r['retained_arrays'],fixture=fixture,policy=POLICY,
        all8_active_native_candidate_BF16_exact_diagnostic=all(c['active_native_candidate_BF16_differences_diagnostic']==0 for c in cases),
        incoming_dScore=r['incoming_gradient'],higher_precision_references_reused_no_GEMM_recompute=True,
        historical_training_source_owner_gap_retained=True,full_attention_VJP_qualified=False,training_quality_qualified=False,automatic_promotion=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"GPU_framework_calls":0}');return
    require(args.plan and args.output and not args.output.exists() and len(os.sched_getaffinity(0))==1 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Fresh CPU/math1/emptyCUDA readout required')
    plan=read(args.plan);require(plan['default_off'] is False and plan['dispatch_admitted'] is True and plan['reader_sha256']==sha(__file__),'Explicit CPU reader admission required')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'CPU source changed:'+path)
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('QK CPU120s')));signal.setitimer(signal.ITIMER_REAL,120)
    result=assess(plan);result['CPU']=dict(seconds=time.monotonic()-began,affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_framework_calls=0)
    require(result['CPU']['seconds']<=120 and result['CPU']['peak_RSS_bytes']<=2*2**30,'CPU readout bounded envelope exceeded');write(args.output,result)


if __name__=='__main__':main()
