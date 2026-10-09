"""Independent streaming CPU qualification of saved current all8 QK scores."""
import argparse
import math
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time

from e2b_global_triangular_qk_operation_resume_20261008_v2 import UUID,require,sha,read,write,contract


def pinned(link):
    require(sha(link['path'])==link['sha256'],'Actual evidence changed:'+link['path']);return read(link['path'])


def assess(plan):
    import numpy as np
    from e2b_global_triangular_qk_numerics_resume_20261008_v1 import summarize
    b=plan['operation'];prep,ap,mf=[pinned(b[k]) for k in ('preparation','admitted_plan','manifest')];contract(prep,ap)
    require(np.__version__==prep['vendor_versions']['numpy'] and prep['numerical_policy']==plan['numerical_policy'],'Original pinned numerical policy/NumPy required')
    job=Path(b['job']);queued,launch,receipt=[read(job/n) for n in ('job.json','launch.json','receipt.json')]
    require(queued==mf and sha(job/'job.json')==launch['job_sha256']==b['manifest']['sha256'] and job.name==mf['label']==receipt['label']==plan['expected_job_label'],'Actual queue binding differs')
    require(mf['source_sha256']==launch['source_sha256']=={**ap['source_sha256'],b['admitted_plan']['path']:b['admitted_plan']['sha256']},'Actual archived source closure differs')
    for digest in set(mf['source_sha256'].values()):require(sha(job/'sources'/digest)==digest,'Archived actual source changed')
    command=[str(Path(prep['worker']).parents[3]/'benchmarks/.venv/bin/python'),prep['worker'],'--run','--plan',b['admitted_plan']['path'],'--output','{output}']
    require(mf['command']==command and launch['command']==receipt['command']==[x.replace('{output}',str(job/'worker')) for x in command],'Actual argv differs')
    require(mf['gpus']==launch['gpus']==receipt['gpus']==[1] and launch['uuids']==[UUID] and launch['environment']['CUDA_VISIBLE_DEVICES']==UUID and len(launch['cores'])==mf['cpu_threads']==mf['worker_threads']==1
        and mf['max_ram_gib']==16 and mf['max_gpu_memory_mib']=={'1':12288} and mf['timeout_seconds']==210 and mf['environment']=={}
        and all(launch['environment'][k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'Exact leased resource/math envelope differs')
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'] and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<=210 and read(job/'worker/executed-plan.json')==ap,'Actual GPU failure retained')
    r=pinned(b['operation_result']);fixture=pinned(b['fixture_qualification'])
    require(r['completed'] and r['error'] is None and r['worker_sha256']==ap['worker_sha256'] and r['plan_sha256']==b['admitted_plan']['sha256'] and r['CPU_affinity']==launch['cores']
        and r['precision_flags_restored'] and 0<r['worker_seconds']<=180 and r['peak_RSS_bytes']<=16*2**30 and r['peak_reserved_bytes']<=12*2**30
        and r['current_training_recipe_qualified'] is False and r['automatic_promotion'] is False and r['new_F64_GEMMs']==len(r['references'])-1<=7 and r['reused_F64_heads']==[0] and r['strict_policy']==prep['numerical_policy']
        and r['actual_call']==prep['actual_call'] and r['capture']==prep['capture'] and r['all8_outputs_finite'] and r['all8_candidate_future_positive_zero'],'Actual operation gates/caps/scope differ')
    for module,link in r['actual_owned_sources'].items():require(ap['source_sha256'].get(link['path'])==link['sha256'],'Unpinned actual owned import:'+module)
    path=Path(prep['fixture']['path']);st=path.stat()
    require([st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]==prep['fixture']['stat'] and fixture['path']==str(path) and fixture['bytes']==st.st_size
        and fixture['actual_current_call']==prep['actual_call'] and fixture['earliest_head']==0 and fixture['sha256']==r['fixture_sha256']==sha(path),'Actual complete represented fixture binding differs')
    with path.open('rb') as f:n=struct.unpack('<Q',f.read(8))[0];require(n<=65536,'Bounded actual header');raw=f.read(n)
    import hashlib
    require(hashlib.sha256(raw).hexdigest()==prep['fixture']['header_sha256'],'Actual header changed')
    N=prep['actual_call']['tokens'];require(N==7437,'Exact earliest current geometry required')
    captured={arm:np.memmap(path,mode='r',dtype='<u2',offset=8+n+prep['fixture']['header'][arm+'_head']['data_offsets'][0],shape=(N,N)) for arm in ('native','candidate')}
    retained={link['role']:link for link in r['retained_arrays']};require(set(retained)=={'native','candidate'} and len(r['retained_arrays'])==2,'Exact two saved actual all8 outputs required')
    references=r['references'];count=len(references);require(1<=count<=8 and [x['head'] for x in references]==[c['head'] for c in r['cases']]==list(range(count)) and r['full8_numerical_coverage']==(count==8),'Exact prospective head order/no bypass coverage required')
    require(references[0]==dict(head=0,reused=True,**{k:v for k,v in prep['head0_reference'].items() if k!='stat'}) and all(not x['reused'] for x in references[1:]),'Only earned head0 reference reused')
    def header(link,dtype,expected_shape,reused=False):
        p=Path(link['path']);require((reused and str(p)==prep['head0_reference']['path'] or not reused and p.parent==job/'worker') and p.stat().st_size==link['bytes'] and sha(p)==link['sha256'],'Complete actual saved array changed')
        with p.open('rb') as f:
            require(np.lib.format.read_magic(f)==(1,0),'Pinned NPYv1 required');shape,fortran,dt=np.lib.format.read_array_header_1_0(f);offset=f.tell()
        require(shape==expected_shape and not fortran and dt==np.dtype(dtype) and offset+math.prod(shape)*dt.itemsize==link['bytes'],'Complete C-order array/header required')
        return offset
    offsets={a:header(link,'<u2',(1,8,N,N)) for a,link in retained.items()};cases=[];captured_metrics=None;repetition=None;captured_future_nonzero=None
    for head,reference in enumerate(references):
        offset=header(reference,'<f8',(N,N),reused=head==0);ref=np.memmap(reference['path'],mode='r',dtype='<f8',offset=offset,shape=(N,N))
        replay={a:np.memmap(link['path'],mode='r',dtype='<u2',offset=offsets[a]+head*N*N*2,shape=(N,N)) for a,link in retained.items()}
        metrics={a:summarize(ref,bits) for a,bits in replay.items()}
        for a,m in metrics.items():
            require(all(m[k]==r['cases'][head]['metrics'][a][k] for k in ('coordinate_failures','each_row_failures','error_over_budget_histogram','coordinate_and_each_row_gates_pass')),'Independent strict error counts/distribution differ:'+str(head)+'/'+a)
        future=sum(int(np.count_nonzero(replay['candidate'][row,row+1:])) for row in range(N))
        differences=sum(int(np.count_nonzero(replay['native'][row,:row+1]!=replay['candidate'][row,:row+1])) for row in range(N))
        if head==0:
            captured_metrics={a:summarize(ref,bits) for a,bits in captured.items()};repetition={a:bool(np.array_equal(captured[a],replay[a])) for a in replay}
            for a,m in captured_metrics.items():require(all(m[k]==r['head0_captured_metrics'][a][k] for k in ('coordinate_failures','each_row_failures','error_over_budget_histogram','coordinate_and_each_row_gates_pass')),'Captured head0 original strict metrics differ')
            require(repetition==r['captured_replayed_head0_BF16_exact_diagnostic'],'Actual captured/replayed head0 diagnostic differs')
            captured_future_nonzero=sum(int(np.count_nonzero(captured['candidate'][row,row+1:])) for row in range(N))
        cases.append(dict(head=head,metrics=metrics,candidate_future_positive_zero_failures=future,active_native_candidate_BF16_differences_diagnostic=differences));del replay,ref
    require(all(c['candidate_future_positive_zero_failures']==0 for c in cases) and captured_future_nonzero==0,'Actual candidate future positive-zero semantic gate failed')
    passed=count==8 and all(c['metrics']['candidate']['coordinate_and_each_row_gates_pass'] for c in cases)
    require(r['numerical_status']==('ALL8_CURRENT_ACTIVE_QK_STRICT_PASS' if passed else 'FIRST_CANDIDATE_STRICT_FAILURE_RETAINED') and (passed or not cases[-1]['metrics']['candidate']['coordinate_and_each_row_gates_pass']) and all(c['metrics']['candidate']['coordinate_and_each_row_gates_pass'] for c in cases[:-1]),'Exact original first-failure stop/status required')
    links=[*references,*retained.values()]
    kernel=r['compiled_kernel'];require(kernel['n_regs']>0 and kernel['n_spills']>=0 and kernel['shared']>=0 and set(kernel['artifacts'])=={'ptx','cubin'},'Actual compiled metadata pair required')
    for link in kernel['artifacts'].values():require(Path(link['path']).parent==job/'worker' and Path(link['path']).stat().st_size==link['bytes'] and sha(link['path'])==link['sha256'],'Actual compiled binary changed')
    require(sum(link['bytes'] for link in [*links,*kernel['artifacts'].values()])<=6*2**30,'Retained6GiB output cap exceeded')
    for a,t in r['timings'].items():require(a in ('native','candidate') and len(t['samples_ms'])==3 and all(0<x<180000 and math.isfinite(x) for x in t['samples_ms']) and t['median_ms']==sorted(t['samples_ms'])[1] and t['full_true8head_output_allocation_and_futurezero_stores_included'],'Actual timing samples/allocation contract differs')
    require(set(r['timings'])=={'native','candidate'} and r['ratio_to_native']==r['timings']['candidate']['median_ms']/r['timings']['native']['median_ms'],'Actual timing ratio differs')
    return dict(status='ACTUAL_CURRENT_ALL8_QK_SOURCE_AND_F64_PASS' if passed else 'ACTUAL_CURRENT_ALL8_QK_NUMERICAL_FAILURE_RETAINED',operation=b,actual_GPU_receipt=receipt,cases=cases,
        all8_candidate_arithmetic_qualified=passed,native_reference_failures_are_diagnostic=True,policy=prep['numerical_policy'],head0_captured_metrics=captured_metrics,captured_replayed_head0_BF16_exact_diagnostic=repetition,
        head0_candidate_future_positive_zero_failures=captured_future_nonzero,timings=r['timings'],ratio_to_native=r['ratio_to_native'],compiled_kernel=kernel,actual_owned_sources=r['actual_owned_sources'],fixture=fixture,references=references,retained_arrays=r['retained_arrays'],
        fresh_reference_GEMMs=0,head0_reference_reused=True,full_attention_VJP_qualified=False,current_training_recipe_qualified=False,automatic_promotion=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"dispatch_allowed":false,"GPU_framework_calls":0}');return
    require(a.plan and a.output and not a.output.exists() and a.output.parent.is_dir() and len(os.sched_getaffinity(0))==1 and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Fresh output/existing parent/oneCPU/emptyCUDA required')
    plan=read(a.plan);prep=read(plan['preparation']);require(plan['default_off'] is False and plan['dispatch_admitted'] is True and plan['hold_reason'] is None and plan['reader_sha256']==sha(__file__) and set(plan)-set(prep)=={'root_source_admission'},'Explicit strict CPU admission required')
    for k,v in prep.items():
        if k not in ('default_off','dispatch_admitted','hold_reason','source_sha256'):require(plan[k]==v,'Protected CPU contract changed:'+k)
    require(all(plan['source_sha256'].get(p)==h for p,h in prep['source_sha256'].items()) and plan['source_sha256'].get(plan['root_source_admission']['path'])==plan['root_source_admission']['sha256'],'CPU source closure/root review required')
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));started=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Current QK CPU120s')));signal.setitimer(signal.ITIMER_REAL,120)
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Frozen CPU source changed:'+path)
    result=assess(plan);result['CPU']=dict(seconds=time.monotonic()-started,affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_framework_calls=0)
    require(result['CPU']['seconds']<=120 and result['CPU']['peak_RSS_bytes']<=2*2**30 and not any(n in sys.modules for n in ('torch','triton','safetensors')),'CPU resource/framework envelope exceeded');write(a.output,result)


if __name__=='__main__':main()
