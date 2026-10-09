"""Default-off all8 actual current QK FP64 extension with earned head0 reuse."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path[:0]=[str(HERE),str(HERE.parent),str(ROOT/'benchmarks/gpu_setup')]
import e2b_global_triangular_qk_operation_resume_20261008_v2 as original
require,sha,read,write=original.require,original.sha,original.read,original.write


def run(plan_path,output):
    started=time.monotonic();plan=read(plan_path);prep=read(plan['preparation'])
    require(prep['default_off'] and not prep['dispatch_allowed'] and not plan['default_off'] and plan['dispatch_allowed'] and plan['hold_reason'] is None
        and set(plan)-set(prep)=={'root_source_admission'},'Explicit current-operation root admission required')
    for k,v in prep.items():
        if k not in ('default_off','dispatch_allowed','hold_reason','source_sha256'):require(plan[k]==v,'Protected current operation changed:'+k)
    require(all(plan['source_sha256'].get(p)==h for p,h in prep['source_sha256'].items()) and plan['source_sha256'].get(plan['root_source_admission']['path'])==plan['root_source_admission']['sha256'],'Original source closure/root review required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==plan['UUID'] and len(os.sched_getaffinity(0))==1 and not output.exists(),'Exact leasedG1/oneCPU/fresh output required')
    output.mkdir();write(output/'executed-plan.json',plan);signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Current QK180s')));signal.setitimer(signal.ITIMER_REAL,180)
    result=dict(completed=False,error=None,current_training_recipe_qualified=False,automatic_promotion=False);torch=None;flags=[];prior=[]
    try:
        for p,h in plan['source_sha256'].items():require(sha(p)==h,'Frozen source changed:'+p)
        source=plan['capture'];ap,mf,witness=[read(source[k]['path']) for k in ('admitted_plan','manifest','witness')];job=Path(source['job']);receipt=read(job/'receipt.json');launch=read(job/'launch.json')
        require(receipt['exit_code']==1 and receipt['reason']=='completed' and not receipt['timed_out'] and not receipt.get('resource_violation') and read(job/'job.json')==mf
            and sha(job/'job.json')==launch['job_sha256']==source['manifest']['sha256'] and mf['source_sha256']==launch['source_sha256']=={**ap['source_sha256'],source['admitted_plan']['path']:source['admitted_plan']['sha256']},'Exact first-failure capture queue closure required')
        for h in set(mf['source_sha256'].values()):require(sha(job/'sources'/h)==h,'Archived current source changed')
        first=witness['state']['first_difference'];record=witness['records'][0]
        require(witness['rank']==1 and witness['qk_arm']=='native' and not witness['completed'] and len(witness['records'])==1 and first['ordinal']==record['ordinal']==0 and first['head']==0 and first['path']==plan['fixture']['path']
            and first['status']=='ARITHMETIC_DIFFERENCE_HELD_FIXED_TOLERANCE_F64_REQUIRED' and record==plan['actual_call'],'Exact earliest local current capture required')
        path=Path(plan['fixture']['path']);st=path.stat();require([st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]==plan['fixture']['stat'],'Actual captured fixture stat changed')
        with path.open('rb') as f:
            n=struct.unpack('<Q',f.read(8))[0];require(0<n<=65536,'Bounded actual fixture header required');raw=f.read(n);header=json.loads(raw)
        fixture_sha=sha(path);after=path.stat()
        require([after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns]==plan['fixture']['stat'] and header==plan['fixture']['header'] and __import__('hashlib').sha256(raw).hexdigest()==plan['fixture']['header_sha256'],'Actual header/unchanged whole represented payload bound required')
        write(output/'fixture-qualification.json',dict(path=str(path),sha256=fixture_sha,bytes=st.st_size,actual_current_call=record,earliest_head=0,scope='Current warmup rank1 raw QK head0 before any optimizer update; all8 true Q retained, no represented incoming dScore captured.'))
        earned_link=plan['qualified_head0'];earned=read(earned_link['result']['path']);cp=read(earned_link['admitted_plan']['path']);cm=read(earned_link['manifest']['path']);cj=Path(earned_link['job']);cr=read(cj/'receipt.json');cl=read(cj/'launch.json')
        require(cr['exit_code']==0 and cr['reason']=='completed' and not cr['timed_out'] and not cr.get('resource_violation') and read(cj/'job.json')==cm and cm['source_sha256']==cl['source_sha256']=={**cp['source_sha256'],earned_link['admitted_plan']['path']:earned_link['admitted_plan']['sha256']},'Actually earned independent CPU head0 closure required')
        require(earned['status']=='ACTUAL_CURRENT_HEAD0_QK_SOURCE_AND_F64_PASS' and earned['candidate_head0_arithmetic_qualified'] and earned['fixture']['sha256']==fixture_sha and earned['fixture']['actual_current_call']==record and earned['reference']=={k:v for k,v in plan['head0_reference'].items() if k!='stat'},'Same represented input and full reference contract required')
        ref0=plan['head0_reference'];rp=Path(ref0['path']);rs=rp.stat();require([rs.st_dev,rs.st_ino,rs.st_size,rs.st_mtime_ns]==ref0['stat'] and sha(rp)==ref0['sha256'],'Earned complete head0 F64 reference changed')
        from e2b_actor_density_v1 import inherited_leases,LAB,sample
        from e2b_owner_snapshot_v2 import check_owners
        inherited_leases((1,));baseline=sample(LAB);base_used=baseline['gpus'][1]['memory_mib'];require(all(o['type']=='G' for o in baseline['gpus'][1]['owners']),'Foreign compute owner before current operation')
        def gate():
            snapshot,_=check_owners(os.getpid(),(1,),baseline,output)
            require(snapshot['gpus'][1]['memory_mib']-base_used<=12288 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=16*2**30 and time.monotonic()-started<=180,'G1/12GiBGPU/16GiBhost/180s cap exceeded')
        import numpy as np
        import torch as torch_module
        torch=torch_module
        from safetensors.torch import load_file
        from e2b_global_triangular_qk_kernel_resume_20261008_v1 import triangular_qk
        from e2b_global_triangular_qk_numerics_resume_20261008_v1 import summarize
        import triton
        import safetensors
        torch.set_num_threads(1);torch.set_num_interop_threads(1);require(torch.__version__==plan['vendor_versions']['torch'] and torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb' and triton.__version__==plan['vendor_versions']['triton'] and safetensors.__version__==plan['vendor_versions']['safetensors'] and np.__version__==plan['vendor_versions']['numpy'] and list(torch.cuda.get_device_capability(0))==[12,0] and torch.cuda.device_count()==1,'Exact vendor/runtime G1 required')
        original.owned_sources(plan)
        flags=[(torch.backends.cuda.matmul,k) for k in ('allow_tf32','allow_bf16_reduced_precision_reduction','allow_fp16_reduced_precision_reduction')]+[(torch.backends.cudnn,'allow_tf32')];prior=[getattr(o,k) for o,k in flags]
        for o,k in flags:setattr(o,k,False)
        torch.cuda.set_per_process_memory_fraction(11*2**30/torch.cuda.get_device_properties(0).total_memory)
        data=load_file(str(path),device='cpu');N=record['tokens'];q=torch.empty_strided((1,8,N,512),tuple(record['query']['stride']),device='cuda',dtype=torch.bfloat16);q.copy_(data['query']);key=data['shared_key'].cuda();k=torch.as_strided(key,(1,8,N,512),tuple(record['key']['stride']))
        require(list(q.stride())==record['query']['stride'] and list(k.stride())==record['key']['stride'] and all(x.dtype==torch.bfloat16 and bool(torch.isfinite(x).all()) for x in data.values()) and bool((q.abs().amax()<=65536).item()) and bool((key.abs().amax()<=65536).item()),'Actual finite bounded represented input/stride required')
        for start in range(0,N,128):
            end=min(start+128,N);rows=torch.arange(start,end)[:,None];cols=torch.arange(N)[None,:];expected=torch.where(cols<=rows,0,-129).to(torch.int16)
            require(torch.equal(data['mask'][0,0,start:end].view(torch.int16),expected),'Actual canonical current finite-min mask required')
        captured={a:data[a+'_head'].view(torch.uint16).numpy() for a in ('native','candidate')}
        handles={}
        def candidate():
            y=torch.empty((1,8,N,N),device='cuda',dtype=torch.bfloat16);h=triangular_qk[((N+63)//64,(N+63)//64,8)](q[0],key,y[0],N,*q[0].stride(),*key.stride(),num_warps=4,num_stages=2,enable_fp_fusion=False);handles['actual']=h;return y
        native=lambda:torch.matmul(q,k.transpose(2,3))
        with torch.no_grad():
            outputs={a:fn() for a,fn in (('native',native),('candidate',candidate))}
            require(all(bool(torch.isfinite(value).all()) for value in outputs.values()),'All8 dense native/candidate outputs finite required')
            future_nonzero=torch.zeros((),device='cuda',dtype=torch.bool)
            for begin in range(0,N,128):
                end=min(begin+128,N);rows=torch.arange(begin,end,device='cuda')[:,None];cols=torch.arange(N,device='cuda')[None,:]
                future_nonzero|=torch.any(outputs['candidate'][0,:,begin:end].view(torch.int16)[:,cols>rows]!=0)
            require(not bool(future_nonzero),'All8 candidate future entries must be positive BF16 zero')
            replay={a:value[0,0].cpu().view(torch.uint16).numpy() for a,value in outputs.items()}
            repeatability={a:np.array_equal(captured[a],replay[a]) for a in captured}
            retained=[]
            for a,value in outputs.items():
                p=output/(a+'-all8-QK-BF16.npy');np.save(p,value.cpu().view(torch.uint16).numpy(),allow_pickle=False);retained.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size,role=a))
            arrays={a:np.load(link['path'],mmap_mode='r',allow_pickle=False) for a,link in ((x['role'],x) for x in retained)}
            require(all(value.shape==(1,8,N,N) and value.dtype==np.uint16 for value in arrays.values()),'Complete saved actual all8 BF16 outputs required')
            references=[];cases=[];new_refs=0;head0_captured_metrics=None
            for head in range(8):
                if head==0:
                    reference=np.load(ref0['path'],mmap_mode='r',allow_pickle=False);reference_link={k:v for k,v in ref0.items() if k!='stat'}
                else:
                    reference=(q[0,head].double()@key.double().T).cpu().numpy();ref_path=output/('current-head'+str(head)+'-QK-reference64.npy');np.save(ref_path,reference,allow_pickle=False);new_refs+=1
                    reference_link=dict(path=str(ref_path),sha256=sha(ref_path),bytes=ref_path.stat().st_size)
                require(reference.shape==(N,N) and reference.dtype==np.float64 and bool(np.isfinite(reference).all()),'Complete same-input head F64 reference required')
                metrics={a:summarize(reference,bits[0,head]) for a,bits in arrays.items()}
                if head==0:head0_captured_metrics={a:summarize(reference,bits) for a,bits in captured.items()}
                references.append(dict(head=head,reused=head==0,**reference_link));cases.append(dict(head=head,metrics=metrics))
                del reference;gate()
                if not metrics['candidate']['coordinate_and_each_row_gates_pass']:break
            del arrays
            del outputs;timings={}
            for a,fn in (('native',native),('candidate',candidate)):
                for _ in range(2):value=fn();torch.cuda.synchronize();del value
                samples=[]
                for _ in range(3):torch.cuda.synchronize();start=time.perf_counter();value=fn();torch.cuda.synchronize();samples.append((time.perf_counter()-start)*1000);del value
                timings[a]=dict(samples_ms=samples,median_ms=sorted(samples)[1],full_true8head_output_allocation_and_futurezero_stores_included=True)
        handle=handles['actual'];artifacts={}
        for kind,blob in (('ptx',handle.asm['ptx'].encode()),('cubin',handle.asm['cubin'])):
            p=output/('current-triangular-QK.'+kind);p.write_bytes(blob);artifacts[kind]=dict(path=str(p),sha256=sha(p),bytes=len(blob))
        require(sum(link['bytes'] for link in references)+sum(link['bytes'] for link in retained)+sum(link['bytes'] for link in artifacts.values())<=6*2**30,'Retained6GiB complete reference/output envelope exceeded')
        result.update(completed=True,scope='All8 actual current rank1 warmup Q/sharedK raw-QK score arithmetic extension; original incoming-gradient/fullattention and full-training qualification remain unassessed.',capture=source,fixture_sha256=fixture_sha,actual_call=record,strict_policy=plan['numerical_policy'],cases=cases,head0_captured_metrics=head0_captured_metrics,captured_replayed_head0_BF16_exact_diagnostic=repeatability,all8_outputs_finite=True,all8_candidate_future_positive_zero=True,
            numerical_status='ALL8_CURRENT_ACTIVE_QK_STRICT_PASS' if len(cases)==8 and all(c['metrics']['candidate']['coordinate_and_each_row_gates_pass'] for c in cases) else 'FIRST_CANDIDATE_STRICT_FAILURE_RETAINED',full8_numerical_coverage=len(cases)==8,new_F64_GEMMs=new_refs,reused_F64_heads=[0],references=references,retained_arrays=retained,timings=timings,ratio_to_native=timings['candidate']['median_ms']/timings['native']['median_ms'],compiled_kernel=dict(n_regs=handle.n_regs,n_spills=handle.n_spills,shared=handle.metadata.shared,artifacts=artifacts),actual_owned_sources=original.owned_sources(plan))
        gate()
    except BaseException as e:result['error']=dict(type=type(e).__name__,message=str(e));raise
    finally:
        for (o,k),v in zip(flags,prior):setattr(o,k,v)
        signal.setitimer(signal.ITIMER_REAL,0);result.update(worker_sha256=sha(__file__),plan_sha256=sha(plan_path),worker_seconds=time.monotonic()-started,CPU_affinity=sorted(os.sched_getaffinity(0)),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,peak_reserved_bytes=torch.cuda.max_memory_reserved() if torch else 0,precision_flags_restored=all(getattr(o,k)==v for (o,k),v in zip(flags,prior)))
        write(output/'current-operation-result.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"dispatch_allowed":false,"framework_GPU_calls":0}')
    else:require(a.plan and a.output,'Exact root-admitted plan/output required');run(a.plan,a.output)
