"""Tiny CPU-only actual native bmm backward role/order/stride observation."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
OUTPUT=HERE/'e2b_global_triangular_qk_native_backward_CPU_fixture_result_resume_20261008_v1.json'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    began=time.monotonic();cap=2*2**30
    resource.setrlimit(resource.RLIMIT_AS,(cap,cap));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Tiny CPU fixture30s')));signal.alarm(30)
    result=dict(completed=False,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),AS_cap_bytes=cap,CPU_affinity=sorted(os.sched_getaffinity(0)),worker_sha256=sha(__file__))
    try:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.sched_getaffinity(0)!={47} or OUTPUT.exists():raise ValueError('Exact CPU47/emptyCUDA/new output required')
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        N=5;D=512
        repeat_path=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py'
        raw=repeat_path.read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='repeat_kv')
        repeat_source=ast.get_source_segment(raw,node);scope={'torch':torch};exec(compile(repeat_source,str(repeat_path),'exec'),scope);repeat_kv=scope['repeat_kv']
        worker=HERE/'e2b_global_triangular_qk_native_backward_operation_resume_20261008_v1.py'
        lines=worker.read_text().splitlines();start=next(i for i,l in enumerate(lines) if 'class NativeBackwardQK(' in l);end=next(i for i,l in enumerate(lines[start+1:],start+1) if l.startswith('            def selected_score('))
        source='\n'.join(l[12:] for l in lines[start:end])
        def require(ok,message):
            if not ok:raise ValueError(message)
        ns=dict(torch=torch,N=N,require=require,selected_score=lambda q,k:torch.matmul(q,k.transpose(2,3)));exec(compile(source,str(worker),'exec'),ns)
        q=torch.empty_strided((1,8,N,D),(N*8*D,D,8*D,1),dtype=torch.bfloat16)
        q.copy_((torch.arange(q.numel()).reshape(q.shape)%19-9).float()/32);q.requires_grad_(True)
        k=((torch.arange(N*D).reshape(1,1,N,D)%13-6).float()/32).bfloat16().requires_grad_(True)
        gradient=((torch.arange(8*N*N).reshape(1,8,N,N)%11-5).float()/64).bfloat16()
        ledger=[];arm='';phase='';incoming=None;outputs={}
        def meta(x):return dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype))
        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                value=func(*args,**(kwargs or {}))
                if str(func)=='aten.bmm.default':
                    row=dict(arm=arm,phase=phase,op=str(func),A=meta(args[0]),B=meta(args[1]),output=meta(value))
                    if incoming is not None:
                        for i,label in ((0,'A'),(1,'B')):
                            if args[i].data_ptr()==incoming.data_ptr():row['actual_dScore_operand']=label
                    ledger.append(row)
                return value
        for arm in ('native','candidate'):
            incoming=None
            with Mode():
                phase='forward';kr=repeat_kv(k,8)
                y=torch.matmul(q,kr.transpose(2,3)) if arm=='native' else ns['NativeBackwardQK'].apply(q,kr)
                def hook(g):
                    nonlocal incoming
                    incoming=g.detach()
                y.register_hook(hook);phase='backward';gq,gk=torch.autograd.grad(y,(q,k),grad_outputs=gradient)
            outputs[arm]=(gq,gk)
        calls={a:[{k:v for k,v in r.items() if k not in ('arm','phase')} for r in ledger if r['arm']==a and r['phase']=='backward' and r.get('actual_dScore_operand')] for a in ('native','candidate')}
        pairs={a:{r['actual_dScore_operand']:r for r in rows} for a,rows in calls.items()}
        result.update(torch_version=torch.__version__,torch_git=torch.version.git_version,query_metadata=meta(q),shared_K_metadata=meta(k),repeat_kv_source_sha256=hashlib.sha256(repeat_source.encode()).hexdigest(),repeat_kv_file_sha256=sha(repeat_path),candidate_backward_source_sha256=hashlib.sha256(source.encode()).hexdigest(),actual_ATen_call_ledger=ledger,
            backward_call_order={a:[r['actual_dScore_operand'] for r in rows] for a,rows in calls.items()},ordered_metadata_equal=calls['native']==calls['candidate'],role_paired_metadata_equal=pairs['native']==pairs['candidate'],gQ_bits_equal=torch.equal(outputs['native'][0].view(torch.int16),outputs['candidate'][0].view(torch.int16)),shared_gK_bits_equal=torch.equal(outputs['native'][1].view(torch.int16),outputs['candidate'][1].view(torch.int16)),fixture_scope='Small represented deterministic CPU inputs with actual Q/K layout pattern, D512 and original repeat_kv; not GPU or original T7436 qualification.',completed=True)
    except BaseException as error:
        result['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);result.update(seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        OUTPUT.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
