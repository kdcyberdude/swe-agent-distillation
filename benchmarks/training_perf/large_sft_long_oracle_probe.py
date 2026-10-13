"""Optional selected-coordinate full-length attention VJP reassurance.

Streaming FP64 oracle, one KV group and <=512 query rows at a time. It never
allocates T*T or all-head FP64 tensors. No training-quality or MFU claim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from benchmarks.training_perf import large_sft_attention_probe as numeric
from benchmarks.training_perf import large_sft_attention_long_probe as synthetic
from benchmarks.training_perf import large_sft_native_chunk_probe as native
from benchmarks.training_perf.large_sft_attention_numerical_v2 import operation_errors


def selected_reference(torch, q, k, v, incoming, positions, window, chunk=512, sparse=False):
    """One group's q[G,T,D], k/v[T,D], incoming[T,G,D].

Every contributing query/head participates in selected dK/dV; selected Y/dQ
use every legal key. Sparse mode skips query rows only when dO is exactly zero.
Delta=dot(dO,P@V) avoids allocating full dP except for selected dQ rows.
"""
    heads, total, dim = q.shape
    keys, values = k.double(), v.double()
    index = {position: slot for slot, position in enumerate(positions)}
    shape = (len(positions), dim)
    result = {n: torch.zeros((heads, *shape), device=q.device, dtype=torch.float64) for n in ('Y','gQ')}
    dk = torch.zeros(shape, device=q.device, dtype=torch.float64); dv = torch.zeros_like(dk)
    for head in range(heads):
        for start in range(0, total, chunk):
            end = min(total, start+chunk)
            rows = torch.arange(start, end, device=q.device)
            if sparse:
                active = incoming[start:end, head].ne(0).any(-1)
                selected = torch.tensor([int(row) in index for row in range(start, end)], device=q.device)
                rows = rows[active | selected]
                if not rows.numel():
                    continue
            first = max(0, start-window+1) if window is not None else 0
            columns = torch.arange(first, end, device=q.device)
            query, go = q[head, rows].double(), incoming[rows, head].double()
            key, value = keys[first:end], values[first:end]
            mask = columns[None, :] > rows[:, None]
            if window is not None:
                mask |= columns[None, :] < rows[:, None]-window+1
            scores = (query @ key.T).masked_fill_(mask, -float('inf'))
            probability = scores.softmax(-1); del scores
            y = probability @ value
            delta = (go*y).sum(-1, keepdim=True)
            selected_keys = [position for position in positions if first <= position < end]
            if selected_keys:
                slots = [index[position] for position in selected_keys]
                psel = probability[:, [position-first for position in selected_keys]]
                dp = go @ values[selected_keys].T
                ds = psel * (dp-delta)
                dk[slots] += ds.T @ query
                dv[slots] += psel.T @ go
                del psel, dp, ds
            for local, row in enumerate(rows.tolist()):
                if row in index:
                    slot=index[row]; result['Y'][head,slot]=y[local]
                    dp=go[local] @ value.T
                    ds=probability[local]*(dp-delta[local])
                    result['gQ'][head,slot]=ds @ key
                    del dp, ds
            del probability, query, go, y, delta, mask
    result['gK'],result['gV']=dk.unsqueeze(0),dv.unsqueeze(0)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--short-receipt',type=Path);parser.add_argument('--kind',choices=['local','global'],default='global')
    parser.add_argument('--incoming',choices=['dense','sparse'],default='dense')
    parser.add_argument('--group',choices=['first','last'],default='first')
    parser.add_argument('--timeout-seconds',type=int,default=180);args=parser.parse_args()
    if args.output.exists():parser.error('Retain prior receipt')
    if not 1<=args.timeout_seconds<=180:parser.error('180-second maximum')
    report=dict(schema='large_sft_long_oracle_probe_v1',kind=args.kind,incoming=args.incoming,group=args.group,
        predeclared_cost='<=180seconds/2CPU/4GiBhost/12GiBGPU, selected coordinates oneKVgroup',
        decision='Check full-length normalization and accumulated KV gradients before longer training; synthetic same-represented inputs only.',
        numerical_qualified=False,training_quality_qualified=False,GPU_calls=0)
    start=time.monotonic()
    try:
        if not args.run:
            report['CPU_import_safe']=True; return
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in numeric.GPU_UUIDS:
            raise ValueError('One parent-owned GPU UUID required')
        if args.short_receipt is None:raise ValueError('Passed hybrid short receipt required')
        from benchmarks.training_perf import large_sft_hybrid_probe as hybrid_probe
        receipt=json.loads(args.short_receipt.read_text())
        if receipt.get('mode')!='short' or receipt.get('error') or receipt.get('source_identities')!=hybrid_probe.source_identities():
            raise ValueError('Short mode/source identity changed')
        if len(receipt.get('cases',[]))!=2 or not all(c['v3_operation_bound_pass'] and c['singleton']['finite'] and c['singleton']['passed'] and c['zero_incoming_pass'] and all(s['passed'] for s in c['synthetic_semantics']) and not c['outlier_review_required'] for c in receipt['cases']):
            raise ValueError('Hybrid short numerical/outlier/semantic gate failed')
        report.update(short_receipt_sha256=numeric.sha(args.short_receipt),source_identities=receipt['source_identities'],probe_sha256=numeric.sha(__file__))
        import torch
        from benchmarks.training_perf import large_sft_hybrid_attention as hybrid
        from benchmarks.training_perf import large_sft_batched_attention as accurate
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
        seed=20261013;torch.cuda.manual_seed(seed)
        report.update(seed=seed,generator_state_before_sha256=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest())
        signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180-second budget')));signal.alarm(args.timeout_seconds)
        shape=synthetic.geometry(args.kind);window=shape['window'];total=shape['Q'][2]
        q,k,v=(synthetic.represented(torch,shape[n],synthetic.SCALES[args.kind][n],head_major=True) for n in ('Q','K','V'))
        go=synthetic.represented(torch,shape['gO'],synthetic.SCALES[args.kind]['gO_nonzero'],head_major=False)
        if args.incoming=='sparse':go[:,:-47]=0
        report['generator_state_after_sha256']=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
        # Retain byte identities without copying any complete long tensor to host.
        report['input_hash_order']='256-token chunks, contiguous B/H/token/D for QKV; B/token/H/D for incoming, raw represented bytes'
        report['input_sha256']={}
        for name,value in zip(('Q','K','V','gO'),(q,k,v,go)):
            digest=hashlib.sha256()
            axis=1 if name=='gO' else 2
            for offset in range(0,value.shape[axis],256):
                piece=value.narrow(axis,offset,min(256,value.shape[axis]-offset))
                digest.update(piece.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            report['input_sha256'][name]=digest.hexdigest()
        positions=sorted({0,1,1023,1024,total//2,total-2,total-1})
        group=0 if args.group=='first' else k.shape[1]-1;groups=q.shape[1]//k.shape[1]
        selection=dict(positions=positions,query_heads=list(range(group*groups,(group+1)*groups)),kv_heads=[group])
        report['selection']=selection;report['comparisons']={};report['phases']={}
        def budget():
            if torch.cuda.max_memory_reserved()>12*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>4*2**30:
                raise MemoryError('12GiBGPU/4GiBhost budget')
        def timed(name,call):
            torch.cuda.synchronize();t=time.monotonic();value=call();torch.cuda.synchronize()
            report['phases'][name]=time.monotonic()-t;budget();return value
        reference=timed('FP64_streaming_reference',lambda:selected_reference(torch,q[0,group*groups:(group+1)*groups],k[0,group],v[0,group],go[0,:,group*groups:(group+1)*groups],positions,window,sparse=args.incoming=='sparse'))
        backends=[('hybrid',hybrid.create(torch,enabled=True)),('native',native.create(torch,256,False)),('accurate',accurate.create(torch,enabled=True))]
        saved_gradients=None
        for label,backend in backends:
            y=timed(label+'_forward',lambda:backend.forward(q,k,v,window))
            ys=numeric.select_samples(y,'Y',selection).clone();del y
            if label=='accurate':
                samples=dict(saved_gradients);report['phases']['accurate_VJP_reused_hybrid']=True
            else:
                gradients=timed(label+'_vjp',lambda:backend.vjp(q,k,v,go,window))
                samples={name:numeric.select_samples(value,name,selection).clone() for name,value in zip(('gQ','gK','gV'),gradients)}
                del gradients
                if label=='hybrid':saved_gradients=samples
            samples=dict(samples,Y=ys)
            report['comparisons'][label]={name:operation_errors(torch,value,reference[name],name) for name,value in samples.items()}
            del samples,ys
        report['selected_coordinate_screen_pass']=all(m['passed'] for m in report['comparisons']['hybrid'].values())
        report['outlier_review_required']=any(m['significant_outlier_count'] for m in report['comparisons']['hybrid'].values())
        report['GPU_calls']=1
    except Exception as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-start
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
