"""Optional same-source selected full-length oracle for explicit successors.

Uses the unchanged streamed FP64 helper; native and selected candidate each
execute their actual VJP. No training-quality or sustained-MFU claim.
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
sys.path.insert(0, str(HERE));sys.path.insert(0, str(HERE.parents[1]))
from benchmarks.training_perf.large_sft_long_oracle_probe import selected_reference
from benchmarks.training_perf import large_sft_attention_probe as numeric
from benchmarks.training_perf import large_sft_attention_long_probe as synthetic
from benchmarks.training_perf import large_sft_native_chunk_probe as native
from benchmarks.training_perf.large_sft_attention_numerical_v2 import operation_errors

VARIANTS = ('hybrid_fused512', 'hybrid_fused1024', 'joined', 'fp16', 'joined_pack', 'joined_pack1024')


def variant_paths(variant):
    if variant not in VARIANTS:raise ValueError('Explicit supported variant required')
    return HERE / ('large_sft_'+variant+'_attention.py'), HERE / ('large_sft_'+variant+'_probe.py')


def variant_identities(variant):
    _, path = variant_paths(variant)
    return numeric.load_module(path, 'oracle_source_'+variant).source_identities()


def validate_short(receipt, identities):
    if receipt.get('mode') != 'short' or receipt.get('error') or receipt.get('source_identities') != identities:
        raise ValueError('Passed same-source short receipt required')
    cases = receipt.get('cases', [])
    if len(cases) != 2 or {case.get('kind') for case in cases} != {'local','global'}:
        raise ValueError('Both local/global short cases required')
    for case in cases:
        singleton = case.get('singleton', {})
        metrics = case.get('comparisons', {}).get('candidate', {})
        if (not case.get('v3_operation_bound_pass') or case.get('outlier_review_required', True)
            or set(metrics) != {'Y','gQ','gK','gV'}
            or not all(m.get('finite') and m.get('passed') and m.get('significant_outlier_count') == 0 for m in metrics.values())
            or not singleton.get('finite') or not singleton.get('passed') or singleton.get('incoming_nonzero',0) <= 0
            or not case.get('zero_incoming_pass')):
            raise ValueError('Short numerical/zero/singleton/outlier gate failed')
        semantics=case.get('synthetic_semantics', [])
        if {(s.get('length'),s.get('sparse')) for s in semantics} != {(13,False),(13,True),(129,False),(129,True)}:
            raise ValueError('Independent dense/sparse partial-tail cases required')
        if not all(s.get('passed') and set(s.get('metrics',{})) == {'Y','gQ','gK','gV'} and all(m.get('passed') and m.get('finite') and m.get('significant_outlier_count') == 0 for m in s.get('metrics',{}).values()) for s in semantics):
            raise ValueError('Short dense/sparse semantic gate failed')
    return True


def runtime_source_pins(variant):
    pins = dict(variant_identities(variant)['files'])
    for path in (Path(__file__), HERE/'large_sft_long_oracle_probe.py'):
        pins[str(path)] = numeric.sha(path)
    return pins


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true');parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--short-receipt',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--kind',choices=['local','global'],default='global')
    parser.add_argument('--group',choices=['first','last'],default='first')
    parser.add_argument('--timeout-seconds',type=int,default=180);args=parser.parse_args()
    if args.output.exists():parser.error('Retain prior receipts')
    if not 1<=args.timeout_seconds<=180:parser.error('180-second maximum')
    report=dict(schema='large_sft_variant_long_oracle_probe_v1',variant=args.variant,kind=args.kind,
        cost='<=180seconds/2CPU/4GiBhost/12GiBGPU; fullT32212 dense selected oracle oneKVgroup',
        decision='Check full-context normalization and all-query/head accumulated KV derivatives before longer training.',
        numerical_qualified=False,training_quality_qualified=False,sustained_MFU=None,GPU_calls=0)
    start=time.monotonic()
    try:
        if not args.run:
            report.update(CPU_import_safe=True,source_sha256=runtime_source_pins(args.variant));return
        if args.short_receipt is None:raise ValueError('Same-source short receipt required')
        identities=variant_identities(args.variant);receipt=json.loads(args.short_receipt.read_text())
        validate_short(receipt,identities)
        report.update(short_receipt_sha256=numeric.sha(args.short_receipt),source_identities=identities,
                      source_sha256=runtime_source_pins(args.variant))
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in numeric.GPU_UUIDS:
            raise ValueError('One parent-owned GPU UUID required')
        import torch
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
        signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180-second budget')));signal.alarm(args.timeout_seconds)
        report.update(seed=20261013,device=torch.cuda.get_device_name(),torch=torch.__version__)
        torch.cuda.manual_seed(report['seed'])
        state_hash=lambda:hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
        report['generator_state_before_sha256']=state_hash()
        shape=synthetic.geometry(args.kind);window=shape['window'];total=shape['Q'][2]
        q,k,v=(synthetic.represented(torch,shape[n],synthetic.SCALES[args.kind][n],head_major=True) for n in ('Q','K','V'))
        go=synthetic.represented(torch,shape['gO'],synthetic.SCALES[args.kind]['gO_nonzero'],head_major=False)
        report['generator_state_after_sha256']=state_hash();report['input_sha256']={}
        report['input_hash_order']='256-token contiguous chunks; B/H/token/D QKV; B/token/H/D incoming'
        for name,value in zip(('Q','K','V','gO'),(q,k,v,go)):
            digest=hashlib.sha256();axis=1 if name=='gO' else 2
            for offset in range(0,value.shape[axis],256):
                part=value.narrow(axis,offset,min(256,value.shape[axis]-offset))
                digest.update(part.contiguous().view(torch.uint8).cpu().numpy().tobytes())
            report['input_sha256'][name]=digest.hexdigest()
        positions=sorted({0,1,1023,1024,total//2,total-2,total-1})
        group=0 if args.group=='first' else k.shape[1]-1;groups=q.shape[1]//k.shape[1]
        first,last=group*groups,(group+1)*groups
        selection=dict(positions=positions,query_heads=list(range(first,last)),kv_heads=[group])
        report.update(selection=selection,phases={},comparisons={})
        def timed(name,call):
            torch.cuda.synchronize();begin=time.monotonic();value=call();torch.cuda.synchronize()
            report['phases'][name]=time.monotonic()-begin
            if torch.cuda.max_memory_reserved()>12*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>4*2**30:
                raise MemoryError('12GiBGPU/4GiBhost limit')
            return value
        reference=timed('FP64_streaming_reference',lambda:selected_reference(torch,q[0,first:last],k[0,group],v[0,group],go[0,:,first:last],positions,window))
        provider,_=variant_paths(args.variant)
        candidate=numeric.load_module(provider,'oracle_candidate_'+args.variant).create(torch,enabled=True)
        control=native.create(torch,256,False)
        for label,backend in [('candidate',candidate),('native',control)]:
            y=timed(label+'_forward',lambda:backend.forward(q,k,v,window))
            samples={'Y':numeric.select_samples(y,'Y',selection).clone()};del y
            gradients=timed(label+'_vjp',lambda:backend.vjp(q,k,v,go,window))
            samples.update({n:numeric.select_samples(x,n,selection).clone() for n,x in zip(('gQ','gK','gV'),gradients)})
            del gradients
            report['comparisons'][label]={n:operation_errors(torch,x,reference[n],n) for n,x in samples.items()}
            del samples
        report['selected_coordinate_screen_pass']=all(m['passed'] for m in report['comparisons']['candidate'].values())
        report['outlier_review_required']=any(m['significant_outlier_count'] for m in report['comparisons']['candidate'].values())
        report['GPU_calls']=1;report['peak_GPU_reserved_bytes']=torch.cuda.max_memory_reserved()
    except Exception as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-start
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
