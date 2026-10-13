"""Bounded leased probe for batched native attention, short oracle then long speed.

No GPU work occurs without --run and an assigned GPU UUID. Short numerical
screens and synthetic long timing never establish training quality or MFU.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from benchmarks.training_perf import large_sft_attention_probe as numeric
from benchmarks.training_perf import large_sft_attention_long_probe as synthetic
from benchmarks.training_perf import large_sft_native_chunk_probe as native
from benchmarks.training_perf.large_sft_attention_numerical_v2 import (
    operation_errors, semantic_incoming, singleton_inputs,
    singleton_reference_and_bounds,
)

POLICY = HERE / 'research/large_sft_mfu_20261013/qualification_plan_v3.json'
PROVIDER = HERE / 'large_sft_batched_attention.py'
ORACLE_RECEIPT = numeric.JOBS / 'sft15-attention-operation-gpu2-v3/worker/result.json'


def source_identities():
    core, pointwise, _ = native.provider_sources()
    paths = [Path(__file__), PROVIDER, POLICY, Path(numeric.__file__),
             Path(synthetic.__file__), Path(native.__file__),
             HERE / 'large_sft_attention_numerical_v2.py', HERE / 'large_sft_attention.py']
    paths += [HERE / 'research' / name for name in (
        'baseline32k-large-natural-attention-v1.py',
        'grpo-fullcycle-root-default-20261011-local-KV-retirement-v1.py',
        'grpo-fullcycle-root-default-20261011-query-gradient-storage-v1.py',
        'sft31-32k-context-resume-20261011-attention-candidate-v1.py',
        'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py',
        'sft31-current-attention-centered-BF16-training-resume-20261010-candidate-v1.py',
        'sft31-current-attention-centered-BF16-reusable-pack-resume-20261010-candidate-v1.py',
        'sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-candidate-v2.py',
        'sft31-current-attention-deterministic-empty-fill-resume-20261010-candidate-v1.py')]

    return dict(files={str(path): numeric.sha(path) for path in paths},
                native_rendered_core_sha256=hashlib.sha256(core.encode()).hexdigest(),
                native_rendered_pointwise_sha256=hashlib.sha256(pointwise.encode()).hexdigest())


def retained_oracle_sanity(kind, manifest, reference_path):
    """Reuse successful same-payload oracle samples; do not repeat expensive checks."""
    receipt = json.loads(ORACLE_RECEIPT.read_text())
    row = next(row for row in receipt['cases'] if row['kind'] == kind)
    if row['payload_sha256'] != manifest['payload']['sha256'] or row['reference_sha256'] != numeric.sha(reference_path):
        raise ValueError('Retained oracle no longer represents these inputs')
    if not row['sampled_FP32_oracle_pass'] or not all(m['passed'] for m in row['reference_FP32_to_FP64'].values()):
        raise ValueError('Retained FP64 sanity failed')
    return dict(receipt=str(ORACLE_RECEIPT), receipt_sha256=numeric.sha(ORACLE_RECEIPT),
                selection=row['FP64_selection'], metrics=row['reference_FP32_to_FP64'], reused=True)


def run(args, report):
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.cuda.manual_seed(20261013)
    torch.cuda.set_per_process_memory_fraction(12 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    report.update(source_identities=source_identities(), device=torch.cuda.get_device_name(), torch=torch.__version__)
    if args.mode == 'long':
        if args.short_receipt is None:
            raise ValueError('Long requires promising same-source short receipt')
        prior = json.loads(args.short_receipt.read_text())
        if prior.get('mode') != 'short' or not prior.get('candidate_promising') or prior.get('source_identities') != report['source_identities']:
            raise ValueError('Short failed or sources changed')
        report['short_admission_sha256'] = numeric.sha(args.short_receipt)
    provider = numeric.load_module(PROVIDER, 'leased_batched_provider')
    candidate = provider.create(torch, enabled=True)
    control = native.create(torch, 256, args.mode == 'short')

    def budget():
        if torch.cuda.max_memory_reserved() > 12 * 2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 4 * 2**30:
            raise MemoryError('GPU12GiB/host4GiB budget exceeded')

    def measure(row, label, call):
        torch.cuda.synchronize()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start = time.monotonic(); begin.record()
        result = call(); end.record(); torch.cuda.synchronize()
        row['phases'].append(dict(label=label, host_seconds=time.monotonic()-start,
            cuda_seconds=begin.elapsed_time(end)/1000,
            peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        budget()
        if not synthetic.outputs_finite(torch, result):
            raise FloatingPointError('Nonfinite operation result')
        return result

    for kind in ['local', 'global']:
        manifest_path = numeric.FIXTURES / (kind+'.json')
        manifest = json.loads(manifest_path.read_text()); window = manifest['window']
        if numeric.sha(manifest_path) != synthetic.SCALES[kind]['manifest_sha256']:
            raise ValueError('Retained manifest changed')
        row = dict(kind=kind, phases=[], comparisons={}, manifest_sha256=numeric.sha(manifest_path))
        report['cases'].append(row)
        if args.mode == 'short':
            payload = Path(manifest['payload']['path'])
            if numeric.sha(payload) != manifest['payload']['sha256']:
                raise ValueError('Retained payload changed')
            cpu = load_file(str(payload)); inputs=[]
            for name in ('Q','K','V','gO'):
                meta=manifest['tensors'][name]
                value=torch.empty_strided(meta['shape'],meta['stride'],device='cuda',dtype=torch.bfloat16)
                value.copy_(cpu[name]); inputs.append(value)
            del cpu
            q,k,v,go=inputs
            reference_path=numeric.REFERENCES/(kind+'-FP32-reference.safetensors')
            if numeric.sha(reference_path) != numeric.REFERENCE_SHA[kind]:
                raise ValueError('Retained reference changed')
            row['FP64_oracle_sanity']=retained_oracle_sanity(kind,manifest,reference_path)
            reference=load_file(str(reference_path),device='cuda')
        else:
            shape=synthetic.geometry(kind)
            q,k,v=(synthetic.represented(torch,shape[n],synthetic.SCALES[kind][n],head_major=True) for n in ('Q','K','V'))
            go=torch.zeros(shape['gO'],device='cuda',dtype=torch.bfloat16)
            go[:,-47:].normal_(0,synthetic.SCALES[kind]['gO_nonzero'])
        row.update(length=q.shape[2],input_strides=[list(x.stride()) for x in (q,k,v,go)])
        if not bool(go.count_nonzero()) or not synthetic.outputs_finite(torch,(q,k,v,go)):
            raise ValueError('Finite inputs and nonzero incoming required')
        for label, backend in [('native',control),('candidate',candidate)]:
            y=measure(row,label+'_forward_warmup',lambda:backend.forward(q,k,v,window))
            gradients=measure(row,label+'_vjp_warmup',lambda:backend.vjp(q,k,v,go,window))
            if args.mode=='short':
                outputs=dict(zip(('Y','gQ','gK','gV'),(y,*gradients)))
                row['comparisons'][label]={n:operation_errors(torch,x,reference[n],n) for n,x in outputs.items()}
                row.setdefault('structural_zero',{})[label]=dict(first_token_dQ_max_absolute=float(gradients[0][:,:,0].abs().max()))
                del outputs
            del y,gradients
        for repeat in range(2):
            for label,backend in ([('native',control),('candidate',candidate)] if repeat%2==0 else [('candidate',candidate),('native',control)]):
                del_result=measure(row,label+'_forward_timed',lambda:backend.forward(q,k,v,window)); del del_result
                del_result=measure(row,label+'_vjp_timed',lambda:backend.vjp(q,k,v,go,window)); del del_result
        row['medians']={label:{phase:statistics.median(p['cuda_seconds'] for p in row['phases'] if p['label']==label+'_'+phase+'_timed') for phase in ['forward','vjp']} for label in ['native','candidate']}
        row['replay_inclusive_speedup']=(2*row['medians']['native']['forward']+row['medians']['native']['vjp'])/(2*row['medians']['candidate']['forward']+row['medians']['candidate']['vjp'])
        if args.mode=='short':
            row['v3_operation_bound_pass']=all(m['passed'] for m in row['comparisons']['candidate'].values())
            row['outlier_review_required']=any(m['significant_outlier_count'] for m in row['comparisons']['candidate'].values())
            del reference,inputs
            # Analytic nonzero singleton and exact-zero incoming semantics.
            sq,sk,sv,sg=singleton_inputs(q,k,v,go)
            ey,ev,bq,bk=singleton_reference_and_bounds(sq,sk,sv,sg)
            sy=candidate.forward(sq,sk,sv,window); dg=candidate.vjp(sq,sk,sv,sg,window)
            row['singleton']=dict(incoming_nonzero=int(sg.count_nonzero()),finite=synthetic.outputs_finite(torch,(sy,*dg)),
                passed=bool(torch.equal(sy,ey) and (dg[0].double().abs()<=bq).all() and (dg[1].double().abs()<=bk).all() and torch.equal(dg[2],ev)))
            zeros=candidate.vjp(q,k,v,torch.zeros_like(go),window)
            row['zero_incoming_pass']=all(not bool(x.count_nonzero()) for x in zeros)
            del sq,sk,sv,sg,ey,ev,bq,bk,sy,dg,zeros
            row['synthetic_semantics']=[]
            for length in (13,129):
                tq,tk,tv=(x[:,:,:length].contiguous() for x in (q,k,v))
                for sparse in (False,True):
                    tg=semantic_incoming(length,32,q.shape[-1],sparse=sparse).to('cuda')
                    sy=candidate.forward(tq,tk,tv,window); dg=candidate.vjp(tq,tk,tv,tg,window)
                    fp64,selection=numeric.fp64_samples(torch,tq,tk,tv,tg,window)
                    metrics={n:operation_errors(torch,numeric.select_samples(x,n,selection),fp64[n],n) for n,x in zip(('Y','gQ','gK','gV'),(sy,*dg))}
                    zeros=candidate.vjp(tq,tk,tv,torch.zeros_like(tg),window)
                    row['synthetic_semantics'].append(dict(length=length,sparse=sparse,metrics=metrics,
                        passed=all(m['passed'] for m in metrics.values()) and all(not bool(x.count_nonzero()) for x in zeros)))
                    del tg,sy,dg,fp64,zeros
                del tq,tk,tv
        del q,k,v,go
        torch.cuda.empty_cache(); budget()
        print(json.dumps(dict(kind=kind,speedup=row['replay_inclusive_speedup'],v3_pass=row.get('v3_operation_bound_pass'))),flush=True)
    report['candidate_promising']=args.mode=='short' and all(c['v3_operation_bound_pass'] and c['singleton']['finite'] and c['singleton']['passed'] and c['zero_incoming_pass'] and all(s['passed'] for s in c['synthetic_semantics']) and c['replay_inclusive_speedup']>1 for c in report['cases'])
    report['outlier_review_required']=args.mode=='short' and any(c['outlier_review_required'] for c in report['cases'])
    report['numerical_qualified']=False


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true');parser.add_argument('--mode',choices=['short','long'],default='short')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--short-receipt',type=Path)
    parser.add_argument('--timeout-seconds',type=int,default=300);args=parser.parse_args()
    if args.output.exists():parser.error('Retain existing receipt')
    if args.timeout_seconds>300:parser.error('300-second maximum')
    report=dict(schema='large_sft_batched_probe_v1',mode=args.mode,cases=[],training_quality_qualified=False,sustained_MFU=None)
    start=time.monotonic()
    try:
        if args.run:
            if os.environ.get('CUDA_VISIBLE_DEVICES') not in numeric.GPU_UUIDS:
                raise ValueError('One parent-owned GPU UUID required; GPU6 excluded')
            signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300-second probe budget')))
            signal.alarm(args.timeout_seconds);run(args,report)
        else:
            provider=numeric.load_module(PROVIDER,'batched_cpu_review')
            report.update(source_identities=source_identities(),GPU_calls=0,provider_import_safe=True)
            for kind in ['local','global']:
                for length in [1,13,129,1924,32212]:
                    geometry=synthetic.geometry(kind,length)
                    assert geometry['Q'][2]==length and geometry['gO'][1]==length
    except Exception as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-start
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
