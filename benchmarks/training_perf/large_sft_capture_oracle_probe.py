"""Prepared selected-FP64 oracle on actual model-boundary diagnostic captures.

Each native/candidate operation receives the same retained represented operands
and original strides. No reuse across model states or training-quality claim.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import statistics
import sys
import time
from types import ModuleType

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parents[1]))
from benchmarks.training_perf import large_sft_attention_probe as numeric
from benchmarks.training_perf import large_sft_native_chunk_probe as native
from benchmarks.training_perf.large_sft_long_oracle_probe import selected_reference
from benchmarks.training_perf.large_sft_attention_numerical_v2 import (
    operation_errors, semantic_incoming, singleton_inputs, singleton_reference_and_bounds)


PREDECLARED_POLICY = dict(
    relative_L2_max={'Y':.01,'gQ':.02,'gK':.02,'gV':.02},
    max_representation_excess_over_RMS_max=.25,
    significant_outlier='abs(error) > 0.05*reference_RMS + 0.02*abs(reference)',
    zero_semantics='Report exact-zero rows and first-token dQ independently for each arm.',
    reference_scope='Selected FP64 derivatives; all legal keys and all contributing query heads/rows in each selected KV group.',
    local_KV_groups=[0,7],global_KV_groups=[0],
    decision='Diagnose actual same-input attention accuracy; no gate relaxation and no inference of gradient correctness from loss agreement.')


VARIANTS = ('joined_pack', 'fused_fp16_forward', 'fused_fp16_forward256', 'dual_flash', 'native_pack')


def variant_sources(variant):
    if variant not in VARIANTS:
        raise ValueError('Unknown captured-input variant')
    provider = HERE / ('large_sft_' + variant + '_attention.py')
    probe = numeric.load_module(HERE / ('large_sft_' + variant + '_probe.py'), 'capture_variant_' + variant)
    return provider, probe.source_identities()


def semantic_native_sources(core, pointwise):
    # Only admit the three bounded semantic lengths; the native arithmetic is unchanged.
    changed = []
    for source, before, after in (
        (core, 'q.shape[2] not in ' + repr(native.LENGTHS), 'q.shape[2] not in ' + repr((1,13,129,*native.LENGTHS))),
        (pointwise, 'total not in ' + repr(native.LENGTHS), 'total not in ' + repr((1,13,129,*native.LENGTHS)))):
        if source.count(before) != 1 or after in source:
            raise ValueError('Exact native semantic length seam')
        rendered = source.replace(before, after)
        assert rendered.replace(after, before) == source
        changed.append(rendered)
    return tuple(changed)


def semantic_native(torch):
    core, pointwise, binding = native.provider_sources()
    core, pointwise = semantic_native_sources(core, pointwise)
    namespace = {}
    exec(compile(pointwise, __file__ + ':semantic_geometry', 'exec'), namespace)
    module = ModuleType('captured_semantic_native')
    module.__dict__['_fused_pack'] = namespace['_pointwise'](torch, binding._bind_kernel())
    exec(compile(core, __file__ + ':semantic_core', 'exec'), module.__dict__)
    return binding._load('fill').create(torch, module.create(torch, enabled=True), enabled=True)


def semantic_checks(torch, q, k, v, window, backends):
    reports = {label: dict(cases=[]) for label in backends}
    for length in (13,129):
        tq,tk,tv = (x[:,:,:length].contiguous() for x in (q,k,v))
        selection = selection_for(length,k.shape[1],window)
        for sparse in (False,True):
            incoming = semantic_incoming(length,32,q.shape[-1],sparse=sparse).to(q.device)
            reference = capture_reference(torch,tq,tk,tv,incoming,selection,window)
            for label,backend in backends.items():
                outputs = (backend.forward(tq,tk,tv,window), *backend.vjp(tq,tk,tv,incoming,window))
                metrics = {name: operation_errors(torch,numeric.select_samples(value,name,selection),reference[name],name)
                    for name,value in zip(('Y','gQ','gK','gV'),outputs)}
                zeros = backend.vjp(tq,tk,tv,torch.zeros_like(incoming),window)
                zero_pass = all(not bool(x.count_nonzero()) for x in zeros)
                reports[label]['cases'].append(dict(length=length,sparse=sparse,incoming_nonzero=int(incoming.count_nonzero()),
                    selection=selection,metrics=metrics,zero_incoming_pass=zero_pass,
                    passed=zero_pass and all(m['passed'] for m in metrics.values()),
                    outlier_review_required=any(m['significant_outlier_count'] or m['exact_zero_row_leakage_count'] for m in metrics.values())))
                del outputs,zeros
    incoming = semantic_incoming(1,32,q.shape[-1]).to(q.device)
    sq,sk,sv,sg = singleton_inputs(q,k,v,incoming)
    ey,ev,bq,bk = singleton_reference_and_bounds(sq,sk,sv,sg)
    for label,backend in backends.items():
        sy = backend.forward(sq,sk,sv,window); dq,dk,dv = backend.vjp(sq,sk,sv,sg,window)
        finite = all(bool(torch.isfinite(x).all()) for x in (sy,dq,dk,dv))
        passed = finite and bool(torch.equal(sy,ey) and (dq.double().abs()<=bq).all() and (dk.double().abs()<=bk).all() and torch.equal(dv,ev))
        reports[label]['singleton'] = dict(incoming_nonzero=int(sg.count_nonzero()),finite=finite,passed=passed)
        reports[label]['passed'] = passed and all(case['passed'] and not case['outlier_review_required'] for case in reports[label]['cases'])
    return reports


def warm_timings(backends, q, k, v, go, window, repeats, measure):
    if repeats not in (0,2):
        raise ValueError('Only zero or two warm timing repeats')
    result = {}
    if not repeats:
        return result
    for label,backend in backends.items():
        row = {}
        for operation,call in (('forward',lambda:backend.forward(q,k,v,window)),
                               ('vjp',lambda:backend.vjp(q,k,v,go,window))):
            measurements = [measure(label + '_warm_' + operation + '_' + str(i),call) for i in range(repeats)]
            row[operation] = dict(measurements=measurements,
                median_seconds=statistics.median(m['seconds'] for m in measurements),
                peak_allocated_bytes=max(m['peak_bytes'] for m in measurements))
        result[label] = row
    return result


def positions(length):
    return sorted({p for p in [0,1,255,256,511,512,1023,1024,length//2,length-2,length-1] if 0<=p<length})


def forward_bit_comparison(torch, actual, expected):
    different=int((actual.view(torch.int16)!=expected.view(torch.int16)).count_nonzero())
    return dict(elements=actual.numel(),different_BF16_bit_patterns=different,passed=different==0)


def selection_for(total,kv,window):
    groups=32//kv
    chosen=[0,7] if window is not None else [0]
    return dict(positions=positions(total),
        query_heads=[h for head in chosen for h in range(head*groups,(head+1)*groups)],
        kv_heads=chosen)


def capture_reference(torch,q,k,v,go,selection,window):
    groups=q.shape[1]//k.shape[1]
    pieces=[]
    for head in selection['kv_heads']:
        first,last=head*groups,(head+1)*groups
        pieces.append(selected_reference(torch,q[0,first:last],k[0,head],v[0,head],
            go[0,:,first:last],selection['positions'],window))
    return {name:torch.cat([piece[name] for piece in pieces]) for name in ('Y','gQ','gK','gV')}


def validate_capture_metadata(manifest,initial,summary,plan,layer):
    if layer not in (0,5,59) or manifest.get('layer')!=layer or manifest.get('rank')!=2:
        raise ValueError('Declared rank2 actual layer capture required')
    if (not initial.get('initial_adapter_match') or initial.get('initial_adapter_sha256')!=plan['diagnostic_initial_adapter_sha256']
        or not summary.get('diagnostic_complete') or summary.get('measured_updates')!=0
        or summary.get('warmup_optimizer_updates')!=1 or set(summary.get('captured_layers',[]))!={0,5,59}
        or initial.get('source_sha256')!=plan['source_sha256'] or manifest.get('source_sha256')!=plan['source_sha256']):
        raise ValueError('Diagnostic identity/completion differs')
    window=1024 if layer==0 else None;dim,kv=(256,16) if window else (512,4)
    total=plan['operation']['actual_tokens'][2]
    expected={'Q':[1,32,total,dim],'K':[1,kv,total,dim],'V':[1,kv,total,dim],'gO':[1,total,32,dim]}
    if (manifest.get('window')!=window or manifest.get('scale')!=1.0 or manifest.get('dropout')!=0.0
        or manifest.get('stage')!='Immediately before actual candidate core.vjp' or set(manifest.get('tensors',{}))!=set(expected)):
        raise ValueError('Original scale/mask/capture stage differs')
    for name,shape in expected.items():
        meta=manifest['tensors'][name]
        if (meta.get('shape')!=shape or meta.get('dtype')!='torch.bfloat16'
            or len(meta.get('stride',[]))!=4 or meta['stride'][-1]!=1
            or any(type(s)!=int or s<0 for s in meta['stride'])
            or meta.get('logical_bytes')!=2*math.prod(shape)):
            raise ValueError('Original BF16 shape/stride contract differs')
    return window,total,kv


def rebuild(torch,value,meta,device):
    if list(value.shape)!=meta['shape'] or value.dtype!=torch.bfloat16:
        raise ValueError('Saved represented tensor differs from manifest')
    result=torch.empty_strided(meta['shape'],meta['stride'],device=device,dtype=torch.bfloat16)
    result.copy_(value)
    return result


def validate_launch_join(jobdata,closure,outer,inner,plan,job_digest,plan_digest,worker):
    def canonical(command):
        return [str(Path(arg).resolve()) if arg.startswith('/') else arg for arg in command]
    planned=[arg.replace('{output}',str(worker)) for arg in jobdata['command']]
    planpath=Path(jobdata['command'][jobdata['command'].index('--plan')+1])
    expected_inner=[str(HERE.parents[1]/'benchmarks/.venv/bin/torchrun'),
        '--standalone','--nproc-per-node=6',jobdata['command'][1],
        '--rank','--plan',str(planpath),'--output',str(worker)]
    if (closure.get('label')!=jobdata.get('label') or plan.get('job_label')!=jobdata.get('label')
        or outer.get('job_sha256')!=job_digest
        or outer.get('source_sha256')!=jobdata.get('source_sha256')
        or outer.get('gpus')!=list(range(6)) or jobdata.get('gpus')!=list(range(6))
        or closure.get('gpus')!=list(range(6)) or outer.get('uuids')!=plan.get('GPU_UUIDs')
        or canonical(outer.get('command',[]))!=canonical(planned)
        or canonical(closure.get('command',[]))!=canonical(planned)
        or canonical(inner.get('command',[]))!=canonical(expected_inner)
        or inner.get('plan_sha256')!=plan_digest
        or jobdata['source_sha256'].get(str(planpath))!=plan_digest
        or inner.get('controller_pid')!=outer.get('pid')
        or not all(jobdata['source_sha256'].get(path)==digest for path,digest in plan['source_sha256'].items())):
        raise ValueError('Queued controller/torchrun/plan/source identity join failed')
    return True


def load_diagnostic_metadata(job,layer):
    closure=json.loads((job/'receipt.json').read_text());worker=job/'worker'
    jobdata=json.loads((job/'job.json').read_text())
    planpath=Path(jobdata['command'][jobdata['command'].index('--plan')+1])
    plan=json.loads(planpath.read_text())
    outer=json.loads((job/'launch.json').read_text());inner=json.loads((worker/'launch.json').read_text())
    validate_launch_join(jobdata,closure,outer,inner,plan,numeric.sha(job/'job.json'),numeric.sha(planpath),worker)
    paths={n:worker/'diagnostics'/n for n in [f'rank2.layer{layer}.manifest.json','rank2.initial-diagnostic.json','rank2.diagnostic-summary.json']}
    manifest,initial,summary=(json.loads(paths[n].read_text()) for n in paths)
    if closure.get('exit_code')!=0 or closure.get('reason')!='completed' or closure.get('timed_out') or not closure.get('finished_utc'):
        raise ValueError('Successful closed diagnostic required')
    controller=json.loads((worker/'summary.json').read_text())
    if not controller.get('diagnostic_complete') or controller.get('measured_updates')!=0 or not controller.get('passed'):
        raise ValueError('Successful warmup-only controller required')
    geometry=validate_capture_metadata(manifest,initial,summary,plan,layer)
    if jobdata['source_sha256'].get(str(planpath))!=numeric.sha(planpath):raise ValueError('Diagnostic plan source pin differs')
    for path,digest in plan['source_sha256'].items():
        archive=job/'sources'/digest
        if numeric.sha(archive)!=digest:raise ValueError('Archived diagnostic source changed')
    for meta in manifest['tensors'].values():
        path=Path(meta['path'])
        if not path.resolve().is_relative_to((worker/'diagnostics').resolve()) or numeric.sha(path)!=meta['sha256']:
            raise ValueError('Retained tensor identity/path differs')
    evidence={str(path):numeric.sha(path) for path in [job/'receipt.json',job/'job.json',job/'launch.json',worker/'launch.json',planpath,worker/'summary.json',*paths.values()]}
    return manifest,geometry,evidence,initial


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--diagnostic-job',type=Path,required=True);parser.add_argument('--layer',type=int,choices=[0,5,59],required=True)
    parser.add_argument('--variant',choices=VARIANTS,default='joined_pack');parser.add_argument('--semantics',action='store_true');parser.add_argument('--timing-repeats',type=int,choices=[0,2],default=0)
    parser.add_argument('--compare-forward-bits',action='store_true')
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--timeout-seconds',type=int,default=240)
    args=parser.parse_args()
    if args.output.exists():parser.error('Preserve previous receipt')
    if not 1<=args.timeout_seconds<=240:parser.error('240-second maximum')
    provider, identities = variant_sources(args.variant)
    report=dict(schema='actual_capture_selected_oracle_v1',variant=args.variant,semantics_requested=args.semantics,timing_repeats=args.timing_repeats,layer=args.layer,rank=2,GPU_calls=0,
        numerical_qualified=False,training_quality_qualified=False,
        scope='Actual same represented model-boundary operands; global first KV group, local first and interior KV7/head14 groups; all contributing queries/keys; no whole-model gradient qualification.',
        predeclared_policy=PREDECLARED_POLICY,
        cost='<=240 seconds worker, 270 seconds queue, 2 CPU threads, 6 GiB host RAM, 12 GiB GPU memory')
    start=time.monotonic()
    try:
        manifest,(window,total,kv),evidence,initial=load_diagnostic_metadata(args.diagnostic_job.resolve(),args.layer)
        report.update(evidence_sha256=evidence,original_initial_adapter_sha256=initial['initial_adapter_sha256'],capture_manifest=manifest,
            candidate_source_identities=identities,native_source_identities=native.identities())
        if not args.run:return
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in numeric.GPU_UUIDS:
            raise ValueError('One parent-owned GPU UUID required')
        import torch
        from safetensors.torch import load_file
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        torch.cuda.set_per_process_memory_fraction(12*2**30/torch.cuda.get_device_properties(0).total_memory)
        signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('240-second budget')));signal.alarm(args.timeout_seconds)
        tensors=[]
        for name in ('Q','K','V','gO'):
            meta=manifest['tensors'][name];cpu=load_file(meta['path'])[name]
            tensors.append(rebuild(torch,cpu,meta,'cuda'));del cpu
        q,k,v,go=tensors;del tensors
        selection=selection_for(total,kv,window)
        report.update(selection=selection,phases={},comparisons={},incoming_nonzero_elements=int(go.count_nonzero()),
            actual_strides={n:list(x.stride()) for n,x in zip(('Q','K','V','gO'),(q,k,v,go))})
        def timed(name,call):
            torch.cuda.synchronize();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();begin=time.monotonic();result=call();torch.cuda.synchronize()
            report['phases'][name]=time.monotonic()-begin
            report.setdefault('phase_allocated_memory',{})[name]=dict(baseline_bytes=baseline,peak_bytes=torch.cuda.max_memory_allocated(),extra_peak_bytes=torch.cuda.max_memory_allocated()-baseline)
            if torch.cuda.max_memory_reserved()>12*2**30 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>6*2**30:
                raise MemoryError('12 GiB GPU / 6 GiB host budget')
            return result
        reference=timed('FP64_streaming_reference',lambda:capture_reference(torch,q,k,v,go,selection,window))
        candidate=numeric.load_module(provider,'captured_' + args.variant).create(torch,enabled=True)
        control=native.create(torch,256,False)
        report['first_token_dQ_max_absolute']={}
        report['cold_operation_peaks_include_retained_native_forward']=args.compare_forward_bits
        native_y=None
        for label,backend in [('native',control),('candidate',candidate)]:
            y=timed(label+'_forward',lambda:backend.forward(q,k,v,window))
            if args.compare_forward_bits:
                if label=='native':native_y=y
                else:
                    report['full_forward_bit_comparison']=forward_bit_comparison(torch,y,native_y)
                    native_y=None
            samples={'Y':numeric.select_samples(y,'Y',selection).clone()};del y
            gradients=timed(label+'_vjp',lambda:backend.vjp(q,k,v,go,window))
            samples.update({n:numeric.select_samples(x,n,selection).clone() for n,x in zip(('gQ','gK','gV'),gradients)})
            report['first_token_dQ_max_absolute'][label]=float(gradients[0][:,:,0].abs().max())
            del gradients
            report['comparisons'][label]={n:operation_errors(torch,x,reference[n],n) for n,x in samples.items()}
            del samples
        report['candidate_selected_screen_pass']=all(m['passed'] for m in report['comparisons']['candidate'].values())
        report['native_selected_screen_pass']=all(m['passed'] for m in report['comparisons']['native'].values())
        report['native_outlier_review_required']=any(m['significant_outlier_count'] or m['exact_zero_row_leakage_count'] for m in report['comparisons']['native'].values())
        report['candidate_outlier_review_required']=any(m['significant_outlier_count'] or m['exact_zero_row_leakage_count'] for m in report['comparisons']['candidate'].values())
        if args.semantics:
            del reference
            report['semantics']=timed('capture_derived_semantics',lambda:semantic_checks(torch,q,k,v,window,dict(native=semantic_native(torch),candidate=candidate)))
        def measure(name,call):
            output=timed(name,call);del output
            return dict(seconds=report['phases'][name],**report['phase_allocated_memory'][name])
        report['warm_actual_timings']=warm_timings(dict(native=control,candidate=candidate),q,k,v,go,window,args.timing_repeats,measure)
        report['warm_timing_scope']='Two warmed same-input operation repeats, after numerical checks; no whole-step MFU or training-quality claim.'
        report['GPU_calls']=1;report['peak_GPU_reserved_bytes']=torch.cuda.max_memory_reserved()
    except Exception as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-start
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
