"""Bounded native versus KV0/KV1..3 token-frame proof on real operands.

One leased card; no model update, transport or MFU claim. Full represented
bytes, selected FP64 derivatives and zero incoming gradients are separate gates.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time
from types import SimpleNamespace

try:
    from . import large_sft_capture_oracle_probe as capture
    from . import large_sft_partitioned_global_frame as candidate
except ImportError:
    import large_sft_capture_oracle_probe as capture
    import large_sft_partitioned_global_frame as candidate


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def validate_plan(plan):
    if (plan['mode']!='operation_only' or plan['updates']!=0 or plan['layer'] not in (5,59)
        or plan['physical_gpu'] not in (2,5) or plan['worker_seconds']!=240
        or plan['GPU_cap_bytes']!=12*2**30 or plan['host_cap_bytes']!=12*2**30
        or plan['original_FP64_policy']!=capture.PREDECLARED_POLICY
        or plan['additional_FP64_KV_groups']!=[3] or plan['zero_incoming'] is not True):
        raise ValueError('Fixed bounded operation/FP64/zero-gradient proof required')
    for path,digest in plan['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('Pinned source changed: '+path)
    return plan


def run(plan,output):
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[plan['physical_gpu']]
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_partitioned_global_token_frame_v1',passed=False,physical_gpu=plan['physical_gpu'],
        source_sha256=plan['source_sha256'],original_FP64_policy=plan['original_FP64_policy'],
        additional_FP64_KV_groups=plan['additional_FP64_KV_groups'],phases={},checks=[],
        numerical_qualified=False,training_quality_qualified=False,
        scope='Same-card current native frame versus KV0 native fallback plus KV1..3 cached persistent-PDS; actual represented training operands. No transport/model update/MFU qualification.')
    began=time.monotonic()
    def publish():
        (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('240second partition proof')))
    signal.alarm(plan['worker_seconds'])
    try:
        manifest,(window,total,kv),evidence,initial=capture.load_diagnostic_metadata(Path(plan['diagnostic_job']).resolve(),plan['layer'])
        assert window is None and total==32212 and kv==4
        report.update(capture_manifest=manifest,evidence_sha256=evidence,
            original_initial_adapter_sha256=initial['initial_adapter_sha256'],tokens=total)
        import torch
        from safetensors.torch import load_file,save_file
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/torch.cuda.get_device_properties(0).total_memory)
        operands=[]
        for name in ('Q','K','V','gO'):
            meta=manifest['tensors'][name];cpu=load_file(meta['path'])[name]
            operands.append(capture.rebuild(torch,cpu,meta,'cuda'));del cpu
        q,k,v,incoming=operands;del operands
        report['actual_strides']={name:list(value.stride()) for name,value in zip(('Q','K','V','gO'),(q,k,v,incoming))}
        report['incoming_nonzero_elements']=int(incoming.count_nonzero())
        blocks=[(start,min(start+1024,total)) for start in range(0,total,1024)]
        assert len(blocks)==32 and blocks[-1]==(31744,32212)
        def timed(name,action):
            torch.cuda.synchronize();started=time.monotonic();result=action();torch.cuda.synchronize()
            report['phases'][name]=time.monotonic()-started
            assert torch.cuda.max_memory_reserved()<=plan['GPU_cap_bytes']
            assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=plan['host_cap_bytes']
            publish();return result
        def execute(provider,label,reference=None,zero=False):
            layer=SimpleNamespace(index=plan['layer'],mode='forward')
            core,frame=provider(layer,torch,total,torch.device('cuda',0))
            outputs=None if reference is not None or zero else dict(
                Y=torch.empty((1,total,32,512),dtype=torch.bfloat16),
                gQ=torch.empty_like(q,device='cpu',memory_format=torch.contiguous_format),
                gK=torch.empty_like(k,device='cpu',memory_format=torch.contiguous_format),
                gV=torch.empty_like(v,device='cpu',memory_format=torch.contiguous_format))
            def check(name,value,start,end):
                assert bool(torch.isfinite(value).all()),(label,name,start,'nonfinite')
                source=(slice(None),slice(start,end)) if name=='Y' else (slice(None),slice(None),slice(start,end))
                actual=value.detach().cpu().contiguous()
                if zero and name!='Y':
                    equal=not bool(actual.count_nonzero())
                elif reference is not None:
                    expected=reference[name][source].contiguous()
                    equal=torch.equal(actual.view(torch.int16),expected.view(torch.int16))
                    if not equal:
                        path=output/f'{label}_first_difference_{name}_{start}.safetensors'
                        save_file(dict(actual=actual,expected=expected),str(path))
                        report['first_divergence']=dict(path=str(path),sha256=sha(path),name=name,start=start,end=end)
                else:
                    outputs[name][source].copy_(actual);equal=True
                report['checks'].append(dict(arm=label,name=name,start=start,end=end,elements=value.numel(),
                    comparison='exact_zero' if zero and name!='Y' else ('native_reference' if reference is not None else 'store_native_reference'),
                    all_represented_bytes_equal=equal,zero_incoming=zero and name!='Y',finite=True))
                publish();assert equal,(label,name,start,'partition bytes or zero-gradient semantics differ')
            for start,end in blocks:
                y=frame.forward(q[:,:,start:end],k[:,:,start:end],v[:,:,start:end],start)
                check('Y',y,start,end);del y
            layer.mode='replay';frame.begin_backward()
            go=torch.zeros_like(incoming) if zero else incoming
            for start,end in reversed(blocks):
                gradients=frame.backward(q[:,:,start:end],go[:,start:end],start)
                for name,value in zip(('gQ','gK','gV'),gradients):check(name,value,start,end)
                del gradients,value
            frame.forward_cursor.finish();frame.backward_cursor.finish();assert frame.context is None
            stream=layer.statistics[1];stream.finish()
            expected_heads=3 if provider is candidate.provider else 4
            assert stream.stored==stream.consumed==candidate.parent.global_layer.current.ownership.planes(total)*expected_heads
            stats=dict(attention_statistics=stream.report(),closed=True,query_step=256,token_packets=blocks,
                full_QKV_input_and_gradient_shapes_unchanged=True)
            if provider is candidate.provider:
                stats['partition']=dict(layer.partitioned_step.ledger)
                assert stats['partition']['calls']==32 and stats['partition']['tokens']==total
            report.setdefault('arms',{})[label]=stats
            return outputs
        native=timed('current_native_frame',lambda:execute(candidate.parent.provider,'native'))
        path=output/'native_frame_reference.safetensors';save_file(native,str(path))
        report['native_reference']=dict(path=str(path),sha256=sha(path))
        timed('partitioned_frame',lambda:execute(candidate.provider,'partitioned',native))
        report['FP64_checks']={}
        for head in (0,3):
            selection=dict(positions=capture.positions(total),query_heads=list(range(head*8,(head+1)*8)),kv_heads=[head])
            reference=timed(f'FP64_group{head}',lambda:capture.capture_reference(torch,q,k,v,incoming,selection,None))
            metrics={name:capture.operation_errors(torch,
                capture.numeric.select_samples(value,name,selection).cuda(),reference[name],name)
                for name,value in native.items()}
            report['FP64_checks'][str(head)]=dict(selection=selection,metrics=metrics,
                scope='Native and candidate have identical full represented bytes; these reference errors apply to both.')
            publish()
            assert all(row['passed'] and not row['significant_outlier_count'] and not row['exact_zero_row_leakage_count'] for row in metrics.values()),('Fixed FP64 or significant-outlier gate',head)
            del reference,metrics
        timed('partitioned_zero_incoming',lambda:execute(candidate.provider,'partitioned_zero',native,zero=True))
        assert len(report['checks'])==3*32*4
        report.update(passed=True,all_output_and_gradient_blocks_exact=True,
            original_group0_FP64_passed=True,additional_group3_FP64_passed=True,full_zero_incoming_passed=True,
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-began
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        publish()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    plan=validate_plan(json.loads(args.plan.read_text()))
    run(plan,args.output)


if __name__=='__main__':main()
