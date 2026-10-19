"""Matched high-PDS attention timings for natural, padded and static K/V.

Use the retained layer59 training operands. Only K/V storage changes; warm
full-coordinate bytes must match before balanced timings. No document overlap,
model update, transport, FP64 replacement, sustained MFU or quality claim.
"""
import argparse
import gc
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import textwrap
import time
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_capture_oracle_probe as capture
    from . import large_sft_padded_global_frame as padded
    from . import large_sft_six_document_KV as memory
except ImportError:
    import large_sft_capture_oracle_probe as capture
    import large_sft_padded_global_frame as padded
    import large_sft_six_document_KV as memory

high=padded.high
sha=memory.alias.base.sha
LAYOUTS=('natural','padded','alias')


def sequence(rank):
    assert rank in range(6)
    rows=[LAYOUTS[i:]+LAYOUTS[:i] for i in range(3)]
    return [name for row in rows for name in (row if rank%2==0 else row[::-1])]


def alias_provider(values):
    original=textwrap.dedent(inspect.getsource(padded.original.__init__))
    after='    self.k,self.v=_layout_values(torch,total,device)\n'
    assert original.count(padded.BEFORE)==1
    changed=original.replace(padded.BEFORE,after,1)
    assert changed.replace(after,padded.BEFORE,1)==original
    def storage(torch,total,device):
        k,v=values
        assert tuple(k.shape)==tuple(v.shape)==(1,4,total,512) and k.device==v.device==device
        k.fill_(float('nan'));v.fill_(float('nan'))
        return k,v
    scope={**padded.original.__init__.__globals__,'_layout_values':storage}
    exec(compile(changed,__file__+':storage_only_constructor','exec'),scope)
    class Frame(padded.original):
        __init__=scope['__init__']
    attention=SimpleNamespace(**{**vars(high.global_layer.attention),'Frame':Frame})
    return FunctionType(high._provider.__code__,{**high._provider.__globals__,'attention':attention},'provider')


def reference(meta):
    assert sha(meta['path'])==meta['sha256']
    return json.loads(Path(meta['path']).read_text())


def validate_plan(plan):
    assert plan['mode']=='matched_KV_layout' and plan['updates']==0 and plan['layer']==59
    assert plan['worker_seconds']==240 and plan['GPU_cap_bytes']==12*2**30
    assert plan['rank_host_cap_bytes']==8*2**30 and plan['warm_passes']==1 and plan['measured_passes_per_layout']==3
    assert plan['layouts']==list(LAYOUTS) and plan['document']==2 and plan['total']==32212
    assert reference(plan['high_PDS_admission'])['admitted']
    assert reference(plan['six_document_memory_admission'])['admitted']
    planning=reference(plan['planning_receipt'])['records'][1]
    assert planning['repetition']==1 and planning['variant']=='last_stage_natural_cap'
    assert len(plan['cases'])==6
    for rank,case in enumerate(plan['cases']):
        old=next(s for s in planning['stages'] if s['physical_gpu']==rank)
        assert case==dict(physical_gpu=rank,page_mapping=[old['page_mapping'][str(d)] for d in range(6)],physical_bundles=old['peak_live_KV_pages'])
        assert memory.slots(case['page_mapping'])==case['physical_bundles']
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest,path
    return plan


def run(plan,output):
    from gpu_queue import UUIDS
    rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==6 and rank in range(6)
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    validate_plan(plan);output.mkdir(parents=True,exist_ok=True);output=output/f'rank{rank}';output.mkdir(exist_ok=False)
    began=time.monotonic();pool=None
    report=dict(schema='large_sft_KV_layout_rank_v1',rank=rank,passed=False,checks=[],timings=[],
        source_sha256=plan['source_sha256'],scope=__doc__,MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert report['peak_host_RSS_bytes']<=plan['rank_host_cap_bytes']
        (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('240second layout diagnostic')))
    signal.alarm(plan['worker_seconds'])
    try:
        manifest,(window,total,kv),evidence,initial=capture.load_diagnostic_metadata(Path(plan['diagnostic_job']),plan['layer'])
        assert window is None and total==plan['total'] and kv==4
        import torch
        from cuda.bindings import driver
        from safetensors.torch import load_file,save_file
        assert torch.version.git_version==plan['expected_torch_commit']
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        device=torch.device('cuda',rank);props=torch.cuda.get_device_properties(rank)
        assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[rank].lower().removeprefix('gpu-')
        case=plan['cases'][rank];external=case['physical_bundles']*8*memory.PAGE
        torch.cuda.set_per_process_memory_fraction((plan['GPU_cap_bytes']-external)/props.total_memory,rank)
        pool=memory.Pages(driver,case['page_mapping'],rank);all_heads=pool.tensor(torch,plan['document']).view(torch.bfloat16)
        values=(all_heads[:4,:total].unsqueeze(0),all_heads[4:,:total].unsqueeze(0));del all_heads
        providers=dict(natural=high.provider,padded=padded.provider,alias=alias_provider(values));del values
        setup_calls=len(pool.calls);pool.phase='attention'
        operands=[]
        for name in ('Q','K','V','gO'):
            meta=manifest['tensors'][name];cpu=load_file(meta['path'])[name]
            operands.append(capture.rebuild(torch,cpu,meta,device));del cpu
        q,k,v,incoming=operands;del operands
        report.update(runtime_uuid=str(props.uuid),tokens=total,capture_manifest=manifest,evidence_sha256=evidence,
            original_initial_adapter_sha256=initial['initial_adapter_sha256'],external_physical_bytes=external,
            page_mapping=case['page_mapping'],actual_input_strides={name:list(x.stride()) for name,x in zip(('Q','K','V','gO'),(q,k,v,incoming))})
        blocks=[(s,min(s+1024,total)) for s in range(0,total,1024)]
        assert len(blocks)==32 and blocks[-1]==(31744,32212)
        expected={name:torch.empty(shape,dtype=torch.bfloat16) for name,shape in (
            ('Y',(1,total,32,512)),('gQ',q.shape),('gK',k.shape),('gV',v.shape))}
        def execute(name,verify=False):
            layer=SimpleNamespace(index=59,mode='forward');_,frame=providers[name](layer,torch,total,device)
            report.setdefault('storage_strides',{})[name]=dict(k=list(frame.k.stride()),v=list(frame.v.stride()))
            def check(label,x,start,end):
                actual=x.detach().cpu().contiguous();index=(slice(None),slice(start,end)) if label=='Y' else (slice(None),slice(None),slice(start,end))
                finite=bool(torch.isfinite(actual).all())
                if name=='natural':expected[label][index].copy_(actual);equal=True
                else:equal=torch.equal(actual.view(torch.int16),expected[label][index].contiguous().view(torch.int16))
                report['checks'].append(dict(layout=name,name=label,start=start,end=end,elements=x.numel(),finite=finite,all_bytes_equal=equal))
                if not equal or not finite:
                    path=output/f'first_difference_{name}_{label}_{start}.safetensors'
                    save_file(dict(actual=actual,expected=expected[label][index].contiguous()),str(path))
                    report['first_difference']=dict(path=str(path),sha256=sha(path));publish()
                assert finite and equal,(name,label,start)
            torch.cuda.synchronize(rank);start_time=time.monotonic()
            f0,f1,b1=(torch.cuda.Event(enable_timing=True) for _ in range(3));f0.record()
            for start,end in blocks:
                y=frame.forward(q[:,:,start:end],k[:,:,start:end],v[:,:,start:end],start)
                if verify:check('Y',y,start,end)
                del y
            f1.record();layer.mode='replay';frame.begin_backward()
            for start,end in reversed(blocks):
                gradients=frame.backward(q[:,:,start:end],incoming[:,start:end],start)
                if verify:
                    for label,x in zip(('gQ','gK','gV'),gradients):check(label,x,start,end)
                    del x
                del gradients
            b1.record();b1.synchronize();elapsed=time.monotonic()-start_time
            frame.forward_cursor.finish();frame.backward_cursor.finish();assert frame.context is None
            state=layer.statistics[1];state.finish()
            assert state.stored==state.consumed==high.global_layer.current.ownership.planes(total)*4
            assert len(pool.calls)==setup_calls
            if not verify:report['timings'].append(dict(layout=name,seconds=elapsed,forward_stream_seconds=f0.elapsed_time(f1)/1000,
                backward_stream_seconds=f1.elapsed_time(b1)/1000,statistics=state.report()))
            frame.k=frame.v=None
            del frame,layer,state
            assert torch.cuda.max_memory_reserved(rank)+external<=plan['GPU_cap_bytes']
            publish()
        for name in LAYOUTS:execute(name,verify=True)
        assert len(report['checks'])==3*32*4 and all(c['finite'] and c['all_bytes_equal'] for c in report['checks'])
        del expected
        for name in sequence(rank):execute(name)
        assert len(report['timings'])==9
        del providers;gc.collect();done=torch.cuda.Event();done.record();done.synchronize()
        report['peak_Torch_reserved_plus_external_bytes']=torch.cuda.max_memory_reserved(rank)+external
        pool.close([done])
        report.update(passed=True,all384_warm_packets_exact=True,mapping_calls_during_attention=0,
            all_mappings_handles_reservation_released=pool.physical_bytes==0,driver_calls=pool.calls,
            timing_includes_forward_backward_pending_init_and_final_wait=True,timing_excludes_constructor_and_CPU_byte_checks=True,
            full_model_layout_cost_cause_proven=False)
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-began;publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
