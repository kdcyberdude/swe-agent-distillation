"""Serial versus two-buffer weight-decode/VJP overlap on retained operands.

Same1024-row providers, decoder bits and guards; all outputs must match the
serial controls. Geometry proxies and isolated timings earn no SFT/MFU credit.
"""
import argparse
import os
from pathlib import Path
import resource
import signal
import statistics
import time

try:
    from . import large_sft_decode_prefetch as candidate
    from . import large_sft_BF16_row_batch_probe as parent
except ImportError:
    import large_sft_decode_prefetch as candidate
    import large_sft_BF16_row_batch_probe as parent

base=parent.base
ORDER=('layer59.down_proj','layer59.up_proj','layer59.gate_proj','layer59.o_proj',
    'layer59.q_proj','layer59.k_proj','layer58.down_proj','layer58.up_proj',
    'layer58.gate_proj','layer58.o_proj','layer58.q_proj','layer58.v_proj','layer58.k_proj')


def validate_plan(plan):
    assert plan['physical_gpu'] in (3,0) and len(plan['captures'])==13 and plan['packet_rows']==1024
    assert plan['worker_seconds']==180 and plan['GPU_cap_bytes']==8*2**30 and plan['host_bound_GiB']==8
    assert plan['updates']==0 and plan['policy']==parent.gates.parent.POLICY
    assert plan['minimum_sequence_speedup']==1.05 and plan['timing_rotations']==7 and plan['sequences_per_sample']==8
    assert parent.prepare.identity(plan['checkpoint_identity'])['stat']==plan['checkpoint_identity']['stat']
    assert [Path(p).stem.removeprefix('rank2.cycle0.') for p in plan['captures']]==list(ORDER)
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return plan


def run(plan,output):
    validate_plan(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    card=plan['physical_gpu'];os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[card]
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='8'
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    try:
        from . import large_sft_rmsnorm_oracle as metrics
    except ImportError:
        import large_sft_rmsnorm_oracle as metrics
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    raw_decoder=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','prefetch_original_weight')
    indices=candidate.decoder.tables(torch,torch.device('cuda',0))
    metadata=[base.read(path) for path in plan['captures']]
    elements=max(row['spec']['shape'][0]*row['spec']['shape'][1] for row in metadata)
    buffers=[torch.empty(elements,device='cuda',dtype=torch.bfloat16) for _ in range(2)]
    output.mkdir(parents=True,exist_ok=False);began=time.monotonic();prepared={};items=[];controls=[]
    report=dict(schema='large_sft_decode_prefetch_operation_v1',physical_gpu=card,runtime_uuid=str(props.uuid),
        source_sha256=plan['source_sha256'],policy=plan['policy'],cases=[],complete=False,passed=False,
        two_weight_buffers_bytes=2*elements*2,actual_SFT_FLOPs_credited=0,model_admitted=False,MFU_qualified=False,scope=__doc__)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180s decodeprefetch operation screen')));signal.alarm(180)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
            peak_CPU_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        assert report['peak_GPU_reserved_bytes']<=8*2**30 and report['peak_CPU_RSS_bytes']<=8*2**30
        base.write(output/'result.json',report)
    def decode(item,weight):
        n,k=item['shape']
        return candidate.decode_into(item['packed'],item['scales'],indices,n=n,k=k,
            group_n=item['group_n'],offset=item['offset'],output=weight)
    def matmul(item,weight):return item['operation'](item['incoming'],weight)
    ring=candidate.Ring(torch,buffers,decode,matmul)
    try:
        for path,capture in zip(plan['captures'],metadata):
            assert base.sha(capture['path'])==capture['sha256'];spec=capture['spec']
            assert spec['path']==plan['checkpoint_identity']['path'] and spec['checkpoint_stat'][1:]==plan['checkpoint_identity']['stat'][1:]
            retained=load_file(capture['path']);actual=retained['incoming'].cuda();old=retained['native_gradient'].cuda()
            assert actual.dtype==old.dtype==torch.bfloat16 and actual.ndim==2 and 0<actual.shape[0]<=1024
            with safe_open(spec['path'],framework='pt',device='cpu') as reader:
                raw=torch.cat([reader.get_tensor(stem+'.weight_packed') for stem in spec['group_stems']]).cuda()
                scales=torch.cat([reader.get_tensor(stem+'.weight_scale') for stem in spec['group_stems']]).cuda()
            group_n,packed_k=raw.shape;n,k=spec['shape'];offset,end=spec['output_slice']
            assert end-offset==n and list(raw.shape)==[spec['group_shape'][0],k//8] and packed_k*8==k
            key=tuple(spec['group_stems'])
            if key not in prepared:
                packed=ops.gptq_marlin_repack(raw.t().contiguous(),size_k=k,size_n=group_n,num_bits=4,is_a_8bit=False)
                permuted=marlin.marlin_permute_scales(scales.t().contiguous(),size_k=k,size_n=group_n,group_size=32,is_a_8bit=False)
                prepared[key]=packed,permuted
            packed,permuted=prepared[key]
            weight=candidate.decoder.decode(packed,permuted,indices,n=n,k=k,group_n=group_n,offset=offset)
            raw_weight=raw_decoder.decode_weight(raw[offset:end].contiguous(),scales[offset:end].contiguous())
            assert torch.equal(weight.view(torch.int16),raw_weight.view(torch.int16));del raw_weight,raw,scales
            reference=actual.double()@weight.double();operation=parent.operation(torch,spec,card)
            incoming=parent.repeated(actual,1024);control=operation(incoming,weight)
            checks=dict(captured_FP64=metrics.metric(torch,old,reference),
                current1024_FP64=metrics.metric(torch,control,parent.repeated(reference,1024)))
            assert all(parent.gates.passed(check) for check in checks.values()),'Original fixedFP64 controls failed'
            zero=operation(torch.zeros_like(incoming),weight);assert not bool(zero.count_nonzero());del zero
            item=dict(shape=(n,k),packed=packed,scales=permuted,group_n=group_n,offset=offset,incoming=incoming,operation=operation)
            into=buffers[0][:n*k].view(n,k);decode(item,into)
            assert torch.equal(weight.view(torch.int16),into.view(torch.int16)),'Reusable output changed weight bits'
            items.append(item);controls.append(control)
            report['cases'].append(dict(capture=path,capture_sha256=capture['sha256'],stem=spec['stem'],shape=[1024,n,k],
                all_BF16_weight_words_exact=True,FP64=checks,exact_zero=True));publish()
            del weight,into,actual,old,reference,retained
        for overlap in (False,True,True,False):
            results=ring.run(items,overlap=overlap,keep=True);torch.cuda.synchronize()
            assert all(torch.equal(value.view(torch.int16),expected.view(torch.int16)) for value,expected in zip(results,controls)), 'Cross-stream weight reuse changed VJP output bits'
            assert len(results)==13;del results
        report['all52_serial_or_async_outputs_exact']=True;publish()
        report['sequence_timings']={}
        for kind,selection in (('local',items[6:]),('global',items[:6]),('combined',items)):
            calls={'serial':lambda:ring.run(selection,overlap=False),'overlap':lambda:ring.run(selection,overlap=True)}
            for call in calls.values():value=call();del value
            torch.cuda.synchronize();timings={name:[] for name in calls}
            for rotation in range(7):
                for name in (list(calls) if rotation%2==0 else list(reversed(calls))):
                    first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True);first.record()
                    for _ in range(8):value=calls[name]()
                    last.record();last.synchronize();del value
                    timings[name].append(first.elapsed_time(last)/8000)
            medians={name:statistics.median(values) for name,values in timings.items()}
            report['sequence_timings'][kind]=dict(projections=len(selection),timings=timings,median_seconds=medians,
                speedup=medians['serial']/medians['overlap'],saved_seconds=medians['serial']-medians['overlap']);publish()
        ring.close();report.update(complete=True,passed=True,timings=timings,median_seconds=medians,
            speedup=medians['serial']/medians['overlap'],saved_seconds_per13_projection_sequence=medians['serial']-medians['overlap'],
            material_operation_gain=medians['serial']/medians['overlap']>=1.05,
            producer_and_consumer_joined=True,all_fixed_source_buffer_bytes=2*elements*2)
        validate_plan(plan);publish()
    except BaseException as error:report['error']=f'{type(error).__name__}: {error}';publish();raise
    finally:signal.alarm(0);publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
