"""Tune launch parameters of unchanged three-pass local VJP kernels.

Keep M16/N32, kernel source, FP32/dual-BF16 operations, head order and the
single-writer reduction schedule. Check every intermediate statistic and VJP
coordinate against the admitted8-warp/1-stage launch before comparing time.
"""
import argparse
import os
from pathlib import Path
import signal
import time

try:
    from . import large_sft_fused_local_vjp as native
    from . import large_sft_native_softmax_probe as shared
    from . import large_sft_dense_linear_probe as timing
except ImportError:
    import large_sft_fused_local_vjp as native
    import large_sft_native_softmax_probe as shared
    import large_sft_dense_linear_probe as timing

base = timing.base
CONFIGURATIONS = ((8,1),(4,1),(4,2),(8,2),(4,3),(8,3))


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    card = plan['physical_gpu']
    assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('240second localVJP launch screen')))
    signal.alarm(240)
    began = time.monotonic()
    import torch
    from triton.runtime.errors import OutOfResources
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(12*2**30/props.total_memory)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    manifest,(window,total,heads),evidence,_ = shared.raw.load_diagnostic_metadata(Path(plan['diagnostic_job']),0)
    assert (window,total,heads) == (1024,32212,16)
    operands = []
    for name in ('Q','K','V','gO'):
        metadata = manifest['tensors'][name]
        cpu = load_file(metadata['path'])[name]
        operands.append(shared.raw.rebuild(torch,cpu,metadata,'cuda'))
        del cpu
    q,k,v,actual_go = operands
    assert native.M == 16 and native.N == 32
    kernels = native.kernels()
    report = dict(schema='large_sft_local_VJP_launch_screen_v1',physical_gpu=card,
        runtime_uuid=str(props.uuid),source_sha256=plan['source_sha256'],evidence_sha256=evidence,
        unchanged_kernel_source=True,unchanged_M16_N32=True,cases=[],complete=False,
        MFU_qualified=False,training_quality_qualified=False,scope=__doc__)
    output.mkdir(parents=True,exist_ok=False)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    def buffers():
        stats = tuple(torch.empty((32,total),device=q.device,dtype=torch.float32) for _ in range(3))
        gradients = tuple(torch.empty(value.shape,device=value.device,dtype=value.dtype) for value in (q,k,v))
        return stats,gradients
    def launch(index,configuration,go,stats,gradients):
        warps,stages = configuration
        common = (q,k,v,go,*stats)
        strides = (q.stride(1),q.stride(2),k.stride(1),k.stride(2),go.stride(2),go.stride(1))
        options = dict(M=16,N=32,num_warps=warps,num_stages=stages,
            enable_fp_fusion=False,enable_reflect_ftz=False)
        if index == 0:kernels[0][((total+15)//16,32)](*common,total,*strides,**options)
        elif index == 1:kernels[1][((total+15)//16,32)](*common,gradients[0],total,*strides,**options)
        else:kernels[2][((total+31)//32,16)](*common,*gradients[1:],total,*strides,**options)
    generator = torch.Generator(device='cpu').manual_seed(19)
    dense_go = (torch.randn(actual_go.shape,generator=generator,dtype=torch.bfloat16)*.001).to('cuda')
    for name,go in (('actual',actual_go),('dense',dense_go)):
        reference_stats,reference_gradients = buffers()
        for index in range(3):launch(index,(8,1),go,reference_stats,reference_gradients)
        candidate_stats,candidate_gradients = buffers()
        for index,kind in enumerate(('statistics','query','key_value')):
            for configuration in CONFIGURATIONS:
                # Query/KV always receive the same admitted statistics. The
                # statistics pass is compared separately in full FP32 bytes.
                inputs = candidate_stats if index == 0 else reference_stats
                try:launch(index,configuration,go,inputs,candidate_gradients)
                except OutOfResources as error:
                    report['cases'].append(dict(incoming=name,pass_name=kind,warps=configuration[0],
                        stages=configuration[1],passed=False,compilation_resource_error=str(error)))
                    publish()
                    continue
                expected = reference_stats if index == 0 else reference_gradients[:1] if index == 1 else reference_gradients[1:]
                actual = candidate_stats if index == 0 else candidate_gradients[:1] if index == 1 else candidate_gradients[1:]
                bits = [torch.equal(a.view(torch.int32 if a.dtype == torch.float32 else torch.int16),
                    b.view(torch.int32 if b.dtype == torch.float32 else torch.int16)) for a,b in zip(actual,expected)]
                finite = all(bool(torch.isfinite(value).all()) for value in actual)
                result = dict(incoming=name,pass_name=kind,warps=configuration[0],stages=configuration[1],
                    all_output_bytes_equal=bits,finite=finite,checked_elements=sum(v.numel() for v in actual),
                    passed=all(bits) and finite)
                if result['passed'] and name == 'actual':
                    result['timing'] = timing.timed(torch,lambda:launch(index,configuration,go,inputs,candidate_gradients))
                report['cases'].append(result)
                publish()
        del reference_stats,reference_gradients,candidate_stats,candidate_gradients,inputs,expected,actual
    report['complete'] = True
    report['passed'] = all(c['passed'] for c in report['cases'] if (c['warps'],c['stages']) == (8,1))
    assert report['passed'] and len(report['cases']) == 36
    publish()
    signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
