"""Full-coordinate local-forward FP64 screen with unchanged VJP byte checks."""
import argparse
import os
from pathlib import Path
import signal
import time

try:
    from . import large_sft_local_batched_forward as candidate
    from . import large_sft_native_softmax_probe as shared
    from . import large_sft_dense_linear_probe as timing
except ImportError:
    import large_sft_local_batched_forward as candidate
    import large_sft_native_softmax_probe as shared
    import large_sft_dense_linear_probe as timing

base = timing.base


def reference_chunk(torch,q,k,v,start,length):
    end = start+length
    key_start = max(0,start-1023)
    query = torch.arange(start,end,device=q.device)[:,None]
    keys = torch.arange(key_start,end,device=q.device)[None,:]
    mask = (keys <= query) & (keys > query-1024)
    result = torch.empty((1,length,32,256),device=q.device,dtype=torch.float64)
    for head in range(16):
        left = q[0,2*head:2*head+2,start:end].double().reshape(2*length,256)
        right = k[0,head,key_start:end].double()
        scores = (left@right.T).reshape(2,length,end-key_start)
        probability = scores.masked_fill_(~mask,-float('inf')).softmax(-1)
        output = probability.reshape(2*length,end-key_start)@v[0,head,key_start:end].double()
        result[0,:,2*head:2*head+2].copy_(output.reshape(2,length,256).transpose(0,1))
    return result


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    card = plan['physical_gpu']
    assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('260second local-batch screen')))
    signal.alarm(260)
    started = time.monotonic()
    import torch
    from safetensors.torch import load_file
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    properties = torch.cuda.get_device_properties(0)
    assert str(properties.uuid).lower().removeprefix('gpu-') == UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(12*2**30/properties.total_memory)
    manifest,(window,total,kv),evidence,_ = shared.raw.load_diagnostic_metadata(Path(plan['diagnostic_job']),0)
    assert window == 1024 and total == 32212 and kv == 16
    operands = []
    for name in ('Q','K','V','gO'):
        metadata = manifest['tensors'][name]
        cpu = load_file(metadata['path'])[name]
        operands.append(shared.raw.rebuild(torch,cpu,metadata,'cuda'))
        del cpu
    q,k,v,go = operands
    control = candidate.current.create(torch,enabled=True)
    proposed = candidate.create(torch,enabled=True)
    output.mkdir(parents=True,exist_ok=False)
    report = dict(schema='large_sft_local_batched_forward_screen_v1',physical_gpu=card,
        runtime_uuid=str(properties.uuid),source_sha256=plan['source_sha256'],evidence_sha256=evidence,
        policy=metrics.POLICY,accuracy_chunk_queries=128,accuracy_chunks=[],complete=False,
        MFU_qualified=False,training_quality_qualified=False,scope=__doc__)
    def publish():
        report.update(seconds=time.monotonic()-started,peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    y0,y1 = control.forward(q,k,v,window),proposed.forward(q,k,v,window)
    assert y0.shape == y1.shape == (1,total,32,256) and y0.dtype == y1.dtype == torch.bfloat16
    report['full_forward_BF16_bytes_equal'] = torch.equal(y0.view(torch.int16),y1.view(torch.int16))
    report['full_forward_differing_elements'] = int((y0.view(torch.int16) != y1.view(torch.int16)).sum())
    publish()
    for start in range(0,total,128):
        length = min(128,total-start)
        reference = reference_chunk(torch,q,k,v,start,length)
        checks = {name:metrics.metric(torch,value[:,start:start+length],reference)
            for name,value in (('native_FP64',y0),('candidate_FP64',y1))}
        passed = all(m['finite'] and m['relative_L2'] <= .005
            and m['max_representation_excess_over_RMS'] <= .02 and m['significant_outlier_count'] == 0
            for m in checks.values())
        report['accuracy_chunks'].append(dict(start=start,length=length,comparisons=checks,passed=passed))
        if not passed or len(report['accuracy_chunks']) % 16 == 0:publish()
        assert passed,'Fixed full-coordinate local-forward FP64 gate failed'
        del reference
    del y0,y1
    original = control.vjp(q,k,v,go,window)
    actual = proposed.vjp(q,k,v,go,window)
    report['full_VJP_BF16_bytes_equal'] = [torch.equal(a.view(torch.int16),b.view(torch.int16)) for a,b in zip(original,actual)]
    assert all(report['full_VJP_BF16_bytes_equal'])
    del original,actual
    native_time = timing.timed(torch,lambda:control.forward(q,k,v,window))
    candidate_time = timing.timed(torch,lambda:proposed.forward(q,k,v,window))
    report.update(complete=True,passed=True,all_forward_coordinates_FP64_checked=sum(
        c['length']*32*256 for c in report['accuracy_chunks']),timing=dict(native=native_time,candidate=candidate_time),
        forward_speedup=native_time['median_seconds']/candidate_time['median_seconds'])
    assert report['all_forward_coordinates_FP64_checked'] == total*32*256
    publish()
    signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
