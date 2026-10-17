"""Native max/sum export and cached probability: full-byte/FP64/timing screen."""
import argparse
import itertools
import os
from pathlib import Path
import signal
import time

try:
    from . import large_sft_native_softmax_probe as parent
    from . import large_sft_native_softmax_stats as stats
    from . import large_sft_dense_linear_probe as timing
except ImportError:
    import large_sft_native_softmax_probe as parent
    import large_sft_native_softmax_stats as stats
    import large_sft_dense_linear_probe as timing

base = timing.base


def run(plan,output):
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    card = plan['physical_gpu']
    assert card in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[card]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('260second cached-softmax screen')))
    signal.alarm(260)
    started = time.monotonic()
    import torch
    from safetensors.torch import load_file
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    properties = torch.cuda.get_device_properties(0)
    assert str(properties.uuid).lower().removeprefix('gpu-') == UUIDS[card].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(12*2**30/properties.total_memory)
    manifest,(window,total,kv),evidence,_ = parent.raw.load_diagnostic_metadata(Path(plan['diagnostic_job']),59)
    assert window is None and total == 32212 and kv == 4
    operands = []
    for name in ('Q','K'):
        metadata = manifest['tensors'][name]
        cpu = load_file(metadata['path'])[name]
        operands.append(parent.raw.rebuild(torch,cpu,metadata,'cuda'))
        del cpu
    q,k = operands
    native = parent.fused.bind(torch,plan['upstream'],plan['license'],plan['native_build_directory'])
    backend = stats.bind(torch,plan['upstream'],plan['license'],plan['build_directory'])
    output.mkdir(parents=True,exist_ok=False)
    report = dict(schema='large_sft_cached_softmax_operation_screen_v1',physical_gpu=card,
        runtime_uuid=str(properties.uuid),source_sha256=plan['source_sha256'],
        evidence_sha256=evidence,policy=metrics.POLICY,cases=[],scope=__doc__,
        binary_path=backend.__file__,binary_sha256=base.sha(backend.__file__),
        MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(passed=bool(report['cases']) and all(r['passed'] for r in report['cases']),
            complete=len(report['cases']) == 17,seconds=time.monotonic()-started,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(output/'result.json',report)
    cases = [(head,end,False) for head,end in itertools.product(range(4),(12288,16384,24576,32212))]
    cases.append((0,32212,True))
    for head,end,zero in cases:
        start = (end-1)//256*256
        length = end-start
        left = q[0,head*8:head*8+8,start:end].reshape(8*length,512)
        right = k[0,head,:end].T
        logits = torch.zeros((8,length,end),device='cuda',dtype=torch.float32) if zero else torch.mm(
            left,right,out_dtype=torch.float32).reshape(8,length,end)
        expected = native.pack(logits,start,length,True)
        exported = backend.pack(logits,start,length,True)
        statistics = exported[3]
        candidate = backend.cached(logits,statistics,start,length,True)
        equal = lambda a,b:torch.equal(a.view(torch.int32 if a.dtype == torch.float32 else torch.int16),
            b.view(torch.int32 if b.dtype == torch.float32 else torch.int16))
        export_bits = [equal(a,b) for a,b in zip(exported[:3],expected)]
        cached_bits = [equal(a,b) for a,b in zip(candidate,expected)]
        assert tuple(statistics.shape) == (8*length,2) and bool(torch.isfinite(statistics).all())
        mask = torch.arange(end,device='cuda')[None,:] <= torch.arange(start,end,device='cuda')[:,None]
        reference = torch.zeros_like(logits,dtype=torch.float64) if zero else (
            left.double()@right.double()).reshape(8,length,end)
        reference = reference.masked_fill_(~mask,-float('inf')).softmax(-1)
        checks = {name:metrics.metric(torch,value,reference) for name,value in (
            ('native_probability_FP64',expected[2]),('cached_probability_FP64',candidate[2]))}
        passed = all(export_bits+cached_bits) and all(m['finite'] and m['relative_L2'] <= .005
            and m['max_representation_excess_over_RMS'] <= .02 and m['significant_outlier_count'] == 0
            for m in checks.values())
        del expected,exported,candidate,reference
        control = timing.timed(torch,lambda:native.pack(logits,start,length,True))
        cached = timing.timed(torch,lambda:backend.cached(logits,statistics,start,length,True))
        report['cases'].append(dict(KV_head=head,query_start=start,query_length=length,classes=end,
            zero_logits=zero,all_export_high_low_probability_bytes_equal=export_bits,
            all_cached_high_low_probability_bytes_equal=cached_bits,comparisons=checks,
            timing=dict(native=control,cached=cached),speedup=control['median_seconds']/cached['median_seconds'],
            passed=passed))
        publish()
        assert passed, 'Native export/cached probability byte or fixed FP64 gate failed'
        del logits,statistics,mask
    signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    run(base.read(args.plan),args.output)
