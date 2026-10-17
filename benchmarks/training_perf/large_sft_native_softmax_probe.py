"""Full-coordinate native probability/pack byte screen on actual global logits."""
import argparse
import os
from pathlib import Path
import signal
import statistics
import time

try:
    from . import large_sft_native_softmax_pack as fused
    from . import large_sft_capture_oracle_probe as raw
    from . import large_sft_joined_pack_attention as packed
except ImportError:
    import large_sft_native_softmax_pack as fused
    import large_sft_capture_oracle_probe as raw
    import large_sft_joined_pack_attention as packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = raw.json.loads(args.plan.read_text())
    for path,digest in plan['source_sha256'].items():assert raw.numeric.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    gpu = plan['physical_gpu'];assert gpu in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[gpu]
    assert not args.output.exists();args.output.mkdir(parents=True)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('240second screen bound')))
    signal.alarm(240)
    begin = time.monotonic()
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    flags = torch.backends.cuda.matmul
    flags.allow_tf32 = flags.allow_bf16_reduced_precision_reduction = flags.allow_fp16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[gpu].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(12*2**30/props.total_memory)
    manifest,(window,total,kv),evidence,initial = raw.load_diagnostic_metadata(Path(plan['diagnostic_job']),59)
    assert window is None and total == 32212 and kv == 4
    values = []
    for name in ('Q','K'):
        meta = manifest['tensors'][name];cpu = load_file(meta['path'])[name]
        values.append(raw.rebuild(torch,cpu,meta,'cuda'));del cpu
    q,k = values
    backend = fused.bind(torch,plan['upstream'],plan['license'],plan['build_directory'])
    report = dict(schema='large_sft_native_softmax_pack_screen_v1',physical_gpu=gpu,
        source_sha256=plan['source_sha256'],evidence_sha256=evidence,
        required_gate='Every actual sampled-plane FP32 probability and both BF16 pack tensors bitwise equal native',
        MFU_qualification=False,training_quality_qualified=False,cases=[])
    for end in (12288,16384,24576,32212):
        start = (end-1)//256*256;length = end-start
        logits = torch.mm(q[0,:8,start:end].reshape(8*length,512),k[0,0,:end].T,
            out_dtype=torch.float32).reshape(8,length,end)
        mask = torch.arange(end,device='cuda')[None,:] <= torch.arange(start,end,device='cuda')[:,None]
        high,low,probability = backend.pack(logits,start,length,True)
        expected = logits.masked_fill(~mask,-float('inf')).softmax(-1)
        eh,el = packed.probability_pack(torch,expected)
        same = [bool(torch.equal(a.view(dtype),b.view(dtype))) for a,b,dtype in (
            (probability,expected,torch.int32),(high,eh,torch.int16),(low,el,torch.int16))]
        row = dict(query_start=start,query_length=length,classes=end,elements=logits.numel(),
            FP32_probability_bytes_equal=same[0],BF16_high_bytes_equal=same[1],BF16_low_bytes_equal=same[2],
            max_FP32_difference=float((probability-expected).abs().max()),passed=all(same))
        del high,low,probability,expected,eh,el
        def control():
            p = logits.masked_fill_(~mask,-float('inf')).softmax(-1)
            return packed.probability_pack(torch,p)
        def candidate():return backend.pack(logits,start,length,False)
        times = {}
        for name,call in [('native_mask_softmax_pack',control),('fused',candidate)]:
            value = call();del value;torch.cuda.synchronize()
            samples = []
            for _ in range(5):
                first,last = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                first.record();value = call();last.record();last.synchronize();del value
                samples.append(first.elapsed_time(last)/1000)
            times[name] = dict(samples=samples,median_seconds=statistics.median(samples))
        row['timing'] = times
        row['speedup'] = times['native_mask_softmax_pack']['median_seconds']/times['fused']['median_seconds']
        report['cases'].append(row)
        report.update(passed=all(x['passed'] for x in report['cases']),seconds=time.monotonic()-begin,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        (args.output/'result.json').write_text(raw.json.dumps(report,indent=2)+'\n')
        del logits,mask
    signal.alarm(0)


if __name__ == '__main__':main()
