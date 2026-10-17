"""Isolated byte roundtrip and transfer-cost screen; no model integration."""
import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import time

try:
    from . import large_sft_lossless_boundary as codec
    from . import large_sft_run as base
except ImportError:
    import large_sft_lossless_boundary as codec
    import large_sft_run as base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = base.read(args.plan)
    for path,digest in plan['source_sha256'].items():assert base.sha(path) == digest
    for path,digest in plan['input_sha256'].items():assert base.sha(path) == digest
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
    gpu = plan['physical_gpu']
    assert gpu in (2,5)
    os.environ['CUDA_VISIBLE_DEVICES'] = UUIDS[gpu]
    assert not args.output.exists()
    args.output.mkdir(parents=True)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('150second storage screen')))
    signal.alarm(150)
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-') == UUIDS[gpu].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory)
    initial_fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.utils.deterministic.fill_uninitialized_memory = False
    report = dict(schema='large_sft_lossless_boundary_probe_v1',physical_gpu=gpu,
        source_sha256=plan['source_sha256'],input_sha256=plan['input_sha256'],cases=[],
        actual_checkpoint_roots=False,model_integrated=False,MFU_qualified=False,training_quality_qualified=False)
    began = time.monotonic()
    def screen(name,value):
        version = value._version
        packed,metadata = codec.encode(torch,value)
        restored = codec.decode(torch,packed,metadata)
        equal = bool(torch.equal(value.view(torch.int16),restored.view(torch.int16)))
        row = dict(case=name,raw_bytes=value.numel()*2,packed_bytes=packed.numel(),metadata=metadata,
            all_BF16_bit_patterns_equal=equal,input_unmutated=value._version==version)
        row['stored_bytes_ratio'] = row['packed_bytes']/row['raw_bytes']
        del restored,packed
        def original():
            host = torch.empty_like(value,device='cpu',pin_memory=True)
            host.copy_(value,non_blocking=False)
            result = host.to(device=value.device,non_blocking=False)
            torch.cuda.synchronize()
            return result
        def compressed():
            encoded,meta = codec.encode(torch,value)
            host = torch.empty_like(encoded,device='cpu',pin_memory=True)
            host.copy_(encoded,non_blocking=False)
            del encoded
            device = host.to(device=value.device,non_blocking=False)
            result = codec.decode(torch,device,meta)
            torch.cuda.synchronize()
            return result
        timings = {}
        for label,call in [('original_pinned_copy_roundtrip',original),('compressed_pinned_copy_roundtrip',compressed)]:
            result = call()
            assert torch.equal(result.view(torch.int16),value.view(torch.int16))
            del result
            samples = []
            for _ in range(3):
                start = time.perf_counter()
                result = call()
                samples.append(time.perf_counter()-start)
                del result
            timings[label] = dict(samples=samples,median_seconds=statistics.median(samples))
        row['timings'] = timings
        row['passed'] = equal and row['input_unmutated']
        report['cases'].append(row)
        report.update(passed=all(x['passed'] for x in report['cases']),seconds=time.monotonic()-began,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated())
        base.write(args.output/'result.json',report)
    try:
        all_bits = torch.arange(65536,device='cuda',dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        screen('all65536_BF16_bit_patterns_including_NaNs',all_bits)
        screen('allzero_noescapes',torch.zeros_like(all_bits))
        torch.manual_seed(7)
        screen('shuffled_all65536_BF16_bit_patterns',all_bits[torch.randperm(65536,device='cuda')])
        del all_bits
        values = load_file(plan['activation_path'])
        value = values['inputs'].to(device='cuda')
        del values
        screen('actual_normalized_K_input_T32212_proxy',value)
        screen('actual_normalized_K_input_T32101_proxy',value[:,:32101].contiguous())
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = initial_fill
    signal.alarm(0)


if __name__ == '__main__':main()
