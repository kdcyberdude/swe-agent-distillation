"""Bounded lossless ANS storage/latency screen on retained real activations.

The codec is isolated from the training environment. Compact retained bytes,
temporary maximum-capacity buffers and CUDA-device memory are distinct. This
operation probe does not implement a cache or earn useful SFT work.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import statistics
import sys
import time


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def validate(plan):
    assert plan['physical_gpus'] == [3, 0] and len(plan['GPU_UUIDs']) == 6
    assert plan['worker_seconds'] == 180 and plan['host_bound_GiB'] == 12
    assert plan['GPU_bound_GiB'] == 6 and plan['repetitions'] == 5
    assert plan['updates'] == 0 and plan['nvcomp_version'] == '6.0.0.12'
    assert [row['rows'] for row in plan['cases']] == [1024, 1024, 468]
    assert all(set(row) == {'rows', 'gate_up', 'down'} for row in plan['cases'])
    return plan


def write(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


def codec_identity(module, plan):
    directory = Path(plan['codec_directory']).resolve()
    assert Path(module.__file__).resolve().is_relative_to(directory)
    metadata = list(directory.glob('nvidia_nvcomp_cu13-*.dist-info'))
    assert len(metadata) == 1
    version = importlib.metadata.Distribution.at(metadata[0]).version
    assert version == plan['nvcomp_version']
    return dict(nvcomp_version=version, nvcomp_binary_version=module.__version__)


def logical_bytes(torch, buffer):
    # Use the CUDA array interface explicitly. This nvCOMP build can export a
    # different pointer/extent through DLPack after resizing compressed output.
    view = torch.as_tensor(buffer).view(torch.uint8).reshape(-1)
    logical = buffer.size*buffer.item_size
    pointer = buffer.__cuda_array_interface__['data'][0]
    assert view.data_ptr() == pointer and 0 < logical <= view.numel()
    assert logical == buffer.buffer_size
    return view[:logical], view.numel()


def run(plan, output):
    import torch
    from safetensors import safe_open
    try:
        from . import large_sft_lossless_boundary as native
    except ImportError:
        import large_sft_lossless_boundary as native
    assert not torch.cuda.is_initialized()
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == plan['GPU_UUIDs']
    sys.path.insert(0, plan['codec_directory'])
    from nvidia import nvcomp
    identity = codec_identity(nvcomp, plan)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('180s ANS screen')))
    signal.alarm(plan['worker_seconds'])
    output.mkdir(parents=True, exist_ok=True)
    report = dict(schema='large_sft_lossless_ANS_operation_v1', complete=False,
        **identity, nvcomp_CUDA_version=nvcomp.__cuda_version__,
        torch_version=torch.__version__, scope=__doc__, records=[], all_word_controls=[],
        actual_SFT_FLOPs_credited=0, cache_implemented=False, MFU_qualified=False,
        training_quality_qualified=False, full_model_memory_admitted=False)
    write(output/'result.json', report)

    def measure(function, device):
        for _ in range(2):
            warm = function()
            torch.cuda.synchronize(device)
            del warm
        rows = []
        result = None
        for _ in range(plan['repetitions']):
            torch.cuda.synchronize(device)
            first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            began = time.perf_counter()
            first.record()
            result = function()
            last.record()
            last.synchronize()
            rows.append(dict(wall_seconds=time.perf_counter()-began,
                CUDA_seconds=first.elapsed_time(last)/1000))
            # Batch views do not own their backing buffer. The caller keeps
            # each result's parent alive until its last consumer completes.
        return result, dict(samples=rows,
            median_wall_seconds=statistics.median(row['wall_seconds'] for row in rows),
            median_CUDA_seconds=statistics.median(row['CUDA_seconds'] for row in rows))

    for card in plan['physical_gpus']:
        torch.cuda.set_device(card)
        device = torch.device('cuda', card)
        props = torch.cuda.get_device_properties(card)
        assert str(props.uuid).removeprefix('GPU-') == plan['GPU_UUIDs'][card].removeprefix('GPU-')
        torch.cuda.set_per_process_memory_fraction(6*2**30/props.total_memory, card)
        stream = torch.cuda.current_stream(device).cuda_stream
        codec = nvcomp.Codec(algorithm='ANS', data_type='<f2', device_id=card, cuda_stream=stream)
        words = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
        source = nvcomp.as_array(words, cuda_stream=stream)
        config = codec.compression_config(words.numel()*2)
        encoded = codec.encode(source, compression_config=config)
        decoded = codec.decode(encoded, data_type='<i2',
            decompression_config=codec.decompression_config(config))
        actual = logical_bytes(torch, decoded)[0].view(torch.int16)
        torch.cuda.synchronize(card)
        assert torch.equal(actual, words), 'ANS changed a BF16 word or NaN payload'
        report['all_word_controls'].append(dict(physical_gpu=card, exact_words=65536,
            includes_all_NaN_payloads_and_signed_zero=True))
        write(output/'result.json', report)
        del words, source, config, encoded, decoded, actual, codec
        gc.collect()
        torch.cuda.synchronize(card)

        for case in plan['cases']:
            host = []
            for field in ('gate_up', 'down'):
                reference = case[field]
                assert sha(reference['path']) == reference['sha256']
                with safe_open(reference['path'], framework='pt', device='cpu') as file:
                    host.append(file.get_tensor('output'))
            joined, down = host
            assert joined.shape == (case['rows'], 43008) and down.shape == (case['rows'], 5376)
            assert joined.dtype == down.dtype == torch.bfloat16
            gate, up = joined.split(21504, dim=1)
            cpu = torch.cat([part.reshape(-1) for part in (gate, up, down)])
            value = cpu.to(device)
            version = value._version
            sizes = [case['rows']*width for width in (21504, 21504, 5376)]
            raw_bytes = value.numel()*2
            baseline, encode_timing = measure(lambda: native.encode(torch, value), device)
            restored, decode_timing = measure(lambda: native.decode(torch, *baseline), device)
            assert torch.equal(restored.view(torch.int16), value.view(torch.int16))
            baseline_bytes = baseline[0].numel()
            row = dict(physical_gpu=card, rows=case['rows'], inputs=case,
                raw_bytes=raw_bytes, native=dict(bytes=baseline_bytes,
                    encode=encode_timing, decode=decode_timing, exact_words=value.numel()), candidates=[])
            del restored, baseline

            for layout in ('whole', 'fields'):
                codec = nvcomp.Codec(algorithm='ANS', data_type='<f2', device_id=card, cuda_stream=stream)
                parts = [value] if layout == 'whole' else list(value.split(sizes))
                input_arrays = [nvcomp.as_array(part.view(torch.int16), cuda_stream=stream) for part in parts]
                source = input_arrays[0] if layout == 'whole' else nvcomp.as_arrays(input_arrays, cuda_stream=stream)
                cc = codec.compression_config([part.numel()*2 for part in parts] if layout == 'fields' else raw_bytes)
                dc = codec.decompression_config(cc)

                def encode():
                    encoded = codec.encode(source, compression_config=cc)
                    buffers = [encoded] if layout == 'whole' else [encoded[i] for i in range(3)]
                    exported = [logical_bytes(torch, buffer) for buffer in buffers]
                    views = [pair[0] for pair in exported]
                    extents = [dict(shape=list(buffer.shape), item_size=buffer.item_size,
                        size=buffer.size, buffer_size=buffer.buffer_size, capacity=buffer.capacity,
                        array_interface_view_bytes=pair[1]) for pair, buffer in zip(exported, buffers)]
                    return dict(buffers=[view.clone() for view in views],
                        original_exported_extent_bytes=sum(pair[1] for pair in exported),
                        native_array_extents=extents,
                        temporaries=(encoded, buffers, views))

                compact, timing_encode = measure(encode, device)
                # measure() joined the final clone event. The compact tensors
                # now own their bytes independently of the native batch.
                compact.pop('temporaries')
                packed_arrays = [nvcomp.as_array(buffer, cuda_stream=stream) for buffer in compact['buffers']]
                packed = packed_arrays[0] if layout == 'whole' else nvcomp.as_arrays(packed_arrays, cuda_stream=stream)

                def decode():
                    decoded = codec.decode(packed, data_type='<i2', decompression_config=dc)
                    buffers = [decoded] if layout == 'whole' else [decoded[i] for i in range(3)]
                    return dict(tensors=[logical_bytes(torch, buffer)[0].view(torch.int16) for buffer in buffers],
                        temporaries=(decoded, buffers))

                decoded, timing_decode = measure(decode, device)
                assert all(torch.equal(actual, expected.view(torch.int16)) for actual, expected in zip(decoded['tensors'], parts))
                retained = sum(buffer.numel() for buffer in compact['buffers'])
                free, total = torch.cuda.mem_get_info(device)
                row['candidates'].append(dict(layout=layout, exact_words=value.numel(),
                    compact_retained_bytes=retained, native_exported_extent_bytes=compact['original_exported_extent_bytes'],
                    native_array_extents=compact['native_array_extents'],
                    ratio_to_current_integer_codec=retained/baseline_bytes,
                    encode_including_compaction=timing_encode, decode=timing_decode,
                    global_device_used_bytes=total-free,
                    Torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(card),
                    Torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(card),
                    memory_scope='Torch cap excludes native nvCOMP allocations; queue GPU guard applies to total device use. Sampled CUDA memory is not a full transient allocator bound.'))
                assert value._version == version and torch.equal(value.cpu().view(torch.int16), cpu.view(torch.int16))
                del decoded, compact, packed, packed_arrays, codec, cc, dc, source, input_arrays, parts
                gc.collect()
                torch.cuda.synchronize(card)
            report['records'].append(row)
            write(output/'result.json', report)
            del value, cpu, host, joined, down, gate, up
            gc.collect()
            torch.cuda.synchronize(card)
    report.update(complete=True, passed=True)
    write(output/'result.json', report)
    signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = validate(json.loads(args.plan.read_text()))
    for path, digest in plan['source_sha256'].items():
        assert sha(path) == digest, path
    assert 'torch' not in sys.modules
    run(plan, args.output)


if __name__ == '__main__':
    main()
