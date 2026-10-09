"""Prepared-only six-rank original-axis packed gather → BF16 decode → native GEMM."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import struct
import threading
import time

N, K, WORLD = 21504, 5376, 6
ROWS = N // WORLD
Q_BYTES = ROWS * (K // 8) * 4
S_BYTES = ROWS * (K // 32) * 2
ROOT = Path(__file__).resolve().parents[3]
STEM = 'model.language_model.layers.4.mlp.gate_proj'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def require(ok, text):
    if not ok:
        raise ValueError(text)


def main(args):
    plan = json.loads(args.plan.read_text())
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Sealed source/fixture changed: ' + path)
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0,
                          'decision': plan['decision'], 'cost': plan['cost']}))
        return
    rank = int(os.environ['LOCAL_RANK'])
    uuids = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    require(int(os.environ['WORLD_SIZE']) == WORLD and uuids == plan['UUIDs'], 'Six-rank physical UUID order changed')
    cores = sorted(os.sched_getaffinity(0))
    require(len(cores) == 24, 'Reserve24CPU cores for six4-thread ranks')
    os.sched_setaffinity(0, cores[rank * 4:(rank + 1) * 4])
    import pynvml as nvml
    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByUUID(uuids[rank])
    baseline = nvml.nvmlDeviceGetMemoryInfo(handle).used
    begun = time.monotonic()
    stop = threading.Event()
    peaks = {'added_NVML_bytes': 0, 'RSS_bytes': 0}
    def guard():
        while not stop.wait(.03):
            peaks['added_NVML_bytes'] = max(peaks['added_NVML_bytes'], nvml.nvmlDeviceGetMemoryInfo(handle).used - baseline)
            rss = int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmRSS:'))) * 1024
            peaks['RSS_bytes'] = max(peaks['RSS_bytes'], rss)
            if peaks['added_NVML_bytes'] > 4 * 2**30 or rss > 8 * 2**30 or time.monotonic() - begun > 75:
                os._exit(86)
    monitor = threading.Thread(target=guard, daemon=True); monitor.start()
    import torch
    import torch.distributed as dist
    from safetensors import safe_open
    from safetensors.torch import save_file
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    import sft31_w4_input_vjp_v1 as prototype
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    torch.cuda.set_per_process_memory_fraction(2 * 2**30 / torch.cuda.get_device_properties(device).total_memory, rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    report = {'status': 'started', 'rank': rank, 'UUID': uuids[rank], 'diagnostic_timing': True,
              'source_sha256': plan['source_sha256'], 'plan_sha256': sha(args.plan),
              'scope': 'One actual frozen gate weight and common captured upstreams; resident local shards, one collective per arm, no FSDP/autograd/model integration.',
              'cases': {}, 'whole_training_speedup': None, 'physical_PCIe_GB_s': None,
              'training_quality': 'unmeasured', 'absolute_accuracy_gate': 'Prior GPU2 sampled1.5ULP budget failed identically for native/custom dot; unchanged. No repeatedFP64 or new absolute qualification.'}
    args.output.mkdir(parents=True, exist_ok=True)
    initialized = False
    try:
        dist.init_process_group('nccl', timeout=timedelta(seconds=75), device_id=device)
        initialized = True
        checkpoint = Path(plan['checkpoint_identity']['path'])
        st = checkpoint.stat()
        require([st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns] == plan['checkpoint_identity']['stat'], 'Checkpoint stat changed')
        with checkpoint.open('rb') as stream:
            header = stream.read(struct.unpack('<Q', stream.read(8))[0])
        require(hashlib.sha256(header).hexdigest() == plan['checkpoint_identity']['header_sha256'], 'Checkpoint header changed')
        cold = time.perf_counter()
        scheme = QuantizationConfig.model_validate(json.loads(checkpoint.with_name('config.json').read_text())['quantization_config']).config_groups['group_0']
        with safe_open(checkpoint, framework='pt', device='cpu') as reader:
            state = {key: reader.get_tensor(STEM + '.' + key) for key in ('weight_packed', 'weight_scale', 'weight_shape')}
        represented = PackedQuantizationCompressor.decompress(state, scheme)['weight'].to(torch.bfloat16).contiguous()
        tensor_sha = lambda value: hashlib.sha256(memoryview(value.detach().cpu().contiguous().view(torch.uint8).numpy()).cast('B')).hexdigest()
        require(tensor_sha(represented) == plan['represented_weight_sha256'], 'Original represented BF16 weight changed')
        report['cold_CPU_weight_read_decompress_seconds'] = time.perf_counter() - cold
        require(tuple(state['weight_packed'].shape) == (N, K // 8)
                and tuple(state['weight_scale'].shape) == (N, K // 32), 'Original q/scales orientation changed')
        first, last = rank * ROWS, (rank + 1) * ROWS
        cold = time.perf_counter()
        dense_shard = represented[first:last].to(device)
        q_shard = state['weight_packed'][first:last].to(device)
        s_shard = state['weight_scale'][first:last].to(device)
        local_packed = torch.cat([q_shard.view(torch.uint8).flatten(), s_shard.view(torch.uint8).flatten()])
        del q_shard, s_shard
        torch.cuda.synchronize()
        report['cold_all_local_shard_upload_pack_seconds'] = time.perf_counter() - cold
        data_gathers = []
        def gather(output, shard, mode):
            data_gathers.append({'mode': mode, 'dtype': str(shard.dtype),
                                 'input_bytes': shard.numel() * shard.element_size(),
                                 'output_bytes': output.numel() * output.element_size()})
            dist.all_gather_into_tensor(output, shard)
        def materialize(mode):
            if mode == 'dense':
                weight = torch.empty((N, K), dtype=torch.bfloat16, device=device)
                gather(weight, dense_shard, mode)
                return weight
            raw = torch.empty((WORLD * (Q_BYTES + S_BYTES),), dtype=torch.uint8, device=device)
            gather(raw, local_packed, mode)
            rows = raw.reshape(WORLD, Q_BYTES + S_BYTES)
            q = torch.cat([rows[i, :Q_BYTES].view(torch.int32).reshape(ROWS, K // 8) for i in range(WORLD)])
            scales = torch.cat([rows[i, Q_BYTES:].view(torch.bfloat16).reshape(ROWS, K // 32) for i in range(WORLD)])
            return prototype.decode_weight(q, scales)
        cold = time.perf_counter()
        for mode in ('dense', 'packed_decode_native'):
            weight = materialize(mode); torch.cuda.synchronize()
            require(tensor_sha(weight) == plan['represented_weight_sha256'], 'Gather/decode weight bytes changed: ' + mode)
            del weight
        report['represented_weight_sha256'] = plan['represented_weight_sha256']
        report['gather_decode_weight_bytes_exact'] = True
        report['cold_weight_verification_compile_collectives_seconds'] = time.perf_counter() - cold
        require(time.monotonic() - begun < 65, 'Too little bounded time after setup')
        for case, chunk_rows in [('T1024', [1024]), ('T2047', [1024, 1023])]:
            with safe_open(plan['fixture_path'], framework='pt', device='cpu') as reader:
                incoming = reader.get_tensor(case + '.gO').to(device)
                recorded = reader.get_tensor(case + '.gI')
            require(tuple(incoming.shape) == (sum(chunk_rows), N), 'Captured chunk geometry changed')
            pieces = incoming.split(1024, dim=0)
            timings, saved = [], {}
            def operation(mode):
                events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                gathers_before = len(data_gathers)
                wall = time.perf_counter(); events[0].record()
                if mode == 'dense':
                    weight = torch.empty((N, K), dtype=torch.bfloat16, device=device)
                    gather(weight, dense_shard, mode); events[1].record(); events[2].record()
                else:
                    raw = torch.empty((WORLD * (Q_BYTES + S_BYTES),), dtype=torch.uint8, device=device)
                    gather(raw, local_packed, mode); events[1].record()
                    rows = raw.reshape(WORLD, Q_BYTES + S_BYTES)
                    q = torch.cat([rows[i, :Q_BYTES].view(torch.int32).reshape(ROWS, K // 8) for i in range(WORLD)])
                    scales = torch.cat([rows[i, Q_BYTES:].view(torch.bfloat16).reshape(ROWS, K // 32) for i in range(WORLD)])
                    weight = prototype.decode_weight(q, scales); events[2].record()
                # Match the native backward's reverse chunk visitation and original GEMM geometry.
                values = [part.matmul(weight) for part in reversed(pieces)]
                events[3].record(); torch.cuda.synchronize()
                spans = {'mode': mode, 'synchronized_total_wall_seconds': time.perf_counter() - wall,
                         'CUDA_total_seconds': events[0].elapsed_time(events[3]) / 1000,
                         'gather_stream_seconds_including_wait': events[0].elapsed_time(events[1]) / 1000,
                         'unpack_decode_stream_seconds': events[1].elapsed_time(events[2]) / 1000,
                         'native_all_chunks_stream_seconds': events[2].elapsed_time(events[3]) / 1000,
                         'actual_gather_calls': len(data_gathers) - gathers_before,
                         'logical_gather_output_bytes': N * K * 2 if mode == 'dense' else WORLD * (Q_BYTES + S_BYTES)}
                # Reassembly/exports/verification are outside timed scope for both arms.
                require(spans['actual_gather_calls'] == 1, 'Expected one actual weight-data collective per arm')
                output = torch.cat(list(reversed(values)), dim=0)
                return output, spans
            for mode in ('dense', 'packed_decode_native'):
                dist.barrier(); torch.cuda.synchronize()
                value, _ = operation(mode); saved[mode] = value.cpu(); del value
            require(torch.equal(saved['dense'].view(torch.uint8), saved['packed_decode_native'].view(torch.uint8)), 'Same representedW/native GEMM outputs changed')
            numerical = {'fresh_arms_byte_exact': True, 'dense_vs_recorded_byte_exact': torch.equal(saved['dense'].view(torch.uint8), recorded.view(torch.uint8)),
                         'fresh_vs_recorded_mismatch_elements': int((saved['dense'] != recorded).sum()),
                         'fresh_vs_recorded_max_abs': float((saved['dense'].float() - recorded.float()).abs().max()),
                         'finite': bool(torch.isfinite(saved['dense']).all())}
            require(numerical['finite'], 'Nonfinite represented native output')
            for mode in ('dense', 'packed_decode_native', 'packed_decode_native', 'dense'):
                dist.barrier(); torch.cuda.synchronize()
                value, spans = operation(mode); del value
                timings.append(spans)
                require(time.monotonic() - begun < 70, 'Bounded worker deadline before next ABBA arm')
            arrays = args.output / f'rank{rank}.{case}.safetensors'
            save_file({**saved, 'recorded': recorded}, str(arrays))
            gathered = [None] * WORLD
            dist.all_gather_object(gathered, timings)
            maximum = [{'mode': row['mode'], 'maximum_rank_wall_seconds': max(gathered[r][i]['synchronized_total_wall_seconds'] for r in range(WORLD)),
                        'maximum_rank_CUDA_seconds': max(gathered[r][i]['CUDA_total_seconds'] for r in range(WORLD))} for i, row in enumerate(timings)]
            report['cases'][case] = {'chunk_rows': chunk_rows, 'numerics': numerical,
                                    'rank_ABBA_timings': timings, 'maximum_rank_ABBA': maximum,
                                    'arrays_path': str(arrays), 'arrays_sha256': sha(arrays)}
            del incoming, recorded, saved
        report.update(status='component_complete', device=torch.cuda.get_device_name(device),
                      torch=torch.__version__, torch_git=torch.version.git_version, cuda=torch.version.cuda,
                      allocator_peak_bytes=torch.cuda.max_memory_allocated(), worker_wall_seconds=time.monotonic() - begun,
                      CPU_affinity=sorted(os.sched_getaffinity(0)), peaks=peaks,
                      BF16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                      weight_data_gather_ledger=data_gathers,
                      raw_collective_payload='Logical gathered output bytes; no PCIe/wire or fullSFT claim')
        dist.barrier(); dist.destroy_process_group(); initialized = False
    except BaseException as error:
        report.update(status='failed_component', error=repr(error), peaks=peaks)
        raise
    finally:
        stop.set(); monitor.join(timeout=1); nvml.nvmlShutdown()
        with (args.output / f'rank{rank}.report.json').open('x') as stream:
            json.dump(report, stream, indent=2); stream.write('\n')
        if initialized:
            dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    require(not args.run or args.output is not None, 'Fresh output required for admitted run')
    main(args)
