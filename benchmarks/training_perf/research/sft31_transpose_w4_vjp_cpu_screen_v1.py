"""Read-only actual group32 scale-axis / represented-weight transpose screen."""
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import time

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    os.sched_setaffinity(0, {28, 29})
    started = time.monotonic()
    import torch
    from safetensors import safe_open
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationConfig
    torch.set_num_threads(2)
    config = json.loads((BASE / 'config.json').read_text())
    scheme = QuantizationConfig.model_validate(config['quantization_config']).config_groups['group_0']
    assert scheme.weights.num_bits == 4 and scheme.weights.group_size == 32 and scheme.weights.symmetric
    checkpoint = BASE / 'model.safetensors'
    st = checkpoint.stat()
    identity = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]
    assert identity == [66308, 64768465, 23265352448, 1780676363000000000]
    with checkpoint.open('rb') as stream:
        header_bytes = stream.read(struct.unpack('<Q', stream.read(8))[0])
    header_sha = hashlib.sha256(header_bytes).hexdigest()
    assert header_sha == '0392b8c3545a7c76e89e79aff4e82be9c4327a07ec21d40c66e5b5405eb2adcd'
    header = json.loads(header_bytes)
    stems = ['model.language_model.layers.4.mlp.gate_proj',
             'model.language_model.layers.4.mlp.up_proj',
             'model.language_model.layers.4.mlp.down_proj',
             'model.language_model.layers.4.self_attn.q_proj',
             'model.language_model.layers.5.self_attn.q_proj']
    cases = []
    witnesses = []
    bytes_read = 0
    with safe_open(checkpoint, framework='pt', device='cpu') as reader:
        for stem in stems:
            n, kp = header[stem + '.weight_packed']['shape']
            k = kp * 8
            assert header[stem + '.weight_scale']['shape'] == [n, k // 32]
            assert header[stem + '.weight_scale']['dtype'] == 'BF16'
            counts = []
            for row in sorted({0, 32, (n // 2) // 32 * 32, n - 32}):
                for col in sorted({0, 32, (k // 2) // 32 * 32, k - 32}):
                    packed = reader.get_slice(stem + '.weight_packed')[row:row + 32, col // 8:col // 8 + 4]
                    scales = reader.get_slice(stem + '.weight_scale')[row:row + 32, col // 32:col // 32 + 1]
                    bytes_read += packed.numel() * packed.element_size() + scales.numel() * scales.element_size()
                    state = {'weight_packed': packed, 'weight_scale': scales,
                             'weight_shape': torch.tensor([32, 32], dtype=torch.int64)}
                    represented = PackedQuantizationCompressor.decompress(state, scheme)['weight'].to(torch.bfloat16)
                    integer = torch.stack([((packed >> (4 * shift)) & 15) - 8 for shift in range(8)], dim=-1).reshape(32, 32)
                    manual = (integer * scales).to(torch.bfloat16)
                    assert torch.equal(represented.view(torch.uint8), manual.view(torch.uint8))
                    # For a transposed group32 column, one scale ×16 integer codes
                    # can represent at most16 distinct BF16 values, even after rounding.
                    unique = [torch.unique(represented[:, j]).numel() for j in range(32)]
                    counts.append({'row_start': row, 'K_start': col,
                                   'scale_unique_in_32_original_rows': torch.unique(scales).numel(),
                                   'transposed_columns_with_more_than_16_distinct_values': sum(v > 16 for v in unique),
                                   'maximum_distinct_values': max(unique)})
                    if max(unique) > 16 and not any(w['stem'] == stem for w in witnesses):
                        j = unique.index(max(unique))
                        witnesses.append({'stem': stem, 'original_rows': [row, row + 32],
                            'original_K': col + j, 'represented_unique_values': unique[j],
                            'signed_int4_codes': integer[:, j].tolist(),
                            'original_scale_BF16_bits': scales.flatten().view(torch.int16).tolist(),
                            'represented_weight_BF16_bits': represented[:, j].contiguous().view(torch.int16).tolist(),
                            'represented_weight_values': represented[:, j].float().tolist()})
            cases.append({'stem': stem, 'dense_shape': [n, k], 'scale_shape': [n, k // 32],
                          'sampled_blocks': counts})
    now = checkpoint.stat()
    assert [now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns] == identity
    assert not torch.cuda.is_initialized()
    paths = [Path(__file__), BASE / 'config.json',
        ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py',
        ROOT / 'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/compressors/pack_quantized/base.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/compressors/pack_quantized/helpers.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/quantization/lifecycle/forward.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/marlin_utils.py']
    result = {'status': 'CPU_represented_weight_screen_complete', 'GPU_calls': 0,
        'checkpoint_identity': {'stat': identity, 'header_sha256': header_sha, 'full_weight_sha256': None},
        'read_only_payload_bytes': bytes_read, 'cases': cases, 'witnesses': witnesses,
        'observation': 'Actual transposed group32 columns contain more than16 represented BF16 values; a single new-column scale with16 int4 codes cannot represent them exactly. Existing group32 scale axis varies along the new reduction dimension.',
        'decision': 'Reject mere packed transpose or ordinary group32 Marlin reuse as a lossless dense-BF16 VJP replacement. Consider a custom orientation-aware dequantize-to-BF16 then tensorcore multiply; prove represented weights first and assess GPU cost before full SFT.',
        'scope': 'Sampled actual checkpoint blocks and algebraic representability constraint; no GPU timing, full-weight enumeration, wholegradient or training-quality claim.',
        'source_sha256': {str(p): sha(p) for p in paths},
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'math_threads': 2,
        'CPU_RSS_peak_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'wall_seconds': time.monotonic() - started}
    assert result['CPU_RSS_peak_bytes'] <= 2 * 2**30 and result['wall_seconds'] < 110
    with Path(__file__).with_name('sft31-transpose-w4-input-vjp-cpu-screen-v1.json').open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps({'witnesses': len(witnesses), 'sampled_blocks': sum(len(c['sampled_blocks']) for c in cases), 'payload_bytes': bytes_read, 'wall_seconds': result['wall_seconds']}))


if __name__ == '__main__':
    main()
