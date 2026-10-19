"""Prepare the fixed native global3D segment-count screen before any integration."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
PRIOR = HERE.parent/'long_decode_3d_2d_v81'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_global_decode_segments_v232')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    prior = read(BASE/'runs_long_decode_3d_2d_v81/readout.json')
    assert prior['all_numerical_controls_passed']
    assert all(row['native_over_2d'] < 1 for row in prior['cases'] if row['name'] == 'layers.14.self_attn.attn')
    write(HERE/'CPU_regression.json', dict(result='8 passed in0.12s',
        command='uv run --offline --no-project --python /usr/bin/python3 --with pytest python -B -m pytest -q benchmarks/training_perf/test_inference_adk_qat_decode_segments_probe.py',
        scope='Global512/batch64-or128/8Q1KV/scale1/softcap0 and fixed4/8/16/32 segment contract; rejects local attention, changed layout, unsupported segments and changed scaling. No CUDA or numerical result.'))
    write(HERE/'prospective_contract.json', dict(
        reason='The current V193 kernel trace assigns substantial kernel time to attention. '
            'V81 shows global2D slower than native16-segment3D on both architectures, so that rejected '
            'policy stays unchanged. This screen tests only native3D segmentation, using unchanged kernels '
            'and the same retained BF16 inputs/FP64 references, including real contexts through31485 tokens.',
        candidates='Native16 control and predeclared4/8/32 segments, batch64 and128. Original masks/scale1, '
            'BF16 Q/K/V and outputs, FP32 scratch and final reduction; no local-attention change.',
        cost='Two independently queued single-GPU diagnostics, physicalGPU0/SM120 orGPU2/SM89 UUID only; '
            '4CPU/22GiB Docker/24GiB queue RAM,15GiB GPU bound,240s whole job each; no model, HTTP or tasks.',
        cheaper_evidence='Eight CPU scope guards pass. Static source inspection cannot predict the '
            'segmentation/reduction balance or validate CUDA results. Reuse existing full-prefix FP64 '
            'targets and independent cache-page layout rather than generate new data or a full model run.',
        gate='Use original V31/V79 represented-BF16 budget: normalized RMS<=0.0078125 and maximum '
            'absolute error in excess of nearest-BF16 rounding floor<=0.0625 times reference RMS, '
            'plus candidate/native normalized RMS<=0.015625. Native16 must also pass. No budget change. '
            'Time the complete operation including final reduction in eager and CUDA-graph modes, '
            'ten warm and ten256MiB-evicted repetitions with alternating order. No operation-only '
            'result permits task-quality or MFU promotion.',
        prior_readout_sha256=sha(BASE/'runs_long_decode_3d_2d_v81/readout.json')))
    RUNTIME.mkdir(exist_ok=False)
    names = ['inference_adk_qat_decode_segments_probe.py', 'test_inference_adk_qat_decode_segments_probe.py',
        'inference_adk_qat_decode_probe.py', 'inference_adk_qat_attention_probe.py',
        'inference_adk_qat_projection_probe.py', 'inference_adk_qat_bf16_budget.py',
        'inference_adk_qat_numeric.py', 'gpu_queue.py']
    sources = [ROOT/'benchmarks/training_perf'/name for name in names]
    sources += [Path(__file__), HERE/'CPU_regression.json', HERE/'prospective_contract.json',
        BASE/'runs_long_decode_3d_2d_v81/readout.json',
        BASE/'runs_full_attention_capture_v77/manifest.json',
        BASE/'runs_full_prefix_FP64_v79/worker/represented_BF16/audit.json',
        HERE.parent/'native_attention_source_v222/receipt.json',
        HERE.parent/'native_uni_profile_v193/kernel_breakdown.json']
    pins = {str(path): sha(path) for path in sources}
    for gpu, arch in ((0, 'sm120'), (2, 'sm89')):
        original = read(PRIOR/f'{arch}_spec.json')
        spec = dict(gpu=gpu, capture=original['capture'], reference=original['reference'],
            work=str(RUNTIME/f'work_{arch}'), container=f'gemma-global-decode-segments-{arch}-v232', source_sha256=pins)
        write(HERE/f'{arch}_spec.json', spec)
        job = dict(label=f'adk-e2b-qat-global-decode-segments-{arch}-20261018-v232', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=240,
            max_gpu_memory_mib={str(gpu): 15360},
            command=[str(ROOT/'benchmarks/.venv/bin/python'),
                str(ROOT/'benchmarks/training_perf/inference_adk_qat_decode_segments_probe.py'),
                '--spec', str(HERE/f'{arch}_spec.json'), '--output', '{output}'],
            source_sha256=dict(pins), decision=read(HERE/'prospective_contract.json')['reason'])
        job['source_sha256'][str(HERE/f'{arch}_spec.json')] = sha(HERE/f'{arch}_spec.json')
        write(HERE/f'{arch}_job.json', job)
        print(job['label'])
