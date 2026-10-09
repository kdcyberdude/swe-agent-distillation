"""Stream retained FSDP collective metadata; derive exact BF16 dependency bytes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import struct
import time

import ijson

ROOT = Path(__file__).resolve().parents[3]
PROFILE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_cpu_rank4_update1_profile_entry_v1_r1'
TRACE = PROFILE / 'worker/rank4.trace.json'
CHECKPOINT = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def padded_bytes(shape):
    return math.ceil(shape[0] / 6) * 6 * math.prod(shape[1:]) * 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {24, 25})
    began = time.monotonic()
    with CHECKPOINT.open('rb') as stream:
        header_raw = stream.read(struct.unpack('<Q', stream.read(8))[0])
    header = json.loads(header_raw)
    annotations, comms, kernels, phases, nccl_launches = [], [], [], [], {}
    counts = Counter()
    with TRACE.open('rb') as stream:
        for e in ijson.items(stream, 'traceEvents.item', use_float=True):
            name = e.get('name', '')
            if e.get('ph') != 'X':
                continue
            counts[e.get('cat', '')] += 1
            if name.startswith('FSDP::all_gather ('):
                annotations.append(e)
            elif name == 'record_param_comms':
                if e.get('args', {}).get('Collective name') == '_allgather_base':
                    comms.append(e)
            elif e.get('cat') == 'kernel' and 'nccl' in name.lower() and 'AllGather' in name:
                kernels.append(e)
            elif name in ('SFT/forward', 'SFT/backward'):
                phases.append(e)
            elif name == 'nccl:_all_gather_base':
                nccl_launches[e['args']['External id']] = e
            if sum(counts.values()) % 10000 == 0:
                assert time.monotonic() - began < 100
                assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 1024**3
    rows = []
    for comm in comms:
        start = comm['ts']
        owners = [a for a in annotations if a['pid'] == comm['pid'] and a['tid'] == comm['tid']
                  and a['ts'] <= start < a['ts'] + a['dur']]
        owner = min(owners, key=lambda a: a['dur']) if owners else None
        layer = int(re.search(r'layers\.(\d+)', owner['name']).group(1)) if owner and 'layers.' in owner['name'] else None
        phase = next((p['name'] for p in phases if p['ts'] <= start <= p['ts'] + p['dur']), 'outside selected phase')
        metadata = comm['args']
        assert metadata['dtype'] == 'BFloat16' and metadata['Rank'] == 4 and metadata['Group size'] == 6
        launches = [l for l in nccl_launches.values() if l['pid'] == comm['pid'] and l['tid'] == comm['tid']
                    and start <= l['ts'] < start + comm['dur']]
        launch_ids = {l['args']['External id'] for l in launches}
        matched = [k for k in kernels if k.get('args', {}).get('Seq') == metadata['Seq']
                   and k.get('args', {}).get('Comms Id') == metadata['Comms Id']
                   and k.get('args', {}).get('Process Group Name') == metadata['Process Group Name']]
        assert len(matched) == 1 and matched[0]['args']['Out msg nelems'] == metadata['Out msg nelems']
        rows.append({'phase': phase, 'layer': layer, 'FSDP_owner': owner['name'] if owner else None,
            'sequence': metadata['Seq'], 'host_ts_us': start, 'host_duration_us': comm['dur'],
            'input_bytes': metadata['In msg nelems'] * 2, 'output_bytes': metadata['Out msg nelems'] * 2,
            'GPU_kernels': [{k: g.get(k) for k in ('name', 'ts', 'dur', 'args')} for g in matched],
            'raw_record_param_comms': comm})
    layers = []
    for index in range(60):
        prefix = f'model.language_model.layers.{index}.'
        projection_rows, norm_rows, lora_rows = [], [], []
        for name, value in header.items():
            if not name.startswith(prefix):
                continue
            if name.endswith('.weight_packed'):
                n, packed_k = value['shape']
                shape = [n, packed_k * 8]
                projection_rows.append({'stem': name.removesuffix('.weight_packed'), 'shape': shape,
                    'BF16_bytes': math.prod(shape) * 2, 'all_gather_padded_bytes': padded_bytes(shape),
                    'forward_value_used_by_native_base': False, 'BF16_input_VJP_required_if_input_requires_grad': True})
            elif name.endswith('.weight'):
                assert value['dtype'] == 'BF16'
                norm_rows.append({'name': name, 'shape': value['shape'], 'BF16_bytes': math.prod(value['shape']) * 2,
                                  'all_gather_padded_bytes': padded_bytes(value['shape']), 'forward_value_required': True})
        for projection in projection_rows:
            if projection['stem'].endswith(('q_proj', 'v_proj')):
                n, k = projection['shape']
                for label, shape in [('lora_A', [32, k]), ('lora_B', [n, 32])]:
                    lora_rows.append({'name': projection['stem'] + '.' + label + '.weight', 'shape': shape,
                                     'BF16_bytes': math.prod(shape) * 2, 'all_gather_padded_bytes': padded_bytes(shape),
                                     'trainable': True, 'forward_and_backward_values_required': True})
        sums = {kind: sum(r['all_gather_padded_bytes'] for r in items)
                for kind, items in [('frozen_native_projection', projection_rows), ('frozen_norms', norm_rows), ('trainable_LoRA', lora_rows)]}
        expected = sum(sums.values())
        actual = [r for r in rows if r['layer'] == index]
        assert len(actual) == 2 and {r['phase'] for r in actual} == {'SFT/forward', 'SFT/backward'}
        assert all(r['output_bytes'] == expected and r['input_bytes'] * 6 == expected for r in actual), (index, expected, actual)
        layers.append({'layer': index, 'kind': 'local' if len(projection_rows) == 7 else 'global',
            'projection_parameters': projection_rows, 'norm_parameters': norm_rows, 'LoRA_parameters': lora_rows,
            'padded_all_gather_bytes_by_dependency': sums, 'padded_output_bytes_per_all_gather': expected,
            'observed_gathers': actual})
    sums = {kind: sum(layer['padded_all_gather_bytes_by_dependency'][kind] for layer in layers)
            for kind in ['frozen_native_projection', 'frozen_norms', 'trainable_LoRA']}
    assert len(comms) == 121 and len(kernels) == 121
    assert sum(len(layer['projection_parameters']) for layer in layers) == 410
    summary = {'recorded_layer_all_gather_count': 120, 'recorded_root_all_gather_count': 1,
        'all_gather_output_bytes_per_layer_pass': sum(sums.values()), 'dependency_output_bytes_per_layer_pass': sums,
        'frozen_projection_fraction_of_layer_all_gather': sums['frozen_native_projection'] / sum(sums.values()),
        'observed_all_gather_output_buffer_bytes_all121': sum(r['output_bytes'] for r in rows),
        'observed_all_gather_input_buffer_bytes_all121': sum(r['input_bytes'] for r in rows),
        'kernel_count': len(kernels), 'summed_all_gather_kernel_seconds': sum(k['dur'] for k in kernels) / 1e6,
        'by_phase': {phase: {'count': sum(r['phase'] == phase for r in rows),
                            'output_buffer_bytes': sum(r['output_bytes'] for r in rows if r['phase'] == phase)}
                     for phase in sorted({r['phase'] for r in rows})}}
    report = {'schema': 'sft31_fsdp_dense_dependency_bytes_v2', 'status': 'PASS', 'profile_rank': 4,
        'trace_path': str(TRACE), 'trace_sha256': sha(TRACE), 'checkpoint_header_sha256': hashlib.sha256(header_raw).hexdigest(),
        'checkpoint_full_digest': None, 'summary': summary, 'layers': layers, 'root_gathers': [r for r in rows if r['layer'] is None],
        'source_sha256': sha(Path(__file__)), 'CPU_affinity': sorted(os.sched_getaffinity(0)),
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'limitations': ['Communication records are actual BF16 input/output logical collective buffer sizes, including FSDP dim0 padding. They are not measured physical PCIe/DRAM/NVLink wire bytes.',
            'Kernel durations include possible peer wait/protocol work and overlap; their sum is not removable step time or bandwidth.',
            'Forward_value_unused refers specifically to native frozen projection weight data, not the norm/LoRA tensors or ownership/backward saved-tensor contract.',
            'Each kernel maps to its recorded host collective by Seq/Comms Id/process group; external-id nesting alone was insufficient in v1.',
            'The trace predates eliminated prepared CPU mirrors and the new host layout cache; current all-gather timing remains unmeasured.']}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(args.output.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
