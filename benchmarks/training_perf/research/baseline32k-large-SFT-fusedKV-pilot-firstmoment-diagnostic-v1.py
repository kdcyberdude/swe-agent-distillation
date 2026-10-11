"""Default-off retained BF16 first-moment/sign diagnostic; no raw-gradient inversion."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-SFT-fusedKV-pilot-'
# Declared before reading operands; bins are descriptive, never acceptance limits.
RELATIVE_EDGES = [0., 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1, 1.]
ABSOLUTE_EDGES = [0., 1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4]


def require(value, message):
    if not value: raise ValueError(message)


def sha(path):
    require(Path(path).stat().st_size < 4*2**20, 'Only compact source/JSON hashing')
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    require(Path(path).stat().st_size < 4*2**20, 'Compact retained metadata')
    return json.loads(Path(path).read_text())


def stat(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def analyze():
    import numpy as np  # CPU arrays only; Torch/CUDA are never imported.
    began = time.monotonic(); prep = read(HERE/(PREFIX+'PREP-v1.json'))
    closed = read(HERE/(PREFIX+'actual-readout-v1.json'))
    require(closed['native_runtime_complete'] and closed['firststep_diagnostic_join_complete']
            and closed['firststep_diagnostic_passed'] is False, 'Retained actual failed first-step comparison')
    baseline = prep['baseline']; control = Path(baseline['state_path'])
    output = Path(next(value['state_artifact']['path'] for value in
                       closed['controller_written_firststep_diagnostics']['per_rank'] if value['rank'] == 0)).parent
    candidate = output/'rank0.training-state.safetensors'
    meta = read(output/'rank0.training-state.json')
    require(sha(Path(baseline['directory'])/'rank0.training-state.json') == baseline['metadata_sha256']
            and stat(control) == baseline['state_stat'], 'Original native reference unchanged')
    require(meta == read(Path(baseline['directory'])/'rank0.training-state.json'), 'Exact retained rank0 tensor geometry')
    dedup_path = HERE/(PREFIX+'replica-dedup-v1.json'); dedup = read(dedup_path)
    require(sys.byteorder == 'little' and len(dedup['rows']) == 6
            and len({row['sha256'] for row in dedup['rows']}) == 1, 'Root all6 whole-payload equality receipt')
    for rank, row in enumerate(dedup['rows']):
        path = output/f'rank{rank}.training-state.safetensors'; after = row['after']
        require(row['path'] == str(path) and stat(path) == [after[key] for key in
                ('device', 'inode', 'size', 'mtime_ns', 'ctime_ns')]
                and path.stat().st_nlink == after['links'], 'Actual post-dedup path/stat/identity join')
    before = dict(native=stat(control), candidate=stat(candidate))
    paths = [control, candidate]; files = [path.open('rb') for path in paths]
    maps = []
    def header(file):
        count = struct.unpack('<Q', file.read(8))[0]
        require(0 < count < 2**20, 'Bounded real safetensors header')
        return json.loads(file.read(count)), 8+count
    try:
        heads = [header(file) for file in files]
        require(all(set(head) == set(meta['tensors']) for head, _ in heads), 'Actual all880 represented tensor keys')
        maps = [mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) for file in files]
        def tensor(which, key):
            head, base = heads[which]; row = head[key]; start, stop = row['data_offsets']
            require(row['dtype'] == 'BF16' and row['shape'] == meta['tensors'][key]['local_shape']
                    and stop-start == 2*math.prod(row['shape']) and base+stop <= len(maps[which]),
                    'Defined BF16 tensor slice only')
            bits = np.frombuffer(maps[which], dtype='<u2', count=(stop-start)//2, offset=base+start)
            result = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            require(bool(np.isfinite(result).all()), 'Actual finite retained first-moment/parameter values')
            return result
        totals = dict(coordinates=0, native_zero=0, candidate_zero=0, native_zero_candidate_nonzero=0,
            native_nonzero_candidate_zero=0, moment_opposite_sign=0, postupdate_parameter_opposite_sign=0,
            parameter_opposite_sign_and_moment_opposite_sign=0,
            native_m_norm_squared=0., delta_m_norm_squared=0., m_dot=0.)
        bins = {name: dict(edges=edges, semantics='Absolute native m magnitude; upper-inclusive bins, final overflow bin.',
            count=[0]*(len(edges)+1), moment_opposite_sign=[0]*(len(edges)+1),
            postupdate_parameter_opposite_sign=[0]*(len(edges)+1)) for name, edges in
            (('per_tensor_peak_fraction', RELATIVE_EDGES), ('absolute_m', ABSOLUTE_EDGES))}
        bins['per_tensor_peak_fraction']['semantics'] = 'abs(native m)/max(abs(native m)) in each original tensor; all-zero reference uses0. Upper-inclusive descriptive bins.'
        rows = []; witnesses = []; zero_tensors = 0; A_coordinates = B_coordinates = 0
        for index in range(220):
            require(time.monotonic()-began < 55, 'Bounded retained CPU analysis')
            key = f'optimizer_{index}_exp_avg'; name = meta['tensors'][key]['parameter_name']
            native_m, candidate_m = tensor(0, key), tensor(1, key)
            native_p, candidate_p = tensor(0, f'parameter_{index}'), tensor(1, f'parameter_{index}')
            require(native_m.shape == candidate_m.shape == native_p.shape == candidate_p.shape,
                    'Original coordinate correspondence, no raw-gradient reconstruction')
            absolute = np.abs(native_m); peak = float(absolute.max()); zero_tensors += peak == 0
            moment_flip = (native_m*candidate_m < 0); parameter_flip = (native_p*candidate_p < 0)
            n = native_m.size; totals['coordinates'] += n
            if 'lora_A' in name: A_coordinates += n
            elif 'lora_B' in name: B_coordinates += n
            else: raise ValueError('Only original LoRA tensors')
            for label, mask in (('native_zero', native_m == 0), ('candidate_zero', candidate_m == 0),
                ('native_zero_candidate_nonzero', (native_m == 0)&(candidate_m != 0)),
                ('native_nonzero_candidate_zero', (native_m != 0)&(candidate_m == 0)),
                ('moment_opposite_sign', moment_flip), ('postupdate_parameter_opposite_sign', parameter_flip),
                ('parameter_opposite_sign_and_moment_opposite_sign', moment_flip&parameter_flip)):
                totals[label] += int(np.count_nonzero(mask))
            totals['native_m_norm_squared'] += float(np.dot(native_m, native_m))
            delta = candidate_m-native_m; totals['delta_m_norm_squared'] += float(np.dot(delta, delta))
            totals['m_dot'] += float(np.dot(native_m, candidate_m))
            for label, magnitude in (('per_tensor_peak_fraction', absolute/peak if peak else absolute), ('absolute_m', absolute)):
                value = bins[label]; bucket = np.searchsorted(value['edges'], magnitude, side='left')
                for field, mask in (('count', None), ('moment_opposite_sign', moment_flip), ('postupdate_parameter_opposite_sign', parameter_flip)):
                    counts = np.bincount(bucket if mask is None else bucket[mask], minlength=len(value['count']))
                    value[field] = [a+int(b) for a, b in zip(value[field], counts)]
            row = dict(index=index, parameter_name=name, coordinates=n, native_m_peak=peak,
                moment_opposite_sign=int(np.count_nonzero(moment_flip)),
                postupdate_parameter_opposite_sign=int(np.count_nonzero(parameter_flip)))
            row['parameter_opposite_sign_fraction'] = row['postupdate_parameter_opposite_sign']/n
            rows.append(row)
            if len(witnesses) < 8:
                for coordinate in np.flatnonzero(parameter_flip)[:8-len(witnesses)]:
                    i = int(coordinate); witnesses.append(dict(parameter_name=name, flattened_coordinate=i,
                        native_m=float(native_m[i]), candidate_m=float(candidate_m[i]),
                        native_m_peak_fraction=0. if peak == 0 else abs(float(native_m[i]))/peak,
                        native_postupdate_parameter=float(native_p[i]), candidate_postupdate_parameter=float(candidate_p[i]),
                        moment_opposite_sign=bool(moment_flip[i])))
        norm = totals['native_m_norm_squared']
        totals.update(relative_L2_m=math.sqrt(totals['delta_m_norm_squared']/norm),
                      projected_m_scale=totals['m_dot']/norm)
        require(before == dict(native=stat(control), candidate=stat(candidate)), 'Actual operand files stable through CPU read')
        require(all(sum(value['count']) == totals['coordinates'] for value in bins.values()), 'All original coordinates binned once')
        result = dict(schema='baseline32k_large_SFT_fusedKV_firstmoment_diagnostic_v1',
            checked_at_UTC=datetime.now(timezone.utc).isoformat(), actual_seconds=time.monotonic()-began,
            CPU_affinity=sorted(os.sched_getaffinity(0)), peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            tensors_compared=220, whole_zero_native_m_tensors=zero_tensors,
            LoRA_A_coordinates=A_coordinates, LoRA_B_coordinates=B_coordinates,
            totals=totals, descriptive_bins=bins,
            largest_parameter_opposite_sign_fractions=sorted(rows,key=lambda row:row['parameter_opposite_sign_fraction'],reverse=True)[:16],
            first8_parameter_opposite_sign_witnesses=witnesses, witness_selection='Increasing original parameter index, then increasing flattened coordinate.',
            operand_paths=[str(path) for path in paths], operand_stats=before, candidate_link_count=candidate.stat().st_nlink,
            dedup_receipt=dict(path=str(dedup_path), sha256=sha(dedup_path)),
            candidate_payload_SHA_from_root=dedup['rows'][0]['sha256'],
            source_sha256=sha(__file__), policy_preserved=prep['comparison_policy'],
            actual_failed_readout_sha256=sha(HERE/(PREFIX+'actual-readout-v1.json')),
            scope='Actual exported BF16 first Adam moments and postupdate parameter coordinates. Native reference remains stat-pinned; root dedup receipt retains candidate whole-payload identity. No whole-payload rehash here.',
            raw_gradient_reconstructed=False, absolute_gradient_or_FP32_oracle=False,
            first_unreduced_local_divergence=None, exact_native_candidate_hash_gate=False,
            acceptance_limits_changed=False, numerical_qualified=False, training_quality_qualified=False,
            performance_gain_qualified=False, framework_GPU_calls=0)
        require(not any(name in sys.modules for name in ('torch', 'triton', 'transformers', 'pynvml')), 'No GPU/framework imports')
        return result
    finally:
        for mapping in maps: mapping.close()
        for file in files: file.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--retained', action='store_true')
    parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.retained: print('{"default_off":true,"framework_GPU_calls":0,"state_payload_reads":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {43}, 'CPU43 only')
        resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30)); signal.alarm(60)
        value = analyze()
        if args.output:
            with args.output.open('x') as file: json.dump(value, file, indent=2, allow_nan=False); file.write('\n')
        print(json.dumps(dict(actual_seconds=value['actual_seconds'], totals=value['totals'],
                              whole_zero_native_m_tensors=value['whole_zero_native_m_tensors'])))
