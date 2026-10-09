"""Default-off bounded stdlib audit of retained sampled 31B attention rows.

No numerical policy is changed and no candidate is run. Full matrices, models,
frameworks and GPU contexts are never loaded. All proof/payload reads together
are capped at 20 MiB; only sampled FP64 references and selected operand rows
are decoded.
"""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import time
import zipfile

HERE = Path(__file__).resolve().parent
PLAN = HERE / 'sft31-deterministic-attention-resume-20261008-operation-admitted-plan-v3.json'
READOUT = HERE / 'sft31-deterministic-attention-resume-20261008-readout-result-v1.json'
LIMIT = 20 * 2**20


class BoundedReads:
    def __init__(self):
        self.bytes = 0

    def read(self, stream, size):
        if self.bytes + size > LIMIT:
            raise ValueError('Retained proof/payload audit exceeds 20 MiB')
        data = stream.read(size)
        if len(data) != size:
            raise ValueError('Truncated retained proof/payload')
        self.bytes += len(data)
        return data

    def file_sha(self, path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            remaining = Path(path).stat().st_size
            while remaining:
                size = min(1 << 20, remaining)
                digest.update(self.read(stream, size))
                remaining -= size
        return digest.hexdigest()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def npy(archive, name, reads):
    info = archive.getinfo(name + '.npy')
    require(info.compress_type == zipfile.ZIP_STORED, 'Only retained uncompressed NPY members admitted')
    with archive.open(info) as stream:
        data = reads.read(stream, info.file_size)
    require(data[:6] == b'\x93NUMPY', 'Wrong NPY format')
    version = data[6:8]
    require(version in (b'\x01\x00', b'\x02\x00'), 'Unsupported NPY version')
    width = 2 if version == b'\x01\x00' else 4
    length = int.from_bytes(data[8:8+width], 'little')
    header = ast.literal_eval(data[8+width:8+width+length].decode('latin1'))
    require(header['fortran_order'] is False, 'FP64 proof order differs')
    format_code = {'<f8': 'd', '<i8': 'q'}[header['descr']]
    count = math.prod(header['shape'])
    offset = 8 + width + length
    require(len(data) - offset == count * 8, 'FP64 proof member geometry differs')
    return header, struct.unpack_from('<' + str(count) + format_code, data, offset)


class SafeRows:
    def __init__(self, path, reads):
        self.path, self.reads = Path(path), reads
        with self.path.open('rb') as stream:
            length = struct.unpack('<Q', reads.read(stream, 8))[0]
            require(length < 64 * 1024, 'Retained tensor header is unexpectedly large')
            self.metadata = json.loads(reads.read(stream, length))
        self.data_start = 8 + length

    def bits(self, key, element, count):
        meta = self.metadata[key]
        require(meta['dtype'] == 'BF16', 'Represented source operand is not BF16')
        require(0 <= element and element + count <= math.prod(meta['shape']), 'Scoped operand read out of bounds')
        with self.path.open('rb') as stream:
            stream.seek(self.data_start + meta['data_offsets'][0] + element * 2)
            data = self.reads.read(stream, count * 2)
        return struct.unpack('<' + str(count) + 'H', data)

    def values(self, key, element, count):
        return tuple(struct.unpack('<f', struct.pack('<I', value << 16))[0]
                     for value in self.bits(key, element, count))


def rms(values):
    return math.sqrt(math.fsum(value * value for value in values) / len(values))


def cancellation_row(source, reference, heads, rows, violations):
    """Scalar FP64 terms are supplemental diagnostics, not replacement gates."""
    head, token, width, allowed_keys = 8, 1023, 512, 1024
    tokens = source.metadata['attention.Q']['shape'][2]
    query = source.values('attention.Q', (head * tokens + token) * width, width)
    incoming = source.values('attention.gO', (token * 32 + head) * width, width)
    kv_head = head // 8
    keys = source.values('attention.K', kv_head * tokens * width, allowed_keys * width)
    values = source.values('attention.V', kv_head * tokens * width, allowed_keys * width)
    require(all(math.isfinite(value) for array in (query, incoming, keys, values) for value in array),
            'Scoped represented operands are nonfinite')
    scores, dp = [], []
    for key in range(allowed_keys):
        offset = key * width
        scores.append(math.fsum(query[d] * keys[offset+d] for d in range(width)))
        dp.append(math.fsum(incoming[d] * values[offset+d] for d in range(width)))
    maximum = max(scores)
    weights = [math.exp(score - maximum) for score in scores]
    denominator = math.fsum(weights)
    probabilities = [weight / denominator for weight in weights]
    winner = scores.index(maximum)
    centered = [value - dp[winner] for value in dp]
    mean = math.fsum(p * value for p, value in zip(probabilities, centered))
    ds = [p * (value - mean) for p, value in zip(probabilities, centered)]
    offset = (heads.index(head) * len(rows) + rows.index(token)) * width
    row = reference[offset:offset+width]
    details = []
    for violation in violations:
        dimension = violation.get('dimension', violation.get('feature', violation.get('dim')))
        if dimension is None:
            raise ValueError('Retained outlier coordinate schema differs')
        terms = [ds[key] * keys[key*width+dimension] for key in range(allowed_keys)]
        total, absolute = math.fsum(terms), math.fsum(abs(term) for term in terms)
        details.append({**violation, 'scalar_F64_reconstruction': total,
            'scalar_reconstruction_minus_frozen_reference': total - row[dimension],
            'sum_abs_F64_terms': absolute,
            'term_cancellation_ratio': absolute / abs(total) if total else None})
    end_offset = (heads.index(head) * len(rows) + rows.index(tokens-1)) * width
    end_row = reference[end_offset:end_offset+width]
    return {'head': head, 'KV_head': kv_head, 'token': token,
        'first_query_chunk_last_row': True, 'last_sequence_row': False,
        'allowed_key_count': allowed_keys, 'reference_row_RMS': rms(row),
        'reference_row_max_abs': max(map(abs, row)),
        'maximum_scalar_F64_probability': max(probabilities), 'maximum_probability_key': winner,
        'other_key_probability_mass': math.fsum(p for i, p in enumerate(probabilities) if i != winner),
        'positive_scalar_F64_probabilities': sum(p > 0 for p in probabilities),
        'entropy_nats': -math.fsum(p * math.log(p) for p in probabilities if p),
        'actual_end_row': {'head': head, 'token': tokens-1, 'allowed_key_count': tokens,
            'reference_RMS': rms(end_row), 'reference_max_abs': max(map(abs, end_row)),
            'same_as_failure_row': False},
        'seven_retained_violations': details,
        'scalar_FP64_analysis_changes_original_reference_or_policy': False}


def run(output):
    began = time.monotonic()
    require(len(os.sched_getaffinity(0)) == 2, 'Audit requires exactly two allocated CPU cores')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    reads = BoundedReads()
    plan, readout = (json.loads(path.read_text()) for path in (PLAN, READOUT))
    cases = []
    for expected, published in zip(plan['cases'], readout['cases'], strict=True):
        require(expected['rank'] == published['rank'] and expected['tokens'] == published['tokens'],
                'Retained case identity differs')
        config = expected['actual_configuration']
        require(config['window'] is None and config['scaling'] == 1.0 and config['groups'] == 8
                and config['query_chunk'] == 1024, 'Original global causal mathematical contract differs')
        require(reads.file_sha(expected['FP64_proof']) == expected['FP64_proof_sha256'],
                'Frozen sampled FP64 proof hash differs')
        with zipfile.ZipFile(expected['FP64_proof']) as archive:
            header, reference = npy(archive, 'reference64', reads)
            _, heads = npy(archive, 'heads', reads)
            _, rows = npy(archive, 'rows', reads)
        require(list(heads) == expected['reference_heads'] and list(rows) == expected['fixed_reference_rows']
                and header['shape'] == (32, len(rows), 512), 'Original fixed reference cohort differs')
        zero_rows = []
        for head_index, head in enumerate(heads):
            for row_index, token in enumerate(rows):
                offset = (head_index * len(rows) + row_index) * 512
                row = reference[offset:offset+512]
                require(all(math.isfinite(value) for value in row), 'Nonfinite sampled FP64 row')
                if all(value == 0 for value in row):
                    zero_rows.append({'head': head, 'token': token})
        require(zero_rows == [{'head': head, 'token': 0} for head in range(32)],
                'Additional or missing sampled zero-reference rows')
        source, retained = SafeRows(expected['arrays'], reads), SafeRows(expected['retained_deterministic_proof'], reads)
        native_rows = []
        for head in range(32):
            row = retained.values('gQ', head * expected['tokens'] * 512, 512)
            native_rows.append({'head': head, 'token': 0, 'row_RMSE': rms(row),
                'max_abs': max(map(abs, row)), 'mathematically_zero': all(value == 0 for value in row)})
        failing = [row for row in native_rows if not row['mathematically_zero']]
        original = published['retained_stage2_original_strict_FP64']
        require(len(failing) == original['row_violations'] == original['sampled_zero_reference_row_failures'],
                'Retained zero-row count differs from admitted verdict')
        value0 = [source.bits('attention.V', head * expected['tokens'] * 512, 512) for head in range(4)]
        output0 = source.bits('attention.Y', 0, 32 * 512)
        require(all(tuple(output0[head*512:(head+1)*512]) == value0[head//8] for head in range(32)),
                'Retained BF16 first-query output differs from its sole key value')
        case = {'rank': expected['rank'], 'tokens': expected['tokens'],
            'frozen_FP64_proof_sha256_verified': expected['FP64_proof_sha256'],
            'fixed_reference_rows': list(rows), 'zero_reference_rows': zero_rows,
            'additional_sampled_zero_reference_rows': [], 'native_zero_reference_rows': native_rows,
            'zero_reference_row_failures': len(failing), 'nonzero_reference_row_failures': 0,
            'native_BF16_Y_first_query_equals_repeated_V_first_key_exact': True,
            'native_internal_F32_output_observed': False,
            'original_strict_verdict_unchanged': original,
            'two_new_repeats_and_retained_stage2_bytes_exact': readout['all_new_vs_retained_stage2_bytes_exact']}
        if expected['tokens'] == 2047:
            violations = original['first_32_violations']
            require(len(violations) == 7 and all(item['head'] == 8 and item['token'] == 1023 for item in violations),
                    'Retained seven-coordinate cohort differs')
            case['separate_nonzero_reference_row'] = cancellation_row(source, reference, heads, rows, violations)
        cases.append(case)
        require(time.monotonic() - began < 110, 'Bounded audit exceeded worker time guard')
    report = {'schema': 'sft31_retained_causal_singleton_row_audit_v1',
        'status': 'RETAINED_SAMPLED_REFERENCE_AND_SOURCE_AUDIT_COMPLETE', 'cases': cases,
        'original_failure_lineage_preserved': True, 'reference_or_tolerance_changed': False,
        'candidate_executed': False, 'GPU_calls': 0, 'framework_imports': False,
        'full_tensor_matrices_or_model_loaded': False, 'automatic_promotion': False,
        'resources': {'actual_CPU_affinity': sorted(os.sched_getaffinity(0)),
            'retained_proof_and_payload_read_bytes': reads.bytes, 'read_cap_bytes': LIMIT,
            'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'max_RAM_GiB': 2, 'max_wall_seconds': 120},
        'scope': 'Pinned small FP64 proofs were rehashed; source and stage2 full tensor files were not rehashed or fully read. Their admitted original source pins remain the provenance anchor.'}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'payload_bytes_read': 0}))
        return
    require(args.output is not None, 'Fresh report output required')
    report = run(args.output)
    print(json.dumps({'status': report['status'], 'resources': report['resources']}))


if __name__ == '__main__':
    main()
