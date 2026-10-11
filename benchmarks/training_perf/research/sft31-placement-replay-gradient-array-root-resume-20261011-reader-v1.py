"""One retained-payload read per file; diagnostic gradient comparison only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import time

ENTRY = Path(__file__).resolve()
LIMITS = dict(CPU=46, threads=1, RAM_bytes=2**30, wall_seconds=300,
              payload_bytes=1052179200, metadata_bytes=8*2**20, output_bytes=4*2**20)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def pinned(ref, suffix, cap):
    path = Path(ref['path'])
    require(set(ref) == {'path', 'bytes', 'sha256'} and path.is_absolute()
            and path.resolve() == path and not path.is_symlink() and path.suffix == suffix,
            'Canonical explicitly pinned file')
    st = path.stat()
    require(0 < st.st_size == ref['bytes'] <= cap, 'Bounded size before the single read')
    with path.open('rb') as handle:
        require(identity(os.fstat(handle.fileno())) == identity(st), 'FD/path identity')
        raw = handle.read(st.st_size+1)
        require(identity(os.fstat(handle.fileno())) == identity(st), 'Stable FD')
    require(identity(path.stat()) == identity(st) and len(raw) == st.st_size,
            'Stable complete single read')
    require(hashlib.sha256(raw).hexdigest() == ref['sha256'], 'Independent complete SHA')
    return raw


def decode(raw, metadata):
    require(len(raw) >= 8, 'Safetensors length prefix')
    length = struct.unpack_from('<Q', raw)[0]
    require(0 < length <= 65536 and 8+length < len(raw), 'Bounded physical header')
    def unique(pairs):
        result = {}
        for k, v in pairs:
            require(k not in result, 'No duplicate physical header keys')
            result[k] = v
        return result
    header = json.loads(raw[8:8+length], object_pairs_hook=unique)
    rows = {row['name']: row for row in metadata['tensors']}
    require(set(header)-{'__metadata__'} == set(rows), 'Exact named gradient set')
    intervals = []
    for name, row in rows.items():
        h = header[name]
        require(set(h) == {'dtype', 'shape', 'data_offsets'} and h['dtype'] == 'BF16'
                and row['dtype'] == 'torch.bfloat16' and h['shape'] == row['shape'],
                'Represented BF16 shape and dtype agree with admitted metadata')
        require(h['shape'] and all(type(n) is int and n > 0 for n in h['shape']),
                'Positive integer physical dimensions')
        offsets = h['data_offsets']
        require(len(offsets) == 2 and all(type(n) is int for n in offsets)
                and 0 <= offsets[0] < offsets[1] <= len(raw)-8-length
                and offsets[1]-offsets[0] == row['bytes'] == 2*math.prod(h['shape']),
                'Exact bounded physical tensor extent')
        intervals.append((offsets[0], offsets[1]))
    intervals.sort()
    require(intervals[0][0] == 0 and intervals[-1][1] == len(raw)-8-length
            and all(a[1] == b[0] for a, b in zip(intervals, intervals[1:])),
            'Nonoverlapping contiguous physical payload; no holes or trailing bytes')
    return header, 8+length


def represented(np, raw, header, start, name):
    h = header[name]
    bits = np.frombuffer(raw, dtype='<u2', count=math.prod(h['shape']),
                         offset=start+h['data_offsets'][0])
    return (bits.astype(np.uint32) << 16).view(np.float32).reshape(h['shape'])


def quantiles(np, values):
    return [float(v) for v in np.quantile(values, [.5, .95, .99, 1], method='nearest')]


def summarize(np, a, b):
    def arm(x):
        finite = np.isfinite(x)
        f = x[finite]
        return dict(count=x.size, nan=int(np.isnan(x).sum()),
                    positive_inf=int(np.isposinf(x).sum()), negative_inf=int(np.isneginf(x).sum()),
                    finite_min=float(f.min()) if f.size else None,
                    finite_max=float(f.max()) if f.size else None,
                    finite_abs_p50_p95_p99_max=quantiles(np, np.abs(f)) if f.size else None)
    result = dict(control=arm(a), candidate=arm(b), exact_equal_coordinates=int((a == b).sum()))
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        result['finite_comparison_available'] = False
        return result
    # Halving before subtraction prevents BF16-extreme overflow and preserves
    # tiny changed coordinates beside large unchanged coordinates.
    delta = b*np.float32(.5)-a*np.float32(.5)
    absolute = np.abs(delta)
    scale = float(absolute.max()) or 1.
    row_scale = np.max(absolute, axis=-1)
    scaled_rows = delta/np.where(row_scale == 0, np.float32(1), row_scale)[..., None]
    row_rms = np.sqrt(np.mean(scaled_rows*scaled_rows, axis=-1, dtype=np.float32))*row_scale
    control_scale = float(np.max(np.abs(a))) or 1.
    scaled_a = a/control_scale
    scaled_delta = delta/scale
    scaled_norm = float(np.sqrt(np.sum(scaled_a*scaled_a, dtype=np.float32)))
    scaled_difference = float(np.sqrt(np.sum(scaled_delta*scaled_delta, dtype=np.float32)))
    norm, difference = scaled_norm*control_scale, scaled_difference*scale*2
    max_at = int(absolute.argmax())
    # These are the largest observed differences, with no invented pass threshold.
    count = min(3, a.size)
    largest = np.argpartition(absolute.ravel(), -count)[-count:]
    largest = largest[np.argsort(absolute.ravel()[largest])[::-1]]
    result.update(finite_comparison_available=True,
                  diagnostic_norm_accumulation='Half-difference and scaled FP32 norms, scalar rescaling; no absolute-reference claim',
                  diagnostic_common_scale=scale,
                  max_abs_difference=float(absolute.flat[max_at])*2,
                  rms_difference=float(np.sqrt(np.mean(scaled_delta*scaled_delta, dtype=np.float32)))*scale*2,
                  L2_difference=difference, control_L2=norm,
                  relative_L2_difference=difference/norm if norm else None,
                  absolute_error_p50_p95_p99_max=[v*2 for v in quantiles(np, absolute)],
                  row_RMS_error_p50_p95_p99_max=[v*2 for v in quantiles(np, row_rms)],
                  zero_control_rows=int((np.max(np.abs(a), axis=-1) == 0).sum()),
                  changed_sign_nonzero=int(((np.signbit(a) != np.signbit(b)) & (a != 0) & (b != 0)).sum()),
                  largest3_differences=[dict(index=list(np.unravel_index(int(i), a.shape)),
                                              control=float(a.flat[i]), candidate=float(b.flat[i]),
                                              absolute_difference=abs(float(b.flat[i])-float(a.flat[i]))) for i in largest],
                  local_gradient_agreement_gate=None, absolute_reference_available=False)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', action='store_true')
    p.add_argument('--permit', type=Path)
    p.add_argument('--permit-sha256')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if not args.run:
        print('{"default_off":true,"payload_reads":0}')
        return
    require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and all(os.environ.get(n) == '1' for n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                     'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')),
            'CPU46, one thread and empty CUDA before admission')
    resource.setrlimit(resource.RLIMIT_AS, (LIMITS['RAM_bytes'],)*2)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('300s cap')))
    signal.alarm(LIMITS['wall_seconds'])
    require(args.permit and args.permit.is_absolute() and args.permit_sha256
            and args.output and args.output.is_absolute() and args.output.resolve() == args.output
            and not args.output.exists(), 'Explicit pinned permit and fresh canonical output')
    began = time.monotonic()
    permit = json.loads(pinned(dict(path=str(args.permit), bytes=args.permit.stat().st_size,
                                  sha256=args.permit_sha256), '.json', 2**20))
    require(permit['schema'] == 'sft31_retained_gradient_array_root_permit_v1'
            and permit['approved'] is True and permit['limits'] == LIMITS
            and permit['reader_sha256'] == hashlib.sha256(ENTRY.read_bytes()).hexdigest()
            and permit['numerical_qualification_authorized'] is False,
            'Root cost/read authority; no numerical promotion')
    review = json.loads(pinned(permit['independent_source_review'], '.json', 2**20))
    require(review['passed'] is True and review['reader_sha256'] == permit['reader_sha256']
            and review['payload_bytes_read'] == 0, 'Reviewed physical decoder before payload reads')
    aligned = json.loads(pinned(permit['metadata_alignment'], '.json', 2**20))
    require(aligned['actual_metadata_alignment_passed'] is True and aligned['arrays_inspected'] is False
            and aligned['paired_gradient_count'] == 1320 and aligned['numerical_policy']['local_gradient_agreement_gate'] is None,
            'Already admitted original-example metadata; tolerance stays unknown')
    refs = aligned['producer_payload_refs']
    require(sum(r['bytes'] for arm in refs.values() for r in arm) == LIMITS['payload_bytes']
            and len(refs['control']) == len(refs['candidate']) == 6, 'Exact retained 12-file budget')
    require(len(aligned['example_joins']) == 6
            and all(sorted(j[a+'_rank'] for j in aligned['example_joins']) == list(range(6))
                    for a in refs), 'Each payload occurs in exactly one original-example pair')
    paths = [r['path'] for values in refs.values() for r in values]
    physical = [identity(Path(p).stat())[:2] for p in paths]
    require(len(set(paths)) == len(set(physical)) == 12, 'Twelve distinct paths and physical payload files')
    capture_refs = [r for values in permit['capture_metadata'].values() for r in values]
    require(sum(Path(r['path']).stat().st_size for r in capture_refs)
            + args.permit.stat().st_size + permit['independent_source_review']['bytes']
            + permit['metadata_alignment']['bytes'] <= LIMITS['metadata_bytes'],
            'Full metadata byte cap before capture metadata reads')
    meta = {}
    metadata_bytes = 0
    for arm in refs:
        meta[arm] = []
        for r in permit['capture_metadata'][arm]:
            raw = pinned(r, '.json', 2**20)
            metadata_bytes += len(raw)
            require(metadata_bytes <= LIMITS['metadata_bytes'], 'Metadata cap')
            meta[arm].append(json.loads(raw))
        require(len(meta[arm]) == 6 and all(m['payload'] == r and m['rank'] == i and m['arm'] == arm
                and m['parameter_names'] == aligned['ordered_parameter_names']
                for i, (m, r) in enumerate(zip(meta[arm], refs[arm]))),
                'Exact producer metadata/payload joins')
    import numpy as np
    rows = []
    payload_bytes = 0
    for join in aligned['example_joins']:
        ranks = {arm: join[arm+'_rank'] for arm in refs}
        raws, headers, starts = {}, {}, {}
        for arm, rank in ranks.items():
            raw = pinned(refs[arm][rank], '.safetensors', 128*2**20)
            payload_bytes += len(raw)
            raws[arm] = raw
            headers[arm], starts[arm] = decode(raw, meta[arm][rank])
        for name in aligned['ordered_parameter_names']:
            a = represented(np, raws['control'], headers['control'], starts['control'], name)
            b = represented(np, raws['candidate'], headers['candidate'], starts['candidate'], name)
            require(a.shape == b.shape, 'Same represented named gradient shape')
            rows.append(dict(**join, name=name, shape=list(a.shape), **summarize(np, a, b)))
        del raws, headers, starts, raw, a, b
    require(payload_bytes == LIMITS['payload_bytes'] and len(rows) == 1320, 'One read of all 12 files')
    finite = all(r[a][k] == 0 for r in rows for a in ('control', 'candidate')
                 for k in ('nan', 'positive_inf', 'negative_inf'))
    result = dict(schema='sft31_retained_local_gradient_array_diagnostic_v1',
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  passed=True, payload_bytes_read=payload_bytes, payload_read_count=12,
                  independent_payload_SHA=True, metadata_alignment=permit['metadata_alignment'],
                  permit=dict(path=str(args.permit), bytes=args.permit.stat().st_size, sha256=args.permit_sha256),
                  physical_headers_verified=True, BF16_represented_inputs=True,
                  finite_captured_local_gradients=finite, paired_gradient_count=len(rows),
                  numerical_qualified=False, pilot_quality_qualified=False,
                  training_quality_qualified=False, performance_qualified=False,
                  reduction_agreement_gate=None, local_gradient_agreement_gate=None,
                  scope='One original reset/Adam1; example-aligned incoming gradients before native reduction. Diagnostic differences are not an absolute reference.',
                  elapsed_seconds=time.monotonic()-began,
                  peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, rows=rows)
    # NumPy indices are integral scalars; serialize them as ordinary integers.
    encoded = (json.dumps(result, indent=2, allow_nan=False, default=lambda n: int(n))+'\n').encode()
    require(len(encoded) <= LIMITS['output_bytes'], 'Bounded diagnostic report')
    with args.output.open('xb') as handle:
        handle.write(encoded)
    print(json.dumps({k: result[k] for k in ('passed', 'payload_bytes_read', 'finite_captured_local_gradients',
                                           'paired_gradient_count', 'numerical_qualified', 'elapsed_seconds')}))


if __name__ == '__main__':
    main()
