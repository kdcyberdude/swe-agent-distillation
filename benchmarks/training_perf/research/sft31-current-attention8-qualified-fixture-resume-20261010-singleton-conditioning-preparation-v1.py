"""Default-off selected-q0 input conditioning only; no native accuracy assessment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import struct
import threading
import time
from fractions import Fraction

HERE = Path(__file__).resolve().parent
PREP = HERE / 'sft31-current-attention8-qualified-fixture-resume-20261010-singleton-conditioning-preparation-v1.json'
AP = HERE / 'sft31-current-attention8-qualified-fixture-resume-20261010-singleton-conditioning-admitted-plan-v1.json'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(item):
    raw = Path(item['path']).read_bytes()
    require(len(raw) <= 1024 * 1024 and len(raw) == item['bytes']
            and hashlib.sha256(raw).hexdigest() == item['sha256'], 'Pinned small source/metadata')
    return raw


def magnitude_units(code):
    """Exact |BF16| integer in units2^-133; no floating-point contraction."""
    exponent, fraction = (code >> 7) & 255, code & 127
    require(exponent != 255, 'Finite selected BF16')
    return fraction if exponent == 0 else (128 + fraction) << (exponent - 1)


def scalar(value):
    return dict(numerator=str(value.numerator), denominator=str(value.denominator),
                display_only_float=float(value))


def admitted(path):
    require(path.resolve() == AP, 'Exact root CPU conditioning admission')
    prep, plan = json.loads(PREP.read_text()), json.loads(path.read_text())
    require(prep['default_off'] and not prep['dispatch_allowed'] and not plan['default_off']
            and plan['dispatch_allowed'], 'Explicit root CPU admission')
    require(set(plan) == set(prep) | {'root_source_admission'}
            and all(plan[k] == v for k, v in prep.items() if k not in ('default_off', 'dispatch_allowed')),
            'Protected sources/ranges/conditional model/cost; no policy change')
    for item in plan['sources']:
        pinned(item)
    pinned(plan['root_source_admission'])
    provenance = json.loads(pinned(plan['capture_provenance']))
    require(provenance['capture_provenance_passed'] and provenance['root_capture_review_eligible'], 'Actual native capture provenance')
    require(json.loads(pinned(plan['capture_outer_receipt']))['exit_code'] == 0, 'Actual native capture C0')
    return plan


def selected(case):
    meta = json.loads(pinned(case['metadata']))
    require(meta['completed'] and meta['rank'] == 1 and meta['mode'] == 'control'
            and meta['kind'] == case['kind'] and meta['source_repetition'] == 1
            and meta['source_batch_index'] == 0 and meta['global_target_tokens'] == 417
            and meta['source_sha256'] == case['native_source_sha256']
            and meta['scaling'] == 1.0 and meta['dropout'] == 0.0
            and meta['module_is_causal'] and meta['mask_window'] == meta['window']
            and meta['mask_length'] == 1924 and meta['groups'] == case['groups'], 'Exact q0 represented contract')
    path = Path(case['payload']['path'])
    stat = path.stat()
    require([stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns] == case['payload']['stat'], 'Immutable payload stat identity; not full hash')
    rows, total, range_digests = {}, 0, []
    with path.open('rb') as stream:
        prefix = stream.read(8); length = struct.unpack('<Q', prefix)[0]
        require(length == case['payload']['header_bytes'] and length < 65536, 'Exact bounded immutable header')
        header = stream.read(length)
        require(hashlib.sha256(prefix + header).hexdigest() == case['payload']['header_sha256'], 'Exact header digest')
        decoded = json.loads(header)
        require(decoded == case['payload']['header'], 'Exact tensor offsets/shapes')
        for item in case['ranges']:
            name, head = item['tensor'], item['head']
            require(decoded[name]['dtype'] == 'BF16' and decoded[name]['shape'] == meta['tensors'][name]['shape'], 'Canonical represented payload shape')
            stream.seek(item['start']); raw = stream.read(item['end'] - item['start'])
            require(len(raw) == 2 * case['D'] and len(raw) == item['end'] - item['start'], 'Selected q0 vector only')
            total += len(raw)
            rows[name, head] = [magnitude_units(code[0]) for code in struct.iter_unpack('<H', raw)]
            range_digests.append(dict(tensor=name, head=head, start=item['start'], end=item['end'], sha256=hashlib.sha256(raw).hexdigest()))
    require(total == case['selected_bytes'] and total < 32 * 2**20, 'Explicit selective input-byte bound')
    return rows, total, range_digests


def conditioning(case, rows):
    D, groups = case['D'], case['groups']
    coefficient = 2 * Fraction(2 * D, 2**24 - 2 * D)
    heads, grouped = [], [Fraction(0) for _ in range(32 // groups)]
    for head in range(32):
        kv = head // groups
        products = [a * b for a, b in zip(rows['gO', head], rows['V', kv])]
        A = Fraction(sum(products), 2**266)
        normal = all(p == 0 or 2**140 <= p <= (2**24 - 1) << 370 for p in products)
        residual = coefficient * A
        Kmax = Fraction(max(rows['K', kv]), 2**133)
        Qmax = Fraction(max(rows['Q', head]), 2**133)
        grouped[kv] += residual * Qmax
        heads.append(dict(head=head, KV_head=kv, sum_abs_gO_V=scalar(A),
            product_FP32_normal_or_zero=normal, K_max_abs=scalar(Kmax), Q_max_abs=scalar(Qmax),
            conditional_independent_reduction_residual=scalar(residual),
            conditional_gQ_max_given_P1_and_model=scalar(residual * Kmax)))
    return dict(kind=case['kind'], D=D, groups=groups, heads=heads,
        mathematical_q0_P=1, scale=1.0, native_rematerialized_P=None, native_stored_LSE=None,
        native_actual_dot_reduction_order=None, native_algorithm_error_bound=None,
        conditional_coefficient_2gamma2D=scalar(coefficient),
        conditional_shared_gK_max_given_P1_and_model=[scalar(x) for x in grouped],
        complete_native_accuracy_bound=None, acceptance_decision='UNKNOWN_NO_OUTPUT_ASSESSMENT',
        scope='Input-conditioning and conditional two-reduction envelope only; no reference/native gradient recomputation, no old output assessment. Internal P/LSE/output and final contraction/cast terms missing.')


def run(path, output):
    started, done = time.monotonic(), threading.Event()
    threading.Thread(target=lambda: (done.wait(20) or os._exit(124)), daemon=True).start()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU conditioning20s')))
    signal.alarm(20)
    try:
        resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
        require(os.sched_getaffinity(0) == {42}, 'CPU42 only')
        plan = admitted(path)
        cases, selected_bytes = [], 0
        for case in plan['cases']:
            rows, count, digests = selected(case); selected_bytes += count
            entry = conditioning(case, rows); entry['selected_range_sha256'] = digests
            cases.append(entry); del rows
        require(selected_bytes == plan['selected_value_bytes_total'], 'Pinned total selective byte count')
        report = dict(status='INPUT_CONDITIONING_ONLY_COMPLETE_NATIVE_BOUND_UNKNOWN', cases=cases,
            selected_value_bytes=selected_bytes, full_payload_hash_performed=False,
            provenance_scope='Pinned prior provenance + small metadata/header digest + current dev/inode/size/mtime; selected-range SHA emitted at execution only, with no independent prior per-range digest. No fresh whole-payload integrity claim.',
            old_policy_unchanged=True, old_failed_gates_reassessed=False,
            FP32_references_recomputed=False, signed_reference_contractions=0, FP64_contractions=0,
            numerical_qualified=False, training_quality_qualified=False, performance_promotion=False,
            global_nonzero_reference_gQ_row_failures_unchanged=5, CPU_affinity=sorted(os.sched_getaffinity(0)),
            whole_worker_seconds=time.monotonic() - started)
        require(not output.exists(), 'New root-owned result only')
        encoded = json.dumps(report, indent=2, allow_nan=False) + '\n'
        require(len(encoded.encode()) <= 256 * 2**10, 'Scalar receipt256KiB cap')
        output.write_text(encoded)
    finally:
        done.set(); signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_GPU_array_payload_calls":0}')
    else:
        require(args.plan is not None and args.output is not None, 'Root exact plan/result paths')
        run(args.plan, args.output)
