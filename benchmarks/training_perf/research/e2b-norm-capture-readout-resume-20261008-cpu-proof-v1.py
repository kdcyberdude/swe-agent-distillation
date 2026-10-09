"""Small stdlib parser/trajectory proof; no captured GPU data is read."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SOURCE = HERE / 'e2b_norm_capture_readout_resume_20261008.py'
spec = importlib.util.spec_from_file_location('_norm_capture_reader_CPU', SOURCE)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
began = time.monotonic()
checks = []


def check(name, value):
    if not value:
        raise AssertionError(name)
    checks.append(name)


def rejected(name, function):
    try:
        function()
    except (ValueError, KeyError, IndexError):
        checks.append(name)
    else:
        raise AssertionError(name)


def encoded(header, payload):
    raw = json.dumps(header, separators=(',', ':')).encode()
    return struct.pack('<Q', len(raw)) + raw + payload


with tempfile.TemporaryDirectory(prefix='e2b_norm_reader_CPU_') as temporary:
    directory = Path(temporary)
    path = directory / 'tiny.safetensors'
    header = {
        'case.X': {'dtype': 'BF16', 'shape': [1, 2], 'data_offsets': [0, 4]},
        'case.Y': {'dtype': 'BF16', 'shape': [1, 2], 'data_offsets': [4, 8]},
        'case.gY': {'dtype': 'BF16', 'shape': [1, 2], 'data_offsets': [8, 12]},
        'case.W': {'dtype': 'F32', 'shape': [2], 'data_offsets': [12, 20]}}
    payload = struct.pack('<6H2f', 0x0000, 0x3f80, 0x8000, 0xbf80, 0x0001, 0x7f7f, 1., -1.)
    wanted = {name: (item['shape'], {item['dtype']}) for name, item in header.items()}
    path.write_bytes(encoded(header, payload))
    good = r.fixture_bytes(path, wanted)
    check('finite_BF16_subnormal_signedzero_maxnormal_and_F32',
          len(good['tensors']) == 4 and all(x['finite'] for x in good['tensors'].values()))
    check('native_Y_payload_hash_is_exact_raw_bytes',
          good['tensors']['case.Y']['payload_sha256'] == hashlib.sha256(payload[4:8]).hexdigest())
    for name, offset, replacement in (
            ('BF16_positive_infinity', 0, struct.pack('<H', 0x7f80)),
            ('BF16_negative_infinity', 0, struct.pack('<H', 0xff80)),
            ('BF16_NaN', 0, struct.pack('<H', 0x7f81)),
            ('F32_infinity', 12, struct.pack('<I', 0x7f800000)),
            ('F32_NaN', 12, struct.pack('<I', 0x7fc00001))):
        changed = payload[:offset] + replacement + payload[offset + len(replacement):]
        path.write_bytes(encoded(header, changed))
        rejected('reject_' + name, lambda: r.fixture_bytes(path, wanted))
    for name, mutate in (
            ('wrong_dtype', lambda h: h['case.X'].update(dtype='F32')),
            ('wrong_shape', lambda h: h['case.X'].update(shape=[2, 1])),
            ('overlap', lambda h: h['case.Y'].update(data_offsets=[0, 4])),
            ('gap', lambda h: h['case.Y'].update(data_offsets=[6, 10])),
            ('missing_gY', lambda h: h.pop('case.gY')),
            ('unexpected_gX', lambda h: h.update({'case.gX': h['case.gY']}))):
        changed = copy.deepcopy(header)
        mutate(changed)
        path.write_bytes(encoded(changed, payload))
        rejected('reject_' + name, lambda: r.fixture_bytes(path, wanted))
    for name, data in (
            ('truncated_prefix', b'abc'),
            ('truncated_payload', encoded(header, payload[:-2])),
            ('trailing_payload', encoded(header, payload) + b'xx')):
        path.write_bytes(data)
        rejected('reject_' + name, lambda: r.fixture_bytes(path, wanted))
    rejected('reject_duplicate_header_keys', lambda: json.loads('{"case.X":1,"case.X":2}', object_pairs_hook=r.unique_object))
    path.write_bytes(struct.pack('<Q', (1 << 20) + 1))
    rejected('reject_unbounded_header', lambda: r.fixture_bytes(path, wanted))
    identity = {name: 'same_' + name for name in r.IDENTITY}
    identity.update(world_size=6, campaign_mutations=0)
    original = {**identity, 'per_rank': []}
    reference = {**identity, 'per_rank': []}
    for rank in range(6):
        rows = []
        for repetition in range(2):
            row = {name: rank * 100 + repetition for name in r.ROW_KEYS}
            row.update(repetition=repetition, warmup=repetition == 0, profiled=False,
                       adapter_grad_norm=1., gradient_sha256=f'{rank + repetition:064x}',
                       global_loss_contribution=float(rank) / 6.)
            rows.append(row)
        row = {'rank': rank, 'initial_adapter_sha256': 'same_initial',
               'parameter_names': ['same_parameter'], 'rows': rows}
        original['per_rank'].append(copy.deepcopy(row))
        reference['per_rank'].append(copy.deepcopy(row))
    check('exact_all6_rank_first2_loss_gradient_rows', len(r.repeated_rows(original, reference)) == 6)
    for field in ('global_loss_contribution', 'gradient_sha256', 'optimizer_step',
                  'batch_sha256', 'global_target_tokens', 'input_tokens'):
        changed = copy.deepcopy(original)
        changed['per_rank'][4]['rows'][1][field] = 'changed'
        rejected('reject_changed_' + field, lambda: r.repeated_rows(changed, reference))
    changed = copy.deepcopy(original)
    changed['per_rank'].pop()
    rejected('reject_missing_rank', lambda: r.repeated_rows(changed, reference))
    changed = copy.deepcopy(original)
    changed['per_rank'][0]['initial_adapter_sha256'] = 'changed'
    rejected('reject_changed_initial_state', lambda: r.repeated_rows(changed, reference))
    changed = copy.deepcopy(original)
    changed['per_rank'][0]['rows'][1]['profiled'] = True
    rejected('reject_profiled_workload', lambda: r.repeated_rows(changed, reference))
    proc = subprocess.run([sys.executable, str(SOURCE)], check=True, capture_output=True, text=True)
    prepared = json.loads(proc.stdout)
    check('defaultoff_no_plan_GPU_tensor_reads_or_output', prepared['status'] == 'prepared_only'
          and prepared['GPU_calls'] == prepared['tensor_payload_reads'] == prepared['Torch_imports'] == 0)
    denied = directory / 'unadmitted.json'
    denied.write_text('{"dispatch_admitted": false}')
    destination = directory / 'never-written.json'
    proc = subprocess.run([sys.executable, str(SOURCE), '--plan', str(denied),
        '--job', str(directory / 'absent-job'), '--output', str(destination), '--run'],
        capture_output=True, text=True)
    check('unadmitted_run_rejects_before_job_or_payload_reads', proc.returncode != 0
          and 'preparation-only' in proc.stderr and not destination.exists())
check('no_framework_or_model_imports', not any(name == 'torch' or name.startswith(('torch.', 'safetensors', 'transformers')) for name in sys.modules))
proof = {'schema': 'e2b_norm_capture_readout_CPU_proof_v1', 'status': 'PASS',
    'reader_sha256': r.sha(SOURCE), 'CPU_test_source_sha256': r.sha(__file__),
    'test_count': len(checks), 'checks': checks,
    'scope': 'Tiny synthetic raw BF16/F32 headers/bytes and six-rank trajectory records only; no actual future capture read.',
    'actual_capture_outputs_read': False,
    'resources': {'CPU_affinity': sorted(os.sched_getaffinity(0)),
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'RAM_cap_GiB': 2, 'timeout_seconds': 120, 'Torch_imports': 0, 'GPU_calls': 0, 'models_loaded': 0}}
output = HERE / 'e2b-norm-capture-readout-resume-20261008-cpu-proof-v1.json'
with output.open('x') as stream:
    json.dump(proof, stream, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps({'status': proof['status'], 'checks': len(checks), 'output': str(output),
                  'sha256': r.sha(output), 'resources': proof['resources']}))
