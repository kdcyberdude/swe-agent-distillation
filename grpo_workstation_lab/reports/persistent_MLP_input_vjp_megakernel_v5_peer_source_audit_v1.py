"""Bounded, CPU-only review of sealed source and existing offline artifacts."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path.insert(0, str(LAB / 'adapters'))
import torch
assert not torch.cuda.is_initialized()
import persistent_MLP_input_vjp_megakernel_v5 as candidate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def link(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


packet_path = LAB / 'reports/persistent_MLP_input_vjp_megakernel_v5_CPU_candidate.json'
assert sha(packet_path) == '06c1593adc04947190f06ed907db9a744f316eded06c290300fdf9d03e51c2cc'
packet = json.loads(packet_path.read_text())
assert len(packet['source_sha256']) == 14
for path, expected in packet['source_sha256'].items():
    assert sha(ROOT / path) == expected, path
assert candidate._original_host.__code__ is candidate.previous.input_vjp_pair.__code__
assert candidate._original_host.__globals__['_persistent_pair'] is candidate._persistent_pair
assert candidate._original_host.__globals__['task_layout'] is candidate.task_layout
assert candidate.ENABLED_BY_DEFAULT is False

audit = json.loads(Path(packet['resource_audit']['path']).read_text())
proofs = {str(packet_path.relative_to(ROOT)): sha(packet_path)}
ir_checks = {}
for name, case in audit['cases'].items():
    for key in ('compiled_result', 'cubin', 'metadata', 'ptx', 'resource'):
        item = case[key]
        assert sha(item['path']) == item['sha256'], (name, key)
        proofs[str(Path(item['path']).relative_to(ROOT))] = item['sha256']
    result = json.loads(Path(case['compiled_result']['path']).read_text())
    assert not result['CUDA_initialized'] and result['compiled_handles_all_None']
    assert result['constants'] == {'M': int(name.rsplit('M', 1)[1]), 'N': 5376,
        'K': 21504, 'BM': 32, 'BN': 64, 'BK': 64, 'POLL_LIMIT': 131072}
    assert result['metadata']['shared'] == 24576
    for kind, item in result['artifacts'].items():
        assert sha(item['path']) == item['sha256'], (name, kind)
        proofs[str(Path(item['path']).relative_to(ROOT))] = item['sha256']
    text = Path(result['artifacts']['ttir']['path']).read_text()
    # Actual emitted SSA, not only the Python casts: both producer rounds must
    # feed BF16->FP32 extensions, the ADD, and its final BF16 round.
    for pattern in (
        r'%gate = arith.truncf .*xf32> to tensor<32x64xbf16>',
        r'%up = arith.truncf .*xf32> to tensor<32x64xbf16>',
        r'%value = arith.extf %gate : tensor<32x64xbf16> to tensor<32x64xf32>',
        r'(%\w+) = arith.extf %up : tensor<32x64xbf16> to tensor<32x64xf32>',
    ):
        assert re.search(pattern, text), (name, pattern)
    up_extension = re.search(r'(%\w+) = arith.extf %up :', text)[1]
    addition = re.search(r'(%\w+) = arith.addf %value, ' + re.escape(up_extension), text)[1]
    final = re.search(r'(%\w+) = arith.truncf ' + re.escape(addition) + r' : tensor<32x64xf32> to tensor<32x64xbf16>', text)[1]
    assert len(re.findall(r' = tt.dot ', text)) == 2
    assert re.search(r'tt.store %\w+, ' + re.escape(final) + r', %\w+', text)
    # Ready appears only as a formal parameter; no unpublished inter-CTA data.
    assert text.count('%Ready') == 1 and 'acquire' not in text and 'release' not in text
    ir_checks[name] = {'separate_emitted_BF16_rounds_before_ADD': True,
        'independent_dots': 2, 'Ready_unused': True,
        'compiled_shared_bytes': 24576, 'registers': case['registers'],
        'stack_bytes': case['stack_bytes'], 'runtime_qualified': False}

# Adversarial CTA completion order: any worker can claim the next unique tile;
# every worker eventually claims exactly one final ticket outside the extent.
schedules = []
for rows in (1, 575, 1024):
    tasks = candidate.task_layout(rows, 5376)['tasks']
    for workers in (1, min(170, tasks)):
        rng = random.Random(rows + workers)
        claims = list(range(workers)); next_ticket = workers
        completed = []
        while claims:
            worker = rng.randrange(len(claims))
            ticket = claims[worker]
            if ticket >= tasks:
                claims.pop(worker)
                continue
            completed.append(ticket)
            claims[worker] = next_ticket
            next_ticket += 1
        assert sorted(completed) == list(range(tasks))
        assert next_ticket == tasks + workers
        schedules.append({'M': rows, 'workers': workers, 'tasks': tasks,
            'all_tiles_once': True, 'termination_tickets': next_ticket})

assert not torch.cuda.is_initialized()
out = {'kind': 'persistent_MLP_input_vjp_megakernel_v5_peer_source_audit_v1',
    'status': 'pass_CPU_source_and_existing_OFFLINE_artifacts_only',
    'UTC': datetime.now(timezone.utc).isoformat(), 'CUDA_initialized': False,
    'packet': link(packet_path), 'verified_source_pins': 14,
    'original_host_code_and_effective_globals_verified': True,
    'existing_OFFLINE_IR_checks': ir_checks, 'counter_schedules': schedules,
    'source_and_evidence_sha256': proofs,
    'limits': 'No GPU compile, device query, handles, model payload, actual kernel execution, measured liveness, equality, peak, occupancy, or timing.'}
target = LAB / 'reports/persistent_MLP_input_vjp_megakernel_v5_peer_source_audit_v1.json'
with target.open('x') as stream:
    json.dump(out, stream, indent=2, sort_keys=True)
    stream.write('\n')
print(json.dumps({'status': out['status'], 'IR_cases': len(ir_checks),
    'counter_schedules': len(schedules), 'CUDA_initialized': False,
    'receipt': link(target)}, sort_keys=True))
