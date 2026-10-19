"""Derive unchanged positive work/retention gates plus actual memory-setting checks."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PREP = HERE/'native_prefill32768_mem98_v535'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    additions = """    assert actual_config['gpu_memory_utilization'] == .98
    assert actual_server['gpu_memory_utilization'] == .98
    assert float(command[command.index('--gpu-memory-utilization')+1]) == .98
    memory_headers = [line for line in native.read_text().splitlines()
        if 'CUDA graph memory profiling is enabled' in line]
    assert len(memory_headers) == 6 and all('--gpu-memory-utilization=0.9800' in line for line in memory_headers)
    result['actual_memory_fraction'] = .98
    result['native_graph_memory_profiling_headers'] = memory_headers
"""
    replacement_sets = [
        (528, 537, [("version, kind = '527', 'native_prefill32768'", "version, kind = '535', 'native_prefill32768_mem98'"),
            ('native_prefill32768_v527', 'native_prefill32768_mem98_v535'),
            ('closed_audit_v528', 'closed_audit_v537'), ('retain_and_audit_v529', 'retain_and_audit_v538')]),
        (529, 538, [('native_prefill32768_v527', 'native_prefill32768_mem98_v535'),
            ('closed_audit_v528', 'closed_audit_v537'), ('per_gpu_work_v529', 'per_gpu_work_v538')]),
        (531, 539, [('native_prefill32768_v527', 'native_prefill32768_mem98_v535'),
            ('retain_and_audit_v528', 'retain_and_audit_v537'), ('closed_audit_v528', 'closed_audit_v537'),
            ('per_gpu_work_v529', 'per_gpu_work_v538'), ('query_mix_v531', 'query_mix_v539'),
            ('query_mix_plan_v531', 'query_mix_plan_v539'), ('native_P32768_candidate', 'native_P32768_mem98_candidate')])]
    proofs = []
    derived = []
    for old_version, version, replacements in replacement_sets:
        original_path = HERE/f'retain_and_audit_v{old_version}.py'
        original = original_path.read_text(); payload = original
        for old, new in replacements:
            assert old in payload and new not in payload
            payload = payload.replace(old, new)
        if version == 537:
            anchor = "    result['actual_native_token_budget'] = 32768\n"
            assert payload.count(anchor) == 1
            payload = payload.replace(anchor, additions+anchor)
        inverse = payload.replace(additions, '') if version == 537 else payload
        for old, new in reversed(replacements):
            inverse = inverse.replace(new, old)
        assert inverse == original
        ast.parse(payload)
        path = HERE/f'retain_and_audit_v{version}.py'
        with path.open('x') as stream:
            stream.write(payload)
        derived.append(path)
        proofs.append(dict(original=str(original_path), original_sha256=sha(original_path),
            derived=str(path), derived_sha256=sha(path), exact_inverse=True,
            additional_memory_checks=version == 537))
    positive = derived[0].read_text()
    assert "assert fresh == measurement['step_work'] and fresh['valid']" in positive
    assert "assert left <= right and not row['invalid_requests']" in derived[1].read_text()
    write(PREP/'closure_derivation_v539.json', dict(passed=True, proofs=proofs,
        positive_work_gate_unchanged=True, per_gpu_conservation_unchanged=True,
        memory_checks='Actual config, server command and all6native profiling headers must show0.98 '
            'and graph-memory profiling enabled. No source/work/error/quality guard relaxed.'))
    job = deepcopy(read(HERE/'native_prefill32768_v527/closure_job_v531.json'))
    gpu = read(PREP/'job.json')
    sources = [Path(__file__), *derived, PREP/'closure_derivation_v539.json', PREP/'job.json']
    job.update(label='adk-e2b-qat-native-P32768-mem98-closure-CPU-20261019-v539',
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(derived[-1])],
        source_sha256={**job['source_sha256'], **gpu['source_sha256'],
            **{str(p):sha(p) for p in sources}},
        decision='Run only after successful terminal memory98 GPU execution. Exact-inverse positive '
            'closure preserves original valid-work, per-GPU conservation, source, seed, hardware, '
            'energy, context/error and full retention guards. Additional actual0.98/native graph '
            'profiling checks. A failed positive gate remains a failure; no quality promotion.')
    write(PREP/'closure_job_v539.json', job)
    print(json.dumps(dict(prepared=True, proofs=len(proofs), source_pins=len(job['source_sha256']),
        positive_work_gate_unchanged=True, CPU_enqueued=False)))
