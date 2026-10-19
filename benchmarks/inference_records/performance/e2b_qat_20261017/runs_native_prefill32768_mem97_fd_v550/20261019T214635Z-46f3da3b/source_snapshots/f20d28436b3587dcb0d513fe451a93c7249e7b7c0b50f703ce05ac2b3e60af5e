"""Preserve the original positive audit chain for the guarded memory97 trial."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=HERE/'native_prefill32768_mem97_fd_v550'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    changes=[
        (542,551,[("version, kind = '541', 'native_prefill32768_mem98_fd'", "version, kind = '550', 'native_prefill32768_mem97_fd'"),
            ('native_prefill32768_mem98_fd_v541','native_prefill32768_mem97_fd_v550'),
            ('closed_audit_v542','closed_audit_v551'),('retain_and_audit_v543','retain_and_audit_v552'),
            (' == .98',' == .97'),('=0.9800','=0.9700'),("actual_memory_fraction'] = .98","actual_memory_fraction'] = .97")]),
        (543,552,[('native_prefill32768_mem98_fd_v541','native_prefill32768_mem97_fd_v550'),
            ('closed_audit_v542','closed_audit_v551'),('per_gpu_work_v543','per_gpu_work_v552')]),
        (544,553,[('native_prefill32768_mem98_fd_v541','native_prefill32768_mem97_fd_v550'),
            ('retain_and_audit_v542','retain_and_audit_v551'),('closed_audit_v542','closed_audit_v551'),
            ('per_gpu_work_v543','per_gpu_work_v552'),('query_mix_v544','query_mix_v553'),
            ('query_mix_plan_v544','query_mix_plan_v553'),('native_P32768_mem98_fd_candidate','native_P32768_mem97_fd_candidate')])]
    derived,proofs=[],[]
    for old,version,replacements in changes:
        original_path=HERE/f'retain_and_audit_v{old}.py';original=original_path.read_text();payload=original
        for before,after in replacements:
            assert before in payload and after not in payload
            payload=payload.replace(before,after)
        inverse=payload
        for before,after in reversed(replacements):inverse=inverse.replace(after,before)
        assert inverse==original
        ast.parse(payload)
        target=HERE/f'retain_and_audit_v{version}.py'
        with target.open('x') as stream:stream.write(payload)
        derived.append(target)
        proofs.append(dict(original=str(original_path),original_sha256=sha(original_path),
            derived=str(target),derived_sha256=sha(target),exact_inverse=True))
    assert "assert fresh == measurement['step_work'] and fresh['valid']" in derived[0].read_text()
    assert "assert left <= right and not row['invalid_requests']" in derived[1].read_text()
    write(PREP/'closure_derivation_v553.json',dict(passed=True,proofs=proofs,
        original_work_and_descriptor_guards_preserved=True,actual_memory97_and_graph_headers_required=True,
        per_gpu_conservation_preserved=True))
    prior=HERE/'native_prefill32768_mem98_fd_v541'
    job=deepcopy(read(prior/'closure_job_v544.json'));gpu=read(PREP/'job.json')
    sources=[Path(__file__),*derived,PREP/'closure_derivation_v553.json',PREP/'job.json']
    job.update(label='adk-e2b-qat-native-P32768-mem97-fd4096-closure-CPU-20261019-v553',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(derived[-1])],
        source_sha256={**job['source_sha256'],**gpu['source_sha256'],**{str(p):sha(p) for p in sources}},
        decision='Run after successful terminal GPU550 only. Exact-inverse original positive '
            'work validity, per-GPU conservation, full retention, source/seed, descriptor admission, '
            'memory/graph profiling, hardware/energy and context/error guards remain. Actual config '
            'and six native profiling headers must show0.97. No invalid-work or quality exception.')
    write(PREP/'closure_job_v553.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),
        exact_inverse_proofs=len(proofs),CPU_enqueued=False)))
