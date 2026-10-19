"""Preserve memory98 positive audit while also verifying actual host FD admission."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PREP = HERE/'native_prefill32768_mem98_fd_v541'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    addition = """    descriptor = read(job/'descriptor_admission.json')
    assert descriptor['actor_lanes'] == 768 and descriptor['descriptor_demand_bound'] == 2560
    assert descriptor['soft_limit'] == 4096 and descriptor['after'][0] == 4096
    assert descriptor['before'][1] == descriptor['after'][1]
    shutil.copyfile(job/'descriptor_admission.json', record/'descriptor_admission.json')
    result['actual_descriptor_admission'] = descriptor
"""
    replacements = [
        (537,542,[("version, kind = '535', 'native_prefill32768_mem98'", "version, kind = '541', 'native_prefill32768_mem98_fd'"),
            ('native_prefill32768_mem98_v535','native_prefill32768_mem98_fd_v541'),
            ('closed_audit_v537','closed_audit_v542'),('retain_and_audit_v538','retain_and_audit_v543')]),
        (538,543,[('native_prefill32768_mem98_v535','native_prefill32768_mem98_fd_v541'),
            ('closed_audit_v537','closed_audit_v542'),('per_gpu_work_v538','per_gpu_work_v543')]),
        (539,544,[('native_prefill32768_mem98_v535','native_prefill32768_mem98_fd_v541'),
            ('retain_and_audit_v537','retain_and_audit_v542'),('closed_audit_v537','closed_audit_v542'),
            ('per_gpu_work_v538','per_gpu_work_v543'),('query_mix_v539','query_mix_v544'),
            ('query_mix_plan_v539','query_mix_plan_v544'),('native_P32768_mem98_candidate','native_P32768_mem98_fd_candidate')])]
    derived, proofs = [], []
    for old, version, changes in replacements:
        original_path = HERE/f'retain_and_audit_v{old}.py'
        original = original_path.read_text(); payload = original
        for before, after in changes:
            assert before in payload and after not in payload
            payload = payload.replace(before, after)
        if version == 542:
            anchor = "    hardware = read(record / 'hardware_artifact_manifest.json')\n"
            assert payload.count(anchor) == 1
            payload = payload.replace(anchor, addition+anchor)
        inverse = payload.replace(addition, '') if version == 542 else payload
        for before, after in reversed(changes):
            inverse = inverse.replace(after, before)
        assert inverse == original
        ast.parse(payload)
        target = HERE/f'retain_and_audit_v{version}.py'
        with target.open('x') as stream: stream.write(payload)
        derived.append(target)
        proofs.append(dict(original=str(original_path),original_sha256=sha(original_path),
            derived=str(target),derived_sha256=sha(target),exact_inverse=True,
            additional_descriptor_check=version==542))
    assert "assert fresh == measurement['step_work'] and fresh['valid']" in derived[0].read_text()
    assert "assert left <= right and not row['invalid_requests']" in derived[1].read_text()
    write(PREP/'closure_derivation_v544.json',dict(passed=True,proofs=proofs,
        original_positive_validity_gate_preserved=True,original_memory98_guards_preserved=True,
        per_gpu_conservation_preserved=True,descriptor_admission_is_additional_guard=True))
    prior = HERE/'native_prefill32768_mem98_v535'
    job = deepcopy(read(prior/'closure_job_v539.json')); gpu = read(PREP/'job.json')
    sources = [Path(__file__),*derived,PREP/'closure_derivation_v544.json',PREP/'job.json']
    job.update(label='adk-e2b-qat-native-P32768-mem98-fd4096-closure-CPU-20261019-v544',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(derived[-1])],
        source_sha256={**job['source_sha256'],**gpu['source_sha256'],**{str(p):sha(p) for p in sources}},
        decision='After successful terminal GPU541 only: retain all native memory98 positive '
            'work, conservation, source/seed, hardware/energy, context/error, memory/graph and '
            'full-retention gates, with additional actual768lane/2560demand/4096soft descriptor '
            'admission and unchanged-hard-limit checks. No invalid-work or quality exception.')
    write(PREP/'closure_job_v544.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),
        exact_inverse_proofs=len(proofs),positive_work_gate_preserved=True,CPU_enqueued=False)))
