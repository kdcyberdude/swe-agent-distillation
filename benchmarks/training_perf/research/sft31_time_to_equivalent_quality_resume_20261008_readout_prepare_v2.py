"""Bounded held CPU routing packet; never reads actual GPU output payloads."""
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import sft31_time_to_equivalent_quality_resume_20261008_readout_v2 as reader

HERE, STEM = reader.original.HERE, reader.original.STEM


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(name, value):
    path = HERE / (STEM + name)
    with path.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    return path


def main():
    began = time.monotonic()
    if os.sched_getaffinity(0) != {45}:
        raise ValueError('Bounded source prep CPU45 required')
    ns = reader.prepared()
    prep = json.loads(reader.original.PREP.read_text())
    prep['schema'] = 'held_endpoint_source_full_state_lease_quality_CPU_readout_v2'
    prep['budget']['CPU'] = 'exactly_one_queue_assigned_core'
    prep['command'] = [str(reader.original.ROOT / 'benchmarks/.venv/bin/python'),
        str(Path(reader.__file__).resolve()), '--run', '--plan', str(ns['ADMITTED']),
        '--output', prep['expected_result']]
    for path in (Path(reader.__file__).resolve(), Path(__file__).resolve()):
        prep['source_sha256'][str(path)] = sha(path)
    prep_path = write('preparation-v2.json', prep)
    closure = {**prep['source_sha256'], str(prep_path): sha(prep_path)}
    mf = dict(kind='cpu', label='sft31_time_to_equivalent_quality_readout_resume_20261008_v2',
        default_off=True, dispatch_allowed=False, root_authorized_once=False, gpus=[],
        cpu_threads=1, worker_threads=1, max_ram_gib=2, timeout_seconds=120,
        command=prep['command'], environment={}, decision=prep['decision'], source_sha256=closure)
    mf_path = write('manifest-preparation-v2.json', mf)
    readout_v1 = Path(reader.original.__file__).read_text()
    rows = []
    for core in (0, 45, 47):
        old = reader.os.sched_getaffinity
        reader.os.sched_getaffinity = lambda _pid, selected=core: {selected}
        try:
            assert reader.owned_affinity() == [core]
            rows.append(core)
        finally:
            reader.os.sched_getaffinity = old
    old = reader.os.sched_getaffinity
    reader.os.sched_getaffinity = lambda _: {0, 1}
    try:
        try:
            reader.owned_affinity()
        except ValueError:
            rejected = True
        else:
            raise ValueError('Multiple CPU affinity incorrectly accepted')
    finally:
        reader.os.sched_getaffinity = old
    guide = dict(schema='endpoint_CPU_v2_root_exact_latebinding_guide_v1', default_off=True,
        CPU_preparation=dict(path=str(prep_path), sha256=sha(prep_path)),
        CPU_manifest_preparation=dict(path=str(mf_path), sha256=sha(mf_path)),
        actual_CPU_plan=str(ns['ADMITTED']), expected_result=prep['expected_result'],
        unchanged_expected_binding={arm:ns['expected_binding'](arm) for arm in reader.original.worker.ENDPOINTS},
        root_steps=[
            'Wait for genuine selected6 and mapped8 GPU C0 receipts; preserve actual failures.',
            'Create byte-identical control-manifest-v1.json and retain-manifest-v1.json copies of the actual selected6/mapped8 manifests if needed, retaining the same SHAs.',
            'Copy held CPUprep v2; flip only default_off/dispatch_allowed; set operation to exact expected_binding and actual_outputs to the original five JSON plus twelve startup/runtime JSON per job.',
            'Add root_source_admission={path,sha256}; exact source closure is original main: held source pins + v2CPUprep + CPUreview + actual GPUAP source closure + GPUAP + both expected manifests + actual_outputs. No arbitrary extra source files.',
            'Build actual heldMF from actualCPUAP source closure + actualCPUAP pin; flip only default_off/dispatch_allowed, retaining generic CPU1/math1/2GiB/120s. Root authorization is in the exact CPUAP; scheduler root_authorized_once may remainFalse.',
            'Queue with no CUDA and inherited single-core affinity; launch cores/receipt must establish the root-owned queue allocation. Reader checks exactly one inherited core and reports it, never reschedules itself.',
            'Retain original110s worker timeout, entire numerical/full-state/source/lease/quality body, original expected result path and .01 margins/10K seed7 bootstrap guards.'],
        actual_output_payload_reads_or_hashes=0, dispatch_performed=False)
    guide_path = write('root-latebinding-guide-v2.json', guide)
    proof = dict(schema='endpoint_CPU_v2_source_inverse_proof_v1',
        original_reader_sha256=reader.ORIGINAL_SHA, reader_v2_sha256=sha(reader.__file__),
        routes=ns['_v2_resource_routes'], singleton_affinities_checked=rows,
        multiple_core_affinity_rejected=rejected,
        original_pair_function_bytecode=ns['pair'].__code__ == reader.original.pair.__code__,
        original_bootstrap_bytecode=ns['bootstrap_with_selection_guard'].__code__ == reader.original.bootstrap_with_selection_guard.__code__,
        original_expected_binding_unchanged=True,
        held_preparation=dict(path=str(prep_path), sha256=sha(prep_path)),
        held_manifest=dict(path=str(mf_path), sha256=sha(mf_path)),
        root_guide=dict(path=str(guide_path), sha256=sha(guide_path)),
        source_prep_only=True, actual_output_payload_reads_or_hashes=0,
        GPU_HTTP_framework_service_calls=0, CPU=dict(affinity=[45],
            AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            seconds=time.monotonic()-began, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    proof_path = write('source-proof-v2.json', proof)
    print(json.dumps(dict(preparation_sha256=sha(prep_path),manifest_sha256=sha(mf_path),
        proof_sha256=sha(proof_path),guide_sha256=sha(guide_path),held_sources=len(prep['source_sha256']))))


if __name__ == '__main__':
    main()
