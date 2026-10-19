"""Retain the successful device-free CPU302 installer witness and exact inputs."""
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    recipe = json.loads((HERE/'mtp4_M32_joint_v301/CPU_job_v302.json').read_text())
    record = BASE/'runs_MTP4_M32_joint_installers_CPU_v302'
    helper = runpy.run_path(str(HERE/'close_native_screens_v240.py'))
    count,receipt = helper['retain'](recipe['label'],record)
    original = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/recipe['label']
    pairs = [(original/n,record/n) for n in ('job.json','launch.json','receipt.json','log.txt')]
    pairs += [(p,record/'source_snapshots'/p.relative_to(original/'sources'))
        for p in (original/'sources').rglob('*') if p.is_file()]
    pairs += [(p,record/'worker'/p.relative_to(original/'worker'))
        for p in (original/'worker').rglob('*') if p.is_file()]
    files = []
    for source,target in pairs:
        digest = sha(source)
        assert target.stat().st_size==source.stat().st_size and sha(target)==digest
        files.append(dict(source=str(source),copy=str(target),bytes=source.stat().st_size,sha256=digest))
    report = json.loads((record/'worker/report.json').read_text())
    assert report['passed'] and report['native_forwarding_bodies_mocked']
    assert report['actual_installer_imports_and_source_guards_passed'] and not report['CUDA_initialized']
    assert report['combined_local_policy_installed'] and report['policy_toggle_preserves_MTP_hooks']
    result = dict(retention_passed=True,source_pins_verified=count,receipt=receipt,files=files,
        CPU_installer_fixture_passed=True,native_forwarding_bodies_mocked=True,
        CUDA_initialized=False,joint_GPU_runtime_qualified=False,
        source_sha256=sha(Path(__file__)),
        scope='Exact CPU queue/source/worker/stdout/stderr retention. Real imports and fixture forwarding only; no model, GPU arithmetic, fresh joint runtime, task-quality or performance qualification.')
    with (record/'retention_audit_v311.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(retention_passed=True,source_pins=count,files=len(files),CUDA_initialized=False)))
