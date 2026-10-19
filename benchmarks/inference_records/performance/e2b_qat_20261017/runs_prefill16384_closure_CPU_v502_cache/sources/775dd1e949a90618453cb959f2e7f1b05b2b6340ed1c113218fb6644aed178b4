"""Prepare the device-free joint installer witness before any GPU admission."""
import ast
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
SOURCE = ROOT/'benchmarks/training_perf'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    static = HERE.parent/'mtp4_M32_composition_source_v296.json'
    previous = json.loads(static.read_text())
    assert previous['static_source_checks_passed'] and not previous['runtime_composition_tested']
    assert all(sha(Path(p))==digest for p,digest in previous['source_sha256'].items())
    driver = SOURCE/'inference_adk_qat_mtp_prefill_cpu.py'
    namespace = runpy.run_path(str(driver))
    paths = [SOURCE/name for name in namespace['SOURCES']]
    for path in paths:
        ast.parse(path.read_text())
    paths += [Path(__file__),static,namespace['MODEL_CONFIG'],
        HERE.parent/'mtp4_native_v279/closed_audit.json']
    paths += [Path(row['path']) for row in previous['reused_operation_model_proofs']]
    job = dict(label='adk-e2b-qat-MTP4-M32-joint-installers-CPU-20261018-v301',
        kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=5,timeout_seconds=300,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(driver),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in paths},
        decision='First gate only: actual pinned MTP/local2D/M32 installer imports and combined class behavior with CUDA uninitialized. Native proposer/verifier bodies and device-property lookup are CPU fixtures; verify forwarding, MTP hook counters, active local policy and M32 toggles without invoking device arithmetic. Only original model config is exposed; no weights, saved prompts, references, verifier or acting model. Existing native MTP4 and M32 operation/model proofs remain unchanged.1CPU/5GiB host/300s queue,1CPU/4GiB/240s read-only no-network runc Docker, no GPU devices. Retain failures and full source/stdout/stderr. This is not fresh joint GPU compatibility, numerics, output equality, accuracy, performance or serving admission; actual two-architecture witnesses remain required.')
    with (HERE/'CPU_job.json').open('x') as stream:
        stream.write(json.dumps(job,indent=2)+'\n')
    print(json.dumps(dict(label=job['label'],source_pins=len(job['source_sha256']),prepared=True,GPU_calls=0)))
