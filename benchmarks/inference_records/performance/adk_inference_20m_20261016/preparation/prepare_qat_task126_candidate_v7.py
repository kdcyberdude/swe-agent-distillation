"""Prepare an immutable QAT queue recipe; submission remains primary-only."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
PREP = Path(__file__).resolve().parent
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    handoff = PREP / 'mpk_cpu/qat/admission_v6/candidate_v7_GPU_handoff.json'
    h = json.loads(handoff.read_text())
    bundle = Path(h['bundle'])
    spec = bundle / 'screen_spec.json'
    assert sha(spec) == h['spec_sha256']
    preflight = PREP / 'mpk_cpu/qat/admission_v6/candidate_v7_CPU_image_preflight_v1.json'
    proof = json.loads(preflight.read_text())
    assert proof['returncode'] == 0
    retained = PREP / 'mpk_cpu/qat/admission_v6/candidate_v7_sources'
    retained.mkdir(exist_ok=False)
    for path in bundle.rglob('*'):
        if path.is_file() and path.suffix in ('.py', '.json'):
            target = retained / path.relative_to(bundle)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    wrapper = ROOT / 'benchmarks/training_perf/inference_mpk_qat_screen.py'
    paths = [p for p in retained.rglob('*') if p.is_file()]
    paths += [wrapper, Path(__file__), handoff, preflight,
              PREP / 'mpk_cpu/qat/admission_v5/qat_worker_resource_audit_v1.json',
              PREP / 'mpk_cpu/staging_v4_sealed.json',
              PREP / 'mpk_cpu/staging_v4_CPU_image_import_v1.json']
    job = dict(
        label=json.loads(spec.read_text())['queue_label'], kind='diagnostic',
        gpus=[1], cpu_threads=8, worker_threads=1, max_ram_gib=18,
        timeout_seconds=390,
        command=['/usr/bin/python3', str(wrapper), '--spec', str(spec),
                 '--spec-sha256', sha(spec)],
        source_sha256={str(p): sha(p) for p in paths},
        decision=(
            'Two original CT INT4/group32 BF16-scale M1N64K128 tiles only. '
            'Physical GPU1 UUID required; native-before/Task126/native-after '
            'strict BF16 bits and unchanged FP64 .01/.1 gates. Original packed '
            'weights/scales; no dense substitution. Exactly two Task126 raw '
            'events required; retain all outputs/traces/failures. No model, '
            'full-quality or speed promotion. Docker8CPU/16GiB/300s; '
            'outer8CPU/18GiB/390s includes timeout cleanup. GPU6 excluded. '
            'Primary must recheck owners/leases/resources/ports and close '
            'the preceding E2B audit before submitting this prepared recipe.'),
    )
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    from gpu_queue import validate
    validate(job)
    output = PREP / 'mpk_cpu/qat/admission_v6/candidate_v7_prepared_job.json'
    assert not output.exists()
    output.write_text(json.dumps(job, indent=2) + '\n')
    print(json.dumps(dict(prepared=str(output), source_pins=len(paths),
                          submitted=False, GPU_calls=0)))


if __name__ == '__main__':
    main()
