"""Bind original near32K inputs and restore only a stale metadata address."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
ART = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017')
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from gpu_queue import validate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    controls = BASE / 'preparation/prefill_query_reuse_v159/controls/FP64_audit.json'
    original = json.loads((BASE / 'preparation/prefill_query_reuse_v159/sm120_spec.json').read_text())
    missing = Path(original['reference']) / 'audit.json'
    assert not missing.exists()
    expected = original['source_sha256'][str(missing)]
    assert sha(controls) == expected
    reference = ART / 'global_vo_reference_v575'
    reference.mkdir(exist_ok=False)
    with (reference / 'audit.json').open('xb') as stream:
        stream.write(controls.read_bytes())
    assert sha(reference / 'audit.json') == expected
    write(HERE / 'GPU_preparation_path_failure_v575.json', dict(exit_code=1,
        error='FileNotFoundError: original historical reference/audit.json address',
        old_path=str(missing), expected_sha256=expected, queue_submissions=0,
        correction='Restore exact retained3427byte metadata to a private Alex address; '
            'all actual QKV tensor inputs remain. Parent worker reads only reference/audit.json '
            'and computes its FP64 rows afresh from original represented inputs.',
        retained_source=str(controls), restored=str(reference / 'audit.json'),
        restored_sha256=sha(reference / 'audit.json'),
        scope='Preparation path failure only; no oracle bytes, numerical budget or GPU result changed.'))
    for arch, gpu in [('sm120', 0), ('sm89', 2)]:
        old = json.loads((BASE / f'preparation/prefill_query_reuse_v159/{arch}_spec.json').read_text())
        sources = old['source_sha256']
        old_reference = str(Path(old['reference']) / 'audit.json')
        assert sources.pop(old_reference) == expected
        sources[str(reference / 'audit.json')] = expected
        assert all(sha(name) == digest for name, digest in sources.items())
        added = [ROOT / 'benchmarks/training_perf/inference_adk_qat_global_vo_probe.py',
                 ROOT / 'benchmarks/training_perf/inference_adk_qat_marlin_operation_run.py',
                 Path(__file__)] + [HERE / name for name in ['generated_attention.py',
                 'native_unified_attention.py', 'source_derivation.json', 'CPU_compile_v573.json',
                 'CPU_closure_v574.json', 'GPU_source_controls_v575.json', 'GPU_contract_v575.json',
                 'GPU_preparation_path_failure_v575.json']]
        sources.update({str(path): sha(path) for path in added})
        spec = dict(old, gpu=gpu, adapter=str(HERE), reference=str(reference),
            work=str(ART / f'global_vo_{arch}_v575'),
            container=f'gemma-qat-global-vo-{arch}-v575', source_sha256=sources)
        specpath = HERE / f'{arch}_spec_v575.json'
        write(specpath, spec)
        job = dict(label=f'adk-e2b-qat-global-VO256-M64-{arch}-20261019-v575', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=420,
            command=[str(ROOT / 'benchmarks/.venv/bin/python'),
                     str(ROOT / 'benchmarks/training_perf/inference_adk_qat_global_vo_probe.py'),
                     '--spec', str(specpath), '--output', '{output}'],
            source_sha256={**sources, str(specpath): sha(specpath)},
            decision='CPU573explicitSM89/SM120compile closes terminal0/noCUDA in13.55s with15pins; '
            'candidate shared90112bytes versus101376limit. One isolated original near32Koperation '
            'on GPU' + str(gpu) + 'UUIDonly: globalBF16M64/K16/V256x2 retains full512QK, '
            'duplicatesQK/softmax and changes online reduction grouping. OriginalV159BF16QKV/FP64/'
            'causal/page/NaN/sampling/error budgets plus native/M32 controls remain, with full '
            'finite/own graph-eager words and12GiB reserved guard. Source-inversionCPU control '
            'passes; unchanged bounded adapter-mount controller reused. Exact old metadata '
            'restored from retained Git bytes to a private Alex address. Per-architecture '
            '10percent graph-gain criterion across both large-query shapes/cache states '
            'predeclared.4CPU/24GiB queue/22GiB Docker,380s+cleanup<=420s,20GiB Alex guard. '
            'No weights, actors, ports, GPU6, precision/tolerance/error-rule change, automatic '
            'serving, MFU, sustained or task-quality promotion. Retain failures/sources/partial outputs.')
        validate(job)
        write(HERE / f'{arch}_job_v575.json', job)
        print(json.dumps(dict(arch=arch, source_pins=len(job['source_sha256']), label=job['label'], validated=True)))
