"""Keep runtime input hashes while the queue snapshots repository-local sources."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from gpu_queue import validate


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    prior = HERE / 'sm120_spec_v575.json'
    original = json.loads(prior.read_text())
    write(HERE / 'GPU_queue_source_failure_v576.json', dict(exit_code=1,
        source=str(HERE / 'prepare_GPU_v576.py'), source_sha256=sha(HERE / 'prepare_GPU_v576.py'),
        error='ValueError: Source changed or is not local: original capture/manifest.json',
        rejected_before_registration=True, queue_submissions=0,
        original_spec=str(prior), original_spec_sha256=sha(prior),
        correction='Queue snapshots only repository-local code/retained metadata. '
            'The complete spec still pins every original runtime metadata path/hash, '
            'which the unchanged operation controller verifies before launch; the '
            'worker independently hashes original tensor bytes. No source rule relaxed.'))
    sources = dict(original['source_sha256'])
    assert all(sha(path) == digest for path, digest in sources.items())
    sources[str(prior)] = sha(prior)
    sources[str(Path(__file__))] = sha(Path(__file__))
    failure = HERE / 'GPU_queue_source_failure_v576.json'
    sources[str(failure)] = sha(failure)
    for arch, gpu in [('sm120', 0), ('sm89', 2)]:
        spec = dict(original, gpu=gpu,
            work=f'/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_vo_{arch}_v577',
            container=f'gemma-qat-global-vo-{arch}-v577', source_sha256=sources)
        specpath = HERE / f'{arch}_spec_v577.json'
        write(specpath, spec)
        local = {path: digest for path, digest in sources.items() if Path(path).is_relative_to(ROOT)}
        runtime = {path: digest for path, digest in sources.items() if path not in local}
        assert len(runtime) == 2
        job = dict(label=f'adk-e2b-qat-global-VO256-M64-{arch}-20261019-v577', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=420,
            max_gpu_memory_mib={str(gpu): 12288},
            command=[str(ROOT / 'benchmarks/.venv/bin/python'),
                     str(ROOT / 'benchmarks/training_perf/inference_adk_qat_global_vo_probe.py'),
                     '--spec', str(specpath), '--output', '{output}'],
            source_sha256={**local, str(specpath): sha(specpath)}, runtime_inputs_sha256=runtime,
            decision='Original near32K/FP64 operation after successful CPU573compile/574closure '
            'and exact native-worker AST inverse. One GPU' + str(gpu) + 'UUIDonly,4CPU/24GiBqueue/'
            '22GiBDocker/12GiBdevice,380s+20scleanup<=420s. Source-inverted globalBF16M64/K16/'
            'V256x2 retains full512QK, duplicatesQK/softmax and changes online reduction grouping. '
            'OriginalV159QKV/FP64/scales/causal/page/NaN/error budgets and native+M32 controls '
            'remain; add full-output finite/own graph-eager word checks. Candidate shared90112 '
            'in explicitSM89/120CPUcompile does not establish actual CUDA fit or correctness. '
            'Require10percent graph gain in both large-query shapes and cache states per '
            'architecture before considering a model witness. Original runtime input hashes '
            'remain bound in the spec and controller; queue snapshots repository-local sources. '
            'Both preparation failures remain. No precision/tolerance/error/source-policy '
            'relaxation, weights/actors/ports/GPU6, automatic serving, MFU or quality promotion.')
        validate(job)
        write(HERE / f'{arch}_job_v577.json', job)
        print(json.dumps(dict(label=job['label'], local_pins=len(job['source_sha256']), runtime_pins=len(runtime), validated=True)))
