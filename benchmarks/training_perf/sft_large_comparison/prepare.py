"""Prepare pinned, bounded SFT comparisons without changing the shared recipes."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import uuid

try:
    from .common import fixture, sha, write
except ImportError:
    from common import fixture, sha, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = Path('/alex/gemma_swe_artifacts/sft_large_comparison_20261015')
LINK = ROOT / 'benchmarks/results/training_perf/sft_large_comparison_20261015'
RETAINED = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft20-QKV-global-norm-sustained600-quality5-v2'


def prepare_native(label, pilot=False):
    sys.path.insert(0, str(HERE.parent))
    import gpu_queue
    old_job = json.loads((RETAINED/'job.json').read_text())
    old_launch = json.loads((RETAINED/'launch.json').read_text())
    plan = json.loads((RETAINED/'sources'/old_job['source_sha256'][old_launch['command'][3]]).read_text())
    ARTIFACTS.mkdir(exist_ok=True)
    if not LINK.exists():
        LINK.symlink_to(ARTIFACTS, target_is_directory=True)
    if LINK.resolve() != ARTIFACTS:
        raise ValueError('Comparison artifact link belongs to another study')
    directory = ARTIFACTS/label
    directory.mkdir(exist_ok=False)
    source = directory/'source'; source.mkdir()
    for path in HERE.glob('*.py'):
        shutil.copy2(path, source/path.name)
    data = directory/'fixture.json'
    shutil.copy2(plan['inputs'], data)
    value = fixture(data)
    if sha(value['source_dataset']) != value['source_sha256']:
        raise ValueError('Admitted SFT source bytes changed')
    sources = {Path(name) for name in old_job['source_sha256'] if name.endswith('.py')}
    sources |= set(HERE.glob('*.py'))
    sources |= {ROOT/'benchmarks/gpu_setup/run.py', HERE.parent/'references.json',
                HERE.parent/'gpu_queue.py', LINK/label/'fixture.json', LINK/'upstream/manifest.json'}
    sources |= {LINK/'upstream'/p.name for p in (ARTIFACTS/'upstream').iterdir() if p.is_file()}
    build = HERE.parent/'research/baseline32k-pm20-collector-v1-build'
    sources |= {build/'baseline32k-pm20-collector-v1',
                HERE.parent/'research/baseline32k-pm20-collector-v1.cpp'}
    # Preserve every current imported source byte; historical measurement-policy
    # receipts are provenance, not dispatch instructions for this new cohort.
    pins = {str(p.absolute()): sha(p) for p in sorted(sources)}
    plan_path = LINK/label/'plan.json'
    plan.update(job_label=label, queue_directory=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label),
        plan_path=str(plan_path), artifact_directory=str(directory/'run'), inputs=str(LINK/label/'fixture.json'),
        mode='pilot' if pilot else 'sustained', updates=2 if pilot else 1,
        minimum_seconds=0 if pilot else 900, source_sha256=pins,
        root_admission=dict(admitted=True, attempt_id=uuid.uuid4().hex),
        quality_fixture=None, measurement_cohort='sft_large_comparison_20261015',
        cohort_scope='Same original QAT checkpoint, six natural documents, rank32/alpha64 q/v LoRA, '
                     '436+1396+47+44+40+64 target tokens; global token-mean CE; BF16 AdamW1e-5, clip1; '
                     'reset warmup then900 continuous seconds. Numerical/performance/quality remain distinct.')
    plan['cost'].update(worker_seconds=1900, controller_seconds=2000)
    plan['operation'].update(optimizer_steps=plan['updates'], minimum_training_seconds=plan['minimum_seconds'])
    write(directory/'plan.json', plan)
    pins = {**pins, str(plan_path):sha(directory/'plan.json')}
    manifest = dict(label=label, kind='performance', gpus=list(range(6)), cpu_threads=26,
        worker_threads=4, max_ram_gib=128, timeout_seconds=2040,
        max_gpu_memory_mib={str(i):24576 for i in range(6)},
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(HERE/'native.py'),
                 '--plan', str(plan_path), '--output', '{output}'], source_sha256=pins,
        decision='User-authorized fifteen-minute large SFT comparison. Reuse the measured opt-in QKV/global '
                 'worker and its retained FP64/common-state gates; arithmetic is unchanged. CPU contracts '
                 'precede execution. Existing five-update gradient-norm screen failure stays disclosed; '
                 'this is a hardware baseline, not convergence qualification. Same GPUs0–5 exclusively; '
                 'GPU6 and unrelated workers excluded. Bound2000s/26CPU/128GiB,22GiB allocator per card. '
                 'Measure900 post-warmup seconds with completed updates, strict byte-counter finalization '
                 'and cumulative energy. Longer interval is required by the user;600s receipt cannot substitute.')
    gpu_queue.validate(manifest)
    write(directory/'queue.json', manifest)
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    print(prepare_native(args.label, args.pilot))
