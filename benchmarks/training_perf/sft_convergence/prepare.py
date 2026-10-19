"""Freeze a bounded stage of the matched multi-GPU default SFT cohort."""
import argparse
import json
from pathlib import Path
import shutil
import sys

from protocol import configuration, sha, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = Path('/alex/gemma_swe_artifacts/convergence_study_20261014')
RUNTIME = Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1')
NOTEBOOK = ARTIFACTS / 'upstream/kaggle-Gemma4_(31B)-Text.ipynb'
MODEL = ARTIFACTS / 'models/gemma-4-31B-it-unsloth-bnb-4bit'
DATA = ARTIFACTS / 'datasets/FineTome-100k/data/train-00000-of-00001.parquet'


def prepare(label, arm='unsloth', seconds=3600, pilot_steps=0, resume=None, prior=0., initial=None, match_step=None, capacity=False, study_seconds=900):
    sys.path.insert(0, str(HERE.parent))
    import gpu_queue
    configuration(NOTEBOOK, '/unused', bool(pilot_steps))
    model_pin = json.loads((ARTIFACTS / 'model-sha256.json').read_text())
    directory = ARTIFACTS / label
    directory.mkdir(parents=True, exist_ok=False)
    source = directory / 'source'
    source.mkdir()
    for path in HERE.glob('*.py'):
        shutil.copy2(path, source / path.name)
    link = ROOT / 'benchmarks/results/training_perf/convergence_study_20261014'
    if not link.exists():
        link.symlink_to(ARTIFACTS, target_is_directory=True)
    if link.resolve() != ARTIFACTS:
        raise ValueError('Artifact symlink belongs to another study')
    inputs = [link / 'upstream' / NOTEBOOK.name, link / 'model-sha256.json']
    if initial:
        (directory / 'initial-reference').symlink_to(Path(initial).parent, target_is_directory=True)
        inputs.append(link / label / 'initial-reference' / Path(initial).name)
    if resume:
        (directory / 'resume-reference').symlink_to(Path(resume), target_is_directory=True)
        inputs.extend(link / label / 'resume-reference' / p.name for p in Path(resume).iterdir() if p.is_file())
    plan_path = directory / 'plan.json'
    plan = dict(label=label, arm=arm, gpu_uuids=gpu_queue.UUIDS, model_path=str(MODEL),
        model_sha256=model_pin, dataset_path=str(DATA), dataset_sha256=sha(DATA),
        notebook_path=str(NOTEBOOK), notebook_sha256=sha(NOTEBOOK), runtime=str(RUNTIME),
        image='sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c',
        source_dir=str(source), plan_path=str(plan_path), segment_seconds=seconds,
        worker_seconds=seconds+1800, pilot_steps=pilot_steps, resume_checkpoint=resume,
        prior_training_seconds=prior, initial_adapter=initial,
        quality_match_step=match_step,
        study_training_seconds=study_seconds,
        capacity_screen=capacity,
        hardware_counters=True,
        input_sha256={str(p): sha(p) for p in inputs},
        source_sha256={str(p): sha(p) for p in source.glob('*.py')},
        duration_change='Pilot keeps60 steps;2h arms share a predeclared10000-step linear horizon and5 warmup steps',
        cohort='Kaggle default NF4/FineTome first3000/r8 alpha8/response-only/Adam8bit/global batch4; '
            + ('balanced6-GPU model sharding' if arm == 'unsloth' else
               'same six-card reservation, text layers on5090 GPUs0/1/5, unused vision onGPU2, saved15 graphs'),
        evaluation='Fixed deduplicated FineTome examples after index3000;32 monitor conversations and256 separate final conversations; native common scorer',
        precision_scope='The32K QAT MFU result is separate. Matching NF4 bytes/targets/objective is required in this notebook comparison.')
    write(plan_path, plan)
    sources = [HERE / 'controller.py', HERE / 'protocol.py', HERE.parent / 'gpu_queue.py',
        HERE.parent / 'telemetry.py', ROOT / 'benchmarks/gpu_setup/run.py', link / label / 'plan.json',
        *[link / label / 'source' / p.name for p in source.glob('*.py')], *inputs]
    from counters import dependencies
    plan['counter_runtime_sha256'] = {str(p): sha(p) for p in dependencies()}
    write(plan_path, plan)
    sources.append(HERE / 'counters.py')
    manifest = dict(label=label, kind='performance', gpus=list(range(6)), cpu_threads=26,
        worker_threads=4, max_ram_gib=208, timeout_seconds=seconds+1860,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(HERE / 'controller.py'),
            '--plan', str(plan_path), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in sources},
        decision='User requests Kaggle31B default SFT multi-GPU convergence: baseline2h then matched optimized arm,10min checkpoints. '
            'Same exclusive GPUs0–5 allocation retains global batch4; GPU6 excluded. '
            + ('Baseline uses original balanced placement. ' if arm == 'unsloth' else
               'Candidate uses measured fast-card placement:20 text layers per5090 GPU0/1/5, vision on4090 GPU2. '
               'GPU3/4 remain reserved and included in energy; no six-active-card compute claim. ')
            +
            'Bounded true-update pilot precedes1h stages with full Adam/scheduler/RNG resume;192GiB container RAM/24CPU. '
            'A five-step gradient-norm screen cannot establish convergence; keep this NF4 notebook cohort separate from QAT32K MFU.')
    gpu_queue.validate(manifest)
    write(directory / 'queue.json', manifest)
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', required=True)
    parser.add_argument('--arm', choices=('unsloth', 'optimized'), default='unsloth')
    parser.add_argument('--seconds', type=int, default=3600)
    parser.add_argument('--pilot-steps', type=int, default=0)
    parser.add_argument('--resume')
    parser.add_argument('--prior-seconds', type=float, default=0.)
    parser.add_argument('--initial-adapter')
    args = parser.parse_args()
    print(prepare(args.label, args.arm, args.seconds, args.pilot_steps, args.resume,
                  args.prior_seconds, args.initial_adapter))
