"""Pin one exclusive, bounded stage of the15-minute E2B notebook study."""
import argparse
import json
from pathlib import Path
import shutil
import sys

from protocol import configuration, sha, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = Path('/alex/gemma_swe_artifacts/small_sft_convergence_20261014')
RUNTIME = Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1')
MODEL = Path('/alex/gemma_swe_artifacts/rl_baselines_20261013/models/gemma-4-E2B-it')
DATA = Path('/alex/gemma_swe_artifacts/convergence_study_20261014/datasets/FineTome-100k/data/train-00000-of-00001.parquet')
NOTEBOOK = ARTIFACTS/'upstream/Gemma4_(E2B)-Text.ipynb'
HELPERS = ('small_sft_bmm_attention.py', 'small_sft_global_attention.py',
           'small_sft_flash_attention.py', 'small_sft_attention_cache23.py')


def prepare(label, arm='unsloth', pilot_steps=0, initial=None, oracle=None, match_step=None):
    sys.path.insert(0, str(HERE.parent))
    import gpu_queue
    configuration(NOTEBOOK, '/unused', bool(pilot_steps))
    directory = ARTIFACTS/label
    directory.mkdir(parents=True, exist_ok=False)
    source = directory/'source'; source.mkdir()
    for path in [*HERE.glob('*.py'), *[HERE.parent/name for name in HELPERS]]:
        shutil.copy2(path, source/path.name)
    link = ROOT/'benchmarks/results/training_perf/small_sft_convergence_20261014'
    if not link.exists():
        link.symlink_to(ARTIFACTS, target_is_directory=True)
    if link.resolve() != ARTIFACTS:
        raise ValueError('Output symlink belongs to another study')
    inputs = [link/'upstream'/NOTEBOOK.name, link/'model-sha256.json']
    if initial:
        (directory/'initial-reference').symlink_to(Path(initial).parent, target_is_directory=True)
        inputs.append(link/label/'initial-reference'/Path(initial).name)
    if oracle:
        (directory/'oracle-reference').symlink_to(Path(oracle), target_is_directory=True)
        inputs.extend(link/label/'oracle-reference'/name for kind in ('global', 'local')
                      for name in (kind+'-attention.json', kind+'-attention.safetensors'))
    plan_path = directory/'plan.json'
    plan = dict(label=label, arm=arm, gpu_uuids=gpu_queue.UUIDS,
        model_path=str(MODEL), model_sha256=json.loads((ARTIFACTS/'model-sha256.json').read_text()),
        dataset_path=str(DATA), dataset_sha256=sha(DATA), notebook_path=str(NOTEBOOK),
        notebook_sha256=sha(NOTEBOOK), runtime=str(RUNTIME),
        image='sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c',
        source_dir=str(source), plan_path=str(plan_path), segment_seconds=900,
        worker_seconds=1800 if pilot_steps or oracle else 2700, pilot_steps=pilot_steps,
        prior_training_seconds=0., resume_checkpoint=None, initial_adapter=initial,
        quality_match_step=match_step,
        oracle_capture=oracle, hardware_counters=not bool(oracle),
        input_sha256={str(p): sha(p) for p in inputs},
        source_sha256={str(p): sha(p) for p in source.glob('*.py')},
        cohort='Official E2B text SFT: BF16/r8 alpha8/text attention+MLP/FineTome first3000/gemma-4 template/response-only/Adam8bit/global batch4',
        duration_change='User selected900 training seconds per arm, no automatic2h follow-up. '
                        'Both share10000-step linear horizon and5 warmup updates; literal60-step pilot retains notebook schedule.',
        evaluation='32 fixed deduplicated FineTome monitor conversations after3000,256 separate final conversations. '
                   'Original Unsloth scorer in both arms. Margin.01nats/token; one paired training seed.',
        bounds='Same single physicalGPU1, all six reserved for isolation and included in board energy. '
               'MFU active209.5TF/s and reserved1124.1TF/s denominators reported separately; no six-active-GPU claim.')
    from counters import dependencies
    plan['counter_runtime_sha256'] = {str(p): sha(p) for p in dependencies()}
    write(plan_path, plan)
    sources = [HERE/'controller.py', HERE/'protocol.py', HERE/'counters.py', HERE/'measured_telemetry.py', HERE.parent/'gpu_queue.py',
        HERE.parent/'telemetry.py', ROOT/'benchmarks/gpu_setup/run.py', link/label/'plan.json',
        *[link/label/'source'/p.name for p in source.glob('*.py')], *inputs]
    manifest = dict(label=label, kind='performance', gpus=list(range(6)), cpu_threads=26,
        worker_threads=4, max_ram_gib=96, timeout_seconds=plan['worker_seconds']+60,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(HERE/'controller.py'),
                 '--plan', str(plan_path), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in sources},
        decision='User-selected15min small SFT notebook comparison. '
            'First bounded actual-update screens and retained-input FP32 forward/VJP oracle; '
            'then baseline900s and candidate900s only if semantic/finite gates pass. '
            'FineTome/r8/Adam8bit masks and initial state matched; checkpoints at10min and15min. '
            'GPU6 excluded.26CPU/96GiB host,64GiB container, output/caches onAlex. '
            'Separate from the earlier six-GPU32K rank32 MFU cohort; no old baseline relabeling.')
    gpu_queue.validate(manifest)
    write(directory/'queue.json', manifest)
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', required=True)
    parser.add_argument('--arm', choices=('unsloth', 'optimized'), default='unsloth')
    parser.add_argument('--pilot-steps', type=int, default=0)
    parser.add_argument('--initial-adapter')
    parser.add_argument('--oracle-capture')
    parser.add_argument('--match-step', type=int)
    args = parser.parse_args()
    print(prepare(args.label, args.arm, args.pilot_steps, args.initial_adapter, args.oracle_capture, args.match_step))
