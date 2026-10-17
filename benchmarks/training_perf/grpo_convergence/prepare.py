"""Freeze one bounded stage of the user-authorized convergence comparison."""
import argparse
import json
from pathlib import Path
import shutil
import sys

from protocol import NOTEBOOK_SHA, sha, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = Path('/alex/gemma_swe_artifacts/grpo_convergence_20261014')
RUNTIME = Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1')
UPSTREAM = Path('/alex/gemma_swe_artifacts/rl_baselines_20261013/upstream/Gemma4_(E2B)_Reinforcement_Learning_Sudoku_Game.ipynb')
MODEL = Path('/alex/gemma_swe_artifacts/rl_baselines_20261013/models/gemma-4-E2B-it')
IMAGE = 'sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c'


def prepare(label, arm, seconds, max_steps, pilot_steps=0, resume=None, prior=0., initial=None,
            oracle_capture=None, warmup_steps=None, evaluation_checkpoint=None, evaluation_samples=128, learner_replay=None,
            evaluation_start_group=0, replay_no_checkpoint=False, likelihood_audit=False):
    sys.path.insert(0, str(HERE.parent))
    import gpu_queue
    if sha(UPSTREAM) != NOTEBOOK_SHA:
        raise ValueError('Downloaded official notebook does not match the chosen revision')
    directory = ARTIFACTS / label
    directory.mkdir(parents=True, exist_ok=False)
    link = ROOT / 'benchmarks/results/training_perf/grpo_convergence_20261014'
    if not link.exists():
        link.symlink_to(ARTIFACTS, target_is_directory=True)
    if link.resolve() != ARTIFACTS:
        raise ValueError('Artifact symlink differs from the campaign')
    source = directory / 'source'; source.mkdir()
    for path in HERE.glob('*.py'):
        shutil.copy2(path, source / path.name)
    plan_path = directory / 'plan.json'
    state_sources = []
    if initial:
        initial_link = directory / 'initial-reference'
        initial_link.symlink_to(Path(initial).parent, target_is_directory=True)
        state_sources.append(link / label / 'initial-reference' / Path(initial).name)
        state_sources += [link / label / 'initial-reference' / 'initial-tokenizer' / path.name
            for path in (Path(initial).parent / 'initial-tokenizer').iterdir() if path.is_file()]
    for name, target in (('resume-reference', resume), ('evaluation-reference', evaluation_checkpoint)):
        if target:
            state_link = directory / name
            state_link.symlink_to(Path(target), target_is_directory=True)
            state_sources += [link / label / name / path.name for path in Path(target).iterdir() if path.is_file()]
            reference = Path(target) / 'ref'
            if reference.is_dir():
                state_sources += [link / label / name / 'ref' / path.name for path in reference.iterdir() if path.is_file()]
    extra = [HERE.parent / name for name in ('small_sft_bmm_attention.py',
        'small_sft_global_attention.py', 'small_sft_flash_attention.py', 'small_sft_rmsnorm.py',
        'small_sft_attention_cache23.py')] if arm == 'native' else []
    if learner_replay:
        replay_link = directory / 'learner-reference'
        replay_link.symlink_to(Path(learner_replay), target_is_directory=True)
        state_sources += [link / label / 'learner-reference' / name for name in
            ('learner-input-adapter.safetensors', 'learner-input-0.pt', 'learner-input-1.pt')]
    if oracle_capture:
        oracle_link = directory / 'oracle-reference'
        oracle_link.symlink_to(Path(oracle_capture), target_is_directory=True)
        state_sources += [link / label / 'oracle-reference' / name for name in
            ('global-attention.safetensors', 'global-attention.json', 'local-attention.safetensors',
             'local-attention.json', 'rms256.safetensors', 'rms512.safetensors', 'rms1536.safetensors', 'head.safetensors')]
    runtime_helper = RUNTIME / 'venv/lib/python3.12/site-packages/unsloth_zoo/rl_environments.py'
    plan = dict(label=label, arm=arm, repo_root=str(ROOT), model_path=str(MODEL),
        notebook_path=str(UPSTREAM), notebook_sha256=NOTEBOOK_SHA, helper_sha256=sha(runtime_helper),
        runtime=str(RUNTIME), source_dir=str(source), plan_path=str(plan_path), image=IMAGE,
        gpu_uuid=gpu_queue.UUIDS[1], segment_seconds=seconds, worker_seconds=seconds+1500,
        max_steps=max_steps, pilot_steps=pilot_steps, resume_checkpoint=resume,
        initial_adapter=initial,
        oracle_capture=oracle_capture,
        warmup_steps=warmup_steps,
        evaluation_checkpoint=evaluation_checkpoint, evaluation_samples=evaluation_samples,
        evaluation_start_group=evaluation_start_group, evaluation_batch_groups=16,
        learner_replay=learner_replay,
        replay_no_checkpoint=replay_no_checkpoint,
        likelihood_audit=likelihood_audit,
        effective_defaults=dict(seed=3407, beta=.001, bf16=True, fp16=False, use_bias_correction_kl=False,
            num_iterations=1, scale_rewards='group', importance_sampling_level='token', steps_per_generation=2,
            torch_empty_cache_steps=250, disable_dropout=False, generation_kwargs={}),
        model_sha256=json.loads((ARTIFACTS / 'model-sha256.json').read_text()),
        checkpoint_sha256={str(path): sha(path) for path in state_sources},
        prior_training_seconds=prior, source_sha256={str(p): sha(p) for p in [*source.glob('*.py'), *extra]},
        schedule_change='Official60-step horizon retained for pilot; longer fixed horizon shared by both2h arms',
        cohort='Official E2B Sudoku4096/r32/G2/accum2/BNPO/Adam8bit single-GPU defaults',
        bounds='All six reserved; only GPU1 computes, GPU6 excluded;8CPU/80GiB host; no MFU claim')
    if evaluation_checkpoint:
        plan['evaluation_cost_decision'] = dict(worker_seconds=seconds+1500, strategy_samples=evaluation_samples,
            reason='Ten-minute rollout samples are small and do not freshly sample the exported policy. '
                'Disjoint G2 seed blocks combine to at least128 strategies per arm; each block has a hard worker deadline. '
                'Sixteen independent G2 streams share each inference batch; private generators retain the seed protocol. '
                'Observed B2 baseline generation takes up to about190s per group; retained512-board CPU checks take seconds. '
                'This bound includes setup/compile and a margin; incomplete blocks cannot qualify quality.')
        if likelihood_audit:
            plan['evaluation_cost_decision']['reason'] = ('One actual G2 generation and learner scorer at a common trained adapter. '
                'CPU algebra and primitive gates cannot detect cached-decoder versus teacher-forcing probability mismatch. '
                'No reward or optimizer update; selected token probabilities and inputs retained; hard worker deadline applies.')
    write(plan_path, plan)
    phase = ('Actual G2 actor/learner likelihood alignment at a common trained adapter; no optimizer updates.' if likelihood_audit else
        'Same-input FP32/FP64 operation forward/VJP qualification; no training updates.' if oracle_capture else
        'Replay one retained nonzero-advantage G2 learner group at a common adapter; no sampling or Adam update.' if learner_replay else
        'Fresh exported-policy quality evaluation; disjoint paired seed blocks; no training updates. See evaluation_cost_decision.' if evaluation_checkpoint else
        'Bounded real-update pilot validates loading, export and actual operands before long training.' if pilot_steps else
        'Two-hour convergence stage retains full Adam/scheduler/RNG and10min checkpoints at complete optimizer boundaries.')
    sources = [HERE / 'controller.py', HERE / 'protocol.py', HERE.parent / 'gpu_queue.py',
        HERE.parent / 'telemetry.py', ROOT / 'benchmarks/gpu_setup/run.py',
        link / label / 'plan.json', link / 'model-sha256.json'] + [link / label / 'source' / p.name for p in source.glob('*.py')] + extra + state_sources
    manifest = dict(label=label, kind='performance', gpus=list(range(6)), cpu_threads=8,
        worker_threads=4, max_ram_gib=80, timeout_seconds=seconds+1560,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(HERE / 'controller.py'),
            '--plan', str(plan_path), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in sources},
        decision='User-requested official Sudoku convergence cohort, baseline first, on matchedGPU1. '
            'CPU notebook/RNG/reward contracts passed. Bounded stage preserves default4096/r32/G2/accum2, '
            'asymmetric BNPO clips, original rewards/dataset/Adam8bit and complete updates. '
            + phase + ' '
            'all6GPU isolation with one active card is explicitly separate from the32K six-GPU MFU cohort.')
    gpu_queue.validate(manifest)
    write(directory / 'queue.json', manifest)
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', required=True)
    parser.add_argument('--arm', choices=('unsloth', 'native'), default='unsloth')
    parser.add_argument('--seconds', type=int, default=3600)
    parser.add_argument('--max-steps', type=int, default=60)
    parser.add_argument('--pilot-steps', type=int, default=0)
    parser.add_argument('--resume')
    parser.add_argument('--prior-seconds', type=float, default=0.)
    parser.add_argument('--initial-adapter')
    parser.add_argument('--oracle-capture')
    parser.add_argument('--warmup-steps', type=int)
    parser.add_argument('--evaluation-checkpoint')
    parser.add_argument('--evaluation-samples', type=int, default=128)
    parser.add_argument('--learner-replay')
    parser.add_argument('--evaluation-start-group', type=int, default=0)
    parser.add_argument('--replay-no-checkpoint', action='store_true')
    parser.add_argument('--likelihood-audit', action='store_true')
    args = parser.parse_args()
    print(prepare(args.label, args.arm, args.seconds, args.max_steps, args.pilot_steps, args.resume,
                  args.prior_seconds, args.initial_adapter, args.oracle_capture, args.warmup_steps,
                  args.evaluation_checkpoint, args.evaluation_samples, args.learner_replay, args.evaluation_start_group,
                  args.replay_no_checkpoint, args.likelihood_audit))
