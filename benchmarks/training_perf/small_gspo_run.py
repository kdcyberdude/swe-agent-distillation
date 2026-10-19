"""Prepare or execute the maintained small GSPO recipe through the GPU queue."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARTIFACTS = Path('/alex/gemma_swe_artifacts/small_gspo_20261015')
DATA = Path('/alex/gemma_swe_artifacts/gspo_mfu10_live_20261013/small_gspo_sustained900_v1/fresh_prep_v4/dataset.jsonl')
PROOFS = Path('/alex/gemma_swe_artifacts/gspo_mfu10_live_20261013/six_gpu_v1')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def prepare(label, mode='pilot', candidate='baseline', profile=False, pilot_steps=3, profile_warmup=False,
            balanced_groups=False, batch_5090=False, profile_generation=False, decode_graph=False,
            retain_attention_inputs=False, grouped_decode=False):
    sys.path.insert(0, str(HERE))
    import gpu_queue
    if not label or not label.replace('-', '').replace('_', '').isalnum():
        raise ValueError('Use a fresh simple queue label')
    if mode not in ('pilot', 'sustained') or candidate not in ('baseline', 'bmm', 'score') or not 1 <= pilot_steps <= 4:
        raise ValueError('Unsupported recipe or cost bound')
    if candidate == 'score' and mode != 'pilot':
        raise ValueError('Scored attention requires a bounded learner pilot')
    if (profile or profile_generation) and mode != 'pilot':
        raise ValueError('Profiling is diagnostic and cannot qualify sustained MFU')
    if profile_warmup and (profile or candidate not in ('bmm', 'score')):
        raise ValueError('Warmup-only native profile requires an optimized continuation')
    if profile_generation and pilot_steps < 2:
        raise ValueError('Generation profiling requires the second cycle')
    if decode_graph and (mode != 'pilot' or profile_generation):
        raise ValueError('Native decode graphs require a separate bounded pilot')
    if grouped_decode and mode != 'pilot':
        raise ValueError('Grouped decode requires a bounded actor pilot')
    if retain_attention_inputs and (mode != 'pilot' or candidate not in ('bmm', 'score')):
        raise ValueError('Retain full attention inputs only in an optimized pilot')
    directory = ARTIFACTS / label
    directory.mkdir(parents=True, exist_ok=False)
    link = ROOT / 'benchmarks/results/training_perf/small_gspo_20261015'
    if not link.exists():
        link.symlink_to(ARTIFACTS, target_is_directory=True)
    if link.resolve() != ARTIFACTS:
        raise ValueError('Result symlink differs from artifact disk')
    source = directory / 'source'
    source.mkdir()
    for path in (HERE / 'small_gspo').glob('*.py'):
        shutil.copy2(path, source / path.name)
    for name in ('common.py', 'generation.py', 'e2b_local_attention.py'):
        shutil.copy2(HERE / 'rl_baselines' / name, source / name)
    if candidate in ('bmm', 'score'):
        for name in ('small_sft_bmm_attention.py', 'small_sft_flash_attention.py'):
            shutil.copy2(HERE / name, source / name)
    if candidate == 'score':
        shutil.copy2(HERE / 'small_sft_score_attention.py', source / 'small_sft_score_attention.py')
    if grouped_decode:
        shutil.copy2(HERE / 'research/baseline32k-D512-GQA-decode-BF16P-candidate-v3.py',
                     source / 'grouped_decode.py')
    shutil.copy2(DATA, directory / 'dataset.jsonl')
    proofs = []
    for name in ('SM120-proof.json', 'SM89-proof.json'):
        shutil.copy2(PROOFS / name, directory / name)
        proofs.append(str(directory / name))
    model = ROOT / 'models/gemma-4-E2B-it'
    seconds = 2100 if mode == 'pilot' else 5400
    plan = dict(name='small-GSPO-' + candidate, label=label, mode=mode, candidate=candidate,
        balanced_groups=balanced_groups, batch_5090=batch_5090,
        decode_graph=decode_graph,
        grouped_decode=grouped_decode,
        retain_attention_inputs=retain_attention_inputs,
        profile=profile, profile_generation=profile_generation, profile_warmup=profile_warmup,
        profile_rank=2, pilot_steps=pilot_steps, worker='worker.py',
        model_path=str(model), gpu_uuids=gpu_queue.UUIDS,
        dataset_path=str(directory / 'dataset.jsonl'), dataset_sha256=sha(directory / 'dataset.jsonl'),
        model_config_sha256=sha(model / 'config.json'), attention_proofs=proofs,
        runtime='/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1',
        image='sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c',
        source_dir=str(source), artifact_root='/alex/gemma_swe_artifacts',
        plan_path=str(directory / 'plan.json'), byte_sampler=str(HERE / 'small_gspo/byte_sampler.py'),
        worker_seconds=seconds, sources={})
    for path in [*source.glob('*.py'), directory / 'dataset.jsonl', *map(Path, proofs), model / 'config.json']:
        plan['sources'][str(path)] = sha(path)
    write(directory / 'plan.json', plan)
    pinned = [HERE / 'small_gspo/controller.py', HERE / 'rl_baselines/controller.py', HERE / 'rl_baselines/common.py',
        HERE / 'telemetry.py', HERE / 'references.json', HERE / 'gpu_queue.py',
        ROOT / 'benchmarks/gpu_setup/run.py', *[HERE / 'small_gspo' / n for n in ('byte_sampler.py', 'counter_host.py')]]
    # The canonical queue pins repository paths, including symlinked artifacts.
    pinned += [link / label / 'plan.json', link / label / 'dataset.jsonl']
    pinned += [link / label / p.name for p in map(Path, proofs)]
    pinned += [link / label / 'source' / p.name for p in source.glob('*.py')]
    for name in ('build.json', 'collector.cpp'):
        build_link = link / 'collector'
        if not build_link.exists():
            build_link.symlink_to('/alex/gemma_swe_artifacts/rl_baselines_20261013/byte_collector_v3', target_is_directory=True)
        pinned.append(build_link / name)
    manifest = dict(label=label, kind='performance', gpus=list(range(6)), cpu_threads=24,
        worker_threads=4, max_ram_gib=192, timeout_seconds=seconds+60,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(HERE / 'small_gspo/controller.py'),
                 '--plan', str(directory / 'plan.json'), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in pinned},
        decision=f'User-requested small E2B GSPO {mode}; G8/r32/real near32K, original sequence clips and calibration rewards. '
            f'Bound {seconds}s/24CPU/192GiB; six actual UUID-assigned DDP ranks, GPU6 excluded. '
            'CPU objective/reward/accounting contracts precede GPU work. Profiling is diagnostic; '
            'sustained run measures900 post-warmup seconds including all cycle phases and waits, DRAM/PCIe and energy. '
            'No zero-variance group filtering or learning-quality claim.')
    gpu_queue.validate(manifest)
    write(directory / 'queue.json', manifest)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--label', required=True)
    prep.add_argument('--mode', choices=('pilot', 'sustained'), default='pilot')
    prep.add_argument('--profile', action='store_true')
    prep.add_argument('--profile-generation', action='store_true')
    prep.add_argument('--decode-graph', action='store_true')
    prep.add_argument('--grouped-decode', action='store_true')
    prep.add_argument('--retain-attention-inputs', action='store_true')
    prep.add_argument('--profile-warmup', action='store_true')
    prep.add_argument('--candidate', choices=('baseline', 'bmm', 'score'), default='baseline')
    prep.add_argument('--balanced-groups', action='store_true')
    prep.add_argument('--batch-5090', action='store_true')
    prep.add_argument('--pilot-steps', type=int, default=3)
    run = commands.add_parser('run')
    run.add_argument('--plan', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(prepare(args.label, args.mode, candidate=args.candidate, profile=args.profile,
                      pilot_steps=args.pilot_steps, profile_warmup=args.profile_warmup,
                      balanced_groups=args.balanced_groups, batch_5090=args.batch_5090,
                      profile_generation=args.profile_generation, decode_graph=args.decode_graph,
                      retain_attention_inputs=args.retain_attention_inputs, grouped_decode=args.grouped_decode))
    else:
        sys.path[:0] = [str(HERE / 'rl_baselines'), str(HERE)]
        spec = importlib.util.spec_from_file_location('small_gspo_controller', HERE / 'rl_baselines/controller.py')
        controller = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(controller)
        raise SystemExit(controller.run(json.loads(args.plan.read_text()), args.output.resolve()))


if __name__ == '__main__':
    main()
