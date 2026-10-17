"""Freeze a bounded six-GPU 31B QAT GSPO recipe; enqueue is explicit."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RL = HERE / 'rl_baselines'
sys.path.insert(0, str(RL))
sys.path.insert(0, str(HERE))
from common import sha, write
import gpu_queue

ARTIFACTS = Path('/alex/gemma_swe_artifacts/large_gspo_20261015')
DATA = Path('/alex/gemma_swe_artifacts/rl_baselines_20261013/rl-baseline-our-31b-qat-32k-r32-900s-v54/dataset.jsonl')


def prepare(label, *, attention='native_pack', mode='pilot', updates=1, replay=None, profile=False, reuse_mlp=False,
            resident_learner=False, resident_admission=None, actor_control=None):
    if attention not in ('native', 'sft_fused', 'native_pack') or mode not in ('pilot', 'sustained'):
        raise ValueError('Known attention provider and measurement mode required')
    if not 1 <= updates <= 3 or replay and (mode != 'pilot' or updates != 1):
        raise ValueError('Bounded one-to-three updates; replay is a single diagnostic')
    if profile and (mode != 'pilot' or updates != 1):
        raise ValueError('Profiler is restricted to one-update diagnostic pilots')
    if resident_learner and not replay:
        if not resident_admission or not actor_control:
            raise ValueError('Resident generation requires retained-group admission and native actor controls')
        import large_gspo_resident
        large_gspo_resident.require_admission(resident_admission)
    directory = ARTIFACTS / label
    directory.mkdir(parents=True, exist_ok=False)
    link = ROOT / 'benchmarks/results/training_perf/large_gspo_20261015'
    if not link.exists():
        link.symlink_to(ARTIFACTS, target_is_directory=True)
    if link.resolve() != ARTIFACTS:
        raise ValueError('Large GSPO artifact link mismatch')
    source = directory / 'source'
    source.mkdir()
    # Freeze the existing rollout/controller closure in this private namespace.
    for path in RL.glob('*.py'):
        shutil.copy2(path, source / path.name)
    for name in ('large_gspo_prepare.py', 'large_gspo_run.py', 'large_gspo_objective.py', 'large_gspo_data.py',
                 'large_gspo_attention.py', 'large_gspo_profile.py', 'large_sft_attention.py'):
        shutil.copy2(HERE / name, source / name)
    shutil.copy2(HERE / 'large_gspo_resident.py', source / 'large_gspo_resident.py')
    shutil.copy2(HERE / 'large_gspo_actor_control.py', source / 'large_gspo_actor_control.py')
    if attention == 'native_pack':
        shutil.copy2(HERE / 'large_gspo_native_pack.py', source / 'large_gspo_native_pack.py')
    dataset = directory / 'dataset.jsonl'
    shutil.copy2(DATA, dataset)
    groups = []
    replay_contracts = set()
    if replay:
        for rank in range(6):
            path = ROOT / f'benchmarks/results/training_perf/gpu_queue/jobs/{replay}/worker/consumer/run/rank{rank}/retained-group-0.json'
            value = json.loads(path.read_text())
            if value['initial_or_current_step'] != 0 or value['dataset_sha256'] != sha(dataset):
                raise ValueError('Replay requires original seed7 groups and exact dataset')
            replay_contracts.add(value.get('reward_contract', 'retained correctness + format replay'))
            target = directory / f'group{rank}.json'
            shutil.copy2(path, target)
            groups.append(str(target))
    if len(replay_contracts) > 1:
        raise ValueError('Replay reward contracts differ across ranks')
    calibration = 'correctness + format +0.25 Brier calibration; equal-response reduction'
    reward_contract = next(iter(replay_contracts)) if replay else calibration
    plan_path = directory / 'plan.json'
    model = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
    checkpoint = model / 'model.safetensors'
    info = checkpoint.stat()
    actor_controls, actor_files, admission_file = [], [], None
    if resident_learner and not replay:
        proof = large_gspo_resident.require_admission(resident_admission)
        if (proof['checkpoint_stat'] != [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
                or proof['model_config_sha256'] != sha(model/'config.json')):
            raise ValueError('Resident admission uses a different initial checkpoint')
        control = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / actor_control
        command = json.loads((control/'job.json').read_text())['command']
        control_plan = json.loads(Path(command[command.index('--plan')+1]).read_text())
        if (control_plan['checkpoint_stat'] != [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
                or control_plan['model_config_sha256'] != sha(model/'config.json')
                or control_plan['dataset_sha256'] != sha(dataset)):
            raise ValueError('Actor controls require the same initial checkpoint and dataset')
        destination = directory/'actor-control'
        destination.mkdir()
        for rank in range(6):
            original = control/f'worker/consumer/run/rank{rank}'
            evidence = json.loads((original/'result.json').read_text())
            if not (evidence.get('qat_actor_representation_gate', {}).get('passed')
                    and evidence.get('qat_fused_decode_gate', {}).get('passed')):
                raise ValueError('Passed native prefill/decode controls required on every GPU')
            paths = {}
            for name, filename in [('prefill', 'actor-represented-gate.pt'), ('decode', 'fused-decode-represented-gate.pt')]:
                target = destination/f'rank{rank}-{name}.pt'
                shutil.copy2(original/filename, target)
                paths[name] = str(target)
                actor_files.append(target)
            target = destination/f'rank{rank}-evidence.json'
            shutil.copy2(original/'result.json', target)
            actor_files.append(target)
            actor_controls.append(paths)
        admission_file = directory/'resident-admission.json'
        shutil.copy2(resident_admission, admission_file)
        actor_files.append(admission_file)
    plan = dict(name='large-gspo-31b-qat', label=label, objective='GSPO', mode=mode,
        learner_attention=attention, pilot_updates=updates, profile=profile, reuse_mlp=reuse_mlp,
        resident_learner=resident_learner, resident_attempt=uuid.uuid4().hex if resident_learner else None,
        native_actor_controls=actor_controls, resident_admission_file=str(admission_file) if admission_file else None,
        model_path=str(model), model_config_sha256=sha(model / 'config.json'),
        checkpoint_stat=[info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns],
        gpu_uuids=gpu_queue.UUIDS, source_dir=str(source), worker='large_gspo_run.py',
        plan_path=str(plan_path), dataset_path=str(dataset), dataset_sha256=sha(dataset),
        context_cap=32768, lora_rank=32, group_size=2, post_warmup_seconds=900,
        epsilon_low=.0003, epsilon_high=.0004, beta=0., learning_rate=1e-5,
        reward=reward_contract, replay_calibration=reward_contract == calibration,
        capture_gradients=bool(replay),
        byte_sampler=str(RL / 'byte_sampler_v3.py'),
        worker_seconds=(1200 if resident_learner else 3600) if mode == 'pilot' else (3540 if resident_learner else 7140),
        host_ram_gib=207, qat_cpu_shards=True, qat_gpu_kv=True, qat_bf16_attention=True,
        qat_actor_inference=not bool(replay), qat_fused_decode=not bool(replay),
        qat_async_weights=False, replay_groups=groups,
        sources={str(path): sha(path) for path in source.glob('*.py')})
    write(plan_path, plan)
    files = [RL / 'native_controller.py', RL / 'common.py',
        RL / 'byte_sampler_v3.py', HERE / 'telemetry.py', HERE / 'gpu_queue.py',
        HERE / 'references.json', ROOT / 'benchmarks/gpu_setup/run.py',
        HERE / 'research/gspo_mfu10_20261013_root_v1/live_measurement_v1/measurement_host.py',
        HERE / 'research/baseline32k-pm20-collector-v1.cpp']
    files += [link / label / 'plan.json', link / label / 'dataset.jsonl']
    files += [link / label / path.relative_to(directory) for path in actor_files]
    files += [model / 'config.json', model / 'generation_config.json', model / 'tokenizer_config.json']
    if attention == 'native_pack':
        import large_gspo_native_pack
        files += large_gspo_native_pack.source_files()
    if reuse_mlp:
        files += [HERE / 'large_sft_projection_reuse.py',
            HERE / 'research/sft31-current-grouped-training-binding-resume-20261009-helper-v1.py',
            HERE / 'research/sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py']
    if resident_learner:
        import large_gspo_resident
        files += large_gspo_resident.source_files()
    files += [link / label / 'source' / path.name for path in source.glob('*.py')]
    files += [link / label / Path(path).name for path in groups]
    for name in ('build.json', 'collector.cpp'):
        files.append(ROOT / 'benchmarks/results/training_perf/rl_baselines_20261013/byte_collector_v3' / name)
    tracked = subprocess.check_output(['git', 'ls-files', 'grpo_workstation_lab/adapters', 'benchmarks/resum_training.py'],
        cwd=ROOT, text=True).splitlines()
    files += [ROOT / path for path in tracked if path.endswith('.py')]
    manifest = dict(label=label, kind='diagnostic' if replay else 'performance', gpus=list(range(6)),
        cpu_threads=24, worker_threads=4, max_ram_gib=208, timeout_seconds=plan['worker_seconds'] + 60,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(RL / 'native_controller.py'),
            '--plan', str(plan_path), '--output', '{output}'],
        source_sha256={str(path): sha(path) for path in files},
        environment={'PYTORCH_ALLOC_CONF': 'expandable_segments:False', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
        decision='User-requested31B QAT GSPO/rank32/32768 combined cap; native rollout probabilities/reward/AdamW. '
            'Sequence ratio/clipping/equal-response objective CPU-tested. '
            'Selected SFT attention must pass forward/QKV FP64 gates before model load. '
            f'Bound{plan["worker_seconds"]}s/24CPU/208GiB; actual GPUs0–5; GPU6 excluded. '
            + ('Retained initial-model replay diagnoses learner only; no end-to-end MFU claim.' if replay else
               'Full sampled cycles; pilot is provisional, sustained mode measures900s after full warmup. '
               'Zero-variance groups and genuine nonzero updates remain separate.'))
    if profile:
        manifest['decision'] += (' Profile only the first learner backward on rank2, after a retained604s learner '
            'showed72s forward and532s backward. This attributes kernels/rematerialization/transfers; '
            'record_shapes/profile_memory/stack recording are disabled and timing is diagnostic. '
            f'The existing207GiB/{plan["worker_seconds"]}s guards also bound profiler overhead.')
    if resident_learner:
        manifest['decision'] += (' Resident learner reuses existing SFT raw-shard/four-layer checkpoint scheduling; '
            'same frozen packed forwards and BF16 input VJPs,220 replicated LoRA tensors,per-response six-rank AVG before G2 accumulation. '
            'Compare first-update adapter/Adam states against the unchanged native-pack pilot; retain full candidate gradients. '
            + ('Generation is excluded and no full-cycle MFU claim is permitted.' if replay else
               'Matched adapter/Adam numerical admission is pinned; fresh actor probes must exactly match retained native controls. '
               'Fresh generation/reward/scoring/update/communication remain inside measured cycles.'))
    if resident_learner and not replay:
        large_gspo_resident.require_configuration(proof, plan, manifest)
    gpu_queue.validate(manifest)
    write(directory / 'queue.json', manifest)
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', required=True)
    parser.add_argument('--attention', choices=('native', 'sft_fused', 'native_pack'), default='native_pack')
    parser.add_argument('--mode', choices=('pilot', 'sustained'), default='pilot')
    parser.add_argument('--updates', type=int, default=1)
    parser.add_argument('--replay-job')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--reuse-mlp', action='store_true')
    parser.add_argument('--resident-learner', action='store_true')
    parser.add_argument('--resident-admission', type=Path)
    parser.add_argument('--actor-control-job')
    args = parser.parse_args()
    print(prepare(args.label, attention=args.attention, mode=args.mode, updates=args.updates,
                  replay=args.replay_job, profile=args.profile, reuse_mlp=args.reuse_mlp,
                  resident_learner=args.resident_learner, resident_admission=args.resident_admission,
                  actor_control=args.actor_control_job))
