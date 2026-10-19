"""Retained-group GSPO trial: save one native decoder graph per group4.

Reuse the existing SFT tail lifetime proof. Forward arithmetic, original MLP
tiles, raw-weight gathers, per-response gradient averaging and AdamW stay fixed.
This diagnostic cannot launch fresh rollouts or qualify complete-cycle MFU.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
from types import FunctionType, SimpleNamespace

import large_gspo_resident as resident
import large_gspo_run as parent
import large_sft_tail_checkpoint as tail

ROOT = Path(os.environ.get('RL_BASELINE_REPO_ROOT', Path(__file__).resolve().parents[2]))
HERE = ROOT / 'benchmarks/training_perf'


def install_tail(policy, audit):
    binding = policy._gspo_resident
    binding.grouped_forward = tail.grouped_forward(binding.grouped_forward)
    scheduler = binding.modules['scheduler']
    original = scheduler.scope

    @contextmanager
    def scope(policy, torch, grouped_forward, function, transport, weights, *, enabled=False):
        with tail.binding(policy, weights, enabled=enabled) as stats:
            audit.setdefault('gspo_saved_tail', []).append(stats)
            with original(policy, torch, grouped_forward, function, transport, weights,
                          enabled=enabled) as checkpoint:
                yield checkpoint
        if not stats['restored'] or stats['saved_tail_entries'] != 15:
            raise ValueError('Every full response must consume and restore all15 saved tails')
    scheduler.scope = scope


def initialize(torch, factory, policy, base, plan, audit):
    policy, mesh = resident.initialize(torch, factory, policy, base, plan, audit)
    install_tail(policy, audit)
    return policy, mesh


def run(plan, output):
    if (not plan.get('saved_tail') or not plan.get('resident_learner')
            or not plan.get('replay_groups') or plan['mode'] != 'pilot'
            or plan['pilot_updates'] != 1 or plan.get('qat_actor_inference')):
        raise ValueError('Saved-tail trial requires one retained-group resident update; no generation')
    selected = SimpleNamespace(**{**vars(resident), 'initialize': initialize})
    worker = FunctionType(parent.run.__code__, {**vars(parent), 'large_gspo_resident': selected}, 'run')
    return worker(plan, output)


def prepare(label):
    import gpu_queue
    import large_gspo_prepare
    # This control preserves the original nonzero calibration groups. Reuse
    # unchanged native and resident controls; do not pay for their reloads.
    directory = large_gspo_prepare.prepare(label, attention='native_pack', reuse_mlp=True,
        resident_learner=True, replay='large-gspo31b-native-pack-matched-control-20261015-v2')
    source = directory / 'source'
    for path in (Path(__file__), HERE / 'large_sft_tail_checkpoint.py'):
        shutil.copy2(path, source / path.name)
    plan_path = directory / 'plan.json'
    plan = json.loads(plan_path.read_text())
    plan.update(saved_tail=True, worker=Path(__file__).name,
        sources={str(path): gpu_queue.sha(path) for path in source.glob('*.py')})
    gpu_queue.write(plan_path, plan)
    manifest = json.loads((directory / 'queue.json').read_text())
    visible = ROOT / 'benchmarks/results/training_perf/large_gspo_20261015' / label
    files = [*map(Path, manifest['source_sha256']),
             visible / 'source' / Path(__file__).name,
             visible / 'source/large_sft_tail_checkpoint.py']
    manifest.update(kind='performance', source_sha256={str(path): gpu_queue.sha(path) for path in files},
        max_gpu_memory_mib={str(i): 30000 if i in (0, 1, 5) else 24100 for i in range(6)})
    manifest['decision'] += (' Saved-tail-only learner trial following retained1.85million-kernel backward profile '
        'with50s packed-forward kernel time. Retain one decoder graph per original group4 to remove15 '
        'redundant decoder replays per response; native arithmetic and MLP checkpoint tiles stay fixed. '
        'Reuse CPU-tested SFT lifetime protocol;120raw gathers and AVG-before-BF16-G2 accumulation unchanged. '
        'Retained inputs, raw gradients,220 adapters and Adam moments compared with existing resident control, '
        'and original native2% per-tensor numerical gate retained. Original22/28GiB allocator limits and '
        '208GiB/1200s worker bound remain. This reserves all six cards for a controlled timing diagnostic '
        'and cannot establish sampled-cycle MFU or training quality. No prepared actor snapshot; expected '
        'retained outputs under4GiB. Single-tail graph trades bounded device memory for less recomputation.')
    gpu_queue.validate(manifest)
    gpu_queue.write(directory / 'queue.json', manifest)
    return visible / 'queue.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(prepare(args.prepare))
    else:
        raise SystemExit(run(json.loads(args.plan.read_text()), args.output / ('rank'+os.environ['RANK'])))
