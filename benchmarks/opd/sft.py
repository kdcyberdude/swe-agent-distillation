"""Supervised fine-tuning of the student on the teacher's solved episodes, on two GPUs (owner, 2026-11-30).

Stage 1 of the owner's plan: before on-policy distillation and rewards, the student learns to act like the teacher
(Inkling-2-Mini + ckpt200) from every solved teacher episode on the training tasks: cross-entropy on the teacher's
turns rendered for the student (the run directories' off-policy .json files, built by offpolicy.py), several epochs.
Each update's episodes are split between a main learner (first GPU) and a helper learner (second GPU), whose
gradient sums are added (trainer.py export/merge), so the step is the one a single learner would take.

Settings follow Google's Gemma QLoRA guide (learning rate 2e-4, 3 epochs, constant rate after a 3% warm-up, gradient
clip 0.3); the adapter shape is the distillation trainer's (rank 32, alpha 32: the same scale as the guide's 16/16),
so stage 2 continues from it. Each episode weighs 1 (its turns' weights sum to 1). A fixed 5% of the tasks (by hash)
is held out: their mean NLL is measured after every epoch.

    python benchmarks/opd/sft.py --out DIR --main-gpu UUID --helper-gpu UUID [--resume]
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from loss import merge_stats  # noqa: E402
from run import ARTIFACTS, ROOT, Trainer  # noqa: E402

INDEXES = [ARTIFACTS / 'opd/pure_20261128/verified7/index.jsonl', *sorted((ARTIFACTS / 'opd').glob('*/offpolicy-live/index.jsonl'))]
EVAL_TASKS = ARTIFACTS / 'opd/pure_20261128/eval_teacher_solved.json'


def episodes():
    """Every solved teacher episode on a training task, once (by its source directory)."""
    barred = set(json.loads(EVAL_TASKS.read_text()))
    rows = {}
    for index in INDEXES:
        for line in index.read_text().splitlines():
            row = json.loads(line)
            if row.get('kind') == 'teacher' and row['task'] not in barred and Path(row['path']).exists():
                rows.setdefault(row['source'], row)
    return sorted(rows.values(), key=lambda r: r['source'])


def held_out(task, share=0.05):
    return int(hashlib.sha256(task.encode()).hexdigest(), 16) % 1000 < 1000 * share


def halves(batch):
    """Two lists of paths with about equal context tokens (largest first, each to the lighter side)."""
    sides, load = ([], []), [0, 0]
    for row in sorted(batch, key=lambda r: -r['context_tokens']):
        side = load.index(min(load))
        sides[side].append(row['path'])
        load[side] += row['context_tokens']
    return sides


def stop_on_signal(*_):
    raise KeyboardInterrupt  # So `finally` closes both learners (a background job ignores SIGINT; use SIGTERM).


def main():
    import signal
    signal.signal(signal.SIGTERM, stop_on_signal)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--main-gpu', required=True)
    parser.add_argument('--helper-gpu', required=True)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch', type=int, default=8, help='Episodes per update')
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--warmup-share', type=float, default=0.03)
    parser.add_argument('--clip-norm', type=float, default=0.3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--init-adapter', type=Path, help='Start from this adapter (default: a new LoRA)')
    parser.add_argument('--resume', action='store_true', help='Continue from OUT/checkpoints/latest')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = episodes()
    train = [r for r in rows if not held_out(r['task'])]
    valid = [r for r in rows if held_out(r['task'])]
    per_epoch = (len(train) + args.batch - 1) // args.batch
    total = per_epoch * args.epochs
    warmup = max(1, round(args.warmup_share * total))
    plan = dict(vars(args), out=str(out), init_adapter=str(args.init_adapter) if args.init_adapter else None,
                train_episodes=len(train), train_tasks=len({r['task'] for r in train}), valid_episodes=len(valid),
                train_target_tokens=sum(r['target_tokens'] for r in train),
                train_context_tokens=sum(r['context_tokens'] for r in train),
                updates_per_epoch=per_epoch, updates=total, warmup_updates=warmup)
    (out / 'plan.json').write_text(json.dumps(plan, indent=1))
    (out / 'episodes.json').write_text(json.dumps(dict(train=[r['path'] for r in train], valid=[r['path'] for r in valid])))
    print(json.dumps(plan), flush=True)

    latest = out / 'checkpoints/latest'
    done = json.loads((latest / 'progress.json').read_text())['updates'] if args.resume and latest.exists() else 0
    old = ARTIFACTS / 'e4b_compaction_sft_20261106'
    command = ['uv', 'run', '--offline', '--no-project', '--python', str(ROOT / 'benchmarks/.venv/bin/python'), 'python',
               str(HERE / 'trainer.py'), '--lr', str(args.lr), '--lmbda', '0', '--warmup', str(warmup),
               '--clip-norm', str(args.clip_norm), '--pack-tokens', '0', '--batch-tokens', '0']
    def env(gpu, work):
        (out / work).mkdir(exist_ok=True)
        return dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                    PYTHONPATH=f'{old}/tensorboard-deps:{old}/deps:{ARTIFACTS}/e4b_distillation_20261106/deps',
                    HF_HOME=str(out / work / 'huggingface'), UNSLOTH_COMPILE_LOCATION=str(out / work / 'unsloth'),
                    UNSLOTH_DISABLE_STATISTICS='1', TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled',
                    UV_CACHE_DIR='/tmp/e4b-audit-uv-cache', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    start = ['--resume', str(latest.resolve())] if done else (['--init-adapter', str(args.init_adapter)] if args.init_adapter else [])
    log = (out / 'trainer.log').open('a')
    with concurrent.futures.ThreadPoolExecutor(2) as pool:  # Both learners load at once.
        main_future = pool.submit(Trainer, command + ['--work', str(out / 'work-main')] + start,
                                  env(args.main_gpu, 'work-main'), log)
        helper_future = pool.submit(Trainer, command + ['--work', str(out / 'work-helper')],
                                    env(args.helper_gpu, 'work-helper'), log)
        main, helper = main_future.result(), helper_future.result()
    events = (out / 'events.jsonl').open('a')
    def record(**fields):
        fields['utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        events.write(json.dumps(fields) + '\n')
        events.flush()
        print(json.dumps(fields), flush=True)
    record(event='ready', main=main.ready, helper=helper.ready, resumed_at=done)
    shared = out / 'work-main/current_adapter'
    part = Path('/dev/shm') / f'sft-{out.name}-{os.getpid()}-helper.pt'

    def sync_helper():
        main('adapter', path=str(shared))
        helper('load_adapter', path=str(shared))

    def both(main_paths, helper_paths):
        """Both learners add their episodes' NLL gradients at once; returns their statistics. Episodes go one at a
        time, largest first, to whichever learner is free: a fixed split by tokens left the helper idle for a third
        of each update (an episode's cost grows faster than its token count)."""
        sizes = {row['path']: row['context_tokens'] for row in rows}
        queue = sorted(main_paths + helper_paths, key=lambda path: -sizes.get(path, 0))
        lock = threading.Lock()
        def work(learner):
            total = {}
            while True:
                with lock:
                    if not queue:
                        return total
                    path = queue.pop(0)
                reply = learner('accumulate_offpolicy', paths=[path])
                peak = max(total.get('peak_bytes', 0), reply.pop('peak_bytes', 0))
                merge_stats(total, reply)
                total['peak_bytes'] = peak
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            a, b = pool.submit(work, main), pool.submit(work, helper)
            return a.result(), b.result()

    def validate(epoch):
        a, b = halves(valid)
        x, y = both(a, b)
        main('reset')
        helper('reset')
        nll = x.get('off_nll_sum', 0) + y.get('off_nll_sum', 0)
        weight = x.get('off_weight', 0) + y.get('off_weight', 0)
        record(event='valid', epoch=epoch, valid_nll_per_episode_token=nll / weight if weight else None,
               episodes=len(valid), oom_passes=x.get('oom_passes', 0) + y.get('oom_passes', 0))

    try:
        sync_helper()
        if not done:
            validate(0)
        for update in range(done, total):
            epoch, position = divmod(update, per_epoch)
            order = list(train)
            random.Random(f'{args.seed}:{epoch}').shuffle(order)
            batch = order[position * args.batch:(position + 1) * args.batch]
            began = time.monotonic()
            a, b = halves(batch)
            x, y = both(a, b)
            accumulated = time.monotonic() - began
            if y:  # The helper took at least one episode.
                helper('export', path=str(part))
                main('merge', path=str(part))
                part.unlink(missing_ok=True)
            step = main('step')
            sync_helper()
            record(event='update', update=update + 1, epoch=epoch + 1, episodes=len(batch),
                   train_nll_per_episode_token=step.get('off_nll_per_unit'), grad_norm=step.get('grad_norm'),
                   lr=step.get('lr'), adapter_step_norm=step.get('adapter_step_norm'),
                   target_tokens=x.get('off_tokens', 0) + y.get('off_tokens', 0),
                   context_tokens=x.get('off_context_tokens', 0) + y.get('off_context_tokens', 0),
                   oom_passes=x.get('oom_passes', 0) + y.get('oom_passes', 0),
                   seconds=round(time.monotonic() - began, 1), accumulate_seconds=round(accumulated, 1),
                   peak_gib=round(max(x.get('peak_bytes', 0), y.get('peak_bytes', 0)) / 2**30, 1))
            last_of_epoch = (update + 1) % per_epoch == 0
            if last_of_epoch or (update + 1) % 10 == 0:
                path = out / 'checkpoints' / f'update-{update + 1:04d}'
                if not path.exists():
                    main('checkpoint', path=str(path), extra=dict(updates=update + 1))
                    (path / 'progress.json').write_text(json.dumps(dict(updates=update + 1)))
                tmp = out / 'checkpoints/latest.tmp'
                tmp.unlink(missing_ok=True)
                tmp.symlink_to(path.name)
                tmp.replace(latest)
            if last_of_epoch:
                main('adapter', path=str(out / f'adapter_epoch{(update + 1) // per_epoch}'))
                validate((update + 1) // per_epoch)
        record(event='done', updates=total)
    finally:
        main.close()
        helper.close()


if __name__ == '__main__':
    main()
