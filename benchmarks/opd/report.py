"""Throughput and GPU use of a run, per phase, from events.jsonl, waves.jsonl and gpu.csv.

    report.py RUN [FIRST_UPDATE [LAST_UPDATE]]

Learner GPU phases, per update: wait (no collected group ready), train, probe, publish_checkpoint.
Rollout GPU phases, per wave: generate (student rollouts), teacher_start (student server asleep, teacher
loading), score (teacher scoring), idle (enough groups are waiting for the learner).
GPU numbers are per-second nvidia-smi samples inside each phase.
"""
from datetime import datetime
import json
from pathlib import Path
import sys


def windows(rows, phases):
    """{phase: [(start, stop)]} from rows holding `started_epoch` and consecutive `seconds`."""
    result = {phase: [] for phase in phases}
    for row in rows:
        clock = row['started_epoch']
        for phase in phases:
            length = row['seconds'].get(phase, 0)
            result[phase].append((clock, clock + length))
            clock += length
    return result


def main():
    run = Path(sys.argv[1])
    config = json.loads((run / 'config.json').read_text())
    events = [json.loads(line) for line in (run / 'events.jsonl').read_text().splitlines()]
    first = int(sys.argv[2]) if len(sys.argv) > 2 else events[0]['update']
    last = int(sys.argv[3]) if len(sys.argv) > 3 else events[-1]['update']
    events = [e for e in events if first <= e['update'] <= last]
    span = (events[0]['started_epoch'], events[-1]['started_epoch'] + events[-1]['seconds']['total'])
    wall = span[1] - span[0]
    waves = [json.loads(line) for line in (run / 'waves.jsonl').read_text().splitlines()]
    waves = [w for w in waves if span[0] <= w['started_epoch'] + w['seconds']['total'] and w['started_epoch'] <= span[1]]
    total = lambda rows, key: sum(row.get(key) or 0 for row in rows)
    took = lambda rows, phase: sum(row['seconds'].get(phase, 0) for row in rows)
    print(f'updates {events[0]["update"]}..{events[-1]["update"]}: {len(events)} updates in {wall / 60:.1f} min '
          f'({wall / len(events):.0f} s each, {3600 * len(events) / wall:.1f} updates/h, '
          f'{3600 * len(events) * config["group_size"] / wall:.0f} rollouts/h); '
          f'policy lag {min(e["policy_lag"] for e in events)}..{max(e["policy_lag"] for e in events)} updates')
    learner = ('wait', 'train', 'probe', 'publish_checkpoint')
    print('learner time: ' + ', '.join(f'{phase} {100 * took(events, phase) / wall:.0f}% ({took(events, phase) / len(events):.0f} s)'
                                       for phase in learner))
    print(f'student training: {total(events, "sequence_tokens") / took(events, "train"):.0f} sequence tokens/s '
          f'({total(events, "context_tokens") / took(events, "train"):.0f} computed tokens/s after sharing prefixes; '
          f'{total(events, "supervised_tokens") / took(events, "train"):.0f} supervised tokens/s); '
          f'{3600 * total(events, "supervised_tokens") / wall / 1e6:.2f} M supervised tokens/h; '
          f'learner peak {max(e["train_peak_gib"] for e in events):.1f} GiB')
    rollout = ('generate', 'teacher_start', 'score')
    if waves:
        print(f'waves: {len(waves)}, {total(waves, "rollouts") / len(waves):.0f} rollouts each; ' + ', '.join(
            f'{phase} {took(waves, phase) / len(waves):.0f} s' for phase in rollout)
            + f'; busy {100 * took(waves, "total") / wall:.0f}% of the time')
        print(f'student generation: {total(waves, "generated_tokens") / took(waves, "generate"):.0f} generated tokens/s '
              f'while generating ({total(waves, "generated_tokens") / total(waves, "rollouts"):.0f} tokens and '
              f'{total(waves, "calls") / total(waves, "rollouts"):.1f} model calls per rollout)')
        print(f'teacher scoring: {total(waves, "teacher_tokens") / total(waves, "rollouts"):.0f} scored tokens and '
              f'{took(waves, "score") / total(waves, "rollouts"):.1f} s per rollout')
    samples = {}
    for line in (run / 'gpu.csv').read_text().splitlines():
        stamp, uuid, use, memory, power = [field.strip() for field in line.split(',')]
        samples.setdefault(uuid, []).append((datetime.strptime(stamp, '%Y/%m/%d %H:%M:%S.%f').timestamp(),
                                             float(use), float(memory), float(power)))
    for key, name, phases in (('learner_gpu', 'learner GPU', windows(events, learner)),
                              ('rollout_gpu', 'rollout GPU', windows(waves, rollout))):
        inside = [r for r in samples.get(config.get(key), []) if span[0] <= r[0] <= span[1]]
        if not inside:
            continue
        busy = [window for phase in phases.values() for window in phase]
        phases = dict(phases, idle=None)
        print(f'{name} ({config[key][:12]}): overall utilization {sum(r[1] for r in inside) / len(inside):.0f}%, '
              f'power {sum(r[3] for r in inside) / len(inside):.0f} W, memory peak {max(r[2] for r in inside) / 1024:.1f} GiB')
        for phase, spans in phases.items():
            if spans is None:
                part = [r for r in inside if not any(a <= r[0] < b for a, b in busy)]
            else:
                part = [r for r in inside if any(a <= r[0] < b for a, b in spans)]
            if len(part) >= 3:
                print(f'    {phase:18s} {100 * len(part) / len(inside):3.0f}% of time  utilization {sum(r[1] for r in part) / len(part):3.0f}%  '
                      f'power {sum(r[3] for r in part) / len(part):3.0f} W  '
                      f'memory mean {sum(r[2] for r in part) / len(part) / 1024:4.1f} GiB, peak {max(r[2] for r in part) / 1024:4.1f} GiB')
    probe = run / 'probe.jsonl'
    if probe.exists():
        rows = [json.loads(line) for line in probe.read_text().splitlines()]
        print('probe (fixed examples, never trained on), importance-weighted reverse-KL estimate per token by update: '
              + ', '.join(f'{r["update"]}: {r["kl_per_token"]:.4f}' for r in rows))


if __name__ == '__main__':
    main()
