"""Measure fixed-PID setup-slot headroom from closed actor event prefixes."""
import hashlib
import json
import os
from pathlib import Path
import resource
from statistics import median

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def analyze(name):
    audit = read(HERE.parent / name / 'closed_audit.json')
    root = Path(audit['run'])
    window = read(root / 'performance/window.json')
    lo, hi = window['start_monotonic'] * 1e9, window['end_monotonic'] * 1e9
    paths = sorted((root / 'episodes').glob('*/actor_stderr.log'))
    paths += sorted((root / 'prior_attempts').glob('*/*/actor_stderr.log'))
    events, inputs, attempts = [], [], {}
    for path in paths:
        digest, consumed, rows = hashlib.sha256(), 0, []
        with path.open('rb') as stream:
            for line in stream:
                digest.update(line)
                consumed += len(line)
                if b'setup_admission' in line:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get('type') == 'setup_admission':
                        assert row['slots'] == 8 and 0 <= row['slot'] < 8
                        rows.append(row)
                        if row['event'] == 'released':
                            break
                if consumed > 2 * 2**20:
                    break
        if not rows:
            continue
        key = str(path.relative_to(root))
        attempts[key] = {r['event']: r for r in rows}
        events += [(r['monotonic_ns'], key, r) for r in rows]
        inputs.append(dict(path=str(path), consumed_prefix_bytes=consumed, prefix_sha256=digest.hexdigest()))
    events.sort(key=lambda row: (row[0], row[1]))
    waiting, active = set(), [set() for _ in range(8)]
    slot_seconds, queued_empty_seconds = [0.] * 8, 0.
    queued_idle_slot_seconds = queued_actor_seconds = 0.
    handoff_overlap_seconds = 0.
    previous = events[0][0]
    for timestamp, key, event in events:
        seconds = max(0, min(timestamp, hi) - max(previous, lo)) / 1e9
        busy = sum(bool(s) for s in active)
        for slot in range(8):
            slot_seconds[slot] += seconds * bool(active[slot])
        queued_actor_seconds += seconds * len(waiting)
        if waiting and busy < 8:
            queued_empty_seconds += seconds
            queued_idle_slot_seconds += seconds * (8 - busy)
        if any(len(s) > 1 for s in active):
            handoff_overlap_seconds += seconds
        if timestamp > hi:
            break
        if event['event'] == 'waiting':
            waiting.add(key)
        elif event['event'] == 'acquired':
            waiting.discard(key)
            active[event['slot']].add(key)
        elif event['event'] == 'released':
            waiting.discard(key)
            active[event['slot']].discard(key)
        previous = timestamp
    waits, holds = [], []
    for attempt in attempts.values():
        if 'acquired' in attempt and lo <= attempt['acquired']['monotonic_ns'] <= hi:
            if 'waiting' in attempt:
                waits.append((attempt['acquired']['monotonic_ns'] - attempt['waiting']['monotonic_ns']) / 1e9)
            if 'released' in attempt and attempt['released'].get('held'):
                holds.append((attempt['released']['monotonic_ns'] - attempt['acquired']['monotonic_ns']) / 1e9)
    span = (hi - lo) / 1e9
    return dict(name=name, window=window, actor_logs=len(paths), event_logs=len(inputs), events=len(events),
        slots=8, slot_busy_seconds=slot_seconds,
        fraction_of_slot_capacity_busy=sum(slot_seconds) / (8 * span),
        seconds_with_waiting_actors_and_idle_slots=queued_empty_seconds,
        idle_slot_seconds_while_actors_wait=queued_idle_slot_seconds,
        fraction_of_slot_capacity_idle_while_queued=queued_idle_slot_seconds / (8 * span),
        average_waiting_actors=queued_actor_seconds / span,
        measured_acquisitions=len(waits), acquisition_wait_seconds_median=median(waits) if waits else None,
        acquired_setup_hold_seconds_median=median(holds) if holds else None,
        handoff_event_order_overlap_seconds=handoff_overlap_seconds, inputs=inputs,
        scope='Source-bound event-prefix reconstruction, not a wall-time speedup prediction. Release '
            'events occur just after close, so short handoff overlaps are conservatively counted busy. '
            'No acting model, new task, source mutation, GPU or quality/MFU qualification.')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    reports = [analyze(name) for name in ('mtp4_M32_mem95_state15_v312', 'mtp4_M32_mem200_state14_v331')]
    with (HERE / 'report.json').open('x') as stream:
        stream.write(json.dumps(dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), runs=reports), indent=2) + '\n')
    for report in reports:
        print(json.dumps({k: v for k, v in report.items() if k not in ('inputs', 'window', 'scope')}))
