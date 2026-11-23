"""Mark agent episodes whose outcome cannot be trusted as evidence or as training data.

An episode is quarantined for any of these reasons:

- installed_library_lookup: a command or file path touched a copy of the task's own library outside
  /workspace (site-packages, dist-packages, vendored copies, wheels). Released copies already
  contain the fix, so the run may have copied it.
- installed_library_seen: tool output showed a path inside such a copy (the episode's own Python
  resolved the library there, or a search printed it), so its checks may have run the wrong code.
- free_pass_task: the task's tests pass with no fix, so "resolved" proves nothing.
- ungradable_task: the reference fix fails this grader, so "unresolved" proves nothing.

Task status: solved (a trusted episode resolved it), solve_withdrawn (resolved only by quarantined
episodes), not_validly_attempted (no trusted episode at all), unsolved, free_pass, ungradable.
Treat solve_withdrawn and not_validly_attempted as not yet inferred: they need fresh runs.

Usage: trace_quarantine.py PROGRESS_JSONL OUTPUT_JSON [--ungradable IDS_JSON] [--free-pass IDS_JSON]
"""
import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

WARNING = ('DO NOT build datasets, skills or score claims from quarantined episodes. '
           'Use only episodes with trusted=true; a task counts as solved only through them.')


def library(instance_id):
    """Import name of the task's own library: fastapi_14258 -> fastapi."""
    return instance_id.rsplit('_', 1)[0].lower().replace('-', '_')


def trace_reasons(steps, name):
    """Return (reasons, first evidence) for one trajectory's steps."""
    lib = re.escape(name)
    copy = rf'(?:site-packages|dist-packages|_vendor|vendored)/{lib}(?:/|\b)'
    lookup = re.compile(rf'{copy}|wheels\S*/{lib}[-_]|\b{lib}[-_][\w.]+\.whl')
    seen = re.compile(copy)
    reasons, evidence = [], None
    for step in steps:
        for call in step.get('tool_calls') or []:
            arguments = call.get('arguments') or {}
            text = f"{arguments.get('command', '')} {arguments.get('filepath', '')}"
            if lookup.search(text) and 'installed_library_lookup' not in reasons:
                reasons.append('installed_library_lookup')
                evidence = evidence or text.strip()[:300]
        output = str((step.get('observation') or {}).get('content', ''))
        if seen.search(output) and 'installed_library_seen' not in reasons:
            reasons.append('installed_library_seen')
            evidence = evidence or seen.search(output).group(0)
    return reasons, evidence


def build(progress, ungradable=(), free_pass=()):
    ungradable, free_pass = set(ungradable), set(free_pass)
    latest = {}
    for line in Path(progress).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            latest[row['episode_key']] = row
    episodes, tasks = {}, {}
    for key, row in sorted(latest.items()):
        if row['status'] == 'infrastructure_error':
            continue
        instance = row['instance_id']
        reasons, evidence = [], None
        trajectory = Path(row.get('retained_directory') or '') / 'trajectory.json'
        if trajectory.is_file():
            reasons, evidence = trace_reasons(json.loads(trajectory.read_text())['steps'], library(instance))
        else:
            reasons.append('trajectory_missing')
        reasons += [name for name, ids in (('free_pass_task', free_pass), ('ungradable_task', ungradable))
                    if instance in ids]
        resolved = bool((row.get('verification') or {}).get('resolved'))
        episodes[key] = dict(instance_id=instance, rollout=int(row['rollout']), resolved=resolved,
                             trusted=not reasons, reasons=reasons, evidence=evidence)
        task = tasks.setdefault(instance, dict(episodes=0, trusted_episodes=0, resolved=0, trusted_resolved=0))
        task['episodes'] += 1
        task['trusted_episodes'] += not reasons
        task['resolved'] += resolved
        task['trusted_resolved'] += resolved and not reasons
    for instance, task in tasks.items():
        task['status'] = ('ungradable' if instance in ungradable else 'free_pass' if instance in free_pass
                          else 'solved' if task['trusted_resolved'] else 'not_validly_attempted'
                          if not task['trusted_episodes'] else 'solve_withdrawn' if task['resolved'] else 'unsolved')
    summary = dict(episodes=len(episodes), trusted_episodes=sum(e['trusted'] for e in episodes.values()),
                   reasons=dict(Counter(r for e in episodes.values() for r in e['reasons'])),
                   raw_resolved_tasks=sum(t['resolved'] > 0 for t in tasks.values()),
                   task_status=dict(Counter(t['status'] for t in tasks.values())))
    return dict(warning=WARNING, generated_utc=datetime.now(timezone.utc).isoformat(), source=str(progress),
                summary=summary, tasks=tasks, episodes=episodes)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('progress', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--ungradable', type=Path, help='JSON list of ids whose reference fix fails this grader')
    p.add_argument('--free-pass', type=Path, help='JSON list of ids whose tests pass with no fix')
    o = p.parse_args()
    ids = lambda path: json.loads(path.read_text()) if path else ()
    manifest = build(o.progress, ids(o.ungradable), ids(o.free_pass))
    o.output.write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(manifest['summary'], indent=1))
