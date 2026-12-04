"""Test a hand-built harness on one task with Inkling-2-Mini on the local GPUs (exact effort 0, official host settings).

  harness_probe.py check OVERLAY                 # validity: submission rules, no task-specific text, YAML compiles
  harness_probe.py start TASK OVERLAY LABEL      # run one episode in the background; prints the run directory
  harness_probe.py status RUN_DIR [--wait SEC]   # outcome line once done (waits up to SEC seconds)
  harness_probe.py view RUN_DIR                  # the agent's view of the episode (tool calls and outputs), no verifier data

Runs live in /alex/gemma_swe_artifacts/agent_harness_20261124/<TASK>/runs/<LABEL>/ (overlay snapshot, probe/, run.md,
result.json). Only the pass/fail outcome of the hidden tests is reported; their content is never shown.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('RECURSION_NAME', 'agent_harness_20261124')
os.environ['SOLVE_ACTOR'] = 'inkling'
sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_recursion as T  # noqa: E402

ROOT = T.ROOT


def check(overlay):
    problems = T.valid(Path(overlay).resolve())
    print('VALID' if not problems else 'INVALID:\n- ' + '\n- '.join(problems))
    return not problems


def view(run_dir, limit=1500):
    row = json.loads((Path(run_dir) / 'row.json').read_text())
    d = Path(row.get('retained_directory') or '')
    steps = json.loads((d / 'trajectory.json').read_text())['steps'] if (d / 'trajectory.json').is_file() else []
    out, calls = [], 0
    for s in steps:
        if s.get('source') != 'agent':
            continue
        if str(s.get('message') or '').strip():
            out.append('AGENT: ' + str(s['message']).strip()[:2000])
        for c in s.get('tool_calls') or []:
            calls += 1
            args = c.get('arguments') or {}
            out.append(f"CALL {calls} {c.get('function_name') or c.get('name')}: {str(args.get('command') or json.dumps(args))[:1500]}")
        obs = str((s.get('observation') or {}).get('content', ''))
        if obs and s.get('tool_calls'):
            out.append('  -> ' + obs[:limit])
    patch = (d / 'agent.patch').read_text() if (d / 'agent.patch').is_file() else ''
    return '\n'.join(out) + '\n\n## Final patch\n' + (patch or '(empty)')


def run(task, overlay, label):
    r = ROOT / task / 'runs' / label
    r.mkdir(parents=True, exist_ok=True)
    if not (r / 'overlay').exists():
        shutil.copytree(overlay, r / 'overlay')
    problems = T.valid(r / 'overlay')
    if problems:
        (r / 'result.json').write_text(json.dumps(dict(task=task, label=label, invalid=problems)))
        return
    row = T.actor_probe(task, r / 'overlay', r / 'probe')
    if row is None:
        result = dict(task=task, label=label, solved=False, outcome='no episode recorded (infrastructure problem)')
    else:
        (r / 'row.json').write_text(json.dumps(row))
        T.write_run(r / 'run.md', row)
        result = dict(task=task, label=label, solved=T.resolved(row), outcome=T.condense(row)['outcome'],
                      server_failure=T.server_failure(row))
    result['finished'] = time.strftime('%H:%M:%S')
    (r / 'result.json').write_text(json.dumps(result))


def status(run_dir, wait=0):
    f = Path(run_dir) / 'result.json'
    end = time.time() + wait
    while not f.exists() and time.time() < end:
        time.sleep(15)
    if not f.exists():
        print('RUNNING', run_dir)
        return
    r = json.loads(f.read_text())
    if r.get('invalid'):
        print('INVALID harness:', '; '.join(r['invalid']))
    else:
        print(('SOLVED' if r['solved'] else 'NOT SOLVED') + ': ' + r['outcome'], '| view:', Path(run_dir) / 'run.md')


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == 'check':
        sys.exit(0 if check(args[0]) else 1)
    elif cmd == 'start':
        task, overlay, label = args
        if task not in T.TASKS:
            sys.exit(f'unknown task {task}')
        r = ROOT / task / 'runs' / label
        if r.exists():
            sys.exit(f'{r} exists; use a new label')
        r.mkdir(parents=True)
        shutil.copytree(overlay, r / 'overlay')
        cpu = 2 * (abs(hash(label + task)) % 22)
        subprocess.Popen([sys.executable, __file__, 'run', task, str(r / 'overlay'), label],
                         env=dict(os.environ, SOLVE_CPU0=str(cpu), SOLVE_SLOTS='1'),
                         stdout=open(r / 'probe.out', 'w'), stderr=subprocess.STDOUT, start_new_session=True)
        print(r)
    elif cmd == 'run':
        run(*args)
    elif cmd == 'status':
        status(args[0], int(args[2]) if len(args) > 2 and args[1] == '--wait' else 0)
    elif cmd == 'view':
        print(view(args[0]))
