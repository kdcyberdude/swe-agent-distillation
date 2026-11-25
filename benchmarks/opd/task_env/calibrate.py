"""Calibration ceiling: tasks resolved in their unmodified published image with the dataset's own test command.

For a random sample of published-image tasks with a SWE-rebench install_config, the image is pulled as published,
the test patch and the reference fix are applied in its checkout, and install_config.test_cmd runs over the test
patch's files (no network, 2 CPUs, 8 GiB), after the install_config pip install step, as the SWE-bench harness
does before its tests (offline: on failure once more without build isolation). Test statuses are read as the
dataset's parse_log_pytest reads them (the first token after the status in the `-rA` summary, or the id before
the status in verbose lines). A task is resolved when every FAIL_TO_PASS and PASS_TO_PASS test PASSED. That pass rate is the ceiling for the admission pipeline (validate.py).

Grader-side only: no acting model sees anything here. Images this script pulled are removed after their run.

    python3 calibrate.py --sample 40 --out ENV/calibration/<run>
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ENV, TASKS, image_id, pull  # noqa: E402
import validate  # noqa: E402

STATUSES = ('PASSED', 'FAILED', 'ERROR', 'SKIPPED', 'XFAIL', 'XPASS')
RUN = r'''set -u
cd "${WORKDIR:-/testbed}"
for conda in /opt/conda /opt/miniconda3; do
  if [ -f $conda/bin/activate ] && [ -d $conda/envs/testbed ]; then . $conda/bin/activate testbed; break; fi
done
git apply -v /calib/test.patch && git apply -v /calib/gold.patch || { echo "CALIBRATION: patch failed"; exit 90; }
%s
%s
echo "CALIBRATION: tests"
%s %s
'''


def statuses(log):
    """{test id: status} as parse_log_pytest reads them: `STATUS id ...` (-rA summary) or `id STATUS` (verbose);
    the id is one whitespace-separated token, as in the dataset's test lists. A failure anywhere wins."""
    out = {}
    for line in log.split('CALIBRATION: tests', 1)[-1].splitlines():
        tokens = line.split()
        if len(tokens) >= 2 and tokens[0] in STATUSES:
            test, status = tokens[1], tokens[0]
        elif len(tokens) >= 2 and tokens[1] in STATUSES and '::' in tokens[0]:
            test, status = tokens[0], tokens[1]
        else:
            continue
        if out.get(test) not in ('FAILED', 'ERROR'):
            out[test] = status
    return out


def installs(config):
    """The install_config pip steps (system packages are in the image already), offline."""
    steps = config.get('install') or []
    steps = [steps] if isinstance(steps, str) else steps
    lines = []
    for step in steps:
        if re.match(r'(python[\d.]* -m )?pip3? install|python[\d.]* setup\.py (develop|install|build_ext)', step):
            fallback = step.replace('pip install', 'pip install --no-build-isolation', 1)
            lines.append(f'({step}) >/tmp/install.log 2>&1 || ({fallback}) >>/tmp/install.log 2>&1 '
                         f'|| {{ echo "CALIBRATION: install failed"; tail -5 /tmp/install.log; }}')
    return '\n'.join(lines)


def test_files(patch):
    return sorted({m for m in re.findall(r'^\+\+\+ b/(\S+)', patch, re.M)})


def run(task, row, tests, config, ref, out, cpus):
    work = out / task
    work.mkdir(parents=True, exist_ok=True)
    (work / 'test.patch').write_text(row['test_patch'])
    (work / 'gold.patch').write_text(row['patch'])
    exports = ''.join(f'export {k}={shlex.quote(str(v))}\n' for k, v in (config.get('env_vars') or {}).items())
    files = ' '.join(shlex.quote(f) for f in test_files(row['test_patch']))
    if re.search(r'\S+\.py\b|\btests?/', config['test_cmd']):
        files = ''  # The command names its tests already (SWE-rebench-V2).
    (work / 'run.sh').write_text(RUN % (exports, installs(config), config['test_cmd'], files))
    present = bool(image_id(ref))
    result = dict(instance_id=task, image=ref, image_was_present=present)
    began = time.monotonic()
    if not present:
        while shutil.disk_usage('/').free < 260 * 2**30:
            time.sleep(30)
        for attempt in range(3):
            ok, message = pull(ref, timeout=1800)
            if ok or not validate.NETWORK.search(message):
                break
            time.sleep(30 * 3 ** attempt)
        if not ok:
            return dict(result, resolved=None, reason='pull_failed: ' + message[-300:])
        with (ENV / 'pulled.jsonl').open('a') as stream:  # Pulled here: removed below.
            stream.write(json.dumps(dict(image=ref, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                         calibration=True)) + '\n')
    result['pull_seconds'] = round(time.monotonic() - began, 1)
    workdir = json.loads(subprocess.check_output(['docker', 'image', 'inspect', ref], text=True))[0]['Config'].get(
        'WorkingDir') or ''
    name = f'opdcalib-{task.lower().replace("_", "-")[:40]}-{os.getpid()}'
    command = ['docker', 'run', '--rm', '--name', name, '--label', 'opd_task_env=calibrate', '--network', 'none',
               '--cpus', '2', '--cpuset-cpus', cpus, '--cpu-shares', '2', '--memory', '8g', '--memory-swap', '8g',
               '--shm-size', '2g', '-e', f'WORKDIR={workdir if workdir not in ("", "/") else "/testbed"}',
               '-v', f'{work}:/calib:ro', '--entrypoint', 'bash', ref, '/calib/run.sh']
    began = time.monotonic()
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=1800)
        log = done.stdout + done.stderr
        code = done.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True)
        log, code = 'CALIBRATION: timed out after 1800s', None
    (work / 'test.log').write_text(log)
    seen = statuses(log)
    required = tests['FAIL_TO_PASS'] + tests['PASS_TO_PASS']
    missed = [t for t in required if seen.get(t) != 'PASSED']
    result.update(seconds=round(time.monotonic() - began, 1), exit=code, tests_seen=len(seen),
                  resolved=not missed and code != 90, f2p=len(tests['FAIL_TO_PASS']), p2p=len(tests['PASS_TO_PASS']),
                  not_passed=missed[:10], not_passed_count=len(missed),
                  reason=None if not missed else 'patch_failed' if code == 90 else 'tests_not_passed')
    if not present:
        subprocess.run(['docker', 'image', 'rm', ref], capture_output=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--images', type=Path, default=Path('/alex/gemma_swe_artifacts/opd_tasks_20261125/v2/candidates.jsonl'))
    parser.add_argument('--sample', type=int, default=40)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--cpus', default='24-47')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    refs = validate.images([args.images], ['published_image'])
    configs = {json.loads(l)['task_id']: json.loads(l)['install_config']
               for l in (ENV / 'rebuild_recipes.jsonl').read_text().splitlines() if l.strip()}
    rows = {r['instance_id']: r for r in map(json.loads, (TASKS / 'tasks.jsonl').read_text().splitlines())}
    tests = {r['instance_id']: r for r in map(json.loads, (TASKS / 'grader/tests.jsonl').read_text().splitlines())}
    pool = sorted(t for t in refs if t in configs and t in rows and t in tests and configs[t].get('test_cmd'))
    sample = random.Random(args.seed).sample(pool, min(args.sample, len(pool)))
    args.out.mkdir(parents=True, exist_ok=True)
    first, last = map(int, args.cpus.split('-'))
    pairs = [f'{c},{c + 1}' for c in range(first, last, 2)]
    results = args.out / 'results.jsonl'
    finished = {json.loads(l)['instance_id'] for l in results.read_text().splitlines()} if results.exists() else set()

    def one(index, task):
        result = run(task, rows[task], tests[task], configs[task], refs[task], args.out, pairs[index % len(pairs)])
        with results.open('a') as stream:
            stream.write(json.dumps(result) + '\n')
        print(json.dumps({k: result.get(k) for k in ('instance_id', 'resolved', 'reason', 'not_passed_count')}),
              flush=True)
    with ThreadPoolExecutor(args.workers) as pool_:
        list(pool_.map(lambda item: one(*item), [(i, t) for i, t in enumerate(sample) if t not in finished]))
    done = [json.loads(l) for l in results.read_text().splitlines()]
    graded = [r for r in done if r['resolved'] is not None]
    print(json.dumps(dict(sample=len(sample), graded=len(graded), resolved=sum(r['resolved'] for r in graded),
                          rate=round(sum(r['resolved'] for r in graded) / max(1, len(graded)), 3))))


if __name__ == '__main__':
    main()
