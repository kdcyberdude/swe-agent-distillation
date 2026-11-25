"""Admission checks for external OPD tasks, in a given order, resumable.

For each task: pull its published image (or build it: build_env.py, for OpenSWE Dockerfiles and tasks
without a recipe), then one container (the image plus the ADK runtime bundle, no
network, 2 CPUs, 8 GiB) runs entry.py validate: find the image's interpreter and repository, build the
official-layout snapshot at the base commit, prepare the environment as a training actor would, and check
  (a) the acting UID gets a shell and Python with pytest in the workspace, imports the task's code from the
      workspace, and cannot read gold inputs or the verifier;
  (b) a no-op control patch is unresolved and no dataset FAIL_TO_PASS test in the test files passes;
  (c) the reference patch is resolved by the official verifier and every FAIL_TO_PASS test in the test files
      passes (PASS_TO_PASS in those files must pass too: the verifier fails on any failing test there);
  (d) the reference run's time (test_seconds).
One row per attempt is appended to STATUS. Images of failed tasks that this validator pulled are removed;
validated images are kept up to --keep-gib, after that their digest is recorded and they are removed too
(training pulls them again by digest). Built images that are not kept are saved to ENV/images/<task>.tar.zst
(training loads them again).

    python benchmarks/opd/task_env/validate.py --order /alex/gemma_swe_artifacts/opd_tasks_20261125/candidates.jsonl
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ENV, IMAGES, RUNTIME, STATUS, TASKS, bundle_mounts, image_id, latest_status, pull, save  # noqa: E402
import build_env  # noqa: E402

ADK = Path(__file__).resolve().parents[2] / 'official_adk'
PULLED = ENV / 'pulled.jsonl'
RETRY = ('validator_error', 'pull_failed', 'container_error', 'disk_floor', 'checkout_failed', 'base_build_failed')
LOCK = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat()


def append(path, row):
    with LOCK, Path(path).open('a') as stream:
        stream.write(json.dumps(row, default=str) + '\n')


def ratelimit():
    """Docker Hub anonymous pull allowance for this address (a HEAD request does not count as a pull)."""
    try:
        with urlopen('https://auth.docker.io/token?service=registry.docker.io&scope=repository:ratelimitpreview/test:pull',
                     timeout=30) as response:
            token = json.load(response)['token']
        request = Request('https://registry-1.docker.io/v2/ratelimitpreview/test/manifests/latest', method='HEAD',
                          headers={'Authorization': f'Bearer {token}'})
        with urlopen(request, timeout=30) as response:
            return dict(limit=response.headers.get('ratelimit-limit'), remaining=response.headers.get('ratelimit-remaining'))
    except Exception as error:  # noqa: BLE001
        return dict(error=str(error)[:200])


def order(paths):
    """Task ids in validation order; a candidates file is read train split by rank, then held-out by rank."""
    ids = []
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        if rows and 'rank' in rows[0] and 'split' in rows[0]:
            rows.sort(key=lambda r: (r['split'] != 'train', r['rank']))
        for row in rows:
            task = row.get('task_id') or row['instance_id']
            if task not in ids:
                ids.append(task)
    return ids


def images(paths, recipes):
    """task -> published image, for rows whose env_recipe is in `recipes` (v1 rows have no env_recipe)."""
    out = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get('image') and row.get('env_recipe', 'published_image') in recipes:
                    out[row.get('task_id') or row['instance_id']] = row['image'].removeprefix('docker.io/')
    return out


def candidates(paths, recipes):
    """Candidate rows (v2 candidates.jsonl) whose env_recipe is built here: 'openswe_dockerfile', 'none'."""
    rows = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if 'env_recipe' in row and str(row['env_recipe']).lower() in recipes and 'task_id' in row:
                    rows.append(row)
    return rows


def archive(image, task, parent):
    """A built image that is not kept locally: saved without its base layers (common.save), and its base
    once in full when this validator built it (openswe-python-X.Y), for training to load again."""
    fields = dict(image_archive=None, image_base=parent, image_base_archive=None)
    if parent.startswith('openswe-python-'):
        base = IMAGES / 'base' / f'{parent}.tar.zst'
        with LOCK:
            if not base.exists() and not save(parent, base):
                return fields
        fields['image_base_archive'] = str(base)
    target = IMAGES / f'{task}.tar.zst'
    if save(image, target, parent):
        fields['image_archive'] = str(target)
    return fields


def inspect(ref):
    value = json.loads(subprocess.check_output(['docker', 'image', 'inspect', ref], text=True))[0]
    digests = value.get('RepoDigests') or []
    return dict(id=value['Id'], digest=digests[0] if digests else None, bytes=value['Size'],
                workdir=value['Config'].get('WorkingDir') or '')


def check(task, image, info, cpus, timeout):
    out = ENV / 'checks' / f'{task}-{time.strftime("%Y%m%dT%H%M%S")}'
    out.mkdir(parents=True)
    name = f'opdtaskenv-{task.lower().replace("_", "-")[:40]}-{os.getpid()}'
    command = ['docker', 'run', '--rm', '--name', name, '--label', 'opd_task_env=validate', '--network', 'none',
               '--cpus', '2', '--cpuset-cpus', cpus, '--memory', '8g', '--memory-swap', '8g', '--shm-size', '2g',
               '-e', f'OPD_IMAGE_WORKDIR={info["workdir"]}', '-e', 'PYTHONDONTWRITEBYTECODE=1',
               '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'GEMMA_SWE_DATA_DIR=/private-input/data', '-e', 'HF_HUB_OFFLINE=1',
               '-e', f'OPD_HOST_UID={os.getuid()}', '-e', f'OPD_HOST_GID={os.getgid()}',
               *bundle_mounts(), '-v', f'{TASKS}:/private-input/data:ro', '-v', f'{ADK}:/reproduction:ro',
               '-v', f'{out}:/out', '--entrypoint', '/opt/adk/bin/python', image,
               '/task_env/entry.py', 'validate', '--instance', task, '--timeout', str(timeout)]
    try:
        run = subprocess.run(command, capture_output=True, text=True, timeout=3 * timeout + 900)
        (out / 'container.log').write_text(run.stdout + run.stderr)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True)
        return dict(ok=False, reason='container_error: validation timed out'), out
    result = out / 'result.json'
    if not result.exists():
        return dict(ok=False, reason='container_error: ' + (run.stderr or run.stdout).strip()[-300:]), out
    return json.loads(result.read_text()), out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--order', type=Path, action='append', required=True,
                        help='candidates.jsonl or an order file (rows with task_id/instance_id); repeatable')
    parser.add_argument('--images', type=Path, action='append', help='files with task_id/instance_id + image '
                        '(default: the order files)')
    parser.add_argument('--recipes', nargs='*', default=['published_image'],
                        help='env_recipe values handled here (published_image, openswe_dockerfile, none); '
                        'the last two are built by build_env.py')
    parser.add_argument('--after-batch', help='shell command run after every --batch finished tasks and at the end')
    parser.add_argument('--batch', type=int, default=25)
    parser.add_argument('--pull-timeout', type=int, default=1500, help='a stalled pull is abandoned (and retried later)')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--only', nargs='*', help='check these tasks again, whatever their status')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--pull-workers', type=int, default=3)
    parser.add_argument('--cpus', default='32-43', help='CPU range; each check gets two of them')
    parser.add_argument('--timeout', type=int, default=300, help='verifier timeout (training uses 300)')
    parser.add_argument('--floor-gib', type=float, default=250, help='stop pulling below this much free space on /')
    parser.add_argument('--keep-gib', type=float, default=250, help='validated images kept locally, in total')
    parser.add_argument('--keep-failed-images', action='store_true', help='for debugging the validator')
    parser.add_argument('--retry', action='store_true', help=f'also redo tasks whose last reason starts with {RETRY}')
    args = parser.parse_args()
    first, last = map(int, args.cpus.split('-'))
    slots = queue.Queue()
    for start in range(first, last, 2):
        slots.put(f'{start}-{start + 1}')
    workers = min(args.workers, slots.qsize())
    status = latest_status()
    rows = {json.loads(line)['instance_id'] for line in (TASKS / 'tasks.jsonl').read_text().splitlines()}
    refs = images(args.images or args.order, args.recipes)
    recipes = build_env.recipes(candidates(args.images or args.order, args.recipes))
    refs.update({task: build_env.tag(task) for task in recipes})
    bases = threading.Lock()
    todo = [t for t in order(args.order) if t in refs and (not args.only or t in args.only)]
    todo = [t for t in todo if args.only or t not in status or (args.retry and str(status[t]['reason']).startswith(RETRY))]
    todo = todo[:args.limit] if args.limit else todo
    pulled_before = {json.loads(line)['image'] for line in PULLED.read_text().splitlines()} if PULLED.exists() else set()
    bundle = json.loads((RUNTIME / 'bundle.json').read_text())
    limit = ratelimit()
    append(ENV / 'ratelimit.jsonl', dict(utc=now(), when='start', **limit))
    print(json.dumps(dict(todo=len(todo), workers=workers, ratelimit=limit)), flush=True)
    kept = dict(bytes=sum(r.get('image_bytes', 0) for r in status.values() if r.get('ok') and r.get('image_kept')))
    stop = threading.Event()
    pulls = dict(count=0)
    gate = threading.Semaphore(args.pull_workers)

    def fetch(task):
        image = refs[task]
        if image_id(image):
            return dict(pulled=image in pulled_before, pull_seconds=0)
        while not stop.is_set() and shutil.disk_usage('/').free < args.floor_gib * 2**30:
            stop.set()
        if stop.is_set():
            return dict(error='disk_floor: free space on / below %d GiB' % args.floor_gib)
        if task in recipes:
            began, cpus = time.monotonic(), slots.get()
            try:
                ok, message = build_env.build(task, recipes[task], cpus, bases=bases)
            finally:
                slots.put(cpus)
            if not ok:
                return dict(error=message, build_seconds=round(time.monotonic() - began, 1))
            append(PULLED, dict(image=image, utc=now(), built=recipes[task]['recipe']))
            return dict(pulled=True, built=True, pull_seconds=round(time.monotonic() - began, 1))
        with gate:
            began = time.monotonic()
            ok, message = pull(image, timeout=args.pull_timeout)
            pulls['count'] += 1
            if pulls['count'] % 25 == 0:
                append(ENV / 'ratelimit.jsonl', dict(utc=now(), when=f'after {pulls["count"]} pulls', **ratelimit()))
        if not ok:
            if 'toomanyrequests' in message or 'rate limit' in message.lower():
                append(ENV / 'ratelimit.jsonl', dict(utc=now(), when='rate limited', message=message, **ratelimit()))
            return dict(error='pull_failed: ' + message)
        append(PULLED, dict(image=image, utc=now()))
        return dict(pulled=True, pull_seconds=round(time.monotonic() - began, 1))

    done = dict(count=0)

    def after_batch():
        if args.after_batch:
            subprocess.run(args.after_batch, shell=True, capture_output=True, timeout=600)

    def finished():
        with LOCK:
            done['count'] += 1
            due = done['count'] % args.batch == 0
        if due:
            after_batch()

    def one(task, fetched):
        image = refs.get(task)
        row = dict(instance_id=task, ok=False, reason=None, image=image, image_digest=None, actor_image=None,
                   test_seconds=None, checked_at=None, runtime=bundle['files_digest'])
        if task not in rows or not image:
            row.update(reason='no_task_row' if task not in rows else 'no_image', checked_at=now())
            append(STATUS, row)
            return row
        got = fetched.result()
        if task in recipes:
            row.update(recipe=recipes[task]['recipe'])
        if got.get('error'):
            row.update(reason=got['error'], checked_at=now(), build_seconds=got.get('build_seconds'))
            if task in recipes and recipes[task]['recipe'] == 'training_env_derived':
                row.update(reason='no_env_recipe (training env: ' + got['error'] + ')')
            append(STATUS, row)
            return row
        info = inspect(image)
        cpus = slots.get()
        try:
            result, out = check(task, image, info, cpus, args.timeout)
        finally:
            slots.put(cpus)
        snapshot = out / 'snapshots' / f'{task}.tgz'
        if result.get('ok'):
            (TASKS / 'snapshots').mkdir(exist_ok=True)
            shutil.move(snapshot, TASKS / 'snapshots' / f'{task}.tgz')
        elif snapshot.exists():
            snapshot.unlink()
        if got.get('built'):  # Base layers are shared; a built image costs only its own layers.
            parent = build_env.parent_of(recipes[task]['dockerfile'])
            info['bytes'] -= inspect(parent)['bytes'] if image_id(parent) else 0
        keep = bool(result.get('ok')) and (kept['bytes'] + info['bytes'] <= args.keep_gib * 2**30 or not got['pulled'])
        reason = result.get('reason')
        if reason and task in recipes and recipes[task]['recipe'] == 'training_env_derived':
            reason = f'no_env_recipe (training env: {reason})'
        row.update(ok=bool(result.get('ok')), reason=reason, image_digest=info['digest'],
                   actor_image=info['digest'] or (image if result.get('ok') else None), test_seconds=result.get('test_seconds'), checked_at=now(),
                   image_id=info['id'], image_bytes=info['bytes'], image_kept=keep, pull_seconds=got.get('pull_seconds'),
                   task_python=result.get('task_python'), repo_dir=result.get('repo_dir'),
                   python_version=result.get('python_version'), image_head_is_base=result.get('image_head_is_base'),
                   checks=result.get('checks'), f2p_in_files=result.get('f2p_in_files'),
                   f2p_outside_files=result.get('f2p_outside_files'), p2p_outside_files=result.get('p2p_outside_files'),
                   snapshot=str(TASKS / 'snapshots' / f'{task}.tgz') if result.get('ok') else None,
                   seconds=result.get('seconds'), log=str(out))
        if keep and got['pulled']:
            kept['bytes'] += info['bytes']
        if row['ok'] and not keep and got.get('built'):
            row.update(archive(image, task, build_env.parent_of(recipes[task]['dockerfile'])))
        if not keep and got['pulled'] and not (args.keep_failed_images and not row['ok']):  # Only images this validator pulled are ever removed.
            subprocess.run(['docker', 'image', 'rm', image], capture_output=True)
        append(STATUS, row)
        print(json.dumps({k: row[k] for k in ('instance_id', 'ok', 'reason', 'test_seconds', 'image_kept')}), flush=True)
        finished()
        return row

    with ThreadPoolExecutor(2 * args.pull_workers) as fetcher, ThreadPoolExecutor(workers) as checker:
        # Pulls (at most --pull-workers at once) and builds run a few tasks ahead of the checks, so unvalidated
        # images stay few; builds and checks share the CPU slots, so at most --workers containers run.
        fetched, results = {}, []
        for index, task in enumerate(todo):
            fetched[task] = fetcher.submit(fetch, task) if task in refs and task in rows else None
            while sum(not f.done() for f in results) >= workers + 2 * args.pull_workers:
                time.sleep(1)
            results.append(checker.submit(one, task, fetched[task]))
        for future in results:
            future.result()
    after_batch()
    append(ENV / 'ratelimit.jsonl', dict(utc=now(), when='end', pulls=pulls['count'], **ratelimit()))
    final = latest_status()
    print(json.dumps(dict(ok=sum(r['ok'] for r in final.values()), failed=sum(not r['ok'] for r in final.values()))))


if __name__ == '__main__':
    main()
