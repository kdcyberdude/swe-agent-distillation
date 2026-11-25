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
One row per attempt is appended to STATUS. Images of failed tasks that this validator pulled are removed.
Every validated image is archived on /alex (common.save: shared zstd layer store ENV/images/layers plus
ENV/images/<task>.json, indexed in ENV/images/index.jsonl); training and inference load it from there and never
pull. Validated images stay on / as a hot set up to --keep-gib, then they are removed after archiving.
Built tasks (OpenSWE Dockerfiles, tasks without a recipe) and published images are two independent queues:
builds and checks share the 2-CPU slots of --cpus and never wait for a pull, and a pulled image is checked
as soon as its pull ends (checks take a free slot before a new build does). The number of concurrent pulls
is read from ENV/pull_workers before each pull (tunable while running); images from the same repository
are pulled back to back, as they share base layers. Received bandwidth is logged to ENV/bandwidth.jsonl
every minute.

    python benchmarks/opd/task_env/validate.py --order /alex/gemma_swe_artifacts/opd_tasks_20261125/candidates.jsonl
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ENV, INDEX, RUNTIME, STATUS, TASKS, archived, bundle_mounts, image_id, latest_status,  # noqa: E402
                    load, pull, save)
import build_env  # noqa: E402

ADK = Path(__file__).resolve().parents[2] / 'official_adk'
PULLED = ENV / 'pulled.jsonl'
# Network failures of git, pip, apt or a pull (DNS, connection, timeouts, registry throttling): the
# infrastructure's, not the task's. They are retried with backoff and never become a task's final status.
NETWORK = re.compile(r'could not resolve|name resolution|name or service not known|no such host|network is unreachable|'
                     r'connection (refused|reset|timed out|aborted|broken)|timed out|read ?timeout|i/o timeout|'
                     r'handshake timeout|max retries exceeded|newconnectionerror|failed to establish a new connection|'
                     r'temporary failure resolving|early eof|remote end hung up|unexpected eof|toomanyrequests|'
                     r'rate limit|502 bad gateway|503 service unavailable|504 gateway|": eof$|tls handshake|'
                     r'unexpected end of json|connection closed', re.I)
# The Docker daemon's, not the task's: a container that could not start or a lost daemon connection.
DAEMON = re.compile(r'cannot connect to the docker daemon|error response from daemon|error during connect|'
                    r'context deadline exceeded|docker: .*(failed|error)|oci runtime|no space left on device', re.I)
# Admission pipeline version: failed rows of an older pipeline are checked again.
PIPELINE = 2
# Reasons that are the task's under any pipeline: such rows are not checked again.
GENUINE = ('fail_to_pass_passes_without_fix', 'control_resolves', 'git_history_beyond_base', 'no_task_row')
FETCHING = ('checkout_failed', 'pull_failed', 'build_failed', 'base_build_failed', 'disk_floor')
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


def archive(image, task):
    """Archive a validated image (common.save) and index it; None when that failed (the image is then kept)."""
    try:
        manifest = save(image, task)
    except Exception as error:  # noqa: BLE001
        print(json.dumps(dict(instance_id=task, archive_error=str(error)[:300])), flush=True)
        return None
    row = json.loads(manifest.read_text())
    append(INDEX, dict(instance_id=task, image=image, image_id=row['image_id'], manifest=str(manifest), utc=now()))
    return str(manifest)


def infra(task, reason):
    """True when `reason` (a failed checkout, build or pull) came from the network or the disk, not the task."""
    reason = str(reason or '').removeprefix('no_env_recipe (training env: ')
    if reason.startswith('container_error') and 'validation timed out' not in reason:
        return bool(DAEMON.search(reason) or NETWORK.search(reason))
    if not reason.startswith(FETCHING):
        return False
    if reason.startswith('disk_floor'):
        return True
    text = '' if reason.startswith('build_failed: timed out after') else reason  # A slow build is the task's.
    if reason.startswith('build_failed'):
        log = build_env.BUILD / 'logs' / f'{task}.log'
    elif reason.startswith('base_build_failed'):
        log = build_env.BUILD / 'base' / reason.split(': ')[1] / 'build.log'
    else:
        log = None
    if log and log.exists():
        with log.open('rb') as stream:  # pip and apt log their network retries long before the final error.
            stream.seek(max(0, log.stat().st_size - 2**20))
            text += stream.read().decode(errors='replace')
    return bool(NETWORK.search(text))


def grouped(tasks, refs, window=100):
    """Within each window of `tasks`, images of one repository next to each other (they share base layers)."""
    def key(task):
        return re.sub(r'[-_.]?\d+$', '', refs[task].rsplit(':', 1)[0] if ':' in refs[task].split('/')[-1]
                      else refs[task])
    out = []
    for start in range(0, len(tasks), window):
        chunk, first = tasks[start:start + window], {}
        for task in chunk:
            first.setdefault(key(task), len(first))
        out += sorted(chunk, key=lambda task: first[key(task)])
    return out


# Containers of the owner's work: while one runs, the lent CPUs are not used.
OWNER = ('inkling-actors-', 'opd-actors-', 'opd-student', 'e4b-eval-')


class Slots:
    """CPU pairs, each shared by up to `per_pair` jobs (builds mostly wait on downloads and layer commits); the
    least loaded usable pair is handed out, and a waiter with a lower `rank` (checks: 0, builds: 1) goes first.
    Pairs in `lent` are handed out only while `lent_ok` (no owner work is running)."""
    def __init__(self, names, lent=(), per_pair=1):
        self.load, self.waiting, self.lent, self.lent_ok = {n: 0 for n in names}, {}, set(lent), True
        self.per_pair = per_pair
        self.condition = threading.Condition()

    def usable(self):
        return [name for name, load in self.load.items()
                if load < self.per_pair and (self.lent_ok or name not in self.lent)]

    def get(self, rank):
        with self.condition:
            self.waiting[rank] = self.waiting.get(rank, 0) + 1
            try:
                while not self.usable() or any(n for r, n in self.waiting.items() if r < rank):
                    self.condition.wait(30)
                name = min(self.usable(), key=lambda n: self.load[n])
                self.load[name] += 1
                return name
            finally:
                self.waiting[rank] -= 1

    def lend(self, ok):
        with self.condition:
            self.lent_ok = ok
            self.condition.notify_all()

    def put(self, name):
        with self.condition:
            self.load[name] -= 1
            self.condition.notify_all()


class Gate:
    """A semaphore whose size is read from a file each time it is entered."""
    def __init__(self, path, default):
        self.path, self.default, self.active = Path(path), default, 0
        self.condition = threading.Condition()
        if not self.path.exists():
            self.path.write_text(f'{default}\n')

    def size(self):
        try:
            return max(1, int(self.path.read_text().strip()))
        except (OSError, ValueError):
            return self.default

    def __enter__(self):
        with self.condition:
            while self.active >= self.size():
                self.condition.wait(5)
            self.active += 1

    def __exit__(self, *exc):
        with self.condition:
            self.active -= 1
            self.condition.notify_all()


def bandwidth(gate, stop, device='eno1np0'):
    """Received MB/s on the uplink, each minute, with the number of active pulls."""
    def rx():
        for line in Path('/proc/net/dev').read_text().splitlines():
            if line.strip().startswith(device + ':'):
                return int(line.split(':', 1)[1].split()[0])
        return 0
    last, began = rx(), time.monotonic()
    while not stop.wait(60):
        value, at = rx(), time.monotonic()
        append(ENV / 'bandwidth.jsonl', dict(utc=now(), rx_mb_s=round((value - last) / (at - began) / 1e6, 1),
                                             pulls_active=gate.active, pull_workers=gate.size()))
        last, began = value, at


def inspect(ref):
    value = json.loads(subprocess.check_output(['docker', 'image', 'inspect', ref], text=True))[0]
    digests = value.get('RepoDigests') or []
    return dict(id=value['Id'], digest=digests[0] if digests else None, bytes=value['Size'],
                workdir=value['Config'].get('WorkingDir') or '', volumes=sorted(value['Config'].get('Volumes') or {}))


HOT = ENV / 'task_env_current'  # symlink to a task_env directory; repointed to hot-patch the checker
RECHECK = ENV / 'recheck.txt'  # task ids appended here are checked again by the running validator


def task_env():
    """The checker code (entry.py and helpers) for the next check: ENV/task_env_current when it exists."""
    return Path(os.path.realpath(HOT)) if HOT.exists() else Path(__file__).resolve().parent


def check(task, image, info, cpus, timeout):
    out = ENV / 'checks' / f'{task}-{time.strftime("%Y%m%dT%H%M%S")}'
    out.mkdir(parents=True)
    name = f'opdtaskenv-{task.lower().replace("_", "-")[:40]}-{os.getpid()}'
    command = ['docker', 'run', '--rm', '--name', name, '--label', 'opd_task_env=validate', '--network', 'none',
               '--cpus', '2', '--cpuset-cpus', cpus, '--cpu-shares', '2', '--memory', '8g', '--memory-swap', '8g', '--shm-size', '2g',
               '-e', f'OPD_IMAGE_WORKDIR={info["workdir"]}', '-e', 'PYTHONDONTWRITEBYTECODE=1',
               '-e', 'OPD_IMAGE_VOLUMES=' + json.dumps(info.get('volumes') or []),
               '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'GEMMA_SWE_DATA_DIR=/private-input/data', '-e', 'HF_HUB_OFFLINE=1',
               '-e', f'OPD_HOST_UID={os.getuid()}', '-e', f'OPD_HOST_GID={os.getgid()}',
               *bundle_mounts(task_env=task_env()), '-v', f'{TASKS}:/private-input/data:ro',
               '-v', f'{ADK}:/reproduction:ro',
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
    parser.add_argument('--workers', type=int, default=6, help='CPU slots used (builds and checks)')
    parser.add_argument('--pull-workers', type=int, default=3, help='initial value of ENV/pull_workers')
    parser.add_argument('--max-pulls', type=int, default=16, help='upper bound for ENV/pull_workers')
    parser.add_argument('--build-workers', type=int, default=12,
                        help='concurrent image builds (each takes a CPU slot; one slot is always left for checks)')
    parser.add_argument('--recheck', nargs='*', default=[], help='check these tasks again first, whatever their status')
    parser.add_argument('--cpus', default='32-43', help='CPU range; each check gets two of them')
    parser.add_argument('--lent-cpus', help='part of --cpus used only while no container of the owner\'s work runs '
                        f'({", ".join(OWNER)}); checked every 30 s, running jobs there finish')
    parser.add_argument('--per-pair', type=int, default=1, help='jobs sharing one CPU pair')
    parser.add_argument('--timeout', type=int, default=300, help='verifier timeout (training uses 300)')
    parser.add_argument('--floor-gib', type=float, default=250, help='pause pulls and builds below this free space on /')
    parser.add_argument('--alex-floor-gib', type=float, default=200,
                        help='pause pulls and builds below this free space on /alex (the archives)')
    parser.add_argument('--keep-gib', type=float, default=250, help='validated images kept locally, in total')
    parser.add_argument('--fallback-first', type=int, default=10**9,
                        help='a published image is pulled only for tasks in the first N of --order, when the task has '
                        'no rebuild recipe or its rebuild fails the checks (default: every task)')
    parser.add_argument('--keep-failed-images', action='store_true', help='for debugging the validator')
    parser.add_argument('--retry', action='store_true', help=f'also redo tasks whose last reason starts with {RETRY}')
    args = parser.parse_args()
    first, last = map(int, args.cpus.split('-'))
    names = [f'{start}-{start + 1}' for start in range(first, last, 2)][:args.workers]
    lent = set()
    if args.lent_cpus:
        low, high = map(int, args.lent_cpus.split('-'))
        lent = {name for name in names if low <= int(name.split('-')[0]) <= high}
    slots = Slots(names, lent, args.per_pair)
    workers = len(names)
    status = latest_status()
    requeue = [t for t, row in status.items() if not row.get('ok') and infra(t, row.get('reason'))]
    for task in requeue:  # Earlier network/disk failures: the task is checked again.
        append(STATUS, dict(instance_id=task, requeued=True, ok=None, reason='requeued: infrastructure failure: '
                            + str(status.pop(task)['reason'])[:200], checked_at=now()))
    rows = {json.loads(line)['instance_id'] for line in (TASKS / 'tasks.jsonl').read_text().splitlines()}
    refs = images(args.images or args.order, args.recipes)
    published_refs = dict(refs)
    recipes = build_env.recipes(candidates(args.images or args.order, args.recipes))
    refs.update({task: build_env.tag(task) for task in recipes})
    rebuilt = {task for task, recipe in recipes.items() if recipe['recipe'] == 'rebench_rebuild'}
    position = {task: index for index, task in enumerate(order(args.order))}
    bases = threading.Lock()

    def due(task):
        row = status.get(task)
        if args.only or row is None:
            return True
        if task in rebuilt and row.get('recipe') != 'rebench_rebuild' and not row.get('fallback'):
            return True  # Checked from its published image: rebuilt now (the published image is removed after).
        if row.get('ok') and not row.get('leak_scan'):
            return True  # Validated before the leak checks existed.
        reason = str(row.get('reason'))
        if (not row.get('ok') and (row.get('pipeline') or 0) < PIPELINE and not reason.startswith(GENUINE)
                and not (reason.startswith(('build_failed', 'base_build_failed')) and not (task in rebuilt and published_refs.get(task)))):
            return True  # Failed under an older admission pipeline (interpreter, generated files, sanitizing).
        if (not row.get('ok') and task in rebuilt and not row.get('fallback') and published_refs.get(task)
                and position.get(task, len(position)) < args.fallback_first):
            return True  # The rebuild failed and the published image was not checked yet.
        return args.retry and str(row['reason']).startswith(RETRY)
    todo = [t for t in order(args.order) if t in refs and (not args.only or t in args.only)]
    todo = [t for t in todo if due(t)]
    for task in [t for t in todo if t in published_refs and t not in recipes and position[t] >= args.fallback_first]:
        todo.remove(task)  # No install recipe, and too far down the order to pull ~2 GB for it.
        append(STATUS, dict(instance_id=task, ok=False, image=published_refs[task], checked_at=now(),
                            reason=f'no_env_recipe: no install recipe to rebuild; published image not pulled '
                            f'(order position {position[task] + 1} > {args.fallback_first})'))
    todo = [t for t in args.recheck if t in refs] + [t for t in todo if t not in args.recheck]
    # A rebuild that failed to build goes straight to its published image; building it again would fail again.
    direct = {t for t in todo if t in rebuilt and status.get(t) and not status[t].get('ok')
              and str(status[t].get('reason')).startswith(('build_failed', 'base_build_failed')) and published_refs.get(t)
              and position.get(t, len(position)) < args.fallback_first and t not in (args.only or ())}
    todo = todo[:args.limit] if args.limit else todo
    pulled_before = {json.loads(line)['image'] for line in PULLED.read_text().splitlines()} if PULLED.exists() else set()
    bundle = json.loads((RUNTIME / 'bundle.json').read_text())
    limit = ratelimit()
    append(ENV / 'ratelimit.jsonl', dict(utc=now(), when='start', **limit))
    print(json.dumps(dict(todo=len(todo), requeued=len(requeue), fallback_direct=len(direct), workers=workers,
                          ratelimit=limit)), flush=True)
    kept = dict(bytes=sum(r.get('image_bytes', 0) for r in status.values() if r.get('ok') and r.get('image_kept')))
    pulls = dict(count=0)
    gate = Gate(ENV / 'pull_workers', args.pull_workers)
    building = args.build_workers
    threading.Thread(target=bandwidth, args=(gate, threading.Event()), daemon=True).start()

    def owner_busy():
        names = subprocess.run(['docker', 'ps', '--format', '{{.Names}}'], capture_output=True, text=True).stdout
        return [n for n in names.split() if n.startswith(OWNER)]

    def owner():
        """Lent CPUs go back while the owner's work runs."""
        while lent:
            busy = owner_busy()
            if bool(busy) == slots.lent_ok:
                append(ENV / 'cpus.jsonl', dict(utc=now(), owner_work=busy[:5], lent_cpus=args.lent_cpus))
                print(json.dumps(dict(owner_work=busy[:5], lent_cpus_used=not busy)), flush=True)
            slots.lend(not busy)
            time.sleep(30)
    if lent:
        slots.lend(not owner_busy())  # Before any job starts.
    threading.Thread(target=owner, daemon=True).start()

    def progress():
        """One line every 30 minutes in ENV/progress.log."""
        def cpu():
            fields = list(map(int, Path('/proc/stat').read_text().split('\n')[0].split()[1:]))
            return sum(fields), fields[3] + fields[4]
        order_ids = list(position)
        began = time.monotonic()
        while True:
            total, idle = cpu()
            time.sleep(1800)
            total2, idle2 = cpu()
            busy = 100 * (1 - (idle2 - idle) / max(1, total2 - total))
            latest = latest_status()
            ok = sum(1 for t in order_ids if latest.get(t, {}).get('ok'))
            pending = sum(1 for t in order_ids if t in latest and not latest[t].get('ok') and pending_recheck(t, latest[t]))
            failed = sum(1 for t in order_ids if t in latest and not latest[t].get('ok')) - pending
            started = sum(1 for t in order_ids if t in latest)
            infra_retry = sum(1 for t in rounds if t not in latest)
            remaining = len(order_ids) - ok - failed
            checked = done['count']
            hours = (time.monotonic() - began) / 3600
            rate = checked / hours if hours else 0
            rows = [json.loads(line) for line in (ENV / 'bandwidth.jsonl').read_text().splitlines()[-30:]]
            mb_s = sum(r['rx_mb_s'] for r in rows) / max(1, len(rows))
            builds = subprocess.run(['pgrep', '-c', '-f', 'docker build -t opd-env/'], capture_output=True,
                                    text=True).stdout.strip()
            with (ENV / 'progress.log').open('a') as stream:
                stream.write(f'{now()[:16]}Z ok={ok} failed_final={failed} pending_recheck={pending} '
                             f'infra_retry={infra_retry} not_started={len(order_ids) - started} '
                             f'rate={rate:.0f}/h checked_this_run={checked} builds={builds} cpu={busy:.0f}% '
                             f'rx={mb_s:.1f}MB/s eta={remaining / rate if rate else float("inf"):.1f}h\n')
    def pending_recheck(task, row):
        """A failed task that this run will still check: an older pipeline, or a rebuild whose published image
        is not checked yet, or one named in ENV/recheck.txt and not done since."""
        reason = str(row.get('reason'))
        if (row.get('pipeline') or 0) < PIPELINE and not reason.startswith(GENUINE):
            return True
        if task in rebuilt and not row.get('fallback') and published_refs.get(task):
            return True
        return task in hot_queue

    rounds = {}
    hot_queue = set()
    threading.Thread(target=progress, daemon=True).start()

    def evictor():
        """Root disk: validated images this validator pulled or built, archived on /alex, leave / (latest in the
        order first) whenever free space nears the floor; in the background, never stopping work."""
        while True:
            try:
                if shutil.disk_usage('/').free < (args.floor_gib + 40) * 2**30:
                    index, latest = archived(), latest_status()
                    owned = {json.loads(l)['image'] for l in PULLED.read_text().splitlines() if l.strip()}
                    hot = sorted(((position.get(t, 10**6), t, r['image']) for t, r in latest.items()
                                  if r.get('ok') and r.get('image') in owned and t in index and image_id(r['image'])),
                                 reverse=True)
                    for _, task, image in hot:
                        if shutil.disk_usage('/').free >= (args.floor_gib + 60) * 2**30:
                            break
                        if subprocess.run(['docker', 'image', 'rm', image], capture_output=True).returncode == 0:
                            append(ENV / 'evicted.jsonl', dict(utc=now(), instance_id=task, image=image,
                                                               archive=index[task]['manifest']))
            except Exception as error:  # noqa: BLE001 - logged, retried
                print(json.dumps(dict(evictor_error=str(error)[:200])), flush=True)
            time.sleep(300)
    threading.Thread(target=evictor, daemon=True).start()

    def room():
        """Wait while / or /alex is below its floor."""
        paused = None
        while True:
            low = [f'{path} {shutil.disk_usage(path).free / 2**30:.0f} GiB free (floor {floor:.0f})'
                   for path, floor in (('/', args.floor_gib), ('/alex', args.alex_floor_gib))
                   if shutil.disk_usage(path).free < floor * 2**30]
            if not low:
                if paused:
                    append(ENV / 'pauses.jsonl', dict(utc=now(), resumed=True))
                return
            if paused is None:
                paused = True
                append(ENV / 'pauses.jsonl', dict(utc=now(), paused=low))
                print(json.dumps(dict(paused=low)), flush=True)
            time.sleep(60)

    def backfill():
        """Validated images from before archiving existed: archive those still on this machine."""
        index = archived()
        for task, row in status.items():
            if row.get('ok') and task not in index and row.get('image_id') and image_id(row['image_id']):
                archive(row.get('image') or row['image_id'], task)
    threading.Thread(target=backfill, daemon=True).start()

    def fetch(task, image=None):
        build = image is None and task in recipes
        image = image or refs[task]
        if image_id(image):
            return dict(pulled=image in pulled_before, pull_seconds=0)
        room()
        if build:
            began, cpus = time.monotonic(), slots.get(rank=1)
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

    def fetch_retrying(task, image=None):
        for attempt in range(3):
            got = fetch(task, image)
            if not got.get('error') or not infra(task, got['error']):
                return got
            append(ENV / 'infra_errors.jsonl', dict(utc=now(), task=task, attempt=attempt, error=got['error'][-300:]))
            if attempt < 2:
                time.sleep(30 * 3 ** attempt)
        return dict(got, infra=True)

    def again(task, got, pool, work):
        """A task that still met network failures goes to the end of its queue (three rounds per run)."""
        if got and got.get('infra') and rounds.get(task, 0) < 3:
            rounds[task] = rounds.get(task, 0) + 1
            futures.append(pool.submit(work, task, False))

    def one(task, got, image=None):
        fallback = image is not None  # The published image of a task whose rebuild failed.
        image = image or refs.get(task)
        row = dict(instance_id=task, ok=False, reason=None, image=image, image_digest=None, actor_image=None,
                   test_seconds=None, checked_at=None, runtime=bundle['files_digest'], pipeline=PIPELINE)
        if task not in rows or not image:
            row.update(reason='no_task_row' if task not in rows else 'no_image', checked_at=now())
            append(STATUS, row)
            return row
        if task in recipes:
            row.update(recipe=recipes[task]['recipe'])
        if fallback:
            row.update(recipe='published_image', fallback=True)
        derived = not fallback and task in recipes and recipes[task]['recipe'] == 'training_env_derived'
        if got.get('infra'):  # Still the network after the backoff: no status row, the next run checks it.
            print(json.dumps(dict(instance_id=task, infra=got['error'][-200:])), flush=True)
            return row
        if got.get('error'):
            row.update(reason=got['error'], checked_at=now(), build_seconds=got.get('build_seconds'))
            if derived:
                row.update(reason='no_env_recipe (training env: ' + got['error'] + ')')
            append(STATUS, row)
            return row
        info = inspect(image)
        cpus = slots.get(rank=0)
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
            parent = recipes[task].get('parent') or build_env.parent_of(recipes[task]['dockerfile'])
            info['bytes'] -= inspect(parent)['bytes'] if image_id(parent) else 0
        keep = bool(result.get('ok')) and (kept['bytes'] + info['bytes'] <= args.keep_gib * 2**30 or not got['pulled'])
        reason = result.get('reason')
        if reason and derived:
            reason = f'no_env_recipe (training env: {reason})'
        row.update(ok=bool(result.get('ok')), reason=reason, image_digest=info['digest'],
                   actor_image=info['digest'] or (image if result.get('ok') else None), test_seconds=result.get('test_seconds'), checked_at=now(),
                   image_id=info['id'], image_bytes=info['bytes'], image_kept=keep, pull_seconds=got.get('pull_seconds'),
                   task_python=result.get('task_python'), repo_dir=result.get('repo_dir'),
                   python_version=result.get('python_version'), image_head_is_base=result.get('image_head_is_base'),
                   checks=result.get('checks'), f2p_in_files=result.get('f2p_in_files'),
                   f2p_outside_files=result.get('f2p_outside_files'), p2p_outside_files=result.get('p2p_outside_files'),
                   snapshot=str(TASKS / 'snapshots' / f'{task}.tgz') if result.get('ok') else None,
                   seconds=result.get('seconds'), log=str(out), leak_scan=result.get('leak_scan'),
                   sanitized=result.get('sanitized'), generated_files=result.get('generated_files'))
        if keep and got['pulled']:
            kept['bytes'] += info['bytes']
        if row['ok']:
            row.update(image_archive=archive(image, task))
            if row['image_archive'] is None:
                keep = True  # Not archived: it must stay on this machine.
            row.update(image_kept=keep)
        if not keep and got['pulled'] and not (args.keep_failed_images and not row['ok']):  # Only images this validator pulled are ever removed.
            subprocess.run(['docker', 'image', 'rm', image], capture_output=True)
        append(STATUS, row)
        print(json.dumps({k: row[k] for k in ('instance_id', 'ok', 'reason', 'test_seconds', 'image_kept')}), flush=True)
        finished()
        return row

    def mine(ref):
        return ref in {json.loads(line)['image'] for line in PULLED.read_text().splitlines()}

    def settle(task, row):
        """After a rebuild: a failed one falls back to the published image (first --fallback-first tasks only);
        otherwise the published image, if this validator pulled it, leaves this machine."""
        ref = published_refs.get(task)
        if not ref:
            return
        if not row['ok'] and position.get(task, len(position)) < args.fallback_first:
            entry = archived().get(task)  # Validated from its published image before: loaded, not pulled.
            if not image_id(ref) and entry and Path(entry['manifest']).is_file():
                load(entry['manifest'])
            futures.append(puller.submit(fallback, task, ref))
            return
        if image_id(ref) and mine(ref):
            subprocess.run(['docker', 'image', 'rm', ref], capture_output=True)

    def fallback(task, ref):
        got = fetch_retrying(task, ref)
        if not got.get('infra'):
            one(task, got, image=ref)

    def built(task, counted=True):
        got = fetch_retrying(task) if task in rows else None
        again(task, got, builder, built)
        row = one(task, got)
        if task in rebuilt and got and not got.get('infra') and row.get('checked_at'):
            settle(task, row)
        return row

    waiting = threading.Semaphore(0)  # pulls started whose image is not yet checked, beyond the active pulls

    def pulled(task, counted=True):
        try:
            image = published_refs[task] if task in direct else None
            got = fetch_retrying(task, image) if task in rows else None
            again(task, got, puller, pulled)
            return one(task, got, image=image)
        finally:
            if counted:
                waiting.release()

    futures = []
    first_tasks = [t for t in todo if t in args.recheck]
    queued = [t for t in todo if t in recipes and t not in first_tasks and t not in direct]
    published = first_tasks + grouped([t for t in todo if (t not in recipes or t in direct) and t not in first_tasks],
                                      {**refs, **{t: published_refs[t] for t in direct}})
    with ThreadPoolExecutor(building) as builder, ThreadPoolExecutor(args.max_pulls) as puller:
        # Builds run in task order on their own threads; pulls start while fewer than ENV/pull_workers + 4
        # pulled images wait for their check, so unvalidated images stay few on /.
        futures.extend(builder.submit(built, task) for task in queued)

        def rechecks():
            seen = len(RECHECK.read_text().splitlines()) if RECHECK.exists() else 0
            while True:
                time.sleep(60)
                lines = RECHECK.read_text().splitlines() if RECHECK.exists() else []
                for task in [l.strip() for l in lines[seen:] if l.strip()]:
                    if task not in rows or task not in refs:
                        continue
                    hot_queue.add(task)
                    work = (builder.submit(lambda t=task: (built(t), hot_queue.discard(t))) if task in recipes
                            else puller.submit(lambda t=task: (pulled(t, False), hot_queue.discard(t))))
                    futures.append(work)
                    print(json.dumps(dict(recheck_queued=task)), flush=True)
                seen = len(lines)
        threading.Thread(target=rechecks, daemon=True).start()
        started = 0
        for task in published:
            while started >= gate.size() + 4:
                waiting.acquire()
                started -= 1
            started += 1
            futures.append(puller.submit(pulled, task))
        for future in futures:
            future.result()
    after_batch()
    append(ENV / 'ratelimit.jsonl', dict(utc=now(), when='end', pulls=pulls['count'], **ratelimit()))
    final = latest_status()
    print(json.dumps(dict(ok=sum(r['ok'] for r in final.values()), failed=sum(not r['ok'] for r in final.values()))))


if __name__ == '__main__':
    main()
