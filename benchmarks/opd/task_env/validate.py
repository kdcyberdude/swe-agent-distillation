"""Admission checks for external OPD tasks, in a given order, resumable.

Environments are used the official way only: a task with a published image (SWE-rebench, V2, SWE-Gym) is
checked on that image as published; an OpenSWE task on its Dockerfile built unmodified (build_env.py). The only
changes made inside the check are the generic anti-cheat ones (own-package copies outside the workspace
removed, git history after the base commit dropped, no network). A task that fails a check is skipped with its
reason and never fixed or checked again; only infrastructure failures are retried. Tasks are taken by order
file relevance (A, B, then C) and order position. For each task: pull its published image (or build it), then
one container (the image plus the ADK runtime bundle, no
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
pull. Below the /alex floor, archives spill to SPILL on / (manifest and new layers there, a symlink per layer in
ENV/images/layers, the real manifest path in the index). Validated images stay on / as a hot set up to --keep-gib, then they are removed after archiving.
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
from common import (ENV, IMAGES, INDEX, RUNTIME, STATUS, TASKS, archived, bundle_mounts, image_id, latest_status,  # noqa: E402
                    pull, save)
import build_env  # noqa: E402

ADK = Path(__file__).resolve().parents[2] / 'official_adk'
PULLED = ENV / 'pulled.jsonl'
# Archives spill here, on the root drive, once /alex is below its floor (owner, 2026-11-26).
SPILL = Path('/home/kd/opd_env_images')
FLOORS = dict(root=250.0, alex=200.0)  # GiB; set from --floor-gib / --alex-floor-gib in main()
# Network failures of git, pip, apt or a pull (DNS, connection, timeouts, registry throttling): the
# infrastructure's, not the task's. They are retried with backoff and never become a task's final status.
NETWORK = re.compile(r'could not resolve|name resolution|name or service not known|no such host|network is unreachable|'
                     r'connection (refused|reset|timed out|aborted|broken)|timed out|read ?timeout|i/o timeout|'
                     r'handshake timeout|max retries exceeded|newconnectionerror|failed to establish a new connection|'
                     r'temporary failure resolving|early eof|remote end hung up|unexpected eof|toomanyrequests|'
                     r'rate limit|502 bad gateway|503 service unavailable|504 gateway|": eof$|tls handshake|'
                     r'unexpected end of json|connection closed', re.I)
# Last line of a build log that timed out while fetching packages (apt index or package, pip/uv download).
STALLED = re.compile(r'^\s*((Get|Ign|Hit|Err):\d+ https?://|(Collecting|Downloading|Obtaining) \S|'
                     r'Looking in indexes: )')
# The Docker daemon's, not the task's: a container that could not start or a lost daemon connection.
DAEMON = re.compile(r'cannot connect to the docker daemon|error response from daemon|error during connect|'
                    r'context deadline exceeded|docker: .*(failed|error)|oci runtime|no space left on device', re.I)
# Admission pipeline version: failed rows of an older pipeline are checked again.
PIPELINE = 2
# Recipes of environments made here rather than published (no longer used): a task that failed on one is checked
# on its published image.
CUSTOM = ('rebench_rebuild', 'training_env_derived')
# Reasons that are the task's under any pipeline: such rows are not checked again.
GENUINE = ('fail_to_pass_passes_without_fix', 'control_resolves', 'git_history_beyond_base', 'no_task_row')
FETCHING = ('checkout_failed', 'pull_failed', 'build_failed', 'base_build_failed', 'disk_floor')
RETRY = ('validator_error', 'pull_failed', 'container_error', 'disk_floor', 'checkout_failed', 'base_build_failed', 'archive_failed')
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


def relevance(paths):
    """task -> relevance rank from order-file rows (A 0, B 1, C 2; rows without one: 1)."""
    out = {}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                out.setdefault(row.get('task_id') or row['instance_id'],
                               {'A': 0, 'B': 1, 'C': 2}.get(row.get('relevance'), 1))
    return out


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


def spilling():
    """Spill allowed: ENV/spill_enabled exists (created once training's common.load reads symlinked layers)."""
    return (ENV / 'spill_enabled').exists()


def archive_root():
    """IMAGES on /alex; SPILL on / when /alex is below its floor; None when both disks are below their floors."""
    if shutil.disk_usage('/alex').free >= FLOORS['alex'] * 2**30:
        return IMAGES
    return SPILL if spilling() and shutil.disk_usage('/').free >= FLOORS['root'] * 2**30 else None


def archive(image, task):
    """Archive a validated image (common.save) and index it; None when that failed (the image is then kept)."""
    try:
        root = archive_root()
        if root is None:
            raise RuntimeError('disk_floor: / and /alex are both below their floors')
        manifest = save(image, task, root=root)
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
    if 'mirrors.cloud.aliyuncs.com' in text:
        return False  # The Dockerfile installs from a mirror reachable only inside Alibaba Cloud: the task's.
    if reason.startswith('build_failed: timed out after') and STALLED.search(text.rstrip().rsplit('\n', 1)[-1]):
        return True  # The build hung on a package download (an apt or pip fetch was the last output): the network's.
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
# Restart-safe rechecks: the lines of RECHECK already taken, and each taken id with the time it was queued; on start,
# an id with no status row since it was queued is queued again (a restart neither loses nor repeats a recheck).
RECHECK_SEEN = ENV / 'recheck_seen'
RECHECK_LOG = ENV / 'recheck_queued.jsonl'


def pending_rechecks(latest, skip=()):
    """Ids taken from RECHECK whose check never recorded a status row after they were queued."""
    queued = {}
    if RECHECK_LOG.exists():
        for line in RECHECK_LOG.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                queued[row['task']] = row['utc']
    return [t for t, utc in queued.items() if t not in skip and (latest.get(t) or {}).get('checked_at', '') < utc]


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
        # Competition control + reference, then (when they fail) the dataset's own control + reference runs.
        run = subprocess.run(command, capture_output=True, text=True, timeout=9 * timeout + 900)
        (out / 'container.log').write_text(run.stdout + run.stderr)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True)
        return dict(ok=False, reason='container_error: validation timed out'), out
    result = out / 'result.json'
    if not result.exists():
        return dict(ok=False, reason='container_error: ' + (run.stderr or run.stdout).strip()[-300:]), out
    return json.loads(result.read_text()), out


def repair_tails(paths):
    """After a power cut an appended file can end in NUL bytes or a torn line: drop them before appending (the
    bytes go to <file>.torn, the repair to ENV/repaired.jsonl). Complete lines are never changed."""
    for path in paths:
        if not path.is_file():
            continue
        with path.open('rb+') as stream:
            size = stream.seek(0, 2)
            start = max(0, size - (1 << 20))
            stream.seek(start)
            tail = stream.read()
            body = tail.rstrip(b'\x00')
            cut = body.rfind(b'\n') + 1 if b'\n' in body else (0 if start == 0 else None)
            if cut is None or (len(body) == len(tail) and cut == len(body)):
                continue
            torn = tail[cut:]
            if torn.strip(b'\x00'):
                with Path(f'{path}.torn').open('ab') as out:
                    out.write(torn + b'\n')
            stream.truncate(start + cut)
        append(ENV / 'repaired.jsonl', dict(utc=now(), path=str(path), dropped_bytes=len(torn),
                                            nul_bytes=torn.count(b'\x00')))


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
    parser.add_argument('--alex-c-margin-gib', type=float, default=60,
                        help='relevance-C tasks are not started while /alex is within this of its floor')
    parser.add_argument('--keep-gib', type=float, default=250, help='validated images kept locally, in total')
    parser.add_argument('--keep-failed-images', action='store_true', help='for debugging the validator')
    parser.add_argument('--retry', action='store_true', help=f'also redo tasks whose last reason starts with {RETRY}')
    args = parser.parse_args()
    FLOORS.update(root=args.floor_gib, alex=args.alex_floor_gib)
    repair_tails([*sorted(p for p in ENV.glob('*.jsonl') if p.name != 'janitor.jsonl'), INDEX, RECHECK, RECHECK_LOG])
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
    refs.update({task: build_env.tag(task) for task in recipes if task not in published_refs})
    position = {task: index for index, task in enumerate(order(args.order))}
    rank = relevance(args.order)
    bases = threading.Lock()

    def due(task):
        """Unchecked tasks; a task that failed on an environment made here (no longer used) and has a published
        image; with --retry, infrastructure failures. Every other failed task stays skipped; ok tasks stay ok."""
        row = status.get(task)
        if args.only or row is None:
            return True
        if row.get('ok'):
            return not row.get('leak_scan')  # Validated before the leak checks existed.
        if row.get('recipe') in CUSTOM and task in published_refs:
            return True
        return args.retry and str(row['reason']).startswith(RETRY)
    todo = [t for t in order(args.order) if t in refs and (not args.only or t in args.only)]
    todo = sorted((t for t in todo if due(t)), key=lambda t: (rank.get(t, 1), position[t]))
    todo = [t for t in args.recheck if t in refs] + [t for t in todo if t not in args.recheck]
    todo = todo[:args.limit] if args.limit else todo
    pulled_before = {json.loads(line)['image'] for line in PULLED.read_text().splitlines()} if PULLED.exists() else set()
    bundle = json.loads((RUNTIME / 'bundle.json').read_text())
    limit = ratelimit()
    append(ENV / 'ratelimit.jsonl', dict(utc=now(), when='start', **limit))
    print(json.dumps(dict(todo=len(todo), requeued=len(requeue), workers=workers,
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
        """A failed task that this run will still check: failed on an environment made here and has a published
        image, or named in ENV/recheck.txt and not done since."""
        return (row.get('recipe') in CUSTOM and task in published_refs) or task in hot_queue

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
        """Wait while / is below its floor (Docker's hot set and the training actors); /alex below its floor alone
        does not stop work while spilling() (archives then go to SPILL on /)."""
        paused = None
        while True:
            low = [f'{path} {shutil.disk_usage(path).free / 2**30:.0f} GiB free (floor {floor:.0f})'
                   for path, floor in (('/', args.floor_gib), ('/alex', args.alex_floor_gib))
                   if shutil.disk_usage(path).free < floor * 2**30]
            if not any(item.startswith('/ ') for item in low) and (spilling() or not low):
                if paused:
                    append(ENV / 'pauses.jsonl', dict(utc=now(), resumed=True))
                return
            if paused is None:
                paused = True
                append(ENV / 'pauses.jsonl', dict(utc=now(), paused=low))
                print(json.dumps(dict(paused=low)), flush=True)
                if len(low) == 2:
                    with (ENV / 'progress.log').open('a') as stream:
                        stream.write(f'{now()[:16]}Z both disks at their floors ({"; ".join(low)}): '
                                     'new tasks are not admitted\n')
            time.sleep(60)

    held_c = set()

    def admit(task):
        """Relevance-C tasks are not started while /alex is within --alex-c-margin-gib of its floor, unless archives
        can spill to / (above its floor): then every tier is admitted."""
        free = shutil.disk_usage('/alex').free / 2**30
        if (rank.get(task, 1) < 2 or free >= args.alex_floor_gib + args.alex_c_margin_gib
                or spilling() and shutil.disk_usage('/').free >= args.floor_gib * 2**30):
            return True
        with LOCK:
            first = not held_c
            held_c.add(task)
        if first:
            message = f'/alex {free:.0f} GiB free: relevance-C tasks are no longer started'
            with (ENV / 'progress.log').open('a') as stream:
                stream.write(f'{now()[:16]}Z {message}\n')
            print(json.dumps(dict(c_admission_stopped=message)), flush=True)
        return False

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
            while True:
                ok, message = pull(image, timeout=args.pull_timeout)
                pulls['count'] += 1
                if pulls['count'] % 25 == 0:
                    append(ENV / 'ratelimit.jsonl', dict(utc=now(), when=f'after {pulls["count"]} pulls', **ratelimit()))
                if ok or not ('toomanyrequests' in message or 'rate limit' in message.lower()):
                    break
                # Docker Hub's anonymous pull allowance: wait for it (builds go on meanwhile).
                append(ENV / 'ratelimit.jsonl', dict(utc=now(), when='rate limited', message=message[-200:], **ratelimit()))
                time.sleep(600)
        if not ok:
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

    def one(task, got):
        image = refs.get(task)
        row = dict(instance_id=task, ok=False, reason=None, image=image, image_digest=None, actor_image=None,
                   test_seconds=None, checked_at=None, runtime=bundle['files_digest'], pipeline=PIPELINE)
        if task not in rows or not image:
            row.update(reason='no_task_row' if task not in rows else 'no_image', checked_at=now())
            append(STATUS, row)
            return row
        row.update(recipe=recipes[task]['recipe'] if task in recipes and task not in published_refs
                   else 'published_image')
        derived = row['recipe'] == 'training_env_derived'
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
                   sanitized=result.get('sanitized'), generated_files=result.get('generated_files'),
                   grader=result.get('grader'), test_cmd=result.get('test_cmd'), has_pytest=result.get('has_pytest'),
                   competition_reason=result.get('competition_reason'), dataset_reason=result.get('dataset_reason'))
        if keep and got['pulled']:
            kept['bytes'] += info['bytes']
        if row['ok']:
            row.update(image_archive=archive(image, task))
            if row['image_archive'] is None:
                # Training loads images only from their archive, so a task is ok only once its archive is complete;
                # the image stays here and --retry checks the task again.
                keep = True
                row.update(ok=False, reason='archive_failed', snapshot=None)
            row.update(image_kept=keep)
        if not keep and got['pulled'] and not (args.keep_failed_images and not row['ok']):  # Only images this validator pulled are ever removed.
            subprocess.run(['docker', 'image', 'rm', image], capture_output=True)
        append(STATUS, row)
        print(json.dumps({k: row[k] for k in ('instance_id', 'ok', 'reason', 'grader', 'test_seconds', 'image_kept')}), flush=True)
        finished()
        return row

    def built(task, counted=True):
        if not admit(task):
            return None
        got = fetch_retrying(task) if task in rows else None
        again(task, got, builder, built)
        return one(task, got)

    waiting = threading.Semaphore(0)  # pulls started whose image is not yet checked, beyond the active pulls

    def pulled(task, counted=True):
        try:
            if not admit(task):
                return None
            got = fetch_retrying(task) if task in rows else None
            again(task, got, puller, pulled)
            return one(task, got)
        finally:
            if counted:
                waiting.release()

    futures = []
    first_tasks = [t for t in todo if t in args.recheck]
    queued = [t for t in todo if t not in published_refs and t not in first_tasks]
    published = first_tasks + grouped([t for t in todo if t in published_refs and t not in first_tasks], refs)
    with ThreadPoolExecutor(building) as builder, ThreadPoolExecutor(args.max_pulls) as puller:
        # Builds run in task order on their own threads; pulls start while fewer than 2 * ENV/pull_workers + 4
        # pulled images wait for their check, so the pulls stay busy and unvalidated images stay few on /.
        futures.extend(builder.submit(built, task) for task in queued)

        def rechecks():
            lines = RECHECK.read_text().splitlines() if RECHECK.exists() else []
            seen = int(RECHECK_SEEN.read_text()) if RECHECK_SEEN.exists() else len(lines)
            resumed = pending_rechecks(latest_status(), skip=set(todo))
            if resumed:
                print(json.dumps(dict(rechecks_resumed=len(resumed))), flush=True)
            while True:
                lines = RECHECK.read_text().splitlines() if RECHECK.exists() else []
                taken = [l.strip() for l in lines[seen:] if l.strip()]
                for task in resumed + taken:
                    if task not in rows or task not in refs:
                        continue
                    hot_queue.add(task)
                    work = (builder.submit(lambda t=task: (built(t), hot_queue.discard(t))) if task not in published_refs
                            else puller.submit(lambda t=task: (pulled(t, False), hot_queue.discard(t))))
                    futures.append(work)
                    print(json.dumps(dict(recheck_queued=task)), flush=True)
                for task in taken:
                    append(RECHECK_LOG, dict(task=task, utc=now()))
                seen, resumed = len(lines), []
                part = RECHECK_SEEN.with_name(f'.{RECHECK_SEEN.name}.{os.getpid()}')
                part.write_text(str(seen))
                os.replace(part, RECHECK_SEEN)
                time.sleep(60)
        threading.Thread(target=rechecks, daemon=True).start()
        started = 0
        for task in published:
            while started >= 2 * gate.size() + 4:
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
