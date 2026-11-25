"""External training tasks for run.py: ordered sampling, startup preflight, per-task actors, runtime skips.

An external task (`--task-source DIR`: DIR/tasks.jsonl + DIR/snapshots, the format of data/tasks.jsonl) runs in
its own actor container: the task's published image (pinned by digest in `--task-status`, written by
task_env/validate.py) with the ADK runtime bundle mounted read-only (task_env/entry.py serve). Pool tasks keep
running in the shared training actor.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WHEELS = HERE.parents[1] / 'data/wheels'
sys.path.insert(0, str(HERE / 'task_env'))
from common import archived, bundle_mounts, image_id, latest_status, load, pinned  # noqa: E402


def now():
    return datetime.now(timezone.utc).isoformat()


def read_order(path):
    """Task ids of an order file in file order (rows with task_id or instance_id; v2 train_order.jsonl rows)."""
    ids = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            ids.append(row.get('task_id') or row['instance_id'])
    return ids


class OrderedSampler:
    """Groups taken in the order of a file; epoch 2 and later use the second file when one is given.

    State (saved in every checkpoint): epoch, position in that epoch's file, `ahead` (tasks served out of order
    as replacements, passed over when the position reaches them) and `bad` (tasks whose environment failed in
    this run: never drawn again). A task not in the pool (preflight skips) is passed over; so is a task already
    in the group being drawn.
    """
    def __init__(self, orders, state=None):
        self.orders = [list(o) for o in orders]
        self.state = state or dict(kind='ordered', epoch=1, position=0, ahead=[], bad={})

    def order(self, epoch=None):
        epoch = self.state['epoch'] if epoch is None else epoch
        return self.orders[min(epoch, len(self.orders)) - 1]

    def usable(self, task, pool, chosen=()):
        return task in pool and task not in self.state['bad'] and task not in chosen

    def next(self, pool, count):
        s, chosen = self.state, []
        if not any(self.usable(t, pool) for order in self.orders for t in order):
            raise RuntimeError('no usable task left in the training order')
        while len(chosen) < count:
            order = self.order()
            if s['position'] >= len(order):
                if not any(self.usable(t, pool, chosen) for t in self.order(s['epoch'] + 1)):
                    break  # Fewer usable tasks than a group: the group runs short.
                s.update(epoch=s['epoch'] + 1, position=0, ahead=[])
                continue
            task = order[s['position']]
            s['position'] += 1
            if task in s['ahead']:
                s['ahead'].remove(task)
                continue
            if self.usable(task, pool, chosen):
                chosen.append(task)
        return chosen

    def replacement(self, pool, exclude):
        """The next usable task after the position, served now; None when the epoch has none left."""
        s = self.state
        for task in self.order()[s['position']:]:
            if self.usable(task, pool, exclude) and task not in s['ahead']:
                s['ahead'].append(task)
                return task
        return None

    def peek(self, pool, count):
        """The tasks the next draws would take, without drawing them (image prefetch)."""
        copy = OrderedSampler(self.orders, json.loads(json.dumps(self.state)))
        return copy.next(pool, count)

    def mark_bad(self, task, reason):
        self.state['bad'][task] = reason


def preflight(order, pool, external, status, task_source, image_present, held_out=(), archives=None):
    """Split the training order into usable tasks and skipped ones (with reasons).

    pool: tasks of the shared training actor (data/tasks.jsonl). external: task_source rows by id. status:
    newest validation row per id. A validated image that is not local is not a skip: it is listed in `missing`
    and loaded from its archive before use. With `archives` (task -> index row), a task whose image is neither
    local nor archived is skipped.
    """
    usable, skipped, missing, seen = [], [], [], set()
    for task in order:
        if task in seen:
            continue
        seen.add(task)
        reason = None
        if task in pool:
            usable.append(task)
            continue
        row = status.get(task)
        if task in held_out:
            reason = 'held_out_for_evaluation (pass --include-held-out 1 to train on it)'
        elif task not in external:
            reason = 'not_in_pool_or_task_source'
        elif row is None:
            reason = 'no_validation_status'
        elif not row.get('ok'):
            reason = f"validation_failed: {row.get('reason')}"
        elif not (Path(task_source) / 'snapshots' / f'{task}.tgz').is_file():
            reason = 'snapshot_missing'
        elif not (row.get('task_python') and row.get('repo_dir') and pinned(row)):
            reason = 'status_row_incomplete'
        if not reason and archives is not None and task not in archives and not image_present(pinned(row)):
            reason = 'image_unavailable: not on this machine and not archived'
        if reason:
            skipped.append(dict(instance_id=task, reason=reason, stage='preflight', utc=now()))
            continue
        usable.append(task)
        if not image_present(pinned(row)):
            missing.append(task)
    return usable, skipped, missing


def warn(skipped, log=print):
    """One WARNING block naming every skipped task with its reason."""
    if not skipped:
        return
    counts = {}
    for row in skipped:
        key = row['reason'].split(':')[0]
        counts[key] = counts.get(key, 0) + 1
    log(f'WARNING: {len(skipped)} tasks of the training order are skipped: '
        + ', '.join(f'{k} {v}' for k, v in sorted(counts.items(), key=lambda kv: -kv[1])))
    for row in skipped:
        log(f"WARNING: skip {row['instance_id']} ({row['stage']}): {row['reason']}")


def runtime_skip(run, sampler, pool, group_tasks, task, reason, log=print):
    """A task's environment failed during collection: never draw it again, log it, and take the next one."""
    sampler.mark_bad(task, reason)
    replacement = sampler.replacement(pool, set(group_tasks))
    row = dict(instance_id=task, reason=reason, stage='runtime', replacement=replacement, utc=now())
    with (Path(run) / 'skipped.jsonl').open('a') as stream:
        stream.write(json.dumps(row) + '\n')
    log(f'WARNING: skip {task} (runtime): {reason}; replaced by {replacement}')
    return replacement


def patch_saved_states(states, task, reason, replacement):
    """Sampler states saved with groups drawn before a runtime skip: the task is bad, its replacement served."""
    for state in states:
        if state.get('kind') == 'ordered':
            state['bad'][task] = reason
            if replacement is not None and replacement not in state['ahead']:
                state['ahead'].append(replacement)


class ExternalTasks:
    """Validated external tasks and the actors that run them."""
    def __init__(self, task_source, status_path, runtime):
        self.source = Path(task_source)
        self.runtime = Path(runtime)
        self.rows = {json.loads(line)['instance_id']: json.loads(line)
                     for line in (self.source / 'tasks.jsonl').read_text().splitlines() if line.strip()}
        self.status = latest_status(status_path)
        self.archives = archived(Path(status_path).parent / 'images/index.jsonl')
        self.count = 0
        self.loaded, self.active = set(), {}  # Images this process loaded; attempts running per task.

    def ok(self):
        return {t for t, r in self.status.items() if r.get('ok') and t in self.rows}

    def ensure_image(self, task, floor_gib=250):
        """The validated image on this machine: present, or loaded from its archive on /alex (never pulled:
        training needs no network)."""
        if image_id(pinned(self.status[task])):
            return None
        entry = self.archives.get(task)
        if not entry or not Path(entry['manifest']).is_file():
            return 'image_unavailable: not on this machine and not archived'
        if shutil.disk_usage('/').free < floor_gib * 2**30:
            return f'image_missing: free space on / below {floor_gib} GiB'
        ok, message = load(entry['manifest'])
        if ok:
            self.loaded.add(task)
        return None if ok else f'load_failed: {message}'

    def evict(self, keep):
        """Remove images this process loaded for tasks not in `keep` and not running (the hot set on / stays small)."""
        for task in sorted(self.loaded - set(keep)):
            if not self.active.get(task):
                subprocess.run(['docker', 'image', 'rm', pinned(self.status[task])], capture_output=True, timeout=300)
                self.loaded.discard(task)

    def task_data(self, task, layout):
        """The actor's /private-input/data: this task's row (gold patch blanked), its tests and its snapshot only.
        An actor never holds other tasks' inputs or the fix; the grader (root in the actor) needs the tests."""
        out = layout['ext'] / 'data' / task
        if (out / 'tasks.jsonl').exists():
            return out
        part = layout['ext'] / 'data' / f'.{task}.{os.getpid()}'
        shutil.rmtree(part, ignore_errors=True)
        (part / 'grader').mkdir(parents=True)
        (part / 'snapshots').mkdir()
        (part / 'tasks.jsonl').write_text(json.dumps(dict(self.rows[task], patch='')) + '\n')
        tests = [line for line in (self.source / 'grader/tests.jsonl').read_text().splitlines()
                 if line.strip() and json.loads(line)['instance_id'] == task]
        (part / 'grader/tests.jsonl').write_text(''.join(line + '\n' for line in tests))
        shutil.copy2(self.source / 'snapshots' / f'{task}.tgz', part / 'snapshots' / f'{task}.tgz')
        try:
            part.rename(out)
        except OSError:  # Another episode of the task made it first.
            shutil.rmtree(part, ignore_errors=True)
        return out

    @staticmethod
    def layout(run):
        """Host directories of a run.py run; inkling_rollouts.py passes its own."""
        return dict(sources=run / 'sources', episodes=run / 'actor/episodes', submission=run / 'submission-source',
                    ext=run / 'ext', label='opd=' + run.name)

    def command(self, task, name, work, run, o, cpus, network, layout=None):
        row, at = self.status[task], layout or self.layout(run)
        return ['docker', 'run', '-d', '--name', name, '--label', at['label'], '--label', 'opd_task=' + task,
                '--network', network, '--cpuset-cpus', ','.join(map(str, cpus)), '--cpus', str(o['task_cpus']),
                '--memory', f"{o['task_memory_gib']}g", '--memory-swap', f"{o['task_memory_gib']}g",
                '--shm-size', '2g', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'GEMMA_SWE_DATA_DIR=/private-input/data',
                '-e', 'GEMMA_SWE_WHEELS_DIR=/private-input/wheels', '-e', 'PYTHONDONTWRITEBYTECODE=1',
                '-e', 'TMPDIR=/kaggle/working/tmp', '-e', 'HF_HUB_OFFLINE=1',
                '-e', f"OPD_TASK_PYTHON={row['task_python']}", '-e', f"OPD_TASK_REPO={row['repo_dir']}",
                '-e', 'OPD_OWN_TOPS=' + json.dumps((row.get('leak_scan') or {}).get('tops') or []),
                '-e', 'OPD_OWN_DISTS=' + json.dumps((row.get('leak_scan') or {}).get('dists') or []),
                *bundle_mounts(self.runtime, at['sources'] / 'task_env'),
                '-v', f'{at["sources"]}:/reproduction:ro', '-v', f'{work}:/kaggle/working',
                '-v', f'{at["episodes"]}:/kaggle/working/episodes',
                '-v', f'{self.task_data(task, at)}:/private-input/data:ro', '-v', f'{WHEELS}:/private-input/wheels:ro',
                '-v', f'{at["submission"]}:/submission-source:ro',
                '--entrypoint', '/opt/adk/bin/python', pinned(row), '/task_env/entry.py', 'serve']

    def episode(self, run, o, task, key, seconds, config, cpus, network, extra_network, attempt, running, layout=None):
        """One attempt in the task's own actor. Environment failures return status 'env_error'."""
        layout = layout or self.layout(run)
        self.count += 1
        self.active[task] = self.active.get(task, 0) + 1
        name = f'opd-task-{os.getpid()}-{self.count}'
        work = layout['ext'] / key
        work.mkdir(parents=True, exist_ok=True)
        began = time.monotonic()

        def failed(reason):
            return dict(episode_key=key, instance_id=task, status='env_error', error=reason[:300],
                        elapsed_seconds=time.monotonic() - began, finished_utc=now())
        error = self.ensure_image(task)
        if error:
            self.active[task] -= 1
            return failed(error)
        (work / 'config.json').write_text(json.dumps(config | dict(
            cpu_threads=o['task_cpus'], memory_gib=o['task_memory_gib'], concurrent_tasks=1, workspace_setup_slots=1,
            cloak_task_libraries=[], wheels_dir='/private-input/wheels'), indent=2))
        server = None
        try:
            started = subprocess.run(self.command(task, name, work, run, o, cpus, network, layout),
                                     capture_output=True, text=True, timeout=300)
            if started.returncode:
                return failed('container_start: ' + started.stderr.strip()[-250:])
            if extra_network:
                subprocess.run(['docker', 'network', 'connect', extra_network, name], capture_output=True, timeout=60)
            # With every network attached: no DNS and no route out (no newer packages, no GitHub).
            check = subprocess.run(['docker', 'exec', name, '/opt/adk/bin/python', '/task_env/entry.py', 'netcheck'],
                                   capture_output=True, text=True, timeout=120)
            if check.returncode:
                return failed('actor_network_reachable: ' + (check.stdout + check.stderr).strip()[-200:])
            deadline = time.monotonic() + 900
            while not (work / 'server-ready.json').exists():
                if not running(name) or time.monotonic() > deadline:
                    return failed('actor_not_ready')
                time.sleep(2)
            server = subprocess.Popen(['docker', 'exec', name, '/opt/adk/bin/python', '/reproduction/fork_worker.py',
                                       'serve', '--capacity', '2', '--seconds', str(seconds + 600)],
                                      stdout=(work / 'fork_server.log').open('a'), stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 300
            while not (work / 'fork_ready.json').exists():
                if server.poll() is not None or time.monotonic() > deadline:
                    return failed('adk_preload_failed')
                time.sleep(.5)
            row = attempt(name)
            if row.get('status') in (None, 'no_result') and row.get('worker_exit_code'):
                return dict(row, status='env_error', error=f"worker exit {row['worker_exit_code']} without a result")
            return row
        finally:
            self.active[task] -= 1
            with (work / 'container.log').open('a') as stream:
                subprocess.run(['docker', 'logs', '--tail', '300', name], stdout=stream, stderr=subprocess.STDOUT,
                               timeout=60)
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=120)
            if server is not None and server.poll() is None:
                server.kill()
