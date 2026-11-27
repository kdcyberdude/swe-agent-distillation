"""External training tasks for run.py: ordered sampling, startup preflight, per-task actors, runtime skips.

An external task (`--task-source DIR`: DIR/tasks.jsonl + DIR/snapshots, the format of data/tasks.jsonl) runs in
its own actor container: the task's published image (pinned by digest in `--task-status`, written by
task_env/validate.py) with the ADK runtime bundle mounted read-only (task_env/entry.py serve). Pool tasks keep
running in the shared training actor.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import contextlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
WHEELS = HERE.parents[1] / 'data/wheels'
sys.path.insert(0, str(HERE / 'task_env'))
from common import archived, bundle_mounts, complete_lines, image_id, latest_status, load, pinned  # noqa: E402


def now():
    return datetime.now(timezone.utc).isoformat()


def read_order(path):
    """Task ids of an order file in file order (rows with task_id or instance_id; v2 train_order.jsonl rows)."""
    ids = []
    for line in complete_lines(path):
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


class GrowingSampler:
    """`--grow 1`: the order files may grow while training runs. Tasks never served come first, in file order (a
    task validated later is served as soon as it is usable); when every usable task has been served, the next
    round over all usable tasks starts, again in file order.

    State (saved in every checkpoint): round, served (every task served in this run), this_round (served in the
    current round) and bad (tasks whose environment failed in this run: never drawn again). `orders` is the list
    of order lists run.py refreshes in place.
    """
    def __init__(self, orders, state=None):
        self.orders = orders
        self.state = state or dict(kind='grow', round=1, served=[], this_round=[], bad={})

    def sequence(self):
        seen = set()
        return [t for order in self.orders for t in order if not (t in seen or seen.add(t))]

    def pick(self, pool, exclude):
        s = self.state
        candidates = [t for t in self.sequence() if t in pool and t not in s['bad'] and t not in exclude]
        served, this_round = set(s['served']), set(s['this_round'])
        return (next((t for t in candidates if t not in served), None)
                or next((t for t in candidates if t not in this_round), None))

    def next(self, pool, count):
        s, chosen = self.state, []
        if not any(t in pool and t not in s['bad'] for t in self.sequence()):
            raise RuntimeError('no usable task left in the training order')
        while len(chosen) < count:
            task = self.pick(pool, chosen)
            if task is None:
                s.update(round=s['round'] + 1, this_round=[])
                task = self.pick(pool, chosen)
                if task is None:
                    break  # Fewer usable tasks than a group: the group runs short.
            if task not in s['served']:
                s['served'].append(task)
            s['this_round'].append(task)
            chosen.append(task)
        return chosen

    def replacement(self, pool, exclude):
        """The next task by the same rule, served now; None when no usable task is left."""
        try:
            got = self.next(set(pool) - set(exclude), 1)
        except RuntimeError:
            return None
        return got[0] if got else None

    def peek(self, pool, count):
        copy = GrowingSampler(self.orders, json.loads(json.dumps(self.state)))
        return copy.next(pool, count)

    def mark_bad(self, task, reason):
        self.state['bad'][task] = reason


class CurriculumSampler(GrowingSampler):
    """`--curriculum 1`: tasks carry a difficulty `stage` (1 tiny .. 4 large) in the order file. Training starts on
    stage 1; when the solve rate of the newest `window` graded episodes of the active stage reaches `promote`, the
    next stage unlocks. With earlier stages unlocked, a group is `share` active-stage tasks and the rest replayed
    from the earlier stages in turn. Within a stage the least-served task comes first (file order breaks ties), and
    a group keeps its repositories distinct while it can. `rows` (task -> order row with stage and repo) is
    refreshed in place by run.py when the order file is rebuilt; tasks join their stage as they appear.

    A task is parked (not drawn) after two episodes stopped by the tool-call budget (or the repeated-call stop) or
    three failures in a row; parked tasks return, with a fresh history, when the next stage unlocks. A task solved
    three times in a row is retired: drawn only as an earlier-stage replay. When nothing else is left, parked and
    retired tasks fill a group rather than leave it short.

    State: stage, served (task -> times drawn), bad, replay (rotation over earlier stages), results
    (stage -> newest [task, solved, tool calls] rows), history (task -> outcomes S solved, B budget, F failed),
    parked (task -> stage), retired."""
    def __init__(self, orders, rows, state=None, window=64, promote=0.3, share=0.6, last=4):
        super().__init__(orders, state or dict(kind='curriculum', stage=1, served={}, bad={}, replay=0, results={}))

        self.rows, self.window, self.promote, self.share, self.last = rows, window, promote, share, last

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, value):  # Also a state saved before parking existed (run.py assigns restored states).
        for key, empty in (('history', {}), ('parked', {}), ('retired', [])):
            value.setdefault(key, empty)
        self._state = value

    def stage_of(self, task):
        return (self.rows.get(task) or {}).get('stage')

    def candidate(self, pool, stages, exclude, repos, skip=()):
        s = self.state
        tasks = [t for t in self.sequence() if t in pool and t not in s['bad'] and t not in exclude
                 and t not in skip and self.stage_of(t) in stages]
        distinct = [t for t in tasks if self.rows[t].get('repo') not in repos] or tasks
        return min(distinct, key=lambda t: s['served'].get(t, 0), default=None)

    def next(self, pool, count):
        s, chosen, repos = self.state, [], set()
        active = s['stage']
        if not any(t in pool and t not in s['bad'] and (self.stage_of(t) or 99) <= active for t in self.sequence()):
            raise RuntimeError('no usable task left in the unlocked stages')
        current = count if active == 1 else math.ceil(self.share * count)
        plan = [active] * current
        for _ in range(count - current):
            plan.append(s['replay'] % (active - 1) + 1)
            s['replay'] += 1
        parked, retired = set(s['parked']), set(s['retired'])
        unlocked = set(range(1, active + 1))
        for stage in plan:
            task = (self.candidate(pool, {stage}, chosen, repos, parked | (retired if stage == active else set()))
                    or self.candidate(pool, unlocked, chosen, repos, parked)
                    or self.candidate(pool, unlocked, chosen, repos))
            if task is None:
                break  # Fewer usable tasks than a group: the group runs short.
            chosen.append(task)
            repos.add(self.rows[task].get('repo'))
            s['served'][task] = s['served'].get(task, 0) + 1
        return chosen

    def peek(self, pool, count):
        copy = CurriculumSampler(self.orders, self.rows, json.loads(json.dumps(self.state)), self.window,
                                 self.promote, self.share, self.last)
        return copy.next(pool, count)

    def record(self, task, solved, tool_calls=None, budget=False):
        """A graded training episode (`budget`: stopped by the tool-call budget or the repeated-call stop); returns
        the newly unlocked stage when it unlocks one."""
        s, stage = self.state, self.stage_of(task)
        if stage is None:
            return None
        history = s['history'].setdefault(task, [])
        history.append('S' if solved else 'B' if budget else 'F')
        if task not in s['parked'] and task not in s['retired']:
            if history[-3:] == ['S'] * 3:
                s['retired'].append(task)
            elif history.count('B') >= 2 or (len(history) >= 3 and 'S' not in history[-3:]):
                s['parked'][task] = stage
        rows = s['results'].setdefault(str(stage), [])
        rows.append([task, bool(solved), tool_calls])
        del rows[:-self.window]
        if (stage == s['stage'] < self.last and len(rows) >= self.window
                and sum(r[1] for r in rows) >= self.promote * len(rows)):
            s['stage'] += 1
            for task in s['parked']:  # Back with a fresh history: the student is better now.
                s['history'].pop(task, None)
            s['parked'] = {}
            return s['stage']
        return None

    def unfit(self, task):
        """The task's prompt alone overflows the student's context: parked without a result, so it neither
        counts against the stage nor comes back before the next unlock."""
        stage = self.stage_of(task)
        if stage is not None and task not in self.state['parked']:
            self.state['parked'][task] = stage

    def stats(self):
        """Per stage: solve rate and mean tool calls of its newest graded episodes."""
        out = {}
        for stage, rows in self.state['results'].items():
            calls = [r[2] for r in rows if r[2] is not None]
            out[stage] = dict(solve_rate=sum(r[1] for r in rows) / len(rows), episodes=len(rows),
                              tool_calls=sum(calls) / len(calls) if calls else None)
        for stage in out:
            out[stage].update(parked=sum(str(v) == stage for v in self.state['parked'].values()),
                              retired=sum(str(self.stage_of(t)) == stage for t in self.state['retired']))
        return out



class MasterySampler(GrowingSampler):
    """`--curriculum 2`: train only on teacher-verified tasks, a few at a time, until the student masters them.

    `source()` (run.py) returns (verified, holdout): verified maps each task the teacher solved with a trusted trace
    to the teacher's tool calls; holdout is a fixed share of them that is attempted but never trained on (the
    overfitting check). The `width` easiest verified tasks (fewest teacher tool calls) form the active set; every
    group holds all ready active tasks, so each is attempted once per group until it is mastered (solved
    `master` times in a row) and replaced by the next easiest. A task not mastered in `park_after` attempts is parked
    and comes back only when no fresh task is left. Each group also replays `review` mastered tasks (two failures in a
    row send one back to the active pool) and attempts `holdout_slots` held-out tasks in rotation.

    State: active, mastered, parked (task -> attempts), history (task -> [[S or F, tool calls], ...]), results
    (newest active-task rows), holdout_results, served, bad, review_turn, holdout_turn."""
    def __init__(self, orders, state=None, width=12, review=2, holdout_slots=2, master=2, park_after=12, window=64):
        super().__init__(orders, state or dict(kind='mastery', stage=1, active=[], mastered=[], parked={}, history={},
                                               results=[], holdout_results=[], served={}, bad={}, review_turn=0,
                                               holdout_turn=0))
        self.width, self.review, self.holdout_slots = width, review, holdout_slots
        self.master, self.park_after, self.window = master, park_after, window
        self.source = lambda: ({}, set())

    def candidates(self, verified, holdout, ready):
        s = self.state
        taken = set(s['active']) | set(s['mastered']) | set(s['parked']) | set(s['bad']) | holdout
        return sorted((t for t in verified if t in ready and t not in taken), key=lambda t: (verified[t], t))

    def rotation(self, tasks, turn, count, exclude):
        tasks = [t for t in tasks if t not in exclude]
        if not tasks:
            return [], turn
        picked = [tasks[(turn + i) % len(tasks)] for i in range(min(count, len(tasks)))]
        return picked, turn + len(picked)

    def next(self, pool, count):
        s, ready = self.state, set(pool)
        verified, holdout = self.source()
        fresh = self.candidates(verified, holdout, ready)
        if not fresh and len(s['active']) < self.width:  # Nothing new: parked tasks get another round.
            for task in sorted(s['parked'], key=lambda t: (verified.get(t, 1e9), t)):
                if task in ready and task not in s['bad']:
                    del s['parked'][task]
                    s['history'].pop(task, None)
                    fresh.append(task)
        while len(s['active']) < self.width and fresh:
            s['active'].append(fresh.pop(0))
        chosen = []
        held, s['holdout_turn'] = self.rotation(sorted(t for t in holdout if t in ready and t not in s['bad']),
                                                s['holdout_turn'], self.holdout_slots, chosen)
        chosen += held
        reviewed, s['review_turn'] = self.rotation([t for t in s['mastered'] if t in ready], s['review_turn'],
                                                   self.review, chosen)
        chosen += reviewed
        chosen += [t for t in s['active'] if t in ready and t not in chosen][:count - len(chosen)]
        if len(chosen) < count:  # Short of active tasks: more review, then the next fresh ones.
            more, s['review_turn'] = self.rotation([t for t in s['mastered'] if t in ready], s['review_turn'],
                                                   count - len(chosen), chosen)
            room = max(0, 2 * self.width - len(s['active']))  # Bounded: missing images are only a delay.
            extra = [t for t in fresh if t not in chosen][:min(room, count - len(chosen) - len(more))]
            s['active'] += extra  # Beyond `width` rather than a short group.
            chosen += more + extra
        chosen = chosen[:count]
        if not chosen:
            raise RuntimeError('no teacher-verified task is ready')
        for task in chosen:
            s['served'][task] = s['served'].get(task, 0) + 1
        return chosen

    def replacement(self, pool, exclude):
        verified, holdout = self.source()
        fresh = self.candidates(verified, holdout, set(pool) - set(exclude))
        if not fresh:
            return None
        self.state['active'].append(fresh[0])
        self.state['served'][fresh[0]] = self.state['served'].get(fresh[0], 0) + 1
        return fresh[0]

    def peek(self, pool, count):
        copy = MasterySampler(self.orders, json.loads(json.dumps(self.state)), self.width, self.review,
                              self.holdout_slots, self.master, self.park_after, self.window)
        copy.source = self.source
        return copy.next(pool, count)

    def mark_bad(self, task, reason):
        s = self.state
        s['bad'][task] = reason
        for name in ('active', 'mastered'):
            if task in s[name]:
                s[name].remove(task)

    def record(self, task, solved, tool_calls=None, budget=False):
        s = self.state
        if task in self.source()[1]:
            s['holdout_results'] = (s['holdout_results'] + [[task, bool(solved), tool_calls]])[-self.window:]
            return None
        history = s['history'].setdefault(task, [])
        history.append(['S' if solved else 'F', tool_calls])
        outcomes = [h[0] for h in history]
        if task in s['mastered']:
            if outcomes[-2:] == ['F', 'F']:  # Forgotten: back among the fresh tasks.
                s['mastered'].remove(task)
                s['history'][task] = []
            return None
        s['results'] = (s['results'] + [[task, bool(solved), tool_calls]])[-self.window:]
        if task in s['active'] and outcomes[-self.master:] == ['S'] * self.master:
            s['active'].remove(task)
            s['mastered'].append(task)
        elif task in s['active'] and len(history) >= self.park_after:
            s['active'].remove(task)
            s['parked'][task] = len(history)
        return None

    def unfit(self, task):
        s = self.state
        if task in s['active']:
            s['active'].remove(task)
        s['parked'][task] = 0

    def stats(self):
        s, out = self.state, {}
        for name, rows in (('active', s['results']), ('holdout', s['holdout_results'])):
            calls = [r[2] for r in rows if r[2] is not None]
            out[name] = dict(solve_rate=sum(r[1] for r in rows) / len(rows) if rows else 0., episodes=len(rows),
                             tool_calls=sum(calls) / len(calls) if calls else None,
                             parked=len(s['parked']), retired=len(s['mastered']))
        return out

def read_rows(path):
    """Order rows by task id (the newest row of a task wins)."""
    rows = {}
    for line in complete_lines(path):
        if line.strip():
            row = json.loads(line)
            rows[row.get('task_id') or row['instance_id']] = row
    return rows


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
        elif state.get('kind') == 'mastery':
            state['bad'][task] = reason
            for name in ('active', 'mastered'):
                if task in state[name]:
                    state[name].remove(task)
            if replacement is not None and replacement not in state['active']:
                state['active'].append(replacement)
        elif state.get('kind') == 'curriculum':
            state['bad'][task] = reason
            if replacement is not None:
                state['served'][replacement] = state['served'].get(replacement, 0) + 1
        elif state.get('kind') == 'grow':
            state['bad'][task] = reason
            if replacement is not None:
                if replacement not in state['served']:
                    state['served'].append(replacement)
                if replacement not in state['this_round']:
                    state['this_round'].append(replacement)


class ExternalTasks:
    """Validated external tasks and the actors that run them."""
    def __init__(self, task_source, status_path, runtime):
        self.source = Path(task_source)
        self.runtime = Path(runtime)
        self.status_path = Path(status_path)
        self.stamp = None
        self.lock = threading.Lock()
        self.refresh()
        self.count = 0
        self.loaded, self.active = set(), {}  # Images this process loaded; attempts running per task.
        self.unloadable = {}  # Task -> (archive manifest mtime, error): a corrupt archive is not reloaded every 30 s.
        self.warmed, self.warming, self.warm_since = {}, set(), {}  # Started actors waiting for their attempt.
        self.claimed = {}  # Warm actors of drawn tasks: their attempts take them; cool() never touches them.

    def files(self):
        return (self.source / 'tasks.jsonl', self.status_path, self.status_path.parent / 'images/index.jsonl')

    def refresh(self):
        """Re-read tasks.jsonl, the status file and the archive index when one of them changed (size or mtime; all
        three are append-only and only whole lines are read). True when something changed."""
        with self.lock:
            stamp = tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in self.files())
            if stamp == self.stamp:
                return False
            tasks, status, index = self.files()
            self.rows = {json.loads(line)['instance_id']: json.loads(line)
                         for line in complete_lines(tasks) if line.strip()}
            self.status = latest_status(status)
            self.archives = archived(index)
            self.stamp = stamp
            return True

    def ok(self):
        return {t for t, r in self.status.items() if r.get('ok') and t in self.rows}

    @staticmethod
    def present():
        """Ids and names of the images on this machine, from one docker call (not one inspect per task)."""
        out = subprocess.run(['docker', 'images', '--no-trunc', '--format',
                              '{{.ID}} {{.Repository}}:{{.Tag}} {{.Repository}}@{{.Digest}}'],
                             capture_output=True, text=True, timeout=120).stdout
        return set(out.split())

    def ready(self, tasks, base):
        """Tasks that start without loading an image: base-pool tasks, and external tasks whose image is here.
        Drawing only these keeps image loads out of the waves; the prefetch thread loads the next ones."""
        here = self.present()
        return [t for t in tasks if t in base or pinned(self.status[t]) in here]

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
        stamp = Path(entry['manifest']).stat().st_mtime
        if self.unloadable.get(task, (None,))[0] == stamp:  # Retried only once the archive is rewritten.
            return self.unloadable[task][1]
        ok, message = load(entry['manifest'])
        if ok:
            self.loaded.add(task)
            return None
        self.unloadable[task] = (stamp, f'load_failed: {message}')
        return self.unloadable[task][1]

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
        tests = [line for line in complete_lines(self.source / 'grader/tests.jsonl')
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

    def start_actor(self, run, o, task, work, seconds, config, cpus, network, extra_network, running, layout=None):
        """Start the task's own actor and its ADK fork server: (name, server, None) or (name, server, error)."""
        layout = layout or self.layout(run)
        with self.lock:
            self.count += 1
            name = f"{layout.get('actor_prefix', 'opd-task')}-{os.getpid()}-{self.count}"
        work.mkdir(parents=True, exist_ok=True)
        error = self.ensure_image(task)
        if error:
            return name, None, error
        (work / 'config.json').write_text(json.dumps(config | dict(
            cpu_threads=o['task_cpus'], memory_gib=o['task_memory_gib'], concurrent_tasks=1, workspace_setup_slots=1,
            cloak_task_libraries=[], wheels_dir='/private-input/wheels'), indent=2))
        started = subprocess.run(self.command(task, name, work, run, o, cpus, network, layout),
                                 capture_output=True, text=True, timeout=300)
        if started.returncode:
            return name, None, 'container_start: ' + started.stderr.strip()[-250:]
        if extra_network:
            subprocess.run(['docker', 'network', 'connect', extra_network, name], capture_output=True, timeout=60)
        # With every network attached: no DNS and no route out (no newer packages, no GitHub).
        check = subprocess.run(['docker', 'exec', name, '/opt/adk/bin/python', '/task_env/entry.py', 'netcheck'],
                               capture_output=True, text=True, timeout=120)
        if check.returncode:
            return name, None, 'actor_network_reachable: ' + (check.stdout + check.stderr).strip()[-200:]
        deadline = time.monotonic() + 900
        while not (work / 'server-ready.json').exists():
            if not running(name) or time.monotonic() > deadline:
                return name, None, 'actor_not_ready'
            time.sleep(2)
        server = subprocess.Popen(['docker', 'exec', name, '/opt/adk/bin/python', '/reproduction/fork_worker.py',
                                   # A warm actor can wait hours for its draw; each attempt has its own limit.
                                   'serve', '--capacity', '2', '--seconds', str(seconds + 600 + 24 * 3600)],
                                  stdout=(work / 'fork_server.log').open('a'), stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 300
        while not (work / 'fork_ready.json').exists():
            if server.poll() is not None or time.monotonic() > deadline:
                return name, server, 'adk_preload_failed'
            time.sleep(.5)
        return name, server, None

    @staticmethod
    def fork_server_gone(run, key):
        """The worker could not reach the actor's fork server (its socket was gone): an infrastructure failure."""
        log = Path(run) / 'actor/episodes' / key / 'cli_stderr.log'
        text = log.read_text(errors='replace') if log.exists() else ''
        return 'fork.sock' in text and ('FileNotFoundError' in text or 'ConnectionRefusedError' in text)

    @staticmethod
    def stop_actor(name, server, work):
        # Never raises: under heavy disk load `docker rm` has taken over 2 minutes, and a cleanup error must not
        # end the run. A removal that has not finished goes on in the background.
        with contextlib.suppress(OSError, subprocess.SubprocessError), (work / 'container.log').open('a') as stream:
            subprocess.run(['docker', 'logs', '--tail', '300', name], stdout=stream, stderr=subprocess.STDOUT,
                           timeout=60)
        try:
            subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=120)
        except subprocess.TimeoutExpired:
            subprocess.Popen(['docker', 'rm', '-f', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if server is not None and server.poll() is None:
            server.kill()

    def warm(self, run, o, task, seconds, config, cpus, network, extra_network, running, layout=None):
        """Start an actor for a task the next draws will take, so its attempt begins without waiting."""
        layout = layout or self.layout(run)
        with self.lock:
            if task in self.warmed or task in self.warming or task in self.claimed:
                return
            self.warming.add(task)
        work = layout['ext'] / f'warm-{task}-{time.time_ns()}'
        try:
            name, server, error = self.start_actor(run, o, task, work, seconds, config, cpus, network, extra_network,
                                                   running, layout)
            if error:
                self.stop_actor(name, server, work)
                return
            with self.lock:
                self.warmed[task] = (name, server, work)
                self.warm_since[task] = time.monotonic()
        finally:
            with self.lock:
                self.warming.discard(task)

    def claim(self, tasks):
        """Called when tasks are drawn: their warm actors now belong to their attempts. Without this, the warmer
        (whose 'next tasks' move on at the draw) could remove an actor before its attempt took it."""
        with self.lock:
            for task in tasks:
                if task in self.warmed:
                    self.claimed[task] = self.warmed.pop(task)

    def cool(self, keep, minutes=20):
        """Remove warm actors of tasks no longer among the next draws (after `minutes`: a task drawn a moment ago
        is no longer 'next' but its attempt is about to take the actor)."""
        with self.lock:
            gone = [(t, self.warmed.pop(t)) for t in list(self.warmed)
                    if t not in keep and time.monotonic() - self.warm_since.get(t, 0) > minutes * 60]
            if not minutes:  # Shutdown: claimed actors whose attempts never started too.
                gone += [(t, self.claimed.pop(t)) for t in list(self.claimed)]
        with ThreadPoolExecutor(8) as stops:  # One at a time, 40 actors took minutes at shutdown.
            list(stops.map(lambda item: self.stop_actor(*item[1]), gone))

    def episode(self, run, o, task, key, seconds, config, cpus, network, extra_network, attempt, running, layout=None):
        """One attempt in the task's own actor (a warm one when ready). Environment failures: status 'env_error'.
        A worker that cannot reach the actor's fork server is the actor's fault: the attempt is made once more in
        a fresh actor, then reported as 'infra_error' (the task stays in the draw)."""
        layout = layout or self.layout(run)
        began = time.monotonic()
        with self.lock:
            self.active[task] = self.active.get(task, 0) + 1
        try:
            while task in self.warming:  # Its actor is starting already: a second start would only take as long.
                time.sleep(1)
            with self.lock:  # Warm actors carry the default layout's harness; another layout starts its own.
                warm = None if layout.get('actor_prefix') else self.claimed.pop(task, None) or self.warmed.pop(task, None)
            for retry in (False, True):
                used_warm = bool(warm) and running(warm[0]) and (warm[1] is None or warm[1].poll() is None)
                if used_warm:
                    name, server, work = warm
                else:
                    if warm:
                        self.stop_actor(*warm)
                    work = layout['ext'] / (key + ('-retry' if retry else ''))
                    name, server, error = self.start_actor(run, o, task, work, seconds, config, cpus, network,
                                                           extra_network, running, layout)
                    if error:
                        self.stop_actor(name, server, work)
                        return dict(episode_key=key, instance_id=task, status='env_error', error=error[:300],
                                    elapsed_seconds=time.monotonic() - began, finished_utc=now())
                warm, waited = None, time.monotonic() - began
                try:
                    row = attempt(name)
                finally:
                    self.stop_actor(name, server, work)
                if row.get('status') not in (None, 'no_result') or not row.get('worker_exit_code'):
                    return dict(row, actor_wait_seconds=waited, warm_actor=used_warm, infra_retry=retry)
                if not self.fork_server_gone(run, key):
                    return dict(row, status='env_error', error=f"worker exit {row['worker_exit_code']} without a result")
                episode_dir = Path(run) / 'actor/episodes' / key  # Kept beside, so the retry can use the key.
                episode_dir.rename(episode_dir.with_name(f'{key}-infra-{time.time_ns()}'))
            return dict(row, status='infra_error', error='fork server unreachable in two actors')
        finally:
            with self.lock:
                self.active[task] -= 1
