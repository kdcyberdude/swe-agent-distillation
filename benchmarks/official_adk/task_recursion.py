"""Per-task harness recursion (harness2-style Propose -> Probe -> Compose -> library) for the ADK Pi harness.

For each hard task: two isolated Codex editors (INVARIANT procedure, DOMAIN knowledge) read the base harness, condensed
agent-view runs of it on that task (no verifier output) and the library of earlier adopted results, and each writes a
candidate overlay. Each valid candidate is probed once on that task with Inkling-2-Mini. A Codex composer keeps only
edits whose mechanism shows in the probes and writes general lessons into the library, which later waves read.
A final Codex session generalizes the library into one harness, which is then tested once on the full sets.

  task_recursion.py run TASKS_JSON [--wave N]   # process tasks in waves of N (each wave reads the library so far)
  task_recursion.py generalize                  # merge the library into one general overlay (final/out/overlay)

Codex runs in a container that sees only its /work directory and a copied ChatGPT login; the login is checked
after every session and the run stops if Codex rewrote it (a refresh would rotate the owner's token).
"""
import argparse
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gepa_harness import OPT, TASKS, condense  # noqa: E402
import meta_harness as M  # noqa: E402
from meta_harness import check_overlay, compile_problems, progress_rows, resolved  # noqa: E402
import task_recursion_prompts as P  # noqa: E402

ART = Path('/alex/gemma_swe_artifacts')
ROOT = ART / os.environ.get('RECURSION_NAME', 'task_recursion_20261124')
BASE_OVERLAY = Path(os.environ.get('RECURSION_BASE', str(ART / 'training_env_20261123/c005_harness_frozen/overlay')))
TEACHER_RUNS = [ART / 'sol_backend_20261124/c005_sol_never22']  # gpt-6.2-sol, same harness, agent view only
BASE_RUNS = [*sorted((OPT / 'meta_runs').glob('c005*/*/progress.jsonl')),
             ART / 'training_env_20261123/c005_rollouts4/progress.jsonl']
SERVERS = ['popt-sglang-5090', 'popt-sglang-5090b']
AUTH = Path.home() / '.codex/auth.json'
MODEL = os.environ.get('RECURSION_MODEL', 'gpt-6.2-sol')
EFFORT = os.environ.get('RECURSION_EFFORT', 'high')
PROBE_CPUS = [30 + 3 * k for k in range(6)]  # 3 CPUs per single-task probe
lock, free_cpus = threading.Lock(), queue.Queue()
for _c in PROBE_CPUS:
    free_cpus.put(_c)
auth_digest = hashlib.sha256(AUTH.read_bytes()).hexdigest()


def fill(template, **parts):
    for k, v in parts.items():
        template = template.replace('{' + k + '}', v)
    return template


def base_rows(task):
    rows = [r for p in BASE_RUNS if p.exists() for r in progress_rows(p.parent)]
    return [r for r in rows if r['instance_id'] == task and r.get('status') == 'complete'][:6]


def write_run(path, row):
    c = condense(row)
    path.write_text(f"# {c['outcome']}\n\n## Episode (agent view)\n{c['episode']}\n\n## Final patch\n{c['final_patch']}\n")


FRONTIER = ART / 'frontier_solvability_20261123'  # Claude Code runs (own tools, no compaction limits): agent view only


def add_teacher(task, w):
    rows = [r for d in TEACHER_RUNS for r in progress_rows(d) if r['instance_id'] == task and r.get('status') == 'complete']
    if rows:
        (w / 'teacher_runs').mkdir(exist_ok=True)
        for k, r in enumerate(rows, 1):
            write_run(w / 'teacher_runs' / f"teacher{k}_{'PASSED' if resolved(r) else 'FAILED'}.md", r)
    passed = json.loads((FRONTIER / 'results.json').read_text()).get(task) or {}
    for model, ok in passed.items():  # only passing frontier sessions serve as references
        view = FRONTIER / 'claude_views' / model / f'{task}.md'
        if ok and view.is_file():
            (w / 'teacher_runs').mkdir(exist_ok=True)
            text = '\n'.join(l for l in view.read_text().splitlines() if not l.startswith('# /'))
            text = re.sub(r'/alex/gemma_swe_artifacts/frontier_solvability_20261123/workspaces/\w+/\w+', '/repo', text)
            text = re.sub(r'/alex/gemma_swe_artifacts/\S*', '/repo', text)
            (w / 'teacher_runs' / f'reference_{model}_PASSED.md').write_text(
                f'# PASSED hidden tests. Reference session by Claude {model} in Claude Code (tools Bash/Read/Edit, '
                f'large context, no compaction), not in the Pi harness.\n\n' + text)


def snapshot_library(dst, lib=None):
    lib = lib or ROOT / 'library'
    lib.mkdir(parents=True, exist_ok=True)
    if not (lib / 'INDEX.md').exists():
        (lib / 'INDEX.md').write_text('# Library of adopted per-task harnesses\n\n(empty)\n')
    shutil.copytree(lib, dst, dirs_exist_ok=True)


def weekly_used():
    """Latest weekly usage percent the Codex backend reported to any of our proxies (their logs)."""
    best = (0.0, 0.0)
    for log in ART.glob('*_backend_20261124/log/*proxy*.jsonl'):
        with open(log, 'rb') as f:
            f.seek(max(0, log.stat().st_size - 20000))
            for line in f.read().decode('utf-8', 'replace').splitlines()[1:]:
                if '"weekly_used"' in line:
                    r = json.loads(line)
                    best = max(best, (r['utc'], float(r['weekly_used'])))
    return best[1]


def codex(work, prompt, name, timeout=3600):
    """One isolated Codex session in WORK. Returns its exit code; output is in WORK/../NAME.log."""
    used = weekly_used()
    if used >= float(os.environ.get('RECURSION_MAX_WEEKLY', '80')):
        raise SystemExit(f'ChatGPT weekly usage {used}% reached the guard; no new Codex sessions')
    home = work.parent / f'{name}_codexhome'
    home.mkdir(parents=True, exist_ok=True)
    shutil.copy(AUTH, home / 'auth.json')
    os.chmod(home / 'auth.json', 0o600)
    (home / 'config.toml').write_text(f'model = "{MODEL}"\napproval_policy = "never"\n')
    (work / 'PROMPT.md').write_text(prompt)
    bin_dir = os.path.realpath(Path.home() / '.codex/packages/standalone/current/bin')
    tag = (os.environ['RECURSION_TAG'],) if os.environ.get('RECURSION_TAG') else ()  # loops sharing task names
    cname = 'h2-' + '-'.join(tag + work.relative_to(ROOT).parts[1:-1] + (name,)).replace('_', '-')  # tasks/<id>/<dim>/work
    cmd = ['docker', 'run', '--rm', '--name', cname, '--user', f'{os.getuid()}:{os.getgid()}', '-e', 'HOME=/codex',
           '-e', 'CODEX_HOME=/codex', '-v', f'{home}:/codex', '-v', f'{bin_dir}:/opt/codex/bin:ro', '-v', f'{work}:/work',
           '-w', '/work', '--entrypoint', '/opt/codex/bin/codex', 'lmsysorg/sglang:inkling-2-mini', 'exec', '-m', MODEL,
           '-c', f'model_reasoning_effort="{EFFORT}"', '-s', 'danger-full-access', '--skip-git-repo-check',
           'Read /work/PROMPT.md and do exactly what it says.']
    with open(work.parent / f'{name}.log', 'w') as log:
        try:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            subprocess.run(['docker', 'rm', '-f', cname], capture_output=True)  # only the container this call started
            code = -1
    if hashlib.sha256((home / 'auth.json').read_bytes()).hexdigest() != auth_digest:
        (ROOT / 'STOP_AUTH').write_text(f'Codex rewrote its login copy in {home}; stop before the owner is logged out.\n')
        raise SystemExit('Codex rewrote the login copy; stopped (see STOP_AUTH)')
    return code


def same_tree(a, b):
    files = lambda d: {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob('*') if p.is_file()}
    return files(a) == files(b)


def valid(overlay):
    problems = check_overlay(overlay)
    return problems or compile_problems(overlay, check_dir=ROOT / 'compile_check' / hashlib.sha1(str(overlay).encode()).hexdigest()[:12])


def propose_valid(work, prompt, name):
    """Run the proposer; on an invalid overlay, give it two chances to repair. Returns the overlay or None."""
    code = codex(work, prompt, name)
    for attempt in range(3):
        notes = work / 'out/notes.md'
        if notes.exists() and notes.read_text().strip().startswith('KEEP_BASE'):
            return None
        overlay = work / 'out/overlay'
        problems = valid(overlay) if overlay.is_dir() else [f'no out/overlay written (codex exit {code})']
        if not problems:
            return overlay
        if attempt == 2:
            (work / 'out/INVALID.md').write_text('\n'.join(problems))
            return None
        code = codex(work, prompt + '\n\n# YOUR PREVIOUS OUTPUT WAS REJECTED\nFix out/overlay so these checks pass, '
                     'keeping its intent:\n- ' + '\n- '.join(problems), f'{name}_fix{attempt + 1}')


def probe(task, overlay, run_dir):
    """One Inkling-2-Mini episode of TASK with OVERLAY on the least busy local server. Returns its progress row."""
    ids = run_dir.parent / f'{run_dir.name}.json'
    ids.write_text(json.dumps([task]))
    procs = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    server = min(SERVERS, key=lambda n: procs.count(f'--server-name {n} '))
    cpu = free_cpus.get()  # waits for a free CPU slot
    try:
        env = dict(os.environ, SERVER=server, CPU_START=str(cpu))
        subprocess.run([str(OPT / 'run_shared.sh'), os.path.relpath(run_dir, OPT), str(ids), '',
                        '--overlay-dir', str(overlay), '--concurrency', '1', '--cpu-count', '3'], env=env)
    finally:
        free_cpus.put(cpu)
    rows = [r for r in progress_rows(run_dir) if r['instance_id'] == task]
    return rows[-1] if rows else None


def one_task(task):
    t = ROOT / 'tasks' / task
    if (t / 'DONE').exists():
        return
    rows = base_rows(task)
    common = dict(surface=P.SURFACE, boundary=P.BOUNDARY, how=P.HOW)
    def propose_dim(dim, text):
        w = t / dim / 'work'
        if not (w / 'out').exists():
            shutil.rmtree(w, ignore_errors=True)
            (w / 'base_runs').mkdir(parents=True)
            (w / 'out').mkdir()
            (w / 'task.md').write_text(TASKS[task]['problem_statement'])
            shutil.copytree(BASE_OVERLAY, w / 'base/overlay')
            for k, r in enumerate(rows, 1):
                write_run(w / 'base_runs' / f"run{k}_{'PASSED' if resolved(r) else 'FAILED'}.md", r)
            add_teacher(task, w)
            snapshot_library(w / 'library')
        name = 'INVARIANT' if dim == 'inv' else 'DOMAIN'
        return propose_valid(w, fill(P.PROPOSE, dim=name, dim_text=text, **common), 'propose')

    with ThreadPoolExecutor(2) as pool:  # both editors at once
        futures = {d: pool.submit(propose_dim, d, text) for d, text in (('inv', P.INV), ('dom', P.DOM))}
    cands = {d: f.result() for d, f in futures.items()}

    with ThreadPoolExecutor(2) as pool:  # both probes at once
        futures = {d: pool.submit(probe, task, o, t / f'probe_{d}') for d, o in cands.items() if o is not None}
    probes = {d: f.result() for d, f in futures.items()}

    w = t / 'compose/work'
    shutil.rmtree(w, ignore_errors=True)
    for sub in ('base_runs', 'candidates', 'probes', 'out'):
        (w / sub).mkdir(parents=True)
    (w / 'task.md').write_text(TASKS[task]['problem_statement'])
    shutil.copytree(BASE_OVERLAY, w / 'base/overlay')
    shutil.copytree(t / 'inv/work/base_runs', w / 'base_runs', dirs_exist_ok=True)
    add_teacher(task, w)
    snapshot_library(w / 'library')
    for d in ('inv', 'dom'):
        src = t / d / 'work/out'
        dst = w / 'candidates' / d
        dst.mkdir()
        if (src / 'notes.md').exists():
            shutil.copy(src / 'notes.md', dst / 'notes.md')
        if cands[d] is not None:
            shutil.copytree(cands[d], dst / 'overlay')
        if probes.get(d):
            write_run(w / 'probes' / f'{d}.md', probes[d])
        else:
            (w / 'probes' / f'{d}.md').write_text('(no probe: the candidate kept the base harness or was invalid)\n')
    final = propose_valid(w, fill(P.COMPOSE, **common), 'compose')

    entry = ROOT / 'library' / task
    shutil.rmtree(entry, ignore_errors=True)
    entry.mkdir(parents=True)
    shutil.copytree(final or BASE_OVERLAY, entry / 'overlay')
    for f in ('notes.md', 'lessons.md'):
        if (w / 'out' / f).exists():
            shutil.copy(w / 'out' / f, entry / f)
    for d in ('inv', 'dom'):
        if (t / d / 'work/out/notes.md').exists():
            shutil.copy(t / d / 'work/out/notes.md', entry / f'{d}_proposal_notes.md')
    outcome = dict(task=task, base=[int(resolved(r)) for r in rows], adopted='composed' if final and not same_tree(final, BASE_OVERLAY) else 'base',
                   probes={d: (int(resolved(r)) if r else None) for d, r in probes.items()},
                   probe_calls={d: condense(r)['outcome'] for d, r in probes.items() if r})
    (entry / 'outcome.json').write_text(json.dumps(outcome, indent=1))
    with lock:
        with open(ROOT / 'library/INDEX.md', 'a') as f:
            f.write(f"- {task}: base {sum(outcome['base'])}/{len(outcome['base'])} solved; probes "
                    f"{outcome['probes']}; adopted {outcome['adopted']}; see {task}/notes.md, lessons.md\n")
        with open(ROOT / 'outcomes.jsonl', 'a') as f:
            f.write(json.dumps(dict(outcome, utc=time.time())) + '\n')
    (t / 'DONE').write_text('')


def run(tasks, wave, name):
    for i in range(0, len(tasks), wave):
        if (ROOT / 'STOP_AUTH').exists() or (ROOT / f'STOP_{name}').exists():
            raise SystemExit('stop file present')
        with ThreadPoolExecutor(wave) as pool:
            for f in [pool.submit(one_task, task) for task in tasks[i:i + wave]]:
                f.result()


def generalize():
    w = ROOT / 'final/work'
    shutil.rmtree(w, ignore_errors=True)
    (w / 'out').mkdir(parents=True)
    shutil.copytree(BASE_OVERLAY, w / 'base/overlay')
    snapshot_library(w / 'library')
    out = propose_valid(w, fill(P.GENERALIZE, surface=P.SURFACE, boundary=P.BOUNDARY), 'generalize')
    print('general overlay:', out or 'none (kept base)')


# ---- solve mode: an iterative per-task loop with a CPU-only stand-in actor (Codex Luna through popt-luna-low) ----
EXT = ART / 'external_eval_20261123'
EXT_RUNS = [ART / 'external_eval_runs' / n for n in ('external_c005_e0', 'external_c005_e0_r2')]
EXT_TASKS = {t['instance_id']: t for t in map(json.loads, (EXT / 'tasks.jsonl').read_text().splitlines())}
for _i, _t in EXT_TASKS.items():  # only problem statements are ever used; never patch/test_patch
    TASKS.setdefault(_i, dict(instance_id=_i, problem_statement=_t['problem_statement']))
    M.POOL_NAMES |= set(re.findall(r'\b(?:[A-Za-z]+_\w+|[a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*|\w+\.\w+\.\w+)\b',
                                   _t['problem_statement']))
for _t in EXT_TASKS.values():  # external repository names are as task-specific as the pool's
    M.BANNED |= {_t['repo'].split('/')[-1].lower().replace('-', '_'), _t['repo'].split('/')[-1].lower()}
ACTOR = os.environ.get('SOLVE_ACTOR', 'popt-luna-low')  # 'inkling' = the least busy local SGLang server
IS_INKLING = ACTOR == 'inkling' or ACTOR.startswith('popt-or')  # popt-or-*: Inkling-2-Mini through OpenRouter
SEED_LIBS = [Path(x) for x in os.environ.get('SOLVE_SEED_LIB', '').split(':') if x]  # the other model's solve_library(s)
SEED_LIB = SEED_LIBS[0] if SEED_LIBS else None
LOCKS = Path(os.environ.get('SOLVE_LOCKS', str(ART / 'task_locks')))  # one loop per task at a time within a lock set
PRIMARY = set(json.loads(Path(os.environ['SOLVE_PRIMARY']).read_text())) if os.environ.get('SOLVE_PRIMARY') else None
INSIGHTS = Path(os.environ['SOLVE_INSIGHTS']) if os.environ.get('SOLVE_INSIGHTS') else None
SOLVE_ATTEMPTS = int(os.environ.get('SOLVE_ATTEMPTS', '4'))
SOLVE_CPUS = queue.Queue()
for _k in range(int(os.environ.get('SOLVE_SLOTS', '16'))):  # slots of 2 CPUs (remote-model episodes are light)
    SOLVE_CPUS.put((int(os.environ.get('SOLVE_CPU0', '4')) + 2 * _k) % 46)


STARTED = []  # (server, start time) of episodes this process launched recently


def actor_server():
    if ACTOR != 'inkling':
        return ACTOR
    procs = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    with lock:  # episodes started in the last minute are not in ps yet: count them too, so a burst is spread
        now = time.time()
        recent = [(n, t) for n, t in STARTED if now - t < 60]
        STARTED[:] = recent
        server = min(SERVERS, key=lambda n: procs.count(f'--server-name {n} ') + sum(1 for m, _ in recent if m == n))
        STARTED.append((server, now))
    return server


def seed_dir(task):
    return next((lib / task for lib in SEED_LIBS if (lib / task / 'overlay').is_dir()), None)


def take_lock(task):
    LOCKS.mkdir(exist_ok=True)
    f = LOCKS / task
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f'{ROOT.name} {os.getpid()}'.encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            os.kill(int(f.read_text().split()[1]), 0)
            return False  # another live loop works on it
        except (ProcessLookupError, ValueError, IndexError, FileNotFoundError):
            f.unlink(missing_ok=True)  # its owner exited
            return take_lock(task)


PEERS = [Path(x) for x in os.environ.get('SOLVE_PEERS', '').split(':') if x]  # other loops with the SAME model


def finished(task):
    t = ROOT / 'solve' / task
    if any((peer / 'solve_library' / task / 'overlay').is_dir() for peer in PEERS):
        return True  # a sibling loop of the same model solved it
    return (t / 'DONE').exists() and ((ROOT / 'solve_library' / task / 'overlay').is_dir() or
                                      len(list((t / 'work/attempts').glob('a*/outcome.json'))) >= SOLVE_ATTEMPTS + 1)


def eligible(task):
    """Own (primary) tasks always; the other model's tasks only once it solved them (we start from its harness)
    or gave up on them."""
    if PRIMARY is None or task in PRIMARY or seed_dir(task):
        return True
    return any((lib.parent / 'solve' / task / 'DONE').exists() for lib in SEED_LIBS)


def actor_probe(task, overlay, run_dir):
    """One stand-in episode of TASK with OVERLAY (external tasks use their own image and task source)."""
    ids = run_dir.parent / f'{run_dir.name}.json'
    ids.write_text(json.dumps([task]))
    extra = ['--task-source', str(EXT), '--actor-image', 'gemma-swe-external-eval:20261123'] if task in EXT_TASKS else []
    cpu = SOLVE_CPUS.get()
    try:
        subprocess.run([str(OPT / 'run_shared.sh'), os.path.relpath(run_dir, OPT), str(ids), '', '--overlay-dir',
                        str(overlay), '--concurrency', '1', '--cpu-count', '2', *extra],
                       env=dict(os.environ, SERVER=actor_server(), CPU_START=str(cpu)))
    finally:
        SOLVE_CPUS.put(cpu)
    rows = [r for r in progress_rows(run_dir) if r['instance_id'] == task]
    return rows[-1] if rows else None


def inkling_rows(task):
    if task in EXT_TASKS:
        return [r for d in EXT_RUNS for r in progress_rows(d) if r['instance_id'] == task and r.get('status') == 'complete']
    return base_rows(task)


def solve_task(task):
    t = ROOT / 'solve' / task
    if finished(task):
        return  # solved, or out of attempts (a relaunch with more attempts continues an unsolved task)
    if not take_lock(task):
        return
    try:
        solve_locked(task, t)
    finally:
        (LOCKS / task).unlink(missing_ok=True)


def server_failure(row):
    """The error text when an episode died before its first model call because the model server refused."""
    if not row or row.get('status') != 'error':
        return None
    official = row.get('official_result') or {}
    message = str(official.get('error_message') or '')
    if official.get('total_llm_calls', 1) == 0 and ('APIError' in message or 'upstream' in message):
        return message[:300]
    return None


def solve_locked(task, t):
    w = t / 'work'
    if not w.exists():
        (w / 'inkling_runs').mkdir(parents=True)
        (w / 'attempts').mkdir()
        (w / 'task.md').write_text(TASKS[task]['problem_statement'])
        shutil.copytree(BASE_OVERLAY, w / 'base/overlay')
        for k, r in enumerate(inkling_rows(task), 1):
            write_run(w / 'inkling_runs' / f"inkling{k}_{'PASSED' if resolved(r) else 'FAILED'}.md", r)
        add_teacher(task, w)
    seed = seed_dir(task)
    if seed and not (w / 'standin_attempts').exists():  # the other model's loop on this task, for comparison
        shutil.copytree(seed.parent.parent / 'solve' / task / 'work' / 'attempts', w / 'standin_attempts')
    add_teacher(task, w)  # refresh on resume, so reference sessions added later are present
    if INSIGHTS and INSIGHTS.exists():
        shutil.copy(INSIGHTS, w / 'insights.md')
    history = []
    for k in range(SOLVE_ATTEMPTS + 1):
        a = w / 'attempts' / f'a{k:02d}'
        if (a / 'outcome.json').exists():
            history.append(json.loads((a / 'outcome.json').read_text()))
            if history[-1]['solved']:
                break
            continue
        seed = seed_dir(task)
        if (a / 'overlay').is_dir():
            pass  # written earlier but never scored (its run was lost to the model server): score it as it is
        elif k == 0 or (seed and not (w / 'SEED_TRIED').exists()):  # the base, or the other model's winning harness as is
            a.mkdir(parents=True, exist_ok=True)
            shutil.copytree(seed / 'overlay' if seed else BASE_OVERLAY, a / 'overlay', dirs_exist_ok=True)
            (a / 'notes.md').write_text(f'Seed: the harness that solved this task with the other model '
                                        f'({seed.parent.parent.name}).\n' if seed else 'Base harness (c005), unchanged.\n')
            if seed:
                (w / 'SEED_TRIED').write_text(str(seed))
        else:
            shutil.rmtree(w / 'out', ignore_errors=True)
            (w / 'out').mkdir()
            shutil.rmtree(w / 'library', ignore_errors=True)
            snapshot_library(w / 'library', ROOT / 'solve_library')  # harnesses that solved other tasks in this loop
            for lib in SEED_LIBS:  # the other model's winning harnesses on other tasks
                if lib.is_dir():
                    shutil.copytree(lib, w / 'library' / f'other_model_{lib.parent.name}', dirs_exist_ok=True)
            overlay = propose_valid(w, fill(P.SOLVE, surface=P.SURFACE, boundary=P.BOUNDARY, how=P.HOW,
                                               actor_text=P.ACTOR_INKLING if IS_INKLING else P.ACTOR_LUNA), f'solve{k:02d}')
            a.mkdir(parents=True, exist_ok=True)
            if (w / 'out/notes.md').exists():
                shutil.copy(w / 'out/notes.md', a / 'notes.md')
            if overlay is None:
                (a / 'outcome.json').write_text(json.dumps(dict(attempt=k, solved=False, invalid=True)))
                history.append(dict(attempt=k, solved=False, invalid=True))
                continue
            shutil.copytree(overlay, a / 'overlay', dirs_exist_ok=True)
        row = actor_probe(task, a / 'overlay', t / f'probe_a{k:02d}')
        if server_failure(row):  # the model server refused (e.g. a spent API key): not an attempt; keep the record aside
            stamp = time.strftime('%Y%m%d%H%M%S')
            (t / f'probe_a{k:02d}').rename(t / f'probe_a{k:02d}_server_failure_{stamp}')
            (a / f'server_failure_{stamp}.json').write_text(json.dumps(dict(attempt=k, error=server_failure(row))))
            time.sleep(600)
            return
        if row is None:
            (a / 'run.md').write_text('(no episode recorded: infrastructure problem)\n')
            out = dict(attempt=k, solved=False, infra=True)
        else:
            write_run(a / 'run.md', row)
            out = dict(attempt=k, solved=resolved(row), status=row.get('status'), outcome=condense(row)['outcome'])
        (a / 'outcome.json').write_text(json.dumps(out))
        history.append(out)
        if out['solved']:
            break
    best = next((h for h in history if h.get('solved')), None)
    entry = ROOT / 'solve_library' / task
    shutil.rmtree(entry, ignore_errors=True)
    entry.mkdir(parents=True)
    if best:
        src = w / 'attempts' / f"a{best['attempt']:02d}"
        shutil.copytree(src / 'overlay', entry / 'overlay')
        shutil.copy(src / 'notes.md', entry / 'notes.md')
    (entry / 'history.json').write_text(json.dumps(history, indent=1))
    with lock:
        with open(ROOT / 'solve_library/INDEX.md', 'a') as f:
            f.write(f"- {task}: {'SOLVED at attempt ' + str(best['attempt']) if best else 'not solved'} "
                    f"after {len(history)} runs; see {task}/notes.md\n")
        with open(ROOT / 'solve_outcomes.jsonl', 'a') as f:
            f.write(json.dumps(dict(task=task, solved_at=best['attempt'] if best else None, runs=len(history),
                                    utc=time.time())) + '\n')
    (t / 'DONE').write_text('')


def solve(tasks, parallel):
    """Work on eligible, unlocked tasks until every task is solved or out of attempts; the other model's tasks
    become eligible when it hands them over (solved: start from its harness; gave up: try ours)."""
    (ROOT / 'solve_library').mkdir(parents=True, exist_ok=True)
    if not (ROOT / 'solve_library/INDEX.md').exists():
        (ROOT / 'solve_library/INDEX.md').write_text('# Harnesses that solved one task with the stand-in actor\n\n')
    running = {}
    with ThreadPoolExecutor(parallel) as pool:
        while True:
            for f in [f for f in running if f.done()]:
                running.pop(f)
                try:
                    f.result()
                except SystemExit:
                    raise
                except Exception as e:  # one task's failure must not stop the others
                    print('task failed:', repr(e)[:300], flush=True)
            left = [x for x in tasks if not finished(x)]
            if not left and not running:
                return
            for x in left:
                if x not in running.values() and len(running) < parallel and eligible(x) and not (
                        (LOCKS / x).exists() and take_lock_owner_alive(x)):
                    running[pool.submit(solve_task, x)] = x
            time.sleep(30)


def take_lock_owner_alive(task):
    try:
        os.kill(int((LOCKS / task).read_text().split()[1]), 0)
        return True
    except (ProcessLookupError, ValueError, IndexError, FileNotFoundError):
        return False


# ---- merge mode: combine Inkling-solved per-task harnesses 1 -> 2 -> 4 -> ... (pairs at each level) ----
MERGE_ATTEMPTS = int(os.environ.get('MERGE_ATTEMPTS', '4'))
MERGE_SOURCES = [Path(x) for x in os.environ.get('MERGE_SOURCES', str(ROOT / 'solve_library')).split(':')]


def leaf_items():
    """Level-0 items: each task an Inkling actor solved, with the harness that solved it and the passing run."""
    items = {}
    for lib in MERGE_SOURCES:
        for entry in sorted(lib.glob('*/overlay')):
            task = entry.parent.name
            hist = json.loads((entry.parent / 'history.json').read_text())
            k = next(h['attempt'] for h in hist if h.get('solved'))
            run = lib.parent / 'solve' / task / 'work/attempts' / f'a{k:02d}' / 'run.md'
            items.setdefault(task, dict(tasks=[task], overlay=entry, notes=entry.parent / 'notes.md',
                                        runs={task: run}, utc=entry.stat().st_mtime))
    return sorted(items.values(), key=lambda i: i['utc'])


def group_item(g):
    r = json.loads((g / 'result.json').read_text())
    return dict(tasks=r['tasks'], overlay=g / 'overlay', notes=g / 'notes.md', utc=(g / 'result.json').stat().st_mtime,
                runs={t: g / 'runs' / f'{t}.md' for t in r['tasks']}, all_passed=r['all_passed'])


def merge_group(level, parents):
    tasks = sorted(t for p in parents for t in p['tasks'])
    g = ROOT / 'merge' / f'L{level}' / ('g' + hashlib.sha1('+'.join(tasks).encode()).hexdigest()[:8])
    if (g / 'result.json').exists():
        return g
    w = g / 'work'
    if not w.exists():
        for t in tasks:
            (w / 'tasks').mkdir(parents=True, exist_ok=True)
            (w / 'tasks' / f'{t}.md').write_text(TASKS[t]['problem_statement'])
        shutil.copytree(BASE_OVERLAY, w / 'base/overlay')
        for n, p in enumerate(parents, 1):
            d = w / 'parents' / f'p{n}'
            shutil.copytree(p['overlay'], d / 'overlay')
            if p['notes'].exists():
                shutil.copy(p['notes'], d / 'notes.md')
            (d / 'tasks.txt').write_text('\n'.join(p['tasks']) + '\n')
            (d / 'passing_runs').mkdir()
            for t, run in p['runs'].items():
                if run.exists() and 'PASSED' in run.read_text()[:200]:
                    shutil.copy(run, d / 'passing_runs' / f'{t}.md')
        (w / 'attempts').mkdir()
    if INSIGHTS and INSIGHTS.exists():
        shutil.copy(INSIGHTS, w / 'insights.md')
    history = []
    for k in range(MERGE_ATTEMPTS + 1):
        a = w / 'attempts' / f'a{k:02d}'
        if (a / 'outcome.json').exists():
            history.append(json.loads((a / 'outcome.json').read_text()))
        else:
            if k == 0:  # a parent that is still the base harness adds nothing: try the other parent as it is
                other = [p for p in parents if not same_tree(p['overlay'], BASE_OVERLAY)]
                if len(other) != 1:
                    continue
                a.mkdir(parents=True, exist_ok=True)
                shutil.copytree(other[0]['overlay'], a / 'overlay')
                (a / 'notes.md').write_text('One parent is the unchanged base harness; the other parent as it is.\n')
            else:
                shutil.rmtree(w / 'out', ignore_errors=True)
                (w / 'out').mkdir()
                overlay = propose_valid(w, fill(P.MERGE, surface=P.SURFACE, boundary=P.BOUNDARY), f'merge{k:02d}')
                a.mkdir(parents=True, exist_ok=True)
                if (w / 'out/notes.md').exists():
                    shutil.copy(w / 'out/notes.md', a / 'notes.md')
                if overlay is None:
                    history.append(dict(attempt=k, passed=[], invalid=True))
                    (a / 'outcome.json').write_text(json.dumps(history[-1]))
                    continue
                shutil.copytree(overlay, a / 'overlay')
            (a / 'runs').mkdir(exist_ok=True)
            with ThreadPoolExecutor(len(tasks)) as pool:
                rows = dict(zip(tasks, pool.map(lambda t: actor_probe(t, a / 'overlay', g / f'probe_a{k:02d}_{t}'), tasks)))
            for t, row in rows.items():
                if row is None:
                    (a / 'runs' / f'{t}.md').write_text('(no episode recorded: infrastructure problem)\n')
                else:
                    write_run(a / 'runs' / f'{t}.md', row)
            history.append(dict(attempt=k, passed=[t for t, r in rows.items() if r is not None and resolved(r)]))
            (a / 'outcome.json').write_text(json.dumps(history[-1]))
        if len(history[-1].get('passed', [])) == len(tasks):
            break
    best = max(history, key=lambda h: (len(h.get('passed', [])), -h['attempt']))
    src = w / 'attempts' / f"a{best['attempt']:02d}"
    shutil.copytree(src / 'overlay', g / 'overlay')
    shutil.copytree(src / 'runs', g / 'runs')
    if (src / 'notes.md').exists():
        shutil.copy(src / 'notes.md', g / 'notes.md')
    (g / 'result.json').write_text(json.dumps(dict(level=level, tasks=tasks, attempt=best['attempt'],
                                                   passed=best['passed'], all_passed=len(best['passed']) == len(tasks),
                                                   runs=len(history), history=history), indent=1))
    return g


def merge(parallel, upstream_done):
    """Pair finished items level by level as they appear; a group of 2^L tasks is built from two of level L-1."""
    running, consumed = {}, set()
    with ThreadPoolExecutor(parallel) as pool:
        while True:
            levels = {0: leaf_items()}
            for d in sorted((ROOT / 'merge').glob('L*')):
                levels[int(d.name[1:])] = sorted((group_item(g) for g in d.glob('g*') if (g / 'result.json').exists()),
                                                 key=lambda i: i['utc'])
            for level, items in sorted(levels.items()):
                free = [i for i in items if (level, tuple(i['tasks'])) not in consumed]
                while len(free) >= 2:
                    pair, free = free[:2], free[2:]
                    for i in pair:
                        consumed.add((level, tuple(i['tasks'])))
                    running[pool.submit(merge_group, level + 1, pair)] = level + 1
            for f in [f for f in running if f.done()]:
                running.pop(f)
                try:
                    f.result()
                except SystemExit:
                    raise
                except Exception as e:
                    print('merge failed:', repr(e)[:300], flush=True)
            if not running and upstream_done() and all(
                    len([i for i in items if (lv, tuple(i['tasks'])) not in consumed]) < 2 for lv, items in levels.items()):
                return
            time.sleep(60)


def confirm(parallel):
    """Re-run each harness this loop found once with Inkling on the local GPUs at exact effort 0 (SOLVE_ACTOR=inkling),
    because OpenRouter cannot send effort 0. Results: ROOT/confirm_gpu/<task>/result.json."""
    running = {}
    with ThreadPoolExecutor(parallel) as pool:
        while True:
            for f in [f for f in running if f.done()]:
                running.pop(f)
            for entry in sorted((ROOT / 'solve_library').glob('*/overlay'), key=lambda e: e.stat().st_mtime):
                task, d = entry.parent.name, ROOT / 'confirm_gpu' / entry.parent.name
                if (d / 'result.json').exists() or task in running.values() or len(running) >= parallel:
                    continue

                def one(task=task, entry=entry, d=d):
                    d.mkdir(parents=True, exist_ok=True)
                    row = actor_probe(task, entry, d / 'probe')
                    (d / 'result.json').write_text(json.dumps(dict(task=task, solved=bool(row and resolved(row)),
                                                                   status=row and row.get('status'), utc=time.time())))
                running[pool.submit(one)] = task
            time.sleep(60)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'generalize', 'solve', 'merge', 'confirm'])
    ap.add_argument('tasks', nargs='?')
    ap.add_argument('--wave', type=int, default=4)
    a = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'solve':
        solve(json.loads(Path(a.tasks).read_text()), a.wave)
    elif a.cmd == 'confirm':
        confirm(a.wave)
    elif a.cmd == 'merge':  # TASKS = the solve task list, used only to know when stage 1 has finished
        names = json.loads(Path(a.tasks).read_text()) if a.tasks else []
        merge(a.wave, lambda: all((ROOT / 'solve' / t / 'DONE').exists() for t in names))
    elif a.cmd == 'run':
        run(json.loads(Path(a.tasks).read_text()), a.wave, Path(a.tasks).stem)
    else:
        generalize()
