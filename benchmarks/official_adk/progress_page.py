"""Minimal live progress page for the harness work (solve rates, current harness, what is running, per-task loops).

  python3 progress_page.py [--host 0.0.0.0] [--port 8765]     # refreshes every 30 s

Reads the loops' own files and `ps`/`docker ps` on each request; it writes nothing.
"""
import argparse
import html
import json
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ART = Path('/alex/gemma_swe_artifacts')
OPT = ART / 'prompt_opt_20261123'
CANDS = OPT / 'meta/candidates'
EXT_ALL = {json.loads(l)['instance_id'] for l in (ART / 'external_eval_20261123/tasks.jsonl').read_text().splitlines()}
IMPOSSIBLE = {'dishka_80', 'parsimonious_203', 'python_statemachine_431', 'pyupgrade_151', 'falcon_2419',
              'sql_metadata_164', 'w3lib_198'}  # unsolvable from the statement (external_eval_runs/analysis/REPORT.md)
EXT_IDS = EXT_ALL - IMPOSSIBLE
EXT_RUNS = ART / 'external_eval_runs'
LOOPS = [  # (key, label, root, lock set, actor is Inkling)
    ('or', 'Inkling on GPUs (main loop)', ART / 'task_solve_or_20261124', ART / 'task_locks_inkling', True),
    ('gpu', 'Inkling on GPUs (2nd loop)', ART / 'task_solve_inkling_20261124', ART / 'task_locks_inkling', True),
    ('luna', 'Luna helper', ART / 'task_recursion_20261124', ART / 'task_locks_luna', False),
]
INKLING_LIST = ART / 'task_solve_or_20261124/inkling_unsolved.json'  # Inkling tasks without a solving harness at 19:15
LUNA_LIST = ART / 'task_recursion_20261124/luna_helper.json'  # of those, the ones Luna had not solved either
MERGE_ROOT = ART / 'task_solve_or_20261124/merge'
OR_LOG = ART / 'openrouter_backend_20261124/log/or_proxy.jsonl'
HARNESSES = {  # name -> (overlay dir, one-line role)
    'c005': (ART / 'training_env_20261123/c005_harness_frozen/overlay', 'previous best harness'),
    'c118': (CANDS / 'c118/overlay', 'current best harness (hardest 25: 5 vs 2.2 for c005; screen28: 25 vs 21.0)'),
    'c121': (CANDS / 'c121/overlay', 'testing: collect code -> think WITHOUT tools (deep reasoning) -> c118 solver'),
    'c122': (CANDS / 'c122/overlay', 'testing: c118 + per-task lessons (read block after 20 cmds w/o edit, repro must fail first, edge inputs)'),
    'c119': (CANDS / 'c119/overlay', 'dropped (2/25): c118 + planner (todos, self-check, plan kept through compaction)'),
    'c000': (CANDS / 'c000p/overlay', 'no harness: the plain base prompt'),
}
_cache = {}


def cached(key, seconds, fn):
    if key not in _cache or time.time() - _cache[key][0] > seconds:
        _cache[key] = (time.time(), fn())
    return _cache[key][1]


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def first_pass(rows, key='instance'):
    """pass@1: the first recorded run of each task."""
    out = {}
    for r in rows:
        out.setdefault(r[key], r)
    return out


def attempts(root, task):
    return len(list((root / 'solve' / task / 'work/attempts').glob('a*/outcome.json')))


def solved_attempt(root, task):
    h = root / 'solve_library' / task / 'history.json'
    if not (root / 'solve_library' / task / 'overlay').is_dir() or not h.exists():
        return None
    return next((x['attempt'] for x in json.loads(h.read_text()) if x.get('solved')), 0)


def holder(locks, task):
    f = locks / task
    try:
        return f.read_text().split()[0] if f.exists() else None
    except OSError:
        return None


def loop_states():
    """Inkling: one state per task across its loops. Luna: whether it found a harness to hand to Inkling."""
    ink = {}
    for task in json.loads(INKLING_LIST.read_text()):
        roots = [l for l in LOOPS if l[4]]
        win = next(((l, k) for l in roots if (k := solved_attempt(l[2], task)) is not None), None)
        tried = sum(attempts(l[2], task) for l in roots)
        if win:
            ink[task] = ('solved', f'{win[0][1].split(" on ")[-1]}, attempt {win[1]}', win[0][0])
            continue
        who = holder(roots[0][3], task)
        where = next((l[1].split(' on ')[-1] for l in roots if l[2].name == who), None)
        ink[task] = ('running', f'{where}, {tried} tried', None) if where else ('waiting', f'{tried} tried' if tried else '', None)
    luna = {}
    _, _, lroot, llocks, _ = LOOPS[2]
    for task in json.loads(LUNA_LIST.read_text()):
        if solved_attempt(lroot, task) is not None:
            luna[task] = ('solved', 'harness found, given to Inkling', 'luna')
        elif ink.get(task, ('',))[0] == 'solved':
            luna[task] = ('other', 'stopped: Inkling solved it', None)
        elif holder(llocks, task):
            luna[task] = ('running', f'{attempts(lroot, task)} tried', None)
        else:
            luna[task] = ('waiting', '', None)
    return ink, luna


def solve_rates(loops):
    """Training pool (92) and evaluation (73): pass@1 without harness, with the current harness, and ever solved."""
    loop_solved = {p.parent.name for l in LOOPS if l[4] for p in (l[2] / 'solve_library').glob('*/overlay')}
    base = {i: r['resolved'] for i, r in first_pass(lines(CANDS / 'c000p/results.jsonl')).items()}
    cur = {i: r['resolved'] for i, r in first_pass(lines(CANDS / 'c005r2/results.jsonl')).items()}
    train = set(base)
    ever_train = {r['instance'] for c in CANDS.glob('*/results.jsonl') for r in lines(c) if r['resolved']} & train
    ext = lambda run: {r['instance_id']: bool((r.get('verification') or {}).get('resolved'))
                       for r in first_pass([r for r in lines(EXT_RUNS / run / 'progress.jsonl')
                                            if r.get('status') == 'complete'], 'instance_id').values()}
    ebase, ecur = ext('external_base_e0_r2'), ext('external_c005_e0')  # base_e0 lost 5 episodes to infra; r2 is complete
    ever_ext = {i for run in ('external_base_e0', 'external_base_e0_r2', 'external_c005_e0', 'external_c005_e0_r2')
                for i, ok in ext(run).items() if ok}
    return [('Training', len(train), sum(base.values()), sum(cur.values()), len((ever_train | loop_solved) & train),
             len(loop_solved & train)),
            ('Evaluation', len(EXT_IDS), sum(v for i, v in ebase.items() if i in EXT_IDS),
             sum(v for i, v in ecur.items() if i in EXT_IDS), len((ever_ext | loop_solved) & EXT_IDS),
             len(loop_solved & EXT_IDS))]


def coverage(loops):
    """Tasks with a harness that made Inkling solve them (any run so far), per set. Goal: all of them."""
    res = lambda r: bool((r.get('verification') or {}).get('resolved'))
    train = {r['instance'] for r in lines(CANDS / 'c000p/results.jsonl')}
    ink = {r['instance'] for c in CANDS.glob('*/results.jsonl') for r in lines(c) if r['resolved']}
    for run in ('external_base_e0', 'external_base_e0_r2', 'external_c005_e0', 'external_c005_e0_r2'):
        ink |= {r['instance_id'] for r in lines(EXT_RUNS / run / 'progress.jsonl') if res(r)}
    for p in (ART / 'training_env_20261123').glob('*/progress.jsonl'):
        ink |= {r['instance_id'] for r in lines(p) if res(r)}
    for l in LOOPS:
        if l[4]:
            ink |= {p.parent.name for p in (l[2] / 'solve_library').glob('*/overlay')}
    return len(ink & train), len(train), len(ink & EXT_IDS), len(EXT_IDS)


def running(loops):
    """Episodes being run and harnesses being written right now, from the process and container lists."""
    procs = subprocess.run(['ps', '-eo', 'etimes,args'], capture_output=True, text=True).stdout.splitlines()
    episodes, seen = [], set()
    for p in procs:
        m = re.search(r'run_shared\.sh (\S+)', p)
        if not m or m.group(1) in seen:
            continue
        seen.add(m.group(1))
        mins = int(p.split()[0]) // 60
        path = m.group(1)
        if (g := re.search(r'task_solve_or_20261124/solve/(\w+)/probe_a(\d+)', path)):
            episodes.append(('Inkling via OpenRouter: testing a per-task harness', f'{g[1]} (attempt {int(g[2])}, {mins} min)'))
        elif (g := re.search(r'task_solve_or_20261124/merge/L(\d+)/\w+/probe_a(\d+)_(\w+)', path)):
            episodes.append((f'Inkling via OpenRouter: testing a combined {2 ** int(g[1])}-task harness',
                             f'{g[3]} (try {int(g[2])}, {mins} min)'))
        elif (g := re.search(r'task_solve_inkling_20261124/solve/(\w+)/probe_a(\d+)', path)):
            episodes.append(('Inkling on local GPUs: testing a per-task harness', f'{g[1]} (attempt {int(g[2])}, {mins} min)'))
        elif (g := re.search(r'task_recursion_20261124/solve/(\w+)/probe_a(\d+)', path)):
            episodes.append(('Luna helper: testing a per-task harness', f'{g[1]} (attempt {int(g[2])}, {mins} min)'))
        elif (g := re.search(r'meta_runs/(c\d+\w*)/', path)):
            episodes.append((f'Inkling on local GPUs: benchmark of harness {g[1]}', f'{mins} min'))
        else:
            episodes.append(('Other inference', path.split('/')[-1]))
    names = subprocess.run(['docker', 'ps', '--format', '{{.Names}} {{.RunningFor}}'], capture_output=True,
                           text=True).stdout.splitlines()
    writing = []
    for line in names:
        name, _, age = line.partition(' ')
        if not name.startswith('h2-'):
            continue
        if (g := re.match(r'h2-or-L(\d+)-g\w+-merge(\d+)', name)):
            writing.append((f'Combining into {2 ** int(g[1])}-task harnesses', f'try {int(g[2])}, {age}'))
        elif (g := re.match(r'h2-(or|gpu|luna)-(.+)-solve(\d+)', name)):
            who = {'or': 'Inkling on OpenRouter', 'gpu': 'Inkling on local GPUs', 'luna': 'Luna helper'}[g[1]]
            task = re.sub(r'-fix\d$', '', g[2]).replace('-', '_')
            writing.append((f'Harness for {who}', f'{task} (#{int(g[3])}, {age})'))
        else:
            writing.append(('Other harness writing', name))
    return episodes, writing


def merges():
    levels = {}
    for d in sorted(MERGE_ROOT.glob('L*')) if MERGE_ROOT.exists() else []:
        done = [json.loads((g / 'result.json').read_text()) for g in d.glob('g*') if (g / 'result.json').exists()]
        working = sum(1 for g in d.glob('g*') if not (g / 'result.json').exists())
        levels[int(d.name[1:])] = (len(done), sum(r['all_passed'] for r in done), working)
    return levels


def spend():
    usd = calls = inp = cached_tokens = 0
    for r in lines(OR_LOG):
        if r.get('kind') == 'call':
            usd += r.get('cost') or 0
            calls += 1
            inp += r.get('input_tokens') or 0
            cached_tokens += r.get('cached_tokens') or 0
    weekly = 0.0
    for log in ART.glob('*_backend_20261124/log/*proxy*.jsonl'):
        with open(log, 'rb') as f:
            f.seek(max(0, log.stat().st_size - 20000))
            for line in f.read().decode('utf-8', 'replace').splitlines()[1:]:
                if '"weekly_used"' in line:
                    weekly = max(weekly, float(json.loads(line)['weekly_used']))
    return usd, calls, (cached_tokens / inp if inp else 0), weekly


def candidate_line(cid, pool):
    rows = first_pass(lines(CANDS / cid / 'results.jsonl'))
    ids = json.loads((OPT / f'{pool}.json').read_text())
    done = [i for i in ids if i in rows]
    return sum(rows[i]['resolved'] for i in done), len(done), len(ids)


STYLE = """<meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><style>
:root{--bg:#fff;--fg:#1a1a1a;--mute:#777;--line:#e5e5e5;--ok:#1a7f37;--run:#9a6700;--bad:#b42318;--wait:#999;--a:#0b5cad}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--mute:#999;--line:#333;--ok:#4ac26b;--run:#d4a72c;
--bad:#f47067;--wait:#666;--a:#6cb6ff}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:24px auto;max-width:900px;padding:0 16px}
a{color:var(--a)}h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:26px 0 8px}.mute{color:var(--mute);font-size:13px}
.big{display:flex;gap:28px;flex-wrap:wrap;margin:12px 0}.big div{min-width:110px}.big b{font-size:26px;display:block}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line)}
th{font-weight:600;font-size:13px;color:var(--mute)}.solved{color:var(--ok)}.running{color:var(--run)}.failed{color:var(--bad)}
.waiting,.other{color:var(--wait)}.chips span{display:inline-block;margin:2px 8px 2px 0;font-size:13px}
details{margin:4px 0}summary{cursor:pointer}pre{white-space:pre-wrap;font-size:13px;border:1px solid var(--line);padding:10px}
</style>"""


def pct(a, b):
    return f'{a}/{b} <span class=mute>({a / b:.0%})</span>' if b else '–'


def page():
    loops = cached('loops', 20, loop_states)
    out = [f'<!doctype html>{STYLE}<meta http-equiv=refresh content=30><title>Harness progress</title>',
           '<h1>Harness progress</h1>',
           f'<div class=mute>Updated {time.strftime("%H:%M:%S")} · refreshes every 30 s · one run per task (pass@1) · '
           'Inkling-2-Mini, effort 0</div>']

    out.append('<h2>Solve rate</h2><table><tr><th>Set</th><th>No harness</th><th>Previous best (c005)</th>'
               '<th>Solved with any harness so far</th></tr>')
    for name, n, base, cur, ever, new in cached('rates', 120, lambda: solve_rates(loops)):
        out.append(f'<tr><td>{name} <span class=mute>({n})</span></td><td>{pct(base, n)}</td><td>{pct(cur, n)}</td>'
                   f'<td class=solved>{pct(ever, n)} <span class=mute>· {new} from the per-task loops</span></td></tr>')
    out.append('</table><div class=mute>Evaluation excludes 7 tasks that cannot be solved from the task text.</div>')

    a, n1, b, n2 = cached('coverage', 120, lambda: coverage(loops))
    out.append('<h2>Goal: a harness that makes Inkling solve every task</h2><div class=big>'
               f'<div><b class=solved>{a}/{n1}</b>training</div><div><b class=solved>{b}/{n2}</b>evaluation</div></div>'
               '<div class=mute>A task counts once any harness (shared or per-task) made Inkling solve it.</div>')

    s, d, n = candidate_line('c118', 'important_pool')
    s2, d2, n2 = candidate_line('c118', 'screen28')
    out.append('<h2>Harnesses</h2><table><tr><th>Harness</th><th>Role</th><th></th></tr>')
    for cid, (_, role) in HARNESSES.items():
        out.append(f'<tr><td><a href="/harness?name={cid}">{cid}</a></td><td>{role}</td><td class=mute>'
                   + (f'hardest 25: {s}/{d} solved (c005 expects 2.2) · regression check: {s2}/{d2} of {n2} done'
                      if cid == 'c118' else '') + '</td></tr>')
    out.append('</table>')

    episodes, writing = cached('running', 15, lambda: running(loops))
    out.append(f'<h2>Running now</h2><div class=big><div><b class=running>{len(episodes)}</b>Inkling/Luna runs</div>'
               f'<div><b class=running>{len(writing)}</b>harnesses being written (Codex)</div></div>')
    for title, items in (('Runs', episodes), ('Harness writing', writing)):
        groups = {}
        for g, item in items:
            groups.setdefault(g, []).append(item)
        for g, its in sorted(groups.items()):
            out.append(f'<details><summary>{len(its)} · {html.escape(g)}</summary><div class="chips mute">'
                       + ''.join(f'<span>{html.escape(x)}</span>' for x in sorted(its)) + '</div></details>')

    ink, luna = loops
    AH = ART / 'agent_harness_20261124'
    rows = []
    for d in sorted(x for x in AH.glob('*/runs') if x.parent.name != 'rich_3063'):
        res = [json.loads(f.read_text()) for f in d.glob('*/result.json')]
        running_n = sum(1 for r in d.iterdir() if r.is_dir() and not (r / 'result.json').exists())
        best = (d.parent / 'BEST').read_text().strip() if (d.parent / 'BEST').exists() else ''
        rows.append((d.parent.name, len(res), running_n, best or any(r.get('solved') for r in res)))
    out.append('<h2>Harnesses built by Claude agents (tested on local GPUs, effort 0)</h2>'
               f'<div class=big><div><b class=solved>{sum(1 for r in rows if r[3])}</b>tasks solved</div>'
               f'<div><b class=running>{len(rows)}</b>tasks being worked</div>'
               f'<div><b>{sum(r[1] for r in rows)}</b>versions tested</div><div><b class=running>{sum(r[2] for r in rows)}</b>runs in progress</div></div>'
               '<div class=chips>' + ''.join(f'<span class={"solved" if b else "running"}>{t} <span class=mute>{n} tested'
               f'{", " + str(rn) + " running" if rn else ""}{" ✓" if b else ""}</span></span>' for t, n, rn, b in rows) + '</div>')
    out.append('<h2>Per-task harnesses for the tasks Inkling had not solved</h2><div class=mute>A loop writes a harness for one '
               'task, runs Inkling once, and retries with what it learned. The local GPUs and OpenRouter never work on the same '
               'task. Luna works on the same tasks only to find a harness faster; Inkling\'s next attempt starts from it.</div>')
    for title, states in (('Inkling', ink), ('Luna helper', luna)):
        c = lambda k: sum(1 for x in states.values() if x[0] == k)
        heads = (('solved', 'solved'), ('running', 'working'), ('waiting', 'waiting')) + ((('other', 'stopped'),) if title != 'Inkling' else ())
        out.append(f'<h2 style="font-size:15px">{title} <span class=mute>({len(states)} tasks)</span></h2><div class=big>'
                   + ''.join(f'<div><b class={k}>{c(k)}</b>{"harness found" if (k, title) == ("solved", "Luna helper") else lbl}</div>' for k, lbl in heads)
                   + '</div><details><summary class=mute>per task</summary><div class=chips>')
        for t in sorted(states, key=lambda t: (('solved', 'running', 'waiting', 'other').index(states[t][0]), t)):
            st, note, key = states[t]
            label_t = html.escape(t) + (' (eval)' if t in EXT_ALL else '')
            if key:
                label_t = f'<a href="/harness?loop={key}&task={html.escape(t)}">{label_t}</a>'
            out.append(f'<span class={st}>{label_t} <span class=mute>{html.escape(note)}</span></span>')
        out.append('</div></details>')
        if title == 'Inkling':
            conf = [json.loads(f.read_text()) for f in (LOOPS[0][2] / 'confirm_gpu').glob('*/result.json')]
            found = len(list((LOOPS[0][2] / 'solve_library').glob('*/overlay')))
            out.append(f'<div class=mute>Re-check on local GPUs at exact effort 0 of harnesses found on OpenRouter: '
                       f'{sum(c["solved"] for c in conf)} passed of {len(conf)} re-run ({found} found so far).</div>')

    out.append('<h2>Combining harnesses (2 → 4 → 8 tasks per harness)</h2>')
    lv = merges()
    out.append('<div class=mute>Paused: per-task harnesses for every task come first.</div>')
    if lv:
        out.append('<table><tr><th>Tasks per harness</th><th>Done</th><th>All tasks passed</th><th>Working</th></tr>')
        for level, (done, ok, working) in sorted(lv.items()):
            out.append(f'<tr><td>{2 ** level}</td><td>{done}</td><td class=solved>{ok}</td><td class=running>{working}</td></tr>')
        out.append('</table>')

    usd, calls, cache, weekly = cached('spend', 60, spend)
    out.append(f'<h2>Spend</h2><div class=mute>OpenRouter ${usd:.2f} (key limit reached 19:05, paused) · {calls:,} calls · {cache:.0%} input cached'
               f' &nbsp;|&nbsp; ChatGPT weekly {weekly:.0f}% (Codex stops at 80%)</div>')
    return ''.join(out)


def harness_page(q):
    if 'name' in q and q['name'][0] in HARNESSES:
        root, title = HARNESSES[q['name'][0]][0], f"{q['name'][0]}: {HARNESSES[q['name'][0]][1]}"
    elif 'loop' in q and 'task' in q:
        loop = next((l for l in LOOPS if l[0] == q['loop'][0]), None)
        task = q['task'][0]
        if loop is None or not re.fullmatch(r'\w+', task):
            return None
        root, title = loop[2] / 'solve_library' / task / 'overlay', f'Harness that solved {task} ({loop[1]})'
    else:
        return None
    if not root.is_dir():
        return None
    out = [f'<!doctype html>{STYLE}<title>{html.escape(title)}</title><a href="/">← back</a>',
           f'<h1>{html.escape(title)}</h1>']
    notes = root.parent / 'notes.md'
    if notes.exists():
        out.append(f'<details open><summary>Why it was built (notes)</summary><pre>{html.escape(notes.read_text())}</pre></details>')
    for f in sorted(p for p in root.rglob('*') if p.is_file()):
        out.append(f'<details open><summary>{html.escape(str(f.relative_to(root)))}</summary>'
                   f'<pre>{html.escape(f.read_text(errors="replace"))}</pre></details>')
    return ''.join(out)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        try:
            data = harness_page(parse_qs(url.query)) if url.path == '/harness' else page() if url.path == '/' else None
            code = 200 if data else 404
            data = data or 'not found'
        except Exception as e:  # a half-written file: show the error, the next refresh recovers
            data, code = f'<meta http-equiv=refresh content=10>Reading files failed: {html.escape(repr(e))}', 200
        data = data.encode()
        self.send_response(code)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--host', default='127.0.0.1')
    a = ap.parse_args()
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()
