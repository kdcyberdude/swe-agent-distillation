"""Meta-Harness-style search over the Pi submission (prompt and declarative structure) for Inkling-2-Mini.

An Opus proposer (claude CLI) reads an on-disk archive: every candidate's files, per-task results, and the agent's
own view of every episode (task text, agent text, tool calls, short outputs, patch, pass/fail). It never sees
verifier logs or reference patches. Each proposal writes a submission overlay plus predicted fixes/regressions.
Candidates race against the incumbent on the discriminative screen in blocks, paired per task, with early drop.

  meta_harness.py seed            # import the paired-recheck runs as c000 (base) and c001 (GEPA candidate 1)
  meta_harness.py loop [N]        # propose and race up to N new candidates, two at a time (one per RTX 5090)
  meta_harness.py board           # rewrite leaderboard.md
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gepa_harness import BANNED, OPT, POOL, SOLVED_SOURCES, TASKS, condense  # noqa: E402

META = OPT / os.environ.get('META_NAME', 'meta')  # one archive per reasoning effort: results are not comparable across
EFFORT = os.environ.get('EFFORT', '0.0')
CANDS, TRACES = META / 'candidates', META / 'traces'
RUNS = OPT / (os.environ.get('META_NAME', 'meta') + '_runs')
SCREEN_HALVES = [json.loads((OPT / f'recheck/half{k}.json').read_text()) for k in (1, 2)]
SERVERS = ['popt-sglang-5090', 'popt-sglang-5090b']
# Racing schedule: (block tasks, rollout, drop if cumulative paired gain < threshold after the block).
# Gain = sum over episodes of (candidate solved - incumbent per-task solve rate). Per-episode sd is about 0.45,
# so one 14-task block has sd about 1.7 and the 56-episode race about 3.4; these are screens, not proofs.
# Failures first (owner's choice, for speed): one pass on the screen tasks the incumbent fails (rate <= 0.5);
# only a candidate whose paired gain there reaches FAIL_GATE also runs the tasks the incumbent solves
# (regression check), and is promoted when its gain over all 28 tasks reaches PROMOTE.
FAIL_GATE, PROMOTE = 2.0, 1.5
# Never-solved pool tasks that Sonnet/Opus solved by process rather than recall (frontier_solvability_20261123):
# added to the failure block with an incumbent rate of 0 (0 solves in 5+ earlier runs with every prompt).
EXTRA_TARGETS = ['fastapi_14099', 'fastapi_14246', 'fastapi_14258', 'fastapi_14371', 'fastapi_14605', 'fastapi_14609',
                 'rich_3470', 'rich_3944']
SLOTS = 4  # concurrent racers: slot k uses server k % 2, CPUs 12k..12k+11, 6 concurrent task actors
ALLOWED = re.compile(r'^(agent\.yaml|prompts/[\w-]+\.md|sub_agents/[\w-]+\.yaml|skills/[\w-]+/(SKILL\.md|[\w-]+\.(md|py)|'
                     r'(scripts|references)/[\w-]+\.(md|py|txt)))$')
MAX_TEXT = 4000  # always-loaded text: prompts, agent YAML (owner: the harness must stay small and generic)
MAX_SUB = 7000  # sub-agent YAML and prompts other than system.md: in the sub-agent's own context
MAX_SKILL, MAX_SKILLS = 5000, 20000  # skill files load on demand: per skill directory and in total
TOOLS = {'run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch'}
POOL_NAMES = set()
for t in TASKS.values():  # identifiers from task texts: a generic harness must not contain them
    POOL_NAMES |= set(re.findall(r'\b(?:[A-Za-z]+_\w+|[a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*|\w+\.\w+\.\w+)\b',
                                 t['problem_statement']))
lock = threading.Lock()


def resolved(row):
    return bool((row.get('verification') or {}).get('resolved'))


def results(cid):
    path = CANDS / cid / 'results.jsonl'
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def rates(cid):
    by = {}
    for r in results(cid):
        by.setdefault(r['instance'], []).append(r['resolved'])
    return {i: sum(v) / len(v) for i, v in by.items()}


def record(cid, row, rollout, run, tag=None):
    """Store one finished episode: a score row and the agent's own view of it (no verifier output)."""
    inst = row['instance_id']
    view = condense(row, limit=30000)
    trace = TRACES / cid / f'{inst}__{tag or f"r{rollout}"}.md'
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text(f"# {inst} rollout {rollout} - {view['outcome']}\n\n## Task\n{view['task']}\n\n## Episode\n"
                     f"{view['episode']}\n\n## Final patch\n```diff\n{view['final_patch']}\n```\n")
    with lock, (CANDS / cid / 'results.jsonl').open('a') as f:
        f.write(json.dumps(dict(instance=inst, rollout=rollout, resolved=resolved(row), status=row.get('status'),
                                outcome=view['outcome'], run=str(run))) + '\n')


def progress_rows(run):
    p = run / 'progress.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def seed():
    """c000/c001 from the paired recheck (3 rollouts on the 28 screen tasks each); trusted solved runs for contrast."""
    for cid, name, prompt in (('c000', 'base', 'base.md'), ('c001', 'gepa1', 'gepa1.md')):
        d = CANDS / cid
        if d.exists():
            continue
        (d / 'overlay/prompts').mkdir(parents=True)
        shutil.copyfile(OPT / 'recheck' / prompt, d / 'overlay/prompts/system.md')
        (d / 'meta.json').write_text(json.dumps(dict(parent=None, status='seed', note=f'recheck {name}')))
        for run in sorted((OPT / 'recheck').glob(f'popt-recheck-{name}-h*')):
            for row in progress_rows(run):
                record(cid, row, row['rollout'], run)
        text = (OPT / 'recheck' / prompt).read_text()  # earlier single passes of the same prompt text
        history = [OPT / 'base'] if name == 'base' else [r for r in sorted((OPT / 'gepa').glob('popt-gepa-e*'))
                                                          if (r / 'prompt.md').exists() and (r / 'prompt.md').read_text() == text]
        screen_ids = set(SCREEN_HALVES[0] + SCREEN_HALVES[1])
        for n, run in enumerate(history):
            for row in progress_rows(run):
                if row['instance_id'] in screen_ids:
                    record(cid, row, 0, run, tag=f'h{n}')
    screen = set(SCREEN_HALVES[0] + SCREEN_HALVES[1])
    ref = TRACES / 'solved_reference_runs'
    if not ref.exists():  # one short trusted solved run per screen task, from earlier campaigns
        best = {}
        for progress, quarantine in SOLVED_SOURCES:
            trusted = json.loads(quarantine.read_text())['episodes']
            for line in progress.read_text().splitlines():
                row = json.loads(line) if line.strip() else {}
                e = trusted.get(row.get('episode_key'))
                if row.get('instance_id') in screen and e and e['trusted'] and e['resolved']:
                    size = Path(row['retained_directory'], 'trajectory.json').stat().st_size
                    if size < best.get(row['instance_id'], (1e18,))[0]:
                        best[row['instance_id']] = (size, row)
        ref.mkdir(parents=True)
        for inst, (_, row) in best.items():
            v = condense(row, limit=30000)
            (ref / f'{inst}.md').write_text(f"# {inst} - solved by an earlier harness\n\n## Episode\n{v['episode']}\n\n"
                                            f"## Final patch\n```diff\n{v['final_patch']}\n```\n")
    (META / 'screen.json').write_text(json.dumps(SCREEN_HALVES))
    (META / 'incumbent').write_text('c001' if gain('c001', 'c000') > 0 else 'c000')
    board()


def gain(cid, inc, blocks=None):
    """Paired gain of cid over incumbent: sum over cid's episodes of (solved - incumbent solve rate on that task)."""
    p = rates(inc)
    return sum(r['resolved'] - p[r['instance']] for r in results(cid)
               if r['instance'] in p and (blocks is None or r['rollout'] in blocks))


def board():
    inc = (META / 'incumbent').read_text().strip() if (META / 'incumbent').exists() else 'c000'
    lines = ['# Leaderboard (28-task screen; gain is paired against the incumbent per-task solve rate)', '',
             f'Incumbent: {inc}', '', '| candidate | parent | status | episodes | solved | gain vs incumbent | note |',
             '|---|---|---|---|---|---|---|']
    for d in sorted(CANDS.iterdir()):
        m = json.loads((d / 'meta.json').read_text())
        rs = results(d.name)
        lines.append(f"| {d.name} | {m.get('parent')} | {m.get('status')} | {len(rs)} | {sum(r['resolved'] for r in rs)} "
                     f"| {gain(d.name, inc):+.2f} | {str(m.get('note', ''))[:80]} |")
    lines += ['', '## Per-task solve rate', '', '| task | ' + ' | '.join(d.name for d in sorted(CANDS.iterdir())) + ' |',
              '|---|' + '---|' * len(list(CANDS.iterdir()))]
    rs = {d.name: rates(d.name) for d in sorted(CANDS.iterdir())}
    for inst in SCREEN_HALVES[0] + SCREEN_HALVES[1]:
        lines.append(f'| {inst} | ' + ' | '.join(f"{rs[c][inst]:.2f}" if inst in rs[c] else '-' for c in rs) + ' |')
    (META / 'leaderboard.md').write_text('\n'.join(lines) + '\n')


def check_overlay(d):
    """Generality and contract checks on a proposed overlay directory. Returns a list of problems."""
    skills = {}
    sub = 0
    problems, total, files = [], 0, [p for p in d.rglob('*') if p.is_file()]
    for p in files:
        rel = p.relative_to(d).as_posix()
        if not ALLOWED.match(rel):
            problems.append(f'file not allowed: {rel}')
            continue
        text = p.read_text()
        if rel.startswith('skills/'):
            skills[rel.split('/')[1]] = skills.get(rel.split('/')[1], 0) + len(text)
        elif rel in ('agent.yaml', 'prompts/system.md'):
            total += len(text)
        else:
            sub += len(text)
        words = set(re.findall(r'\w+(?:\.\w+)*', text))
        hits = sorted({w for w in words if w.lower() in BANNED} | (words & POOL_NAMES - TOOLS - {'problem_description'}))
        if hits:
            problems.append(f'{rel}: names specific to the tasks or repositories: {", ".join(hits[:15])}')
    if total > MAX_TEXT:
        problems.append(f'main agent text (agent.yaml + prompts/system.md) is {total} characters, limit {MAX_TEXT}')
    if sub > MAX_SUB:
        problems.append(f'sub-agent text (sub_agents/*.yaml, other prompts) is {sub} characters, limit {MAX_SUB}')
    for name, n in skills.items():
        if n > MAX_SKILL:
            problems.append(f'skill {name} is {n} characters, limit {MAX_SKILL}')
    if sum(skills.values()) > MAX_SKILLS:
        problems.append(f'skills total {sum(skills.values())} characters, limit {MAX_SKILLS}')
    if not (d / 'prompts/system.md').is_file():
        problems.append('prompts/system.md is required')

    class Loader(yaml.SafeLoader):
        pass
    Loader.add_constructor('!include', lambda loader, node: loader.construct_scalar(node))
    for y in [d / 'agent.yaml', *d.glob('sub_agents/*.yaml')]:
        if not y.exists():
            continue
        try:
            cfg = yaml.load(y.read_text(), Loader=Loader)
        except yaml.YAMLError as e:
            problems.append(f'{y.name}: {e}')
            continue
        for agent in walk(cfg):
            if agent.get('agent_class', 'LlmAgent') == 'LlmAgent' and agent.get('model', 'Inkling-2-Mini') != 'Inkling-2-Mini':
                problems.append(f"{y.name}: model must be Inkling-2-Mini")
            for t in agent.get('tools') or []:
                if isinstance(t, str) and t not in TOOLS:
                    problems.append(f'{y.name}: unknown tool {t}')
            for s in agent.get('skills') or []:
                if not (d / s / 'SKILL.md').is_file():
                    problems.append(f'{y.name}: skill {s} has no SKILL.md')
            for ref in [x.get('config_path') for x in agent.get('sub_agents') or []] + \
                       [t['agent_tool'].get('config_path') for t in agent.get('tools') or [] if isinstance(t, dict) and 'agent_tool' in t]:
                if ref and not (y.parent / ref).is_file():
                    problems.append(f'{y.name}: missing {ref}')
    return problems


def compile_problems(overlay, check_dir=None):
    """Compile base submission + overlay with the official compiler inside the actor image (no model calls)."""
    sub = check_dir or RUNS / 'compile_check'  # a separate dir per caller when checks run concurrently
    shutil.rmtree(sub, ignore_errors=True)
    shutil.copytree(OPT / 'recheck/popt-recheck-base-h1/submission-source', sub)
    shutil.copytree(overlay, sub, dirs_exist_ok=True)
    here = Path(__file__).resolve().parent
    out = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '-v', f'{sub}:/sub:ro', '-v',
                          f'{here}/validate_submission.py:/v.py:ro', '--entrypoint', '/opt/adk/bin/python',
                          'gemma-swe-train-env:20261123-v3', '/v.py', '/sub'], capture_output=True, text=True, timeout=300)
    return [] if out.returncode == 0 else ['official compiler rejected the submission: ' + out.stderr[-1500:]]


def walk(cfg):
    if isinstance(cfg, dict):
        yield cfg
        for s in cfg.get('sub_agents') or []:
            if isinstance(s, dict) and 'config_path' not in s:
                yield from walk(s)


PROPOSE = """You are improving the harness of a small coding agent (Inkling-2-Mini, a small open MoE model, reasoning
effort 0) that fixes bugs and implements small features in Python repositories under the official swegemma ADK harness.
Its score is the fraction of tasks whose hidden tests pass. It will be scored on a PRIVATE test set with OTHER
repositories and tasks, so the harness must stay generic: nothing specific to a repository, library, task, file or
identifier seen here.

Your working directory is the experiment archive. Read README_PROPOSER.md first, then leaderboard.md, the candidates
(candidates/*/overlay, meta.json, results.jsonl), frontier_lessons.md and frontier_playbook.md (what Sonnet/Opus did differently on
tasks this model never solves; it measured that the model wastes many calls on git history and re-reading files),
and the raw episodes under traces/ (traces/<candidate>/<task>__r<k>.md,
plus traces/solved_reference_runs/ for runs that solved a task). Read as many raw episodes as you need: diagnose WHY
the incumbent fails on tasks other candidates or seeds solve, and why it wastes calls. Prefer causes that recur across
several tasks. Look for regressions too: tasks the incumbent's parent solved that it now fails.

Then write ONE new candidate to {new}/overlay/ (start from the incumbent {inc} or any other candidate) and
{new}/proposal.json with keys: parent, hypothesis (one paragraph), change (what you changed), predicted_fixes (task
ids you expect to flip from failing to passing), predicted_regressions (task ids at risk), kind ("prompt" or
"structure"). Do not write anywhere else.

You may change the prompt and also the declarative structure (agent.yaml, sub_agents/*.yaml, skills/<name>/SKILL.md
and skill scripts), within the rules in README_PROPOSER.md. Structural changes (a read-only explorer agent_tool,
a skill the agent loads when relevant, a workflow) are encouraged where the traces show a cause a prompt line did
not fix; earlier prompt-only rewrites moved results little. Keep text short: every token of the system prompt is
paid on every call, and the model loses earlier context to compaction. {feedback}"""

README = """# Rules for proposals

- The overlay replaces files of the base submission. Base files: agent.yaml (shown below) and prompts/system.md.
- Allowed overlay files: agent.yaml, prompts/*.md, sub_agents/*.yaml, skills/<name>/SKILL.md and
  skills/<name>/{scripts,references}/*.{md,py,txt}. eval_config.yaml (budgets) is fixed and may not be changed.
- Main agent text (agent.yaml + prompts/system.md) <= 4000 characters; sub-agent text (sub_agents/*.yaml and their
  prompts) <= 3000 characters, since it lives in the sub-agent's own context. Keep it small:
  replace or delete rules rather than append; a new rule must earn its tokens. Smaller is better at equal score.
- Skills are loaded on demand, so they have their own budget: <= 5000 characters per skill directory, 20000 in total.
  Use skills for situational know-how (a procedure for one kind of task), with a short, specific description so the
  agent loads the right one at the right time; keep the always-loaded prompt for what applies to every task. prompts/system.md is required. Braces in prompts are ADK state templates:
  only {problem_description?} is defined (it inserts the task text and survives context compaction).
- Every LlmAgent uses model "Inkling-2-Mini" and the same generate_content_config as the base. Tools available:
  run_command, read_file, edit_file, write_file, get_status, submit_patch (submit_patch and get_status are free; the
  others count toward a budget of 200 calls; 60 minutes per task; context 32768 tokens with automatic compaction that
  keeps only the agent's own text and loses tool outputs). Agent tools: `- agent_tool: {config_path: sub_agents/x.yaml,
  skip_summarization: true}` runs a sub-agent whose intermediate reads stay out of the caller's context.
  Skills: `skills: [skills/name]` on an LlmAgent gives it load_skill / load_skill_resource / run_skill_script.
- No names of repositories, libraries, files, functions or other identifiers from these tasks. A checker rejects them.
- Results are noisy: one rollout of one task is a coin flip for mid-rate tasks. Judge by patterns over many tasks.
- Racing (failures first): a new candidate runs one pass on the screen tasks the incumbent fails (per-task rate
  <= 0.5). It continues only if it solves at least 2 more of them than the incumbent's rates predict; then it runs the
  tasks the incumbent solves (regression check) and is promoted if its gain over all tasks is at least +1.5.
  The failure block also holds 8 never-solved tasks that stronger models solved (see frontier_lessons.md).
  So aim at the incumbent's failures without breaking what it solves. Several candidates race at once; the
  incumbent may change while you work.

## Base agent.yaml
```yaml
{agent_yaml}```
"""


def propose(cid, inc, feedback=''):
    new = CANDS / cid
    new.mkdir(parents=True, exist_ok=True)
    ask = PROPOSE.format(new=f'candidates/{cid}', inc=inc, feedback=feedback)
    for attempt in range(3):
        shutil.rmtree(new / 'overlay', ignore_errors=True)
        out = subprocess.run(['claude', '-p', '--model', 'claude-opus-5-5', '--allowedTools', 'Read,Grep,Glob,Write,Edit',
                              '--permission-mode', 'acceptEdits'], input=ask, cwd=META, capture_output=True, text=True,
                             timeout=3600)
        (new / f'proposer_{attempt}.log').write_text(out.stdout[-20000:] + '\n' + out.stderr[-5000:])
        problems = check_overlay(new / 'overlay') if (new / 'overlay').is_dir() else ['no overlay written']
        problems = problems or compile_problems(new / 'overlay')
        try:
            prop = json.loads((new / 'proposal.json').read_text())
        except (OSError, ValueError):
            prop, problems = {}, problems + ['proposal.json missing or invalid']
        if not problems:
            (new / 'meta.json').write_text(json.dumps(dict(parent=prop.get('parent', inc), status='racing',
                                                           note=prop.get('change', '')[:300], kind=prop.get('kind'))))
            return True
        ask += f'\n\nYour proposal in {cid} was rejected: ' + '; '.join(problems) + '. Fix it in place.'
    (new / 'meta.json').write_text(json.dumps(dict(parent=inc, status='invalid', note='; '.join(problems)[:300])))
    return False


def run_block(cid, ids, rollout, k):
    """One block of tasks for one rollout on server k. Returns episodes not finished (infrastructure trouble)."""
    d = CANDS / cid
    run = RUNS / cid / f'r{rollout}_{len(ids)}_{ids[0]}'  # outside the archive: run dirs hold verifier output
    run.parent.mkdir(parents=True, exist_ok=True)
    idfile = RUNS / cid / f'{run.name}.json'
    idfile.write_text(json.dumps(ids))
    procs = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    server = min(SERVERS, key=lambda n: (procs.count(f'--server-name {n} '), SERVERS.index(n) != k % 2))  # least busy
    env = dict(os.environ, SERVER=server, CPU_START=str(12 * k))
    subprocess.run([str(OPT / 'run_shared.sh'), str(run.relative_to(OPT)), str(idfile), '',
                    '--overlay-dir', str(d / 'overlay'), '--first-rollout', str(rollout), '--rollouts', str(rollout),
                    '--concurrency', '8', '--cpu-count', '12', '--reasoning-effort', EFFORT], env=env)
    collect(cid)
    done = {r['instance'] for r in results(cid)}
    return [i for i in ids if i not in done]


def collect(cid):
    """Record finished episodes from all of the candidate's run dirs that are not recorded yet."""
    seen = {(r['instance'], r['rollout']) for r in results(cid)}
    for run in sorted((RUNS / cid).glob('r*_*')):
        if run.is_dir():
            for row in progress_rows(run):  # infrastructure errors are not attempts: the driver reruns them
                if (row['instance_id'], row['rollout']) not in seen and row.get('status') not in INFRA:
                    record(cid, row, row['rollout'], run)
                    seen.add((row['instance_id'], row['rollout']))


INFRA = ('infrastructure_error', 'wrapper_timeout', None)


def driver_alive(cid):
    out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    return f'{RUNS.name}/{cid}/' in out


def race(cid, k):
    while driver_alive(cid):  # a driver left by a restarted loop: let it finish, then reuse its episodes
        time.sleep(60)
    collect(cid)
    inc = (META / 'incumbent').read_text().strip()
    p = rates(inc)
    screen = SCREEN_HALVES[0] + SCREEN_HALVES[1] + EXTRA_TARGETS
    fail = [i for i in screen if p.get(i, 0) <= 0.5]
    m = json.loads((CANDS / cid / 'meta.json').read_text())
    for ids, floor, stage in ((fail, FAIL_GATE, 'incumbent failures'), (screen, PROMOTE, 'all')):
        todo = [i for i in ids if i not in {r['instance'] for r in results(cid)}]
        missing = run_block(cid, todo, 1, k) if todo else []
        bad = sum(r['status'] != 'complete' for r in results(cid) if r['instance'] in ids)
        if missing or bad > len(ids) // 2:
            m.update(status='error', note=f'{len(missing)} unfinished, {bad} not complete: ' + m.get('note', ''))
            break
        with lock:
            inc_now = (META / 'incumbent').read_text().strip()
            q = rates(inc_now)
            g = sum(r['resolved'] - q.get(r['instance'], 0.0) for r in results(cid) if r['instance'] in ids)
            if g < floor:
                m.update(status=f'dropped ({g:+.2f} < {floor} on {stage} vs {inc_now})')
                break
    else:
        with lock:
            (META / 'incumbent').write_text(cid)
            m.update(status=f'promoted ({g:+.2f} on all {len(screen)} over {inc_now})')
    (CANDS / cid / 'meta.json').write_text(json.dumps(m))
    with lock:
        board()


def loop(n):
    agent_yaml = (OPT / 'recheck/popt-recheck-base-h1/submission-source/agent.yaml').read_text()
    (META / 'README_PROPOSER.md').write_text(README.replace('{agent_yaml}', agent_yaml))
    made = [0]
    pending = [d.name for d in sorted(CANDS.iterdir()) if json.loads((d / 'meta.json').read_text()).get('status') in ('racing', 'proposing')]

    def worker(k):
        while True:
            with lock:
                resume = pending.pop(0) if pending else None
            if resume:
                if json.loads((CANDS / resume / 'meta.json').read_text()).get('status') == 'proposing':
                    shutil.rmtree(CANDS / resume)  # unfinished proposal of a stopped loop
                    continue
                print(time.strftime('%H:%M'), 'slot', k, 'resuming', resume, flush=True)
                race(resume, k)
                print(time.strftime('%H:%M'), 'slot', k, resume, json.loads((CANDS / resume / 'meta.json').read_text())['status'], flush=True)
                continue
            with lock:
                if made[0] >= n:
                    return
                made[0] += 1
                cid = f'c{max(int(d.name[1:]) for d in CANDS.iterdir()) + 1:03d}'
                (CANDS / cid).mkdir()
                (CANDS / cid / 'meta.json').write_text(json.dumps(dict(parent=None, status='proposing')))
                inc = (META / 'incumbent').read_text().strip()
                board()
            print(time.strftime('%H:%M'), 'slot', k, 'proposing', cid, 'on incumbent', inc, flush=True)
            try:
                if propose(cid, inc):
                    print(time.strftime('%H:%M'), 'slot', k, 'racing', cid, flush=True)
                    race(cid, k)
                print(time.strftime('%H:%M'), 'slot', k, cid, json.loads((CANDS / cid / 'meta.json').read_text())['status'],
                      flush=True)
            except Exception as e:  # keep the other slots going; the archive keeps what finished
                print(time.strftime('%H:%M'), 'slot', k, cid, 'FAILED', repr(e), flush=True)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(SLOTS)]
    for k, t in enumerate(threads):
        t.start()
        time.sleep(20)
    for t in threads:
        t.join()
    with lock:
        board()


def bench(cids, ids):
    """Run each candidate once on ids (no racing, in parallel blocks; up to 3 passes so episodes lost to server
    trouble get a real attempt), then rewrite the leaderboard."""
    def one(c, k):
        for _ in range(3):
            while driver_alive(c):
                time.sleep(60)
            collect(c)
            todo = [i for i in ids if i not in {r['instance'] for r in results(c)}]
            if not todo:
                return
            run_block(c, todo, 1, k)
    threads = [threading.Thread(target=one, args=(c, k)) for k, c in enumerate(cids)]
    for t in threads:
        t.start()
        time.sleep(20)
    for t in threads:
        t.join()
    board()


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'board'
    {'seed': seed, 'board': board, 'bench': lambda: bench(sys.argv[2].split(','), json.loads(Path(sys.argv[3]).read_text())), 'loop': lambda: loop(int(sys.argv[2]) if len(sys.argv) > 2 else 12)}[cmd]()
