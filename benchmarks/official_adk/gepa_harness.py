"""Optimize the Pi system prompt with GEPA (reflective prompt evolution) over real agent episodes.

Each candidate prompt is scored by running the agent through `prompt_opt_20261123/run.sh` (inkling_rollouts.py,
training image, library cloak, effort 0); the score of a task is 1 if the hidden tests pass, else 0.
Claude (CLI) reads failed and solved episodes and rewrites the prompt. Each failed episode is paired with a
trusted solved episode of the same task from an earlier pass (other prompt or seed), when one exists, so the
reflection can see what a working run did differently.

Speed: the minibatch is one wave of 8 episodes; tasks every pass solves are left out of the minibatch pool; the
validation screen is 24 tasks. Confirm the best candidates on all 110 tasks and the external set afterwards.

Holdout rules: the reflection model sees the task text, the agent's own actions and patch, and pass/fail only.
Verifier output, hidden tests and reference fixes are never read. A proposal is rejected if it names a
repository/library or any code identifier from the episodes, is too long, or has template braces other
than {problem_description?}.

Run with the GEPA venv: /alex/gemma_swe_artifacts/gepa_venv/bin/python gepa_harness.py
"""
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path

from gepa import optimize
from gepa.core.adapter import EvaluationBatch

ROOT = Path(__file__).resolve().parents[2]
OPT = Path('/alex/gemma_swe_artifacts/prompt_opt_20261123')
RUN_DIR = OPT / 'gepa'
POOL = Path('/alex/gemma_swe_artifacts/training_env_20261123')
TASKS = {t['instance_id']: t for t in map(json.loads, (ROOT / 'data/tasks.jsonl').read_text().splitlines())}
SEED = (ROOT / 'benchmarks/official_adk/profiles/pi/system.md').read_text()
MAX_CHARS = 3000
SERVERS = ['popt-sglang-5090', 'popt-sglang-5090b']  # start_server.sh 5090 / 5090b
BANNED = {'fastapi', 'starlette', 'pydantic', 'rich', 'requests', 'httpx', 'urllib3', 'pygments', 'typer', 'click'}
# Earlier single passes whose prompt text is known: reused instead of re-running (same prompt, same task).
SOLVED_SOURCES = [  # (progress.jsonl, quarantine.json or None): trusted solved episodes for contrast
    (Path('/alex/gemma_swe_artifacts/inkling_rollouts/campaign/progress.jsonl'),
     ROOT / 'benchmarks/inference_records/campaign/quarantine.json'),
    (Path('/alex/gemma_swe_artifacts/inkling_rollouts/clean_rerun_20261123/progress.jsonl'),
     ROOT / 'benchmarks/inference_records/clean_rerun_20261123/quarantine.json')]
PRIOR = {'base': SEED, 'v1': (OPT / 'v1.md').read_text(), 'v2': (OPT / 'v2.md').read_text(), 'v3': (OPT / 'v3.md').read_text()}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_runs(run):
    rows = {}
    for line in (run / 'progress.jsonl').read_text().splitlines() if (run / 'progress.jsonl').exists() else ():
        if line.strip():
            row = json.loads(line)
            rows[row['instance_id']] = row
    return rows


def condense(row, limit=14000):
    """The agent's own view of one episode: task, its text, its tool calls, short outputs, patch, outcome."""
    instance = row['instance_id']
    d = Path(row.get('retained_directory') or '')
    resolved = bool((row.get('verification') or {}).get('resolved'))
    steps = json.loads((d / 'trajectory.json').read_text())['steps'] if (d / 'trajectory.json').is_file() else []
    lines, calls = [], 0
    for s in steps:
        if s.get('source') != 'agent':
            continue
        text = str(s.get('message') or '').strip()
        if text:
            lines.append('AGENT: ' + text[:400])
        for c in s.get('tool_calls') or []:
            calls += 1
            args = c.get('arguments') or {}
            arg = args.get('command') or json.dumps(args)[:300]
            lines.append(f"CALL {calls} {c.get('function_name') or c.get('name')}: {str(arg)[:300]}")
        out = str((s.get('observation') or {}).get('content', ''))
        if out and s.get('tool_calls'):
            lines.append('  -> ' + out[:200].replace('\n', ' | '))
    body = '\n'.join(lines)
    if len(body) > limit:  # keep the start and the end of long episodes
        body = body[:limit // 2] + '\n[... middle of episode omitted ...]\n' + body[-limit // 2:]
    patch = (d / 'agent.patch').read_text() if (d / 'agent.patch').is_file() else ''
    outcome = ('PASSED hidden tests' if resolved else 'FAILED hidden tests') + \
        f'; {calls} tool calls of 200' + ('; hit the call limit' if calls >= 195 else '') + \
        ('; submitted an EMPTY patch' if not patch.strip() else '') + \
        ('' if row.get('status') == 'complete' else f"; harness status {row.get('status')}")
    return dict(task=TASKS[instance]['problem_statement'][:3000], outcome=outcome,
                episode=body, final_patch=patch[:3000] or '(empty)')


class PiAdapter:
    def __init__(self):
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        self.cache = {}  # (prompt digest, instance) -> progress row
        for name, text in PRIOR.items():
            for instance, row in load_runs(OPT / name).items():
                self.cache[(digest(text), instance)] = row
        for run in sorted(RUN_DIR.glob('popt-gepa-e*')):
            prompt = run / 'prompt.md'
            if prompt.exists():
                for instance, row in load_runs(run).items():
                    self.cache[(digest(prompt.read_text()), instance)] = row
        self.solved = {}  # instance -> trusted solved progress rows (library cloak on for all prompt_opt runs)
        for row in self.cache.values():
            if (row.get('verification') or {}).get('resolved'):
                self.solved.setdefault(row['instance_id'], []).append(row)
        for progress, quarantine in SOLVED_SOURCES:
            trusted = json.loads(quarantine.read_text())['episodes']
            for line in progress.read_text().splitlines():
                row = json.loads(line) if line.strip() else {}
                e = trusted.get(row.get('episode_key'))
                if e and e['trusted'] and e['resolved']:
                    self.solved.setdefault(row['instance_id'], []).append(row)

    def evaluate(self, batch, candidate, capture_traces=False):
        text = candidate['system_prompt']
        key = digest(text)
        todo = list(dict.fromkeys(i for i in batch if (key, i) not in self.cache))  # a minibatch can repeat a task
        if todo:  # split the batch across the persistent servers (one per RTX 5090), run in parallel
            n = max([int(d.name[-4:]) for d in RUN_DIR.glob('popt-gepa-e[0-9][0-9][0-9][0-9]') if d.is_dir()], default=0) + 1
            runs, procs = [], []
            for k, server in enumerate(SERVERS):
                part = todo[k::len(SERVERS)]
                if not part:
                    continue
                run = RUN_DIR / f'popt-gepa-e{n + k:04d}'
                run.mkdir(parents=True)
                (run / 'prompt.md').write_text(text)
                (run / 'ids.json').write_text(json.dumps(part))
                env = dict(os.environ, SERVER=server, CPU_START=str(24 * k))
                procs.append(subprocess.Popen([str(OPT / 'run_shared.sh'), f'gepa/{run.name}', str(run / 'ids.json'),
                                               str(run / 'prompt.md')], env=env))
                runs.append(run)
            for proc in procs:
                proc.wait()
            for run in runs:
                for instance, row in load_runs(run).items():
                    self.cache[(key, instance)] = row
                    if (row.get('verification') or {}).get('resolved'):
                        self.solved.setdefault(instance, []).append(row)
        missing = [i for i in batch if (key, i) not in self.cache]
        if missing:  # infrastructure failure: do not score the prompt on it; finished episodes stay cached
            raise RuntimeError(f'{len(missing)} episodes did not finish: {missing[:5]}')
        rows = [self.cache[(key, i)] for i in batch]
        scores = [float(bool((r.get('verification') or {}).get('resolved'))) for r in rows]
        return EvaluationBatch(outputs=rows, scores=scores, trajectories=rows if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        items = []
        for r in eval_batch.trajectories:
            if not r.get('retained_directory'):
                continue
            item = condense(r)
            if not (r.get('verification') or {}).get('resolved'):
                other = [s for s in self.solved.get(r['instance_id'], ())
                         if s.get('retained_directory') != r['retained_directory']]
                if other:  # the shortest solved run is the clearest contrast
                    best = min(other, key=lambda s: Path(s['retained_directory'], 'trajectory.json').stat().st_size)
                    c = condense(best, limit=6000)
                    item['solved_elsewhere'] = f"{c['outcome']}\n{c['episode']}\nFINAL PATCH:\n{c['final_patch']}"
            items.append(item)
        return {'system_prompt': items}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        current = candidate['system_prompt']
        items = reflective_dataset['system_prompt']
        names = set()
        for item in items:  # code identifiers the episodes mention, which a generic prompt must not contain
            names |= set(re.findall(r'\b(?:[A-Za-z]+_\w+|[a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*|\w+\.\w+\.\w+)\b',
                                    item['task'] + item['episode'] + item.get('solved_elsewhere', '')))
        names -= set(re.findall(r'\w+(?:\.\w+)*', current))
        episodes = '\n\n'.join(f'### Episode {k + 1}\nOUTCOME: {e["outcome"]}\nTASK:\n{e["task"]}\n'
                               f'EPISODE (agent text, calls, truncated outputs):\n{e["episode"]}\nFINAL PATCH:\n{e["final_patch"]}'
                               + (f'\nA SOLVED RUN OF THE SAME TASK (other prompt or seed), for contrast:\n{e["solved_elsewhere"]}'
                                  if 'solved_elsewhere' in e else '')
                               for k, e in enumerate(items))
        ask = META.format(current=current, episodes=episodes, max_chars=MAX_CHARS - 400,
                          banned=', '.join(sorted(BANNED)))
        feedback = ''
        for attempt in range(3):
            out = subprocess.run(['claude', '-p', '--model', 'claude-opus-5-5'], input=ask + feedback,
                                 capture_output=True, text=True, timeout=1800).stdout
            m = re.search(r'<prompt>\n?(.*?)\n?</prompt>', out, re.S)
            new = m.group(1).strip() + '\n' if m else ''
            problems = check(new, names)
            log = RUN_DIR / 'proposals.jsonl'
            with log.open('a') as f:
                f.write(json.dumps(dict(attempt=attempt, parent=digest(current), digest=digest(new),
                                        problems=problems, prompt=new, notes=out.split('<prompt>')[0][-3000:])) + '\n')
            if not problems:
                return {'system_prompt': new}
            feedback = '\n\nYour previous proposal was rejected: ' + '; '.join(problems) + '. Fix that and answer again.'
        raise RuntimeError('no valid proposal after 3 attempts')


def check(text, names):
    problems = []
    if not text:
        problems.append('no <prompt>...</prompt> block')
    if len(text) > MAX_CHARS:
        problems.append(f'{len(text)} characters, limit {MAX_CHARS}')
    if re.search(r'[{}]', text.replace('{problem_description?}', '')) or text.count('{problem_description?}') > 1:
        problems.append('braces are only allowed as a single {problem_description?}')
    words = set(re.findall(r'\w+(?:\.\w+)*', text))
    hits = sorted({w for w in words if w.lower() in BANNED} | (words & names))
    if hits:
        problems.append('names specific to the episodes: ' + ', '.join(hits[:20]))
    return problems


META = """You are improving the system prompt of a coding agent. The agent is a small open model running with
reasoning disabled inside a fixed harness. It fixes bugs in unfamiliar Python repositories under /workspace with tools
read_file (max 150 lines), run_command, edit_file, write_file, submit_patch; it has 200 tool calls and a 32k-token
context. Older conversation is periodically replaced by a summary written from the agent's own text only, so tool
output is lost; the system prompt is never summarized. Success = hidden tests pass on the submitted patch; test and
config edits are stripped before grading. The prompt will be used on a private test set of DIFFERENT repositories
and tasks, so it must contain only generic engineering behaviour.

Current system prompt:
<current>
{current}
</current>

Below are episodes run with the current prompt, with outcome. Study what the agent did in failed episodes versus
solved ones: where calls were wasted, when the first edit happened, what made the fix wrong, incomplete or missing.
Where a failed episode has a solved run of the same task, find the generic habit that made the difference
(how it searched, when it edited, how it checked); do not copy anything specific to that task.

{episodes}

Write an improved system prompt. Rules:
- Target the behaviours that most often caused failure across episodes; one concrete instruction beats general advice.
  The model follows short, direct imperatives; it ignores vague ones.
- Keep the existing tool and rule structure unless an episode shows a rule hurts. Do not pad.
- At most {max_chars} characters.
- Strictly generic: never name any repository, library or package ({banned}), module, file, function, class,
  option or error message from these episodes, and give no task-specific hints.
- You may include the original task text once with the placeholder {{problem_description?}} (it survives
  summarization). No other curly braces anywhere.
First give a short diagnosis (at most 10 bullet points), then the full new prompt between <prompt> and </prompt>."""


def main():
    hist = json.loads((POOL / 'baseline_effort0.json').read_text())
    pool = json.loads((POOL / 'pool_ids.json').read_text())
    rng = random.Random(0)
    some = [i for i in pool if 0 < hist[i]['clean_solves_of_4'] < 4]
    always = [i for i in pool if hist[i]['clean_solves_of_4'] == 4]
    valset = rng.sample(some, 20) + rng.sample(always, 4)  # outcome can move, plus regression checks
    trainset = [i for i in pool if i not in always]  # always-solved tasks teach and score nothing
    rng.shuffle(trainset)
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    result = optimize(seed_candidate={'system_prompt': SEED}, trainset=trainset, valset=valset, adapter=PiAdapter(),
                      reflection_minibatch_size=8, max_metric_calls=budget, run_dir=str(RUN_DIR / 'state'),
                      candidate_selection_strategy='pareto', seed=0, raise_on_exception=False)
    best = result.best_candidate['system_prompt']
    (RUN_DIR / 'best.md').write_text(best)
    (RUN_DIR / 'result.json').write_text(json.dumps(dict(
        val_scores=result.val_aggregate_scores, candidates=[c['system_prompt'] for c in result.candidates],
        best_idx=result.best_idx), indent=1))
    print('best val score', max(result.val_aggregate_scores), 'candidate', result.best_idx)


if __name__ == '__main__':
    main()
