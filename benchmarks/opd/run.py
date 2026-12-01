"""On-policy distillation of Inkling-2-Mini into Gemma 4 E4B (LoRA).

Two loops run side by side, one per GPU.

Rollout GPU, in waves: the student server loads the newest adapter and runs
`--wave-groups` groups of `--group-size` distinct tasks at once, one fresh rollout
each in the ADK harness; the server then stops, the frozen teacher starts on the
same card, scores every generated turn on the context the student saw, and stops.

Learner GPU, without pause: one optimizer update per collected group, in order.
A group is therefore trained a few updates after the adapter that sampled it
(recorded as `policy_lag`; the loss's importance ratio accounts for it).
`--wave-groups 1 --wave-ahead 0` waits for every update instead: no lag.

    run.py start  --run /alex/gemma_swe_artifacts/opd/NAME --learner-gpu GPU-... --rollout-gpu GPU-...
    run.py resume --run /alex/gemma_swe_artifacts/opd/NAME
    run.py create --run ... [options]   # Only writes the options; the first `resume` then starts it.

External tasks (external.py): `--task-source DIR` (tasks.jsonl + snapshots/ of validated tasks) with
`--task-status` (task_env/validate.py's status.jsonl) adds the validated tasks to the pool; each runs in its
own actor built from its published image. `--train-order FILE` (and `--train-order-2 FILE` for epoch 2 on)
replaces the shuffled passes: groups are taken in file order, and a startup preflight writes skipped.jsonl
and prints a WARNING for every task that cannot run. A task whose environment fails during collection is
skipped with a WARNING and replaced by the next task of the order.

Stop with Ctrl-C / SIGTERM: the loop ends after the current update; collected
groups not yet trained are set aside and drawn again on resume. A second signal
aborts at once. Exit code 75: the pool needs a restart (new task libraries to hide).

Every `--eval-every` updates the rollout GPU, when it would otherwise wait for the
learner, evaluates the newest adapter on the external tasks (`eval_e4b.py`).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ADK = ROOT / 'benchmarks/official_adk'
ARTIFACTS = Path('/alex/gemma_swe_artifacts')
NETWORK = 'inkling-adk-net'
STUDENT = 'gemma-4-e4b-it-qat-w4a16-ct'  # Name the harness asks for; the server maps it to the current adapter.
STUDENT_DIR = ARTIFACTS / 'models' / STUDENT
TEACHER_DIR = ARTIFACTS / 'models/Inkling-2-Mini'
VLLM_IMAGE = 'gemma-swe-adk-perf:0.30.0-split-v1'
SGLANG_IMAGE = 'lmsysorg/sglang:inkling-2-mini'
EXCLUDED_GPU = 'GPU-de4ab831-1ea8-9d1b-1077-336952bb134c'
TENSORBOARD_DEPS = ARTIFACTS / 'e4b_compaction_sft_20261106/tensorboard-deps'
SOURCES = ['runtime.py', 'agent_profiles.py', 'context_monitor.py', 'fork_worker.py', 'readonly_inputs.py',
           'setup_admission.py', 'source-lock.json', 'actor_isolation.py', 'single_gpu_runtime.py']
DEFAULTS = dict(
    learner_gpu=None, rollout_gpu=None, teacher_server=None, student_server=None,
    pool=str(ARTIFACTS / 'training_env_20261123/prompt_split.json'), pool_key='optimize',
    group_size=8, rollouts_per_task=1, wave_groups=3, wave_ahead=2, system_prompt=None, overlay_dir=None, reasoning_effort=0.0, thinking_budget=0,
    task_minutes=60.0, max_tool_calls=200, max_output_tokens=8192, compaction_tokens=14336,
    lr=2e-5, init_adapter=None, keep_minutes=60.0, student_kv_gib=8.0, eval_every=50, eval_concurrency=24, resident=1, helper=1, helper_share=0.5,
    pack_tokens=0, batch_tokens=0, probe=None, probe_every=10,
    max_behavior_gap=0.1, include_held_out=0, teacher_context=49152, cpu_count=24, cpu_start=0, memory_gib=96, setup_slots=4,
    actor_image='gemma-swe-train-env:20261123-v3', extra_network='opd-blackhole', seed=3407, trainer_arg=[],
    task_source=None, task_status=None, task_runtime=None, train_order=None, train_order_2=None,
    task_cpus=2, task_memory_gib=8, image_floor_gib=250, grow=0,
    budget_start=0, budget_growth=2.0, episode_weighting=0, reward_weight=0.0,
    # --reward-calls F: a solved episode's reward is 1 - F x (its tool calls beyond the teacher's for that task) / the
    # teacher's calls, at least --reward-floor; an unsolved episode stays 0 whatever its length (records.episode_reward).
    reward_calls=0.0, reward_floor=0.25,
    # --reward-overrun P: an unsolved episode loses up to P as its tool calls go from 1.3x to 3x the teacher's for that
    # task (overrun_penalty). --reward-order W: a solve keeps (1 - W) + W x the order similarity of its steps (read, write
    # code, run tests, submit) to the teacher's fewest-call solve of that task (phase_similarity).
    reward_overrun=0.0, reward_order=0.0,
    # --reward-partial W: a failure loses up to W for how little it got done: no code edit, none of the files the
    # teacher's solve changed, few of the task's tests passing (partial_credit); it stays below every solve.
    # --hints 1: a task whose attempts all failed gets a hint in its statement (task_hint: level 1 the files the
    # teacher's solve changed, level 2 also their functions, level 3 also the first half of its code changes); a task
    # solved by half its attempts or more steps down, and once its hint is gone it is retried once without one.
    reward_partial=0.0, hints=0,
    # --refill 1: free slots early in a wave start more groups (collect).
    refill=0,
    # --overrun-free F: every attempt (solved too) loses up to --reward-overrun for calls past F x the teacher's, in
    # proportion up to --max-tool-calls (replaces the failures-only penalty from 1.0x to the budget factor).
    overrun_free=0.0,
    # --overrun-end E: with --overrun-free, the full --reward-overrun is lost at E x the teacher's calls (0: the budget).
    overrun_end=0.0,
    # --distill 0: no teacher scores of the student's tokens; the loss is the reward alone (GRPO-like, PSP paper
    # arXiv 2609.29051: matching a teacher's tokens taught its style without its skill).
    distill=1,
    # --late-penalty P: a read-only call past --overrun-free x the teacher's calls loses P advantage per token, solved
    # or not (records.late_reads): a signal even when every attempt at a task runs to the budget.
    late_penalty=0.0,
    # --hindsight L: a solved attempt that kept going after its final patch was in place and a command had run clean
    # also trains submit_patch at that state (records.hindsight_submit), all such turns together L of the group's
    # weighted tokens: the one action that ends an attempt, which the rewards alone almost never reach.
    hindsight=0.0,
    # --analyzer 1 (with --hints): the teacher reads a hinted task's failed attempts beside its own solve and writes
    # 3-6 general skills for it (PSP's analyzer); they lead the task's hint at every level (task_hint).
    analyzer=0,
    # --sample-calls K: score and train K random calls of a longer episode, weighted up (records.build_episode).
    sample_calls=0,
    curriculum=0, curriculum_window=64, curriculum_promote=0.3, curriculum_share=0.6, eval_tasks=None, stop_repeats=0, repeat_penalty=0.0, fail_weight=1.0, ppo_clip=0,
    brake=0, brake_ratio=0.5, brake_minimum=0.15, brake_episodes=24, brake_min_lr=2.5e-6,
    teacher_model=str(TEACHER_DIR),
    lmbda=1.0, offpolicy=None, offpolicy_episodes=2,
    # --teacher-generate N: N teacher episodes on training tasks run whenever the rollout GPU would otherwise
    # wait (paused during student waves and evaluations); trusted solves join the off-policy set at once.
    teacher_generate=0, teacher_overlay=None, teacher_task_minutes=240.0, teacher_attempts=2,
    # --curriculum 2 (MasterySampler): only teacher-verified tasks, easiest first, each repeated until mastered.
    mastery_width=12, mastery_review=2, mastery_holdout=0.2, mastery_holdout_slots=2, mastery_master=2,
    mastery_park=12,
    # --budget-teacher-factor F: a verified task's tool-call budget is F x the teacher's calls (at least --budget-floor).
    budget_teacher_factor=0.0, budget_floor=30,
    # --lmbda 0: supervised training on the teacher's solved episodes only; student rollouts are then graded as a
    # measurement, not scored by the teacher or trained on. --offpolicy-steps S optimizer steps per update, each on
    # --offpolicy-episodes teacher episodes; an episode is trained at most --offpolicy-passes times (0: no limit);
    # --wave-minutes M: a student wave starts no sooner than M minutes after the previous one (the rollout GPU's
    # remaining time goes to --teacher-generate).
    offpolicy_steps=1, offpolicy_passes=0, wave_minutes=0.0,
    # --own-solves 1 (with --lmbda 0): each graded pass of the student's own joins the supervised set, as the token
    # IDs its server recorded (offpolicy.build_own_episode); never from a held-out task (--mastery-holdout share,
    # by hash) or a quarantined trace. --student-temperature: sampling temperature of --lmbda 0 rollouts.
    # --eval-rollouts R: attempts per task of each --eval-every evaluation; with --lmbda 0 the evaluation runs the
    # run's own submission (tools, prompt, temperature) under its --task-minutes and --max-tool-calls.
    own_solves=0, student_temperature=1.0, eval_rollouts=1,
    # --verified-only 1: training draws only tasks with a trusted teacher solve (--offpolicy index and this run's
    # --teacher-generate solves, which join as they finish); the order repeats over them when all were served.
    verified_only=0,
    # The evaluation's own limits (0: the training limits).
    eval_task_minutes=0.0, eval_max_tool_calls=0,
    # --mask-thinking 1: the student's thinking tokens carry no loss; the teacher scores only what follows them
    # (r14: the thinking held most of the loss, shrank 343 -> 215 tokens a call, and held-out solves fell 23 -> 3 of 144).
    # --mask-thinking 2: only the text of the thinking is masked; the choice to think (its first span) and its
    # close stay scored. Meant for use with --joint-opener 1, which scores the other side of that choice.
    mask_thinking=0,
    # --joint-opener 1: `<|tool_call>call:` and the tool name are one span beside the teacher's header and name
    # (apart, the opener met the teacher's header, probability 1: +0.5 to +0.7 for every turn without thinking).
    # --unsorted-args 1: a call whose argument keys are not sorted is compared argument by argument with the
    # teacher template's sorted rendering instead of being dropped (about 7% of calls, mostly edit_file).
    # --advantage-clip C: a span's advantage is held within C per student token (0: no bound).
    # --skip-first-call 1: no loss on an episode's first tool-call turn (prompt c136 mandates a copied setup script).
    joint_opener=0, unsorted_args=0, advantage_clip=0.0, skip_first_call=0,
    # --eval-temperature T: the evaluation's sampling temperature (below 0: --student-temperature).
    eval_temperature=-1.0,
    # --corrections 1: after a wave, the teacher is asked for its own next turn at --corrections-per-episode states
    # of each student episode (the request the student saw); the student's prompt followed by that turn is a
    # supervised sequence (offpolicy.build_corrections), trained with the group through the off-policy path. The
    # update is lmbda * on-policy loss + --corrections-weight * NLL per episode (not 1 - lmbda, which is 0 at
    # --lmbda 1); --lmbda 0 trains on the corrections alone and the rollouts are not scored.
    corrections=0, corrections_per_episode=4, corrections_weight=1.0,
    # Three supervised sources beside the on-policy loss (--lmbda 1), each with its own coefficient:
    #   update = lmbda * on-policy loss + corrections_weight * NLL(corrections)
    #            + teacher_weight * NLL(teacher's solved episodes) + own_weight * NLL(student's own graded passes),
    # every NLL a mean over the source's episodes of the episode's mean per target token (nats per token, the
    # on-policy loss's unit). --teacher-weight W > 0: --offpolicy-episodes teacher solves an update, those of the
    # group's own tasks first. --own-weight W > 0 (with --own-solves 1): up to --own-episodes of the student's
    # newest graded passes, each trained once: the policy gradient of the solve reward with no baseline (a pass
    # is made more likely, a failure is left alone). --teacher-thinking 1: teacher solves of this run keep the
    # teacher's reasoning in history and targets (offpolicy.build_episode). The update's event lists each
    # source's NLL and gradient norm.
    teacher_weight=0.0, own_weight=0.0, own_episodes=8, teacher_thinking=0,
    # --idle-training 1: the learner never waits for the rollout GPU. With no scored group ready for 30 s (a
    # held-out evaluation holds that GPU for most of an hour; a start has nothing collected yet) it trains on
    # what exists: the newest trained group not yet repeated (--replay-limit times at most; the same loss and
    # sources as its first pass, the on-policy part under the importance ratio of the policy that sampled it),
    # else 2 x --offpolicy-episodes teacher solves alone. Each is an update of its own (event `replay`).
    idle_training=0, replay_limit=1,
    # The teacher writes files through run_command scripts (845 such calls against 30 edit_file calls in 120
    # solved episodes) and gives the student's choice of edit_file about -11 nats each time; the student solves
    # with edit_file (26% of its edit_file-only episodes, 1 of 25 with shell edits only).
    # --free-tool-choice edit_file[,name]: no on-policy loss on the choice of these tools (arguments stay scored).
    # --teacher-shell-edits 0: a teacher turn that writes a file through run_command teaches its thinking only
    # (corrections and this run's teacher solves; offpolicy.py --no-shell-edits for a built directory).
    # --corrections-note TEXT: added to the system prompt of the teacher's copy of a corrections request.
    free_tool_choice=None, teacher_shell_edits=1, corrections_note=None,
    # --note-free 1: a teacher turn that calls a tool without a note (39% of the teacher's calls, 6% of the
    # student's) gives no loss on the token that opens the call, and no teacher turn gives a loss on the end of its
    # note (teacher notes: median 317 characters, the student's 534), in teacher episodes and corrections: the
    # student is not trained to skip or cut short its own note (offpolicy.py --note-free for a built directory).
    note_free=0,
    # --teacher-max-calls N: only teacher episodes of at most N model calls are cross-entropy targets (0: all). The
    # longer ones still say which tasks the teacher solves and in how many calls. The student solves 52% of its
    # episodes of at most 15 calls and 7-9% of those over 30 (r18 groups 30-44: 50/96 and 5/58; r22: 10/19 and
    # 2/29); with every teacher episode a target (36 calls on average) r22 moved its episodes over 30 calls from
    # 20% to 38% in six updates, 83% in the held-out test (2 of 36 solved).
    teacher_max_calls=0,
    # --own-replay N: an update's own passes (--own-episodes) are filled up with earlier graded passes of the
    # student, this run's and those of --own-buffer DIR (an offpolicy.py index of other runs' passes), each at
    # most N times, the least used first. --own-max-calls M: a pass of more than M model calls is no target, new
    # or replayed (0: any). A new pass alone is used once: 3 to 8 episodes per update against 16 student episodes
    # scored by the teacher, whose scores lengthen episodes (r18: 18.9 -> 24.5 calls from update 34 to 43; with
    # teacher text r23: 23 -> 35 in five updates). Of r18's passes 61% took at most 15 calls.
    own_replay=0, own_max_calls=0, own_buffer=None,
    # --ladder-start N --ladder-step S: easiest first. The student's tasks are the N teacher-solved tasks the
    # teacher solved in the fewest tool calls (ties included), and a teacher episode is a cross-entropy target
    # only when it took no more calls than the hardest of them; every update adds S tasks. The teacher's call
    # count is how hard a task is for the student: of 553 episodes at r18's level it solved 57% where the teacher
    # needed at most 10 calls, 40% at 11-15, 29% at 16-20, 16% at 21-45, 12% above. Teacher text on tasks far
    # above the student moves its behaviour where no solve can confirm it (r22: all 268 episodes from the first
    # update, 2 of 36 in the test after five).
    # --ladder-gate G: the ladder grows only while the student keeps its solve rate: the newest --ladder-window
    # graded episodes solved at least G times what --ladder-baseline (max teacher calls:solve rate, ascending)
    # expects for their tasks. Below that the ladder waits on the tasks it has.
    ladder_start=0, ladder_step=0.0, ladder_gate=0.0, ladder_window=48,
    ladder_baseline='10:0.57,15:0.40,20:0.29,45:0.16,1000000:0.12',
    # --source-cap C: a supervised source (corrections, teacher episodes, own passes) adds at most C times the
    # on-policy gradient's norm to an update (0: no bound). r20 update 8: the own passes, 8 episodes, came in at
    # 2.7 times the on-policy gradient after 0.4 to 0.9 times before. The event keeps the uncapped norm.
    source_cap=0.0)  # A fine-tuned Inkling-2-Mini with the same tokenizer and chat template.


CURRICULUM_PROGRESS = ('stage', 'results', 'history', 'parked', 'retired')


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temporary.replace(path)


def append(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value, default=str) + '\n')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def call(command, timeout=300):  # Under heavy disk load `docker run -d` has taken over a minute.
    return subprocess.check_output(command, text=True, timeout=timeout).strip()


def running(name):
    return subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', name],
                          capture_output=True, text=True).stdout.strip() == 'true'


def address(name, port):
    ip = call(['docker', 'inspect', '-f', '{{(index .NetworkSettings.Networks "%s").IPAddress}}' % NETWORK, name])
    return f'http://{ip}:{port}'


def http(url, body=None, timeout=120):
    request = Request(url, data=None if body is None else json.dumps(body).encode(),
                      headers={'Content-Type': 'application/json'}, method='GET' if body is None else 'POST')
    with urlopen(request, timeout=timeout) as response:
        text = response.read().decode()
    return json.loads(text) if text.strip().startswith(('{', '[')) else text


def wait_http(url, name, seconds):
    deadline = time.monotonic() + seconds
    while True:
        with contextlib.suppress(OSError):
            return http(url, timeout=10)
        if not running(name):
            raise RuntimeError(f'{name} exited before it answered')
        if time.monotonic() > deadline:
            raise TimeoutError(f'{name} did not answer in {seconds}s')
        time.sleep(5)


def load_pool(o):
    value = json.loads(Path(o['pool']).read_text())
    pool = list(value[o['pool_key']] if isinstance(value, dict) else value)
    held_out = set(json.loads((ARTIFACTS / 'training_env_20261123/prompt_split.json').read_text())['held_out'])
    if held_out & set(pool) and not o['include_held_out']:
        raise SystemExit(f'{len(held_out & set(pool))} pool tasks are held out for evaluation; '
                         'drop them or pass --include-held-out 1')
    return pool


def manifest(run, o, pool, update, external=None):
    """Record what defines each task's starting state the first time it is offered."""
    path = run / 'tasks.json'
    known = json.loads(path.read_text()) if path.exists() else {}
    if set(pool) <= set(known):
        return
    for task in sorted(set(pool) - set(known)) if external else ():
        if task in external.rows and task in external.status:
            row, status = external.rows[task], external.status[task]
            known[task] = dict(
                repo=row['repo'], base_commit=row['base_commit'], actor_image=status['actor_image'],
                runtime=status.get('runtime'),
                problem_statement_sha256=hashlib.sha256(row['problem_statement'].encode()).hexdigest(),
                snapshot=str(external.source / 'snapshots'), first_offered_update=update)
    for line in (ROOT / 'data/tasks.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['instance_id'] in pool and row['instance_id'] not in known:
            known[row['instance_id']] = dict(
                repo=row['repo'], base_commit=row['base_commit'], actor_image=o['actor_image'],
                problem_statement_sha256=hashlib.sha256(row['problem_statement'].encode()).hexdigest(),
                snapshot=str(ROOT / 'data/snapshots'), first_offered_update=update)
    if set(pool) - set(known):
        raise SystemExit(f'Unknown tasks in the pool: {sorted(set(pool) - set(known))[:5]}')
    write(path, known)


class Sampler:
    """Shuffled passes over the pool; tasks added later join the current pass."""
    def __init__(self, seed, state=None):
        self.seed, self.state = seed, state or dict(epoch=0, queue=[], served=[])

    def next(self, pool, count):
        s, chosen = self.state, []
        s['queue'] = [t for t in s['queue'] if t in pool]
        rng = random.Random(f"{self.seed}:{s['epoch']}:{len(s['served'])}")
        for task in pool:
            if task not in s['queue'] and task not in s['served']:
                s['queue'].insert(rng.randrange(len(s['queue']) + 1), task)
        while len(chosen) < min(count, len(pool)):
            if not s['queue'] or all(t in chosen for t in s['queue']):
                s['epoch'] += 1
                s['served'] = []
                fresh = list(pool)
                random.Random(f"{self.seed}:{s['epoch']}").shuffle(fresh)
                s['queue'] += [t for t in fresh if t not in s['queue']]
            task = next(t for t in s['queue'] if t not in chosen)
            s['queue'].remove(task)
            s['served'].append(task)
            chosen.append(task)
        return chosen


class Trainer:
    """The learner process; one JSON command in, one JSON reply out."""
    def __init__(self, command, env, log, wait=True):
        # Its own process group: the command is `uv run ... trainer.py`, and killing only uv leaves the
        # trainer holding its GPU (r8's rollout server then failed to wake with CUDA out of memory).
        self.process = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=log, text=True, bufsize=1, start_new_session=True)
        self.log = log
        self.ready = self.read() if wait else None

    def read(self):
        for line in self.process.stdout:
            if line.startswith('@@OPD '):
                return json.loads(line[6:])
            self.log.write(line)
        raise RuntimeError('learner exited; see trainer.log')

    def send(self, op, **fields):
        self.process.stdin.write(json.dumps(dict(op=op, **fields)) + '\n')
        self.process.stdin.flush()

    def __call__(self, op, **fields):
        self.send(op, **fields)
        return self.read()

    def close(self):
        if self.process.poll() is None:
            with contextlib.suppress(OSError):
                self.process.stdin.write('{"op": "exit"}\n')
                self.process.stdin.close()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(120)
        self.kill()

    def kill(self):
        """End the whole process group and wait (up to a minute) until none of it is left."""
        for _ in range(600):
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                break
            with contextlib.suppress(subprocess.TimeoutExpired, ChildProcessError):
                self.process.wait(0.1)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(5)


def ladder_ceiling(calls, size):
    """The teacher's tool calls on the `size`-th easiest task: tasks at or below it are on the ladder."""
    calls = sorted(calls)
    return calls[min(max(int(size), 1), len(calls)) - 1] if calls else None


def ladder_open(results, baseline, gate):
    """results: (teacher's tool calls on the task, solved) of the newest graded student episodes. True when they
    solved at least `gate` times what `baseline` ([(max teacher calls, solve rate)], ascending) expects."""
    expected = sum(next(rate for top, rate in baseline if calls <= top) for calls, _ in results)
    solved = sum(bool(s) for _, s in results)
    return dict(open=not gate or not results or solved >= gate * expected, solved=solved, expected=round(expected, 2),
                episodes=len(results))


def shaped_reward(solved, calls, teacher_calls, factor, floor):
    """--reward-calls: a solve that takes more tool calls than the teacher needed is worth less (1 down to `floor`);
    a failure is 0 at any length, so stopping early never pays (run e4b-inkling-r4: -1 for running out of calls
    taught the student to submit an empty patch at once)."""
    if not solved:
        return 0.
    if not factor or not teacher_calls:
        return 1.
    return max(floor, 1. - factor * max(0, (calls or 0) - teacher_calls) / teacher_calls)


def _is_test_file(path):
    name = path.rsplit('/', 1)[-1]
    return '/tests/' in '/' + path or '/test/' in '/' + path or name.startswith('test_') or name.endswith('_test.py') \
        or name == 'conftest.py'


def patch_locations(patch):
    """The non-test files a unified diff changes and, per file, the enclosing definitions its hunk headers name."""
    files, functions, current = [], {}, None
    for line in (patch or '').splitlines():
        found = re.match(r'diff --git a/(\S+) b/', line)
        if found:
            current = found.group(1) if not _is_test_file(found.group(1)) else None
            if current and current not in files:
                files.append(current)
                functions[current] = []
        elif current and line.startswith('@@'):
            context = line.split('@@', 2)[-1].strip()
            name = re.match(r'(?:async\s+)?(?:def|class)\s+(\w+)', context)
            if name and name.group(1) not in functions[current]:
                functions[current].append(name.group(1))
    return files, functions


def task_hint(patch, level, skills=''):
    """--hints: the text added to a task's statement at `level` (0: none) from the teacher's solving patch. With
    --analyzer `skills`, level 1 is the skills alone, 2 adds the files and functions, 3 also part of the change."""
    skills = general_skills(skills, patch)
    if skills and level:
        located = task_hint(patch, {1: 0, 2: 2}.get(level, level))
        return 'Advice for this task:\n' + skills + ('\n\n' + located if located else '')
    files, functions = patch_locations(patch)
    if not level or not files:
        return ''
    text = 'Hint: a fix for this issue changes ' + ', '.join(f'`{f}`' for f in files) + '.'
    named = [f'`{name}` in `{f}`' for f in files for name in functions[f]]
    if level >= 2 and named:
        text += ' Look at ' + ', '.join(named[:8]) + '.'
    if level >= 3:
        hunks = patch_hunks(patch)
        shown = '\n'.join(hunks[:max(1, len(hunks) // 2)]).splitlines()[:40]
        text += ' Part of that fix:\n```diff\n' + '\n'.join(shown) + '\n```'
    return text


def patch_hunks(patch):
    """The hunks (header line included, file named) of a unified diff's non-test files."""
    hunks, current = [], None
    for line in (patch or '').splitlines():
        found = re.match(r'diff --git a/(\S+) b/', line)
        if found:
            current = found.group(1) if not _is_test_file(found.group(1)) else None
        elif current and line.startswith('@@'):
            hunks.append([f'--- {current}', line])
        elif current and hunks and hunks[-1][0] == f'--- {current}' and line[:1] in ' +-' \
                and not line.startswith(('--- ', '+++ ')):
            hunks[-1].append(line)
    return ['\n'.join(h) for h in hunks]


ANALYZER_SYSTEM = (
    'You coach a small coding agent that fixes GitHub issues by calling shell tools in a repository at /workspace. '
    'You get the issue, a REFERENCE attempt by a stronger agent that solved it, and recent ATTEMPTS by the small agent '
    'that failed or used far more tool calls than the reference. The small agent wastes most of its calls reading '
    'files again and again and rarely submits.\n\n'
    'Write 3 to 5 general skills that would have let the small agent solve this issue in about as many tool calls as '
    'the reference, and that would help just as much on other issues in other repositories. Each skill is one line '
    'starting with "- ": a short, positive instruction about the way to work (how to search, when to stop reading and '
    'edit, how to check, when to submit). Rules: never name a file, directory, function, class, variable or API of '
    'this repository; never describe the code change or quote code; never ask for new tests, docs or changelog '
    'entries (they are not graded); do not describe what any attempt did. At least one skill says when to stop '
    'reading and make the edit.\n'
    'Good: "- Grep once for the name in the error message, read only the matching function, then edit it."\n'
    'Bad: "- Edit `pkg/networks.py` and add a lookahead after the ipv4 group."\n'
    'The last skill is always: check the fix with one short script built from the issue\'s example, then call '
    'submit_patch at once. At most 100 words. Output only the skills.')


_CODE = re.compile(r"`|\w/\w|\w\.(?:py|pyi|cfg|toml|txt|md|rst|json|yaml|yml|ini)\b|\w\(|\b[A-Z][a-z0-9]+[A-Z]\w*"
                   r"|\b(?!submit_patch\b|run_command\b|edit_file\b|read_file\b)[a-z0-9]+_\w+")


def general_skills(skills, patch):
    """--analyzer: the skill lines with no code in them (no backticks, paths, file names, calls, CamelCase or
    snake_case names other than the agent's tools) and naming none of the files or definitions the teacher's patch
    changes. The analyzer does not always keep to general skills: r27's first ones were whole fix recipes."""
    files, functions = patch_locations(patch)
    names = {n for f in files for n in (f, f.rsplit('/', 1)[-1], f.rsplit('/', 1)[-1].rsplit('.', 1)[0]) if len(n) > 3}
    names |= {n for f in files for n in functions[f] if len(n) > 3}
    return '\n'.join(line for line in (skills or '').splitlines() if not _CODE.search(line)
                     and not any(re.search(r'(?<![\w])' + re.escape(n) + r'(?![\w])', line) for n in names))


def render_attempt(trajectory, budget):
    """An agent trajectory (trajectory.json steps) as compact text of at most about `budget` characters: each tool
    call with its note and result, cut; the middle steps are dropped first."""
    lines = []
    for step in trajectory.get('steps') or []:
        if step.get('source') != 'agent':
            continue
        note = ' '.join(str(step.get('message') or '').split())[:300]
        calls = [f"{c.get('function_name')} {json.dumps(c.get('arguments'), ensure_ascii=False)[:400]}"
                 for c in step.get('tool_calls') or []]
        result = ' '.join(str((step.get('observation') or {}).get('content') or '').split())[:500]
        lines.append(f'[{len(lines) + 1}] ' + (f'note: {note}\n    ' if note else '') +
                     (f'call: {"; ".join(calls)}\n    result: {result}' if calls else 'finished'))
    text = '\n'.join(lines)
    if len(text) <= budget:
        return text
    head, tail = [], []
    for line in lines:  # Keep the start and the end, alternately, while they fit.
        if sum(map(len, head + tail)) + len(line) > budget:
            break
        head.append(line)
    for line in reversed(lines[len(head):]):
        if sum(map(len, head + tail)) + len(line) > budget * 1.5:
            break
        tail.insert(0, line)
    return '\n'.join(head + [f'[... {len(lines) - len(head) - len(tail)} steps omitted ...]'] + tail)


def task_statement(trajectory):
    """The task prompt a trajectory started from (its first user step)."""
    return next((str(s.get('message') or '') for s in trajectory.get('steps') or [] if s.get('source') == 'user'), '')


def analyzer_request(reference, reference_calls, attempts):
    """--analyzer: chat messages from the teacher's solving trajectory and [(trajectory, calls, solved)] attempts."""
    parts = [f'ISSUE:\n{task_statement(reference)[:4000]}',
             f'REFERENCE ATTEMPT (solved, {reference_calls} tool calls):\n{render_attempt(reference, 20000)}']
    for number, (trajectory, calls, solved) in enumerate(attempts, 1):
        outcome = f'solved only after {calls} tool calls' if solved else f'not solved, {calls} tool calls'
        parts.append(f'ATTEMPT {number} ({outcome}):\n{render_attempt(trajectory, 8000)}')
    return dict(messages=[dict(role='system', content=ANALYZER_SYSTEM), dict(role='user', content='\n\n'.join(parts))])


def parse_skills(text):
    """The analyzer's skills: up to 6 lines starting with '- ' (an empty string when there are none)."""
    skills = [line.strip() for line in (text or '').splitlines() if line.strip().startswith('- ')]
    return '\n'.join(line[:400] for line in skills[:6])


def partial_credit(agent_patch, teacher_patch, test_log):
    """--reward-partial: how much of a fix an unsolved attempt got done, 0 to 1: a code edit (0.4), the share of the
    teacher's changed files it changed (0.3), the share of the task's tests that passed (0.3)."""
    mine, _ = patch_locations(agent_patch)
    theirs, _ = patch_locations(teacher_patch)
    summary = (test_log or '').split('short test summary')[-1]
    counts = {'passed': 0, 'failed': 0}
    for number, kind in re.findall(r'(\d+) (passed|failed|errors?)\b', summary):
        counts['passed' if kind == 'passed' else 'failed'] += int(number)
    ran = counts['passed'] + counts['failed']
    return (0.4 * bool(mine) + 0.3 * (len(set(mine) & set(theirs)) / len(theirs) if theirs else 0.)
            + 0.3 * (counts['passed'] / ran if ran else 0.))


def hint_level(level, solved, attempts):
    """--hints: a task's next hint level after a group: up when every attempt failed, down when half or more solved."""
    if attempts < 2:
        return level
    if not solved:
        return min(3, level + 1)
    return max(0, level - 1) if 2 * solved >= attempts else level


def base_task(label):
    """A group's label of a task's repeated rollout (--rollouts-per-task): task, task@r2, task@r3, ..."""
    return label.split('@r', 1)[0]


def overrun_penalty(calls, teacher_calls, penalty, start=1.3, end=3.0):
    """--reward-overrun: what an unsolved episode loses for its length: 0 up to `start` x the teacher's tool calls
    (trying within the teacher's budget is free, so stopping early never pays), rising to `penalty` at `end` x.
    e4b-r25-reward u10-u16: median calls 19 -> 40, episodes over 100 calls 0 -> 9 of 96, all but one unsolved, while
    a failure of any length was worth 0."""
    if not penalty or not teacher_calls:
        return 0.
    return -penalty * min(1., max(0., (calls - start * teacher_calls) / ((end - start) * teacher_calls)))


_WRITES = re.compile(r"sed\s+-i|perl\s+-p?i|git\s+apply|\bpatch\s+-p|write_text\(|open\([^)]*,\s*['\"][wa]"
                     r"|(?:cat|tee)\s*>+\s*(?!/tmp/|/dev/)[\w./-]|>\s*(?!/tmp/|/dev/)[\w./-]+\.(?:py|pyi|cfg|toml|txt|rst|md)\b")
_TESTS = re.compile(r"pytest|unittest|/tmp/probe\.py|\btox\b|\bnox\b|python3?\s+(?:-\w+\s+)*\S*test\S*\.py")


def call_phase(name, arguments):
    """The step a tool call takes: W (writes code), T (runs tests or a probe), S (submits), R (reads or searches)."""
    if 'submit' in name:
        return 'S'
    if name in ('edit_file', 'write_file', 'add_file', 'str_replace', 'apply_patch'):
        return 'W'
    command = str((arguments or {}).get('command') or '') if isinstance(arguments, dict) else str(arguments)
    command = command.split('. /tmp/w &&', 1)[-1]  # The harness prefix every command repeats.
    return 'W' if _WRITES.search(command) else 'T' if _TESTS.search(command) else 'R'


def episode_phases(directory):
    """An episode's steps in order, repeats of one step collapsed (R R W T T S -> R W T S): the order, not the count."""
    import align, offpolicy
    path = Path(directory) / 'provider_logprobs.jsonl'
    if not path.exists() and not path.with_suffix('.jsonl.gz').exists():
        return ''
    phases = []
    for record in offpolicy.read_rows(path):
        choice = ((record.get('response') or {}).get('choices') or [None])[0]
        if choice:
            phases += [call_phase(name, args) for name, args in align.canonical_message(choice.get('message') or {})['calls']]
    return ''.join(p for i, p in enumerate(phases) if not i or p != phases[i - 1])


def phase_similarity(a, b):
    """1 - edit distance / longer length between two step strings (1: same order)."""
    if not a and not b:
        return 1.
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return 1. - row[-1] / max(len(a), len(b))


def replay_pick(rows, uses, limit, count, seed):
    """At most `count` of `rows` used fewer than `limit` times: the least used first, a seeded order among equals,
    one per task while other tasks are left. `uses` (path -> times) is updated."""
    rows = [row for row in rows if uses.get(row['path'], 0) < limit]
    random.Random(seed).shuffle(rows)
    rows.sort(key=lambda row: uses.get(row['path'], 0))
    picked, tasks = [], set()
    for again in (False, True):  # A second episode of a task only when every other task is taken.
        for row in rows:
            if len(picked) < count and row not in picked and (again or row['task'] not in tasks):
                picked.append(row)
                tasks.add(row['task'])
    for row in picked:
        uses[row['path']] = uses.get(row['path'], 0) + 1
    return picked


def brake_target(tallies, floor, ratio, minimum, episodes):
    """The policy to roll back to when training solves collapse, else None.

    `tallies` maps policy update -> [graded episodes, solved, active curriculum stage]. Only policies from
    `floor` on with at least `episodes` graded count; the best of them is compared with the two newest at the
    same stage (a stage unlock makes the tasks harder, which is not a collapse). Both newest below `ratio` times
    a best of at least `minimum`: roll back to the best. r5 would have stopped at policy 13 (11/32 at policy 5,
    then 2/32 and 0/32) instead of training to 0/32 for another ten updates."""
    final = sorted(p for p, (n, _, _) in tallies.items() if p >= floor and n >= episodes)
    if len(final) < 3:
        return None
    stage = tallies[final[-1]][2]
    same = [p for p in final if tallies[p][2] == stage]
    rate = lambda p: tallies[p][1] / tallies[p][0]
    best = max(same[:-2] or [None], key=lambda p: -1 if p is None else rate(p))
    if best is None or rate(best) < minimum or not all(rate(p) < ratio * rate(best) for p in same[-2:]):
        return None
    # Back to the best policy of any stage: in r6 the collapse began before the stage-2 unlock, and the best
    # stage-2 policy (13) was already past the turn (stage-1 replay 1/12 against 12/32 at policy 9).
    return max((p for p in final if p < same[-2]), key=rate)


def balanced_share(share, mine, theirs, main_seconds, helper_seconds):
    """The helper's next share of an update's bytes, so both learners finish together.

    The helper's time includes loading the adapter, and the main learner waits for the slower side, so each
    side's measured bytes per second sets the split; half a step towards it per update keeps one odd group
    from swinging the split."""
    sizes = [sum(os.path.getsize(p) for p in side) for side in (mine, theirs)]
    if min(sizes) <= 0 or min(main_seconds, helper_seconds) <= 0:
        return share
    main_rate, helper_rate = sizes[0] / main_seconds, sizes[1] / helper_seconds
    target = helper_rate / (main_rate + helper_rate)
    return min(0.6, max(0.1, share + 0.5 * (target - share)))


ANALYZER_REQUESTS = 4  # --analyzer: tasks whose skills are written at once.
CORRECTION_REQUESTS = 8  # --corrections: student episodes whose corrections are asked for at once.


def teacher_command(o, name, run):
    chat = o['teacher_generate'] + (CORRECTION_REQUESTS if o['corrections'] else 0) + (
        ANALYZER_REQUESTS if o['analyzer'] else 0)  # Requests to the chat API.
    return ['docker', 'run', '-d', '--name', name, '--label', 'opd=' + run.name, '--gpus', 'device=' + o['rollout_gpu'],
            '--ipc=host', '--ulimit', 'memlock=-1', '--network', NETWORK, '-v', f'{o["teacher_model"]}:/model:ro',
            '-v', f'{run / "sglang-cache"}:/root/.cache', '-e', 'HF_HUB_OFFLINE=1',
            '-e', 'SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1', '-e', 'SGLANG_LOGPROB_CHUNK_SIZE=512',
            SGLANG_IMAGE, 'sglang', 'serve', '--model-path', '/model', '--served-model-name', 'Inkling-2-Mini',
            '--tp', '1', '--ep', '1', '--attention-backend', 'fa4', '--dtype', 'bfloat16', '--page-size', '128',
            # Scoring only: no speculative decoding, and room for prompts that tokenize longer than the student's.
            '--context-length', str(o['teacher_context']), '--max-running-requests', str(2 + chat),
            # --teacher-generate, --corrections: these talk to the chat API (scoring uses /generate).
            *(['--grammar-backend', 'xgrammar', '--reasoning-parser', 'inkling', '--tool-call-parser', 'inkling2']
              if chat else []),
            # Started for every wave: skipping graph capture and warm-up brings startup from 3 minutes to
            # about 20 s, with the same scoring speed (measured).
            '--disable-prefill-cuda-graph', '--skip-server-warmup',
            # --teacher-generate: the resident teacher also decodes (measured without graphs: ~40 tokens/s for
            # 5 requests, GPU ~21%); graphs are captured once per process.
            *(['--cuda-graph-max-bs-decode', str(2 + chat)] if chat else ['--disable-decode-cuda-graph']),
            # --resident 1: the teacher stays up and hands the card back between waves (release 10 s, resume
            # 4 s, the same log-probabilities; a fresh start takes about 2 minutes, measured).
            *(['--enable-memory-saver', '--enable-weights-cpu-backup', '--admin-api-key', ADMIN_KEY]
              if o['resident'] else []),
            '--host', '0.0.0.0', '--port', '30000']


ADMIN_KEY = 'opd-local'  # Only for the teacher's memory release/resume calls, inside the docker network.


def admin(url, body=None):
    request = Request(url, data=json.dumps(body or {}).encode(), method='POST', headers={'Content-Type': 'application/json',
                                                                'Authorization': 'Bearer ' + ADMIN_KEY})
    with urlopen(request, timeout=600) as response:
        response.read()


def student_command(o, name, run, adapter):
    return ['docker', 'run', '-d', '--name', name, '--label', 'opd=' + run.name, '--gpus', 'device=' + o['rollout_gpu'],
            '--ipc=host', '--network', NETWORK, '-v', f'{STUDENT_DIR}:/model:ro', '-v', f'{run / "adapters"}:/adapters:ro',
            '-v', f'{run / "vllm-cache"}:/root/.cache', '-e', 'HF_HUB_OFFLINE=1', '-e', 'VLLM_NO_USAGE_STATS=1',
            '-e', 'CUDA_VISIBLE_DEVICES=0',  # The image defaults to none: it is also the CPU-only actor image.
            '-e', 'VLLM_ALLOW_RUNTIME_LORA_UPDATING=True', '-e', 'VLLM_SERVER_DEV_MODE=1',
            '--entrypoint', '/usr/bin/python3', VLLM_IMAGE, '-m', 'vllm.entrypoints.cli.main', 'serve', '/model',
            '--served-model-name', 'gemma-4-e4b-base', '--host', '0.0.0.0', '--port', '8000', '--dtype', 'bfloat16',
            # The KV cache size is given explicitly; the fraction then only gates startup.
            '--max-model-len', '32768', '--gpu-memory-utilization', '0.4',
            '--kv-cache-memory-bytes', str(int(o['student_kv_gib'] * 2**30)), '--language-model-only',
            '--max-num-seqs', str(o['wave_groups'] * o['group_size']), '--enable-prefix-caching',
            # Neutral sampling defaults (not the checkpoint's top-k 64 / top-p 0.95); log-probabilities are
            # those of the unmodified distribution.
            '--generation-config', 'vllm', '--logprobs-mode', 'raw_logprobs',
            '--enable-auto-tool-choice', '--tool-call-parser', 'gemma4', '--reasoning-parser', 'gemma4',
            '--enable-lora', '--max-loras', '1', '--max-lora-rank', '32', '--enable-sleep-mode',
            '--lora-modules', f'{STUDENT}=/adapters/{adapter}']


def actor_config(o, cpus, student):
    sys.path.insert(0, str(ADK))
    from local_settings import DEFAULTS as HOST
    tasks = map(json.loads, (ROOT / 'data/tasks.jsonl').read_text().splitlines())
    libraries = sorted({row['repo'].split('/')[-1].lower().replace('-', '_') for row in tasks})
    # --lmbda 0: rollouts are a measurement, sampled as the evaluation samples (Gemma's recommended top-p 0.95,
    # top-k 64). Otherwise they are on-policy training data and must come from the unmodified distribution.
    measure = o['lmbda'] == 0
    extra = dict(logprobs=True, top_logprobs=0, return_token_ids=True, top_k=64 if measure else -1, min_p=0.0,
                 repetition_penalty=1.0)
    if not o['thinking_budget']:
        extra['chat_template_kwargs'] = dict(enable_thinking=False)
    return HOST | dict(
        repository_root=str(ROOT), model=STUDENT, model_dir=str(STUDENT_DIR), agent_profile='pi',
        builtin_submission=True, submission_dir='/submission-source', task_minutes=o['task_minutes'],
        max_tool_calls=o['max_tool_calls'], max_output_tokens=o['max_output_tokens'],
        # Samples come from the unmodified student distribution: temperature 1, no truncation, no penalties.
        temperature=o['student_temperature'] if measure else 1.0, top_p=0.95 if measure else 1.0,
        thinking_budget=o['thinking_budget'],
        dynamic_output_budget=False,
        competition_settings=False, compaction_tokens=o['compaction_tokens'], context_length=32768,
        tensor_parallel=1, pipeline_parallel=1, data_parallel=1, tool_call_parser='gemma4', reasoning_parser='gemma4',
        external_server=dict(host=student, port=8000), record_logprobs=True, extra_body=extra,
        cpu_threads=len(cpus), memory_gib=o['memory_gib'], workspace_setup_slots=o['setup_slots'], isolate_actor=True,
        wheels_dir='/private-input/wheels', startup_timeout=1800, cloak_task_libraries=libraries,
        package_validation_names=['swegemma', 'adk-submission', 'adk-eval-core', 'google-adk', 'google-genai'],
        concurrent_tasks=o['wave_groups'] * o['group_size'])


def actor_command(o, name, run, cpus):
    work = run / 'actor'
    return ['docker', 'run', '-d', '--name', name, '--label', 'opd=' + run.name, '--network', NETWORK,
            '--cpuset-cpus', ','.join(map(str, cpus)), '--cpus', str(len(cpus)),
            '--memory', f"{o['memory_gib']}g", '--memory-swap', f"{o['memory_gib']}g", '--shm-size', '8g',
            '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'GEMMA_SWE_DATA_DIR=/private-input/data',
            '-e', 'GEMMA_SWE_WHEELS_DIR=/private-input/wheels', '-e', 'PYTHONDONTWRITEBYTECODE=1',
            '-e', 'TMPDIR=/kaggle/working/tmp', '-e', 'HF_HUB_OFFLINE=1',
            '-v', f'{run / "sources"}:/reproduction:ro', '-v', f'{work}:/kaggle/working',
            '-v', f'{ROOT / "data"}:/private-input/data:ro', '-v', f'{ROOT / "data/wheels"}:/private-input/wheels:ro',
            '-v', f'{run / "submission-source"}:/submission-source:ro',
            '--entrypoint', '/opt/adk/bin/python', o['actor_image'], '/reproduction/single_gpu_runtime.py', 'serve']


def identity(o):
    """What a resumed run must still be training and scoring with."""
    files = {}
    for directory in (STUDENT_DIR, Path(o['teacher_model'])):
        for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
                     'generation_config.json', 'hf_quant_config.json', 'download_provenance.json'):
            if (directory / name).is_file():
                files[f'{directory.name}/{name}'] = sha(directory / name)
        files[f'{directory.name}/weights_bytes'] = sum(p.stat().st_size for p in directory.glob('*.safetensors'))
    images = {image: call(['docker', 'image', 'inspect', '-f', '{{.Id}}', image])
              for image in (VLLM_IMAGE, SGLANG_IMAGE, o['actor_image'])}
    return dict(files=files, images=images)


def episode(run, actor, task, key, seconds, settings=None):
    """One student attempt, through verification. Returns its result row."""
    directory = run / 'actor/episodes' / key
    directory.mkdir(parents=True)
    if settings:  # fork_worker.py merges these into the harness settings for this episode only.
        (directory / 'config_override.json').write_text(json.dumps(settings))
    began = time.monotonic()
    command = ['docker', 'exec', actor, '/opt/adk/bin/python', '/reproduction/fork_worker.py', 'task',
               '--instance', task, '--episode-key', key, '--seconds', str(seconds)]
    try:
        with (directory / 'cli_stderr.log').open('w') as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=seconds + 60).returncode
    except subprocess.TimeoutExpired:
        code = 124
    result = directory / 'result.json'
    row = json.loads(result.read_text()) if result.exists() else dict(status='no_result')
    return dict(episode_key=key, instance_id=task, status=row.get('status'), worker_exit_code=code,
                resolved=(row.get('verification') or {}).get('resolved'),
                max_tool_calls=(settings or {}).get('max_tool_calls'), repeat_stop=(directory / 'repeat_stop.json').exists(),
                tool_calls=(row.get('official_result') or {}).get('tool_calls'),
                error=str((row.get('official_result') or {}).get('error_message') or '')[:300],
                elapsed_seconds=time.monotonic() - began, finished_utc=now())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('start', 'resume', 'create'))
    parser.add_argument('--run', type=Path, required=True, help='Run directory on the artifact disk')
    parser.add_argument('--max-updates', type=int, help='Stop when this many updates exist in total (default: never)')
    for key, value in DEFAULTS.items():
        flag = '--' + key.replace('_', '-')
        if key == 'trainer_arg':
            parser.add_argument(flag, action='append')
        else:
            parser.add_argument(flag, type=type(value) if value is not None else str)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ARTIFACTS):
        parser.error('Store runs on the artifact disk')
    given = {k: v for k, v in vars(args).items() if k in DEFAULTS and v is not None}
    if args.mode in ('start', 'create'):
        if (run / 'config.json').exists():
            parser.error('This run exists; use resume')
        o = DEFAULTS | given
        run.mkdir(parents=True, exist_ok=True)
    else:
        o = DEFAULTS | json.loads((run / 'config.json').read_text()) | given  # Options added later get defaults.
    if not (o['student_server'] and o['teacher_server']) and not o['rollout_gpu']:
        parser.error('Give --rollout-gpu (a GPU UUID) or both --student-server and --teacher-server')
    if o['teacher_generate'] and not (o['task_source'] and (o['resident'] or o['teacher_server'])):
        parser.error('--teacher-generate needs --task-source and a resident or external teacher')
    if EXCLUDED_GPU in (o['learner_gpu'], o['rollout_gpu']):
        parser.error('That GPU is excluded')
    lock = (run / 'run.lock').open('a')  # One process per run: the service and a manual resume exclude each other.
    try:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another process is running this run')
    write(run / 'config.json', o)
    if args.mode == 'create':
        return
    fresh = not (run / 'checkpoints/latest').exists()  # A created run starts on its first resume.
    for name in call(['docker', 'ps', '-a', '-q', '--filter', f'label=opd={run.name}']).split():
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=120)  # Left by an earlier process.

    sys.path.insert(0, str(HERE))
    from transformers import AutoTokenizer
    from records import build_episode, episode_reward, reweight, hindsight_submit
    from teacher import Teacher
    from external import (CurriculumSampler, ExternalTasks, MasterySampler, GrowingSampler, OrderedSampler, patch_saved_states, preflight, read_order, read_rows,
                          runtime_skip, warn)
    from task_env.common import RUNTIME, STATUS, pinned

    for name in ('adapters', 'groups', 'checkpoints', 'actor/episodes', 'actor/tmp', 'actor/cache', 'sources'):
        (run / name).mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        shutil.copyfile(ADK / name, run / 'sources' / name)
    shutil.rmtree(run / 'sources/profiles', ignore_errors=True)
    shutil.copytree(ADK / 'profiles', run / 'sources/profiles')
    external = None
    if o['task_source']:
        shutil.rmtree(run / 'sources/task_env', ignore_errors=True)
        shutil.copytree(HERE / 'task_env', run / 'sources/task_env', ignore=shutil.ignore_patterns('__pycache__'))
        external = ExternalTasks(o['task_source'], o['task_status'] or STATUS, o['task_runtime'] or RUNTIME)
    orders = [read_order(path) for path in (o['train_order'], o['train_order_2']) if path]
    order_rows = read_rows(o['train_order']) if o['curriculum'] else {}  # Stages and repos; refreshed in place.
    current = identity(o)
    if not fresh and current['files'] != json.loads((run / 'identity.json').read_text())['files']:
        raise SystemExit('Model, tokenizer or template files changed since this run started')
    write(run / 'identity.json', current)
    launch = dict(started_utc=now(), mode=args.mode, options=o,
                  opd_source_sha256={str(p.relative_to(HERE)): sha(p)
                                     for p in sorted(HERE.glob('*.py')) + sorted(HERE.glob('task_env/*.py'))},
                  harness_source_sha256={name: sha(ADK / name) for name in SOURCES})

    tag = str(os.getpid())
    student = o['student_server'] or f'opd-student-{tag}'
    teacher_name = o['teacher_server'] or f'opd-teacher-{tag}'
    actor = f'opd-actors-{tag}'
    owned = [actor] + [name for name, given_name in ((student, o['student_server']), (teacher_name, o['teacher_server']))
                       if not given_name]
    cpus = sorted(os.sched_getaffinity(0))[o['cpu_start']:o['cpu_start'] + o['cpu_count']]
    config = actor_config(o, cpus, student)
    submission = run / 'submission-source'
    shutil.rmtree(submission, ignore_errors=True)
    from agent_profiles import write_mini_submission
    write_mini_submission(submission, config, 'pi')
    if o['system_prompt']:
        shutil.copyfile(o['system_prompt'], submission / 'prompts/system.md')
    if o['overlay_dir']:
        shutil.copytree(o['overlay_dir'], submission, dirs_exist_ok=True)
    write(run / 'actor/config.json', config)
    teacher_config = teacher_layout = None
    if o['teacher_generate']:  # The teacher's own harness: its model name, parsers and sampling (as inkling_rollouts.py).
        teacher_config = config | dict(
            model='Inkling-2-Mini', model_dir=o['teacher_model'], tool_call_parser='inkling2', reasoning_parser='inkling',
            external_server=dict(host=teacher_name, port=30000), temperature=None, top_p=None, thinking_budget=None,
            extra_body=dict(chat_template_kwargs=dict(reasoning_effort=o['reasoning_effort']), logprobs=True,
                            top_logprobs=0),
            task_minutes=o['teacher_task_minutes'], max_tool_calls=o['max_tool_calls'], max_output_tokens=8192)
        teacher_layout = ExternalTasks.layout(run) | dict(submission=run / 'submission-teacher', actor_prefix='opd-tgen')
        shutil.rmtree(teacher_layout['submission'], ignore_errors=True)
        write_mini_submission(teacher_layout['submission'], teacher_config, 'pi')
        if o['teacher_overlay']:
            shutil.copytree(o['teacher_overlay'], teacher_layout['submission'], dirs_exist_ok=True)
        launch['teacher_agent_yaml'] = (teacher_layout['submission'] / 'agent.yaml').read_text()
    launch['agent_yaml'] = (submission / 'agent.yaml').read_text()
    launch['system_prompt_sha256'] = sha(submission / 'prompts/system.md')
    for stale in ('fork.sock', 'fork_ready.json', 'server-ready.json', 'submission.zip'):
        with contextlib.suppress(FileNotFoundError):
            (run / 'actor' / stale).unlink()

    stop = dict(requested=False)
    def on_signal(signum, frame):
        print(json.dumps(dict(stop_signal=signum, utc=time.strftime('%H:%M:%S', time.gmtime()))), flush=True)
        if stop['requested']:
            raise KeyboardInterrupt
        stop['requested'] = True
        print('Stopping after the current update and the wave being collected (up to --task-minutes); '
              'signal again to abort now.', flush=True)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    gpus = [gpu for gpu in (o['learner_gpu'], len(owned) > 1 and o['rollout_gpu']) if gpu]
    owners = call(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader']) if gpus else ''
    if any(gpu in owners for gpu in gpus):
        raise SystemExit('A selected GPU has a live compute owner')
    spec = importlib.util.spec_from_file_location('uuid_lease_launcher', ROOT / 'benchmarks/training_perf/run.py')
    launcher = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    spec.loader.exec_module(launcher)
    def queue_status(stage):
        with (run / f'gpu-queue-{stage}-{tag}.json').open('w') as stream:
            subprocess.run([sys.executable, str(ROOT / 'benchmarks/training_perf/gpu_queue.py'), 'status'],
                           stdout=stream, stderr=subprocess.STDOUT, timeout=60)
    with contextlib.suppress(subprocess.CalledProcessError):
        call(['docker', 'network', 'create', '--internal', NETWORK])
    if o['extra_network'] == 'opd-blackhole':  # Room for 1000 actors (train-blackhole has 64 addresses).
        with contextlib.suppress(subprocess.CalledProcessError):
            call(['docker', 'network', 'create', '--internal', '--subnet', '10.254.0.0/22', '--gateway',
                  '10.254.3.254', 'opd-blackhole'])

    trainer, grading, state = None, [], dict(update=-1)
    wave_size = o['wave_groups'] * o['group_size']
    grader = ThreadPoolExecutor(max_workers=4 * wave_size)
    # Collected groups not yet trained, oldest first; the one being trained stays in until its adapter is out.
    waiting, cond, shared = [], threading.Condition(), dict(error=None, done=False)
    with (launcher.gpu_leases(ROOT / 'grpo_workstation_lab/orchestration', gpus) if gpus else contextlib.nullcontext()), \
            (run / 'trainer.log').open('a') as trainer_log:
        try:
            queue_status('admission')
            # Learner first: it reports the update to continue from and writes the adapter the server loads.
            latest = run / 'checkpoints/latest'
            command =['uv', 'run', '--offline', '--no-project', '--python', str(ROOT / 'benchmarks/.venv/bin/python'),
                       'python', str(HERE / 'trainer.py'), '--work', str(run / 'trainer-work'), '--lr', str(o['lr']),
                       '--pack-tokens', str(o['pack_tokens']), '--batch-tokens', str(o['batch_tokens'])] + (
                           ['--ppo-clip'] if o['ppo_clip'] else []) + (['--lmbda', str(o['lmbda'])] if o['lmbda'] < 1 else []) + (
                               ['--advantage-clip', str(o['advantage_clip'])] if o['advantage_clip'] else []) + (
                                   ['--off-coefficient', str(o['corrections_weight'])] if o['corrections'] else []) + (
                               ['--lmbda-always'] if o['teacher_weight'] > 0 or o['own_weight'] > 0 else [])
            helper_command = list(command)
            if not fresh:
                command += ['--resume', str(latest.resolve())]
            elif o['init_adapter']:
                command += ['--init-adapter', o['init_adapter']]
            old = ARTIFACTS / 'e4b_compaction_sft_20261106'
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=o['learner_gpu'] or '', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                       PYTHONPATH=f'{old}/tensorboard-deps:{old}/deps:{ARTIFACTS}/e4b_distillation_20261106/deps',
                       HF_HOME=str(run / 'trainer-work/huggingface'), UNSLOTH_COMPILE_LOCATION=str(run / 'trainer-work/unsloth'),
                       UNSLOTH_DISABLE_STATISTICS='1', TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled',
                       UV_CACHE_DIR='/tmp/e4b-audit-uv-cache', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
            (run / 'trainer-work').mkdir(exist_ok=True)
            trainer = Trainer(command + (o['trainer_arg'] or []), env, trainer_log)
            # --helper 1: a second learner on the rollout GPU while its servers sleep takes part of each update.
            helper_command[helper_command.index('--work') + 1] = str(run / 'trainer-work-helper')
            helper_command += o['trainer_arg'] or []
            helper_env = dict(env, CUDA_VISIBLE_DEVICES=o['rollout_gpu'] or '',
                              UNSLOTH_COMPILE_LOCATION=str(run / 'trainer-work-helper/unsloth'))
            helper = dict(trainer=None, booting=None, busy=False, wanted=False)
            helper_cond = threading.Condition()
            helper_part = Path('/dev/shm') / f'opd-{run.name}-{os.getpid()}-helper.pt'
            use_helper = not o['teacher_generate'] and (o['helper'] == 2 or bool(  # 2: also with external servers
                o['helper'] and o['rollout_gpu'] and not o['student_server'] and not o['teacher_server']))  # (CPU test).
            # The rollout GPU's spare time goes to either the helper learner or teacher generation (both need the card).

            def helper_start():
                """The rollout GPU is free (servers asleep): start the helper learner in the background."""
                if not use_helper:
                    return
                with helper_cond:
                    helper['wanted'] = False
                    if helper['trainer'] is not None or helper['booting'] is not None:
                        return
                    booting = helper['booting'] = Trainer(helper_command, helper_env, trainer_log, wait=False)
                def boot():
                    try:
                        booting.ready = booting.read()
                    except Exception as error:  # Killed by helper_stop, or failed: the main learner works alone.
                        booting.close()
                        print(json.dumps(dict(helper_exited=repr(error)[:300])), flush=True)
                        booting.ready = None
                    with helper_cond:
                        helper['booting'] = None
                        if booting.ready is not None and not helper['wanted']:
                            helper['trainer'] = booting
                        elif booting.ready is not None:
                            booting.close()
                        helper_cond.notify_all()
                threading.Thread(target=boot, daemon=True).start()

            def helper_stop():
                """The rollout GPU is needed: wait for the helper's part of the current update, then end it."""
                with helper_cond:
                    helper['wanted'] = True
                    if helper['booting'] is not None:
                        helper['booting'].kill()
                    while helper['busy'] or helper['booting'] is not None:
                        helper_cond.wait(1)
                    ended, helper['trainer'] = helper['trainer'], None
                if ended is not None:
                    ended.close()

            def helper_lease():
                with helper_cond:
                    if helper['trainer'] is None or helper['wanted'] or helper['trainer'].process.poll() is not None:
                        return None
                    helper['busy'] = True
                    return helper['trainer']

            def helper_return(failed=None):
                with helper_cond:
                    ended = None
                    if failed is not None:
                        print(json.dumps(dict(helper_failed=repr(failed)[:300])), flush=True)
                        ended, helper['trainer'] = helper['trainer'], None
                    helper['busy'] = False
                    helper_cond.notify_all()
                if ended is not None:
                    ended.close()

            def split(paths, share):
                """Episode files for the main learner and the helper, balanced by size (work grows with tokens)."""
                mine, theirs, load = [], [], [0., 0.]
                for path in sorted(paths, key=lambda p: -os.path.getsize(p)):
                    size = os.path.getsize(path)
                    side = 0 if load[0] / (1 - share) <= load[1] / share else 1
                    (mine, theirs)[side].append(path)
                    load[side] += size
                return mine, theirs

            (run / 'trainer-work-helper').mkdir(exist_ok=True)

            def roll_back(best):
                """--brake: weights and optimizer of the newest kept checkpoint at or before policy `best`, at half the
                learning rate, published as a new update; groups sampled before it are discarded."""
                kept = sorted(int(p.name.split('-')[1]) for p in (run / 'checkpoints').glob('update-*')
                              if not (p / 'transient').exists())
                choice = max([u for u in kept if u <= best], default=kept[0])
                lr = max(o['brake_min_lr'], o['lr'] / 2)
                trainer('rollback', path=str(run / 'checkpoints' / f'update-{choice:06d}'), lr=lr)
                o['lr'] = lr
                write(run / 'config.json', o)
                state['update'] += 1
                state['brake_floor'] = state['update']
                write_adapter()
                save()
                with cond:
                    published['update'] = shared['brake_floor'] = state['update']
                    shared['rollback'] = None
                    cond.notify_all()
                event = dict(event='rollback', utc=now(), best_policy=best, checkpoint=choice, lr=lr,
                             update=state['update'])
                append(run / 'events.jsonl', event)
                append(run / 'rollbacks.jsonl', event)
                print(json.dumps(event), flush=True)
            state = trainer.ready['extra'] or dict(update=0, sampler=None, tokens=0, episodes=0)
            state.setdefault('group', state['update'])  # Groups consumed; ahead of `update` after a skipped step.
            base_pool = load_pool(o)
            held_out = set(json.loads((ARTIFACTS / 'training_env_20261123/prompt_split.json').read_text())['held_out'])
            grown = dict(usable=[], logged=set(), stamp=None)

            def check_order(log=True):
                """Every task of the order is checked; what cannot run is named in skipped.jsonl once. With --grow,
                tasks still being validated are not skips: they join when their status row turns ok."""
                here = external.present() if external else set()
                usable, skipped, missing = preflight(
                    [t for order in orders for t in order], set(base_pool), external.rows if external else {},
                    external.status if external else {}, external.source if external else '', here.__contains__,
                    held_out=held_out - set(base_pool), archives=external.archives if external else None)
                if o['grow']:
                    skipped = [r for r in skipped if r['reason'] not in ('no_validation_status',
                                                                         'not_in_pool_or_task_source')]
                new = [r for r in skipped if r['instance_id'] not in grown['logged']]
                for row in new:
                    append(run / 'skipped.jsonl', row)
                grown['logged'] |= {r['instance_id'] for r in new}
                if log:
                    warn(new)
                added = len(set(usable) - set(grown['usable']))
                dropped = len(set(grown['usable']) - set(usable))
                grown['usable'] = usable
                print(json.dumps(dict(preflight=dict(order=sum(map(len, orders)), usable=len(usable), added=added,
                                                     dropped=dropped, skipped=len(new), images_to_load=len(missing)))),
                      flush=True)

            def order_stamp():
                return tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in
                             (Path(path) for path in (o['train_order'], o['train_order_2']) if path))

            def refresh_pool():
                """--grow: before each group is drawn, newly validated tasks (status, task rows, archives, order
                files; all append-only) join and tasks whose status turned not-ok leave. Cheap when nothing changed."""
                changed = external.refresh() if external else False
                stamp = order_stamp()
                if stamp != grown['stamp']:
                    orders[:] = [read_order(path) for path in (o['train_order'], o['train_order_2']) if path]
                    if o['curriculum']:
                        order_rows.clear()
                        order_rows.update(read_rows(o['train_order']))
                    grown['stamp'], changed = stamp, True
                if changed:
                    check_order()
            if orders:
                grown['stamp'] = order_stamp()
                check_order()
                while o['grow'] and not grown['usable'] and not stop['requested']:
                    time.sleep(60)  # Nothing validated yet: wait for the validator.
                    refresh_pool()
                if not grown['usable']:
                    raise SystemExit('No task of the training order can run')
                kind = ('mastery' if o['curriculum'] == 2 else 'curriculum' if o['curriculum']
                        else 'grow' if o['grow'] else 'ordered')
                saved = state['sampler'] if (state['sampler'] or {}).get('kind') == kind else None
                if state['sampler'] and saved is None:
                    print(f'WARNING: the saved sampler state is not a {kind} one; the order starts at its beginning',
                          flush=True)
                if o['curriculum'] == 2:
                    sampler = MasterySampler(orders, saved, o['mastery_width'], o['mastery_review'],
                                             o['mastery_holdout_slots'], o['mastery_master'], o['mastery_park'])
                elif o['curriculum']:
                    sampler = CurriculumSampler(orders, order_rows, saved, o['curriculum_window'],
                                                o['curriculum_promote'], o['curriculum_share'])
                else:
                    sampler = GrowingSampler(orders, saved) if o['grow'] else OrderedSampler(orders, saved)
            else:
                sampler = Sampler(o['seed'], state['sampler'])

            def training_pool():
                if orders:
                    return grown['usable']
                return load_pool(o) + sorted(external.ok() - set(base_pool) if external else [])
            launch.update(trainer=trainer.ready, resumed_update=state['update'], fresh=fresh)
            append(run / 'launches.jsonl', launch)
            sys.path.append(str(TENSORBOARD_DEPS))
            from torch.utils.tensorboard import SummaryWriter
            board = SummaryWriter(str(run.parent / 'tensorboard' / run.name), flush_secs=30)
            def scalars(prefix, values, step):
                for key, value in values.items():
                    if isinstance(value, dict):
                        scalars(f'{prefix}_{key}', value, step)
                    elif isinstance(value, (int, float)) and not isinstance(value, bool):
                        board.add_scalar(f'{prefix}/{key}', value, step)

            def adapter_name(update):
                return f'v{update:06d}'
            def write_adapter():
                """The learner's current weights, where the student server can load them."""
                path = run / 'adapters' / adapter_name(state['update'])
                shutil.rmtree(path, ignore_errors=True)
                trainer('adapter', path=str(path))
            def serve(update):
                """Make the server sample from the adapter of this update, and prove which file it holds."""
                name = adapter_name(update)
                if not running(student):
                    if o['student_server']:
                        raise RuntimeError(f'{student} is not running')
                    subprocess.run(['docker', 'rm', '-f', student], capture_output=True)
                    while not o['teacher_server'] and not running(teacher_name) and o['rollout_gpu'] in call(
                            ['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader']):
                        time.sleep(1)  # The teacher has left the card.
                    call(student_command(o, student, run, name))
                    wait_http(address(student, 8000) + '/v1/models', student, 1800)
                url = address(student, 8000)
                if http(url + '/is_sleeping')['is_sleeping']:
                    http(url + '/wake_up', {})
                # Unload, then load: vLLM 0.30.0's in-place reload (`load_inplace`) leaves the server about
                # seven times slower (19 instead of 141 tokens/s per stream, measured) until the adapter is reloaded.
                with contextlib.suppress(OSError):  # Nothing loaded yet; a failed unload makes the load below fail.
                    http(url + '/v1/unload_lora_adapter', dict(lora_name=STUDENT))
                http(url + '/v1/load_lora_adapter', dict(lora_name=STUDENT, lora_path=f'/adapters/{name}'))
                http(url + '/reset_prefix_cache', {})  # Cached states were computed with the previous adapter.
                served = {m['id']: m.get('root') for m in http(url + '/v1/models')['data']}
                if served.get(STUDENT) != f'/adapters/{name}':
                    raise RuntimeError(f'student server serves {served.get(STUDENT)}, expected {name}')
                for path in (run / 'adapters').iterdir():
                    if path.name < name:
                        shutil.rmtree(path)
                return url

            def save():
                """Complete resumable checkpoint of the current update; `latest` moves only once it is whole.

                Every update is saved (about 1.5 s); one checkpoint per `--keep-minutes` stays, the others are
                replaced by the next one."""
                checkpoint = run / 'checkpoints' / f"update-{state['update']:06d}"
                if not checkpoint.exists():
                    keep = time.time() - state.get('kept_epoch', 0) >= o['keep_minutes'] * 60
                    if keep:
                        state['kept_epoch'] = time.time()
                    trainer('checkpoint', path=str(checkpoint), extra=state)
                    if not keep:
                        (checkpoint / 'transient').touch()
                    previous = latest.resolve() if latest.exists() else None
                    link = run / 'checkpoints/latest.tmp'
                    with contextlib.suppress(FileNotFoundError):
                        link.unlink()
                    link.symlink_to(checkpoint.name)
                    link.replace(latest)
                    if previous and previous != checkpoint and (previous / 'transient').exists():
                        shutil.rmtree(previous)
                return checkpoint

            save()  # A fresh run can be resumed before its first update too.
            # One line per GPU per second: utilization, memory, power. report.py joins it with the update phases.
            telemetry = subprocess.Popen(
                ['nvidia-smi', '--query-gpu=timestamp,uuid,utilization.gpu,memory.used,power.draw',
                 '--format=csv,noheader,nounits', '-l', '1'], stdout=(run / 'gpu.csv').open('a'), stderr=subprocess.DEVNULL)
            probe_paths = sorted(str(path) for path in Path(o['probe']).glob('*.json')) if o['probe'] else []
            # --lmbda < 1: off-policy teacher episodes (offpolicy.py), each once per epoch in a seeded order.
            offpolicy_rows = [json.loads(line) for line in (Path(o['offpolicy']) / 'index.jsonl').read_text().splitlines()
                              ] if o['offpolicy'] and (o['lmbda'] < 1 or o['verified_only']) else []
            live = run / 'offpolicy-live'  # --teacher-generate: this run's own teacher solves (offpolicy.py format).
            live_rows = [json.loads(line) for line in (live / 'index.jsonl').read_text().splitlines()
                         ] if (live / 'index.jsonl').exists() else []
            if o['lmbda'] < 1 or o['verified_only']:
                offpolicy_rows += live_rows
            if o['own_buffer']:  # Other runs' graded passes of the student: replayed by own_pick, never fresh.
                offpolicy_rows += [dict(json.loads(line), kind='own') for line in
                                   (Path(o['own_buffer']) / 'index.jsonl').read_text().splitlines()]
            if o['lmbda'] < 1 and not offpolicy_rows and not o['teacher_generate'] and not o['own_solves'] \
                    and not o['corrections']:
                raise SystemExit('--lmbda below 1 needs --offpolicy, a directory built by offpolicy.py')
            offpolicy_lock = threading.Lock()
            state.setdefault('offpolicy_fresh', [])  # New teacher solves, each trained once before the seeded order.
            # The state is saved with each update: episodes joined after the last one are untrained and were lost on
            # resume (r18 updates 36-38 after a power cut: no own passes, the on-policy term alone).
            state['offpolicy_fresh'] += [row['path'] for row in live_rows[state.get('live_rows', len(live_rows)):]]
            state['live_rows'] = len(live_rows)
            verified_cache = dict(rows=-1, value=({}, set()))
            weighted = o['teacher_weight'] > 0 or o['own_weight'] > 0  # Sources with their own coefficients.
            def holdout_of(task):  # A fixed share of verified tasks, by hash: never trained on.
                return int(hashlib.sha256(task.encode()).hexdigest(), 16) % 1000 < 1000 * o['mastery_holdout']
            def verified_tasks():
                """(task -> the teacher's fewest tool calls in a trusted solve, held-out tasks)."""
                with offpolicy_lock:
                    if verified_cache['rows'] == len(offpolicy_rows):
                        return verified_cache['value']
                    rows = list(offpolicy_rows)
                verified = {}
                for row in rows:
                    if row.get('kind') == 'own':  # The student's pass says nothing about the teacher.
                        continue
                    calls = row.get('teacher_tool_calls')
                    if calls is None:
                        with contextlib.suppress(OSError, ValueError, KeyError):
                            result = json.loads((Path(row['source']) / 'result.json').read_text())
                            calls = (result.get('official_result') or {}).get('tool_calls')
                        row['teacher_tool_calls'] = calls = calls or row.get('calls') or 0
                    verified[row['task']] = min(verified.get(row['task'], calls), calls)
                value = (verified, {t for t in verified if holdout_of(t)} if o['curriculum'] == 2 else set())
                with offpolicy_lock:
                    verified_cache.update(rows=len(rows), value=value)
                return value
            phases_cache = {}
            def teacher_phases(task):
                """--reward-order: the steps of the teacher's fewest-call solve of `task` ('' when none)."""
                if task not in phases_cache:
                    verified_tasks()  # Fills teacher_tool_calls on the rows.
                    with offpolicy_lock:
                        rows = [r for r in offpolicy_rows if r['task'] == task and r.get('kind') != 'own']
                    best = min(rows, key=lambda r: r.get('teacher_tool_calls') or 1e9, default=None)
                    phases_cache[task] = episode_phases(best['source']) if best else ''
                return phases_cache[task]
            patch_cache = {}
            def teacher_patch(task):
                """--hints, --reward-partial: the patch of the teacher's fewest-call solve of `task` ('' when none)."""
                if task not in patch_cache:
                    verified_tasks()
                    with offpolicy_lock:
                        rows = [r for r in offpolicy_rows if r['task'] == task and r.get('kind') != 'own']
                    best = min(rows, key=lambda r: r.get('teacher_tool_calls') or 1e9, default=None)
                    path = Path(best['source']) / 'agent.patch' if best else None
                    patch_cache[task] = path.read_text() if path and path.exists() else ''
                    source_cache[task] = Path(best['source']) if best else None
                return patch_cache[task]
            source_cache = {}
            def teacher_source(task):
                """--analyzer: the episode directory of the teacher's fewest-call solve of `task` (None when none)."""
                teacher_patch(task)
                return source_cache.get(task)
            ladder_baseline =[(int(top), float(rate)) for top, rate in
                               (pair.split(':') for pair in o['ladder_baseline'].split(','))]
            def ceiling_now():
                """--ladder-start: the most teacher tool calls a task or teacher episode may have now (None: off)."""
                if not o['ladder_start']:
                    return None
                return ladder_ceiling(verified_tasks()[0].values(),
                                      max(state.get('ladder', o['ladder_start']), o['group_size']))
            def trainable():
                """Teacher-solved tasks the student is given now (task -> the teacher's fewest tool calls)."""
                verified, ceiling = verified_tasks()[0], ceiling_now()
                return verified if ceiling is None else {t: c for t, c in verified.items() if c <= ceiling}
            def ladder_step():
                """After an update: the ladder grows by --ladder-step unless the gate is closed."""
                verified, newest = verified_tasks()[0], []
                if (run / 'episodes.jsonl').exists():
                    for line in (run / 'episodes.jsonl').read_text().splitlines()[-8 * o['ladder_window']:]:
                        try:
                            row = json.loads(line)
                        except ValueError:  # A line a grader is writing.
                            continue
                        if '__g' in row.get('episode_key', '') and row.get('status') == 'complete' \
                                and row.get('instance_id') in verified:
                            newest.append((verified[row['instance_id']], row.get('resolved')))
                gate = ladder_open(newest[-o['ladder_window']:], ladder_baseline, o['ladder_gate'])
                state['ladder'] = state.get('ladder', o['ladder_start']) + (o['ladder_step'] if gate['open'] else 0)
                ceiling = ceiling_now()
                return dict(gate, size=state['ladder'], ceiling=ceiling, tasks=len(trainable()))
            def offpolicy_pick(count, tasks=()):
                """Teacher solutions of the group's own tasks first (how the teacher solved what the student just
                tried), then new teacher solves, then the seeded order; never a held-out task."""
                holdout, ceiling = verified_tasks()[1], ceiling_now()
                with offpolicy_lock:
                    uses, cap = state.setdefault('offpolicy_uses', {}), o['offpolicy_passes']
                    open_ = lambda row: row['task'] not in holdout and (not cap or uses.get(row['path'], 0) < cap) \
                        and not (weighted and row.get('kind') == 'own') and (
                            not o['teacher_max_calls'] or row.get('kind') == 'own'
                            or row.get('calls', 0) <= o['teacher_max_calls']) and (
                            ceiling is None or row.get('kind') == 'own'
                            or (row.get('teacher_tool_calls') or row.get('calls', 0)) <= ceiling)
                    usable = [row for row in offpolicy_rows if open_(row)]
                    by_task = {}
                    for row in usable:
                        by_task.setdefault(row['task'], []).append(row)
                    matched = [t for t in tasks if t in by_task] if o['lmbda'] > 0 else []  # --lmbda 0: plain epochs.
                    random.Random(f"{o['seed']}:match:{state['update']}").shuffle(matched)
                    picked = [by_task[t][state['update'] % len(by_task[t])] for t in matched[:count]]
                    fresh = [row for row in usable if row['path'] in state['offpolicy_fresh'] and row not in picked]
                    picked += fresh[:count - len(picked)]
                    used = {row['path'] for row in picked}
                    cursor = state.get('offpolicy_cursor', 0)
                    while len(picked) < count and usable and cursor - state.get('offpolicy_cursor', 0) < 4 * len(offpolicy_rows):
                        row = offpolicy_order(cursor)
                        cursor += 1
                        if open_(row) and row['path'] not in used:
                            picked.append(row)
                            used.add(row['path'])
                    if o['own_solves'] and not weighted and len(picked) < count:
                        return []  # A full batch or none: these wait for more of the student's solves.
                    state['offpolicy_fresh'] = [p for p in state['offpolicy_fresh'] if p not in used]
                    state['offpolicy_cursor'] = cursor
                    for row in picked:
                        uses[row['path']] = uses.get(row['path'], 0) + 1
                    return picked
            def own_pick(count):
                """--own-weight: the student's newest graded passes not yet trained, at most `count`; each once.
                --own-replay: the rest of `count` is earlier passes (replay_pick)."""
                holdout = verified_tasks()[1]
                with offpolicy_lock:
                    fresh = set(state['offpolicy_fresh'])
                    short = lambda row: not o['own_max_calls'] or row.get('calls', 0) <= o['own_max_calls']
                    own = [row for row in offpolicy_rows if row.get('kind') == 'own' and row['task'] not in holdout]
                    rows = [row for row in own if row['path'] in fresh]
                    picked = [row for row in rows if short(row)][-count:] if count > 0 else []
                    gone = {row['path'] for row in rows}  # Older passes left over are from a policy long replaced.
                    state['offpolicy_fresh'] = [p for p in state['offpolicy_fresh'] if p not in gone]
                    if o['own_replay'] and len(picked) < count:
                        picked += replay_pick([row for row in own if row['path'] not in fresh and short(row)],
                                              state.setdefault('own_uses', {}), o['own_replay'],
                                              count - len(picked), f"{o['seed']}:own:{state['update']}")
                    return picked
            if o['curriculum'] == 2:
                sampler.source = verified_tasks
            def offpolicy_order(position):
                epoch, at = divmod(position, len(offpolicy_rows))
                return offpolicy_rows[random.Random(f"{o['seed']}:offpolicy:{epoch}").sample(
                    range(len(offpolicy_rows)), len(offpolicy_rows))[at]]
            def probe():
                """Distance to the teacher on fixed examples that are never trained on."""
                result = trainer('probe', paths=probe_paths)
                append(run / 'probe.jsonl', dict(update=state['update'], utc=now(), **result))
                return result
            if probe_paths and not any(json.loads(line)['update'] == state['update'] for line in
                                       ((run / 'probe.jsonl').read_text().splitlines() if (run / 'probe.jsonl').exists() else [])):
                probe()
            for path in (run / 'adapters').iterdir():  # Left by an earlier process; the checkpoint holds the weights.
                shutil.rmtree(path)
            write_adapter()
            # Scored but never trained (an earlier process stopped): trained first, in order. Groups collected
            # but not scored are set aside and drawn again.
            for path in sorted((run / 'groups').glob('g??????')):
                if int(path.name[1:]) < state['group']:
                    continue
                kept = None
                if int(path.name[1:]) == state['group'] + len(waiting) and (path / 'scored.json').exists():
                    kept = json.loads((path / 'scored.json').read_text())
                    if not all(Path(row['path']).exists() for row in kept['rows'] if row.get('sequences')):
                        kept = None
                if kept is None:
                    path.rename(run / 'groups' / f'{path.name}-aborted-{time.time_ns()}')
                    continue
                waiting.append(dict(kept, directory=path))
                sampler.state = json.loads(json.dumps(kept['sampler']))
            if waiting:
                print(json.dumps(dict(resumed_scored_groups=[g['index'] for g in waiting])), flush=True)
            progress = run / 'curriculum_state.json'  # Written after every graded episode: newer than any group's.
            if o['curriculum'] and progress.exists():
                sampler.state.update(json.loads(progress.read_text()))
            # A worker that exits without a result can be an actor fault, not the task (until 2026-11-26 a warm
            # actor's fork server ended after 100 minutes): such tasks get one more try in each launch.
            bad = (sampler.state or {}).get('bad') or {}
            retried = sorted(t for t, why in bad.items() if 'without a result' in str(why))
            for task in retried:
                del bad[task]
            if retried:
                print(json.dumps(dict(retry_skipped_tasks=retried)), flush=True)
            published = dict(update=state['update'])
            # --brake: graded episodes per policy (rebuilt from the records, so a restart keeps the baseline).
            policy_of, tallies = {}, {}
            shared['brake_floor'], shared['rollback'] = state.get('brake_floor', 0), None
            for path in (run / 'groups').glob('*/group.json'):
                if not path.read_text().strip():
                    continue  # A power cut left the file of the group being drawn empty (r14).
                made = json.loads(path.read_text())
                stage = ((made.get('sampler_before') or {}).get('stage')) or 0
                for key in made['episode_keys'].values():
                    policy_of[key] = (made['policy_update'], stage)
            if (run / 'episodes.jsonl').exists():
                for line in (run / 'episodes.jsonl').read_text().splitlines():
                    row = json.loads(line)
                    if row['episode_key'] in policy_of and row.get('status') not in ('env_error', 'infra_error'):
                        policy, stage = policy_of[row['episode_key']]
                        tally = tallies.setdefault(policy, [0, 0, stage])
                        tally[0] += 1
                        tally[1] += bool(row['resolved'])
            serve(state['update'])
            call(actor_command(o, actor, run, cpus))
            if o['extra_network']:
                call(['docker', 'network', 'connect', o['extra_network'], actor])
            deadline = time.monotonic() + 1800
            while not (run / 'actor/server-ready.json').exists():
                if not running(actor) or time.monotonic() > deadline:
                    raise RuntimeError('actor container did not become ready')
                time.sleep(2)
            capacity = 4 * wave_size  # Rollouts of this wave plus verifiers still finishing from earlier ones.
            forks = subprocess.Popen(['docker', 'exec', actor, '/opt/adk/bin/python', '/reproduction/fork_worker.py',
                                      'serve', '--capacity', str(capacity), '--seconds', str(30 * 24 * 3600)],
                                     stdout=(run / 'fork_server.log').open('a'), stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 180
            while not (run / 'actor/fork_ready.json').exists():
                if forks.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('ADK preload failed')
                time.sleep(.2)

            def budget_for(task):
                """--budget-teacher-factor: the student gets F times the tool calls the teacher needed for this task."""
                teacher_calls = verified_tasks()[0].get(task)
                if not o['budget_teacher_factor'] or teacher_calls is None:
                    return None
                return min(o['max_tool_calls'], max(o['budget_floor'], math.ceil(o['budget_teacher_factor'] * teacher_calls)))
            def call_budget(policy, task=None):
                """Harness settings of a training episode of adapter `policy`: a tool-call budget that starts small and
                grows, so episodes stay short while the student learns to finish, and the repeated-call stop."""
                settings = {}
                if o['budget_start']:
                    settings['max_tool_calls'] = min(o['max_tool_calls'],
                                                     int(o['budget_start'] + o['budget_growth'] * policy))
                if task is not None and budget_for(task) is not None:
                    settings['max_tool_calls'] = budget_for(task)
                if o['stop_repeats']:
                    settings['max_repeated_calls'] = o['stop_repeats']
                level = state.get('hint_levels', {}).get(task, 0) if o['hints'] and task is not None else 0
                hint = task_hint(teacher_patch(task), level, state.get('hint_skills', {}).get(task, '')) if level else ''
                if hint:  # The harness (runtime.evaluate) adds it to this episode's task statement.
                    settings.update(task_hint=hint, hint_level=level)
                return settings or None

            def attempt(task, key, seconds, budget=None):
                try:
                    if external is not None and task in external.rows and task not in base_pool:
                        return external.episode(run, o, task, key, seconds, config, cpus, NETWORK, o['extra_network'],
                                                lambda name: episode(run, name, task, key, seconds, budget), running)
                    return episode(run, actor, task, key, seconds, budget)
                except Exception as error:  # A machine hiccup (docker timeout) loses this attempt, not the run.
                    return dict(episode_key=key, instance_id=task, status='infra_error', resolved=False,
                                error=repr(error)[:2000])

            def prefetch():
                """Load images of the next external tasks of the order (from their archives) before they are drawn;
                images this run loaded and no longer needs are removed again."""
                def load(task):
                    if not stop['requested']:
                        external.ensure_image(task, o['image_floor_gib'])
                while not stop['requested']:
                    with contextlib.suppress(Exception):
                        upcoming = sampler.peek(set(training_pool()), 4 * wave_size) + list(external.warmed)
                        external.evict(set(upcoming))
                        here = external.present()
                        todo = [t for t in upcoming if t in external.rows and t not in base_pool
                                and pinned(external.status[t]) not in here]
                        # Two loads at a time: enough to stay ahead of the waves (which draw only tasks whose image
                        # is here) without the disk stalls that many parallel loads caused.
                        with ThreadPoolExecutor(2) as loads:
                            list(loads.map(load, todo))
                    time.sleep(30)
            def warmer():
                """Start the actors of the next wave's external tasks while the current wave runs, so their attempts
                begin at once (an actor takes 45 s to 3 minutes to come up)."""
                seconds = int((o['task_minutes'] + 30) * 60)
                with ThreadPoolExecutor(4) as starts:
                    while not stop['requested']:
                        with contextlib.suppress(Exception):
                            # The next wave draws from this same ready set (an image loaded meanwhile could
                            # otherwise come first in the order and take the place of a warmed task).
                            key = json.dumps(sampler.state, sort_keys=True)
                            if shared.get('plan', ('',))[0] != key:
                                shared['plan'] = (key, external.ready(training_pool(), set(base_pool)))
                            pool = set(shared['plan'][1])
                            if o['verified_only']:
                                pool &= set(trainable())
                            nxt = [t for t in sampler.peek(pool, wave_size) if t in external.rows and t not in base_pool]
                            external.cool(set(nxt))
                            for task in nxt:
                                starts.submit(external.warm, run, o, task, seconds, config, cpus, NETWORK,
                                              o['extra_network'], running)
                        time.sleep(10)
            if external is not None and orders:
                threading.Thread(target=prefetch, daemon=True).start()
                threading.Thread(target=warmer, daemon=True).start()

            student_tokenizer = AutoTokenizer.from_pretrained(str(STUDENT_DIR))
            teacher_tokenizer = AutoTokenizer.from_pretrained(o['teacher_model'])

            # --teacher-generate: teacher episodes whose model calls go to the resident teacher while the rollout GPU
            # would otherwise wait. The gate opens after a wave's scoring and closes before the next wave or an
            # evaluation: running episodes are paused (docker pause), the teacher drains and hands the card back.
            gen = dict(open=False, awake=False, live=set(), running={}, attempts={}, solved=set(), student=None)
            gen_cond = threading.Condition()
            INFRA = ('env_error', 'infra_error')
            def gate_open(awake):
                with gen_cond:
                    gen['open'], gen['awake'] = True, awake  # awake: resident, its memory is to be released again.
                    for name in gen['live']:
                        subprocess.run(['docker', 'unpause', name], capture_output=True, timeout=120)
                    gen_cond.notify_all()
            def gate_close():
                """Pause the generating episodes, let the teacher finish their requests, release its memory."""
                with gen_cond:
                    gen['open'] = False
                    for name in gen['live']:
                        subprocess.run(['docker', 'pause', name], capture_output=True, timeout=120)
                if not gen['awake']:
                    return
                url, began = address(teacher_name, 30000), time.monotonic()
                while running(teacher_name):
                    try:
                        admin(url + '/release_memory_occupation')  # Refused while requests are running.
                        break
                    except OSError:
                        if time.monotonic() - began > 120:  # Requests of paused episodes: their call fails.
                            with contextlib.suppress(OSError):
                                admin(url + '/abort_request', dict(abort_all=True))
                        if time.monotonic() - began > 600:
                            raise RuntimeError('the teacher did not become idle to release the rollout GPU')
                        time.sleep(2)
                gen['awake'] = False
                gen['drain_seconds'] = time.monotonic() - began

            def teacher_attempt(task, key, name, seconds):
                with gen_cond:  # Its model calls start only through an open gate.
                    while not gen['open'] and not stop['requested']:
                        gen_cond.wait(5)
                    if stop['requested']:
                        raise RuntimeError('stopping')
                    gen['live'].add(name)
                try:
                    return episode(run, name, task, key, seconds)
                finally:
                    with gen_cond:
                        gen['live'].discard(name)

            def join_supervised(task, key, built, kind='teacher'):
                """Save a built episode (offpolicy.py format) and add it to the supervised set, newest first."""
                if not built['sequences']:
                    return None
                directory = run / 'actor/episodes' / key
                live.mkdir(exist_ok=True)
                path = live / f'{key}.json'
                path.write_text(json.dumps(dict(sequences=built['sequences'], source=str(directory))))
                added = dict(path=str(path), task=task, source=str(directory), kind=kind,
                             **{k: v for k, v in built['stats'].items() if k != 'excluded'})
                append(live / 'index.jsonl', added)
                with offpolicy_lock:
                    offpolicy_rows.append(added)
                    state['offpolicy_fresh'].append(added['path'])
                    state['live_rows'] += 1
                return added

            def own_solved(row):
                """--own-solves: a graded pass of the student's own becomes a supervised episode, unless its task
                is held out or the trace is quarantined (the same check as for teacher episodes)."""
                from offpolicy import build_own_episode
                sys.path.insert(0, str(ADK))
                from trace_quarantine import library, trace_reasons
                task, key = row['instance_id'], row['episode_key']
                trajectory = run / 'actor/episodes' / key / 'trajectory.json'
                reasons = ['held_out'] if holdout_of(task) else trace_reasons(
                    json.loads(trajectory.read_text())['steps'], library(task))[0] if trajectory.exists() \
                    else ['trajectory_missing']
                added = None if reasons else join_supervised(task, key, build_own_episode(
                    trajectory.parent, skip_first=bool(weighted and o['skip_first_call'])), 'own')
                append(run / 'own_solves.jsonl', dict(
                    utc=now(), instance_id=task, episode_key=key, policy=policy_of.get(key, [None])[0],
                    tool_calls=row.get('tool_calls'), quarantine=reasons, added=bool(added),
                    target_tokens=added and added['target_tokens']))

            def teacher_finished(task, key, row, began):
                """Record a teacher episode; a resolved, trusted one joins the off-policy set (offpolicy.py)."""
                from offpolicy import note_ids, build_episode as build_offpolicy, read_rows as read_records
                sys.path.insert(0, str(ADK))
                from trace_quarantine import library, trace_reasons
                directory = run / 'actor/episodes' / key
                reasons, added = [], None
                if row.get('status') in INFRA:
                    gen['attempts'][task] -= 1
                if row.get('resolved'):
                    trajectory = directory / 'trajectory.json'
                    reasons = trace_reasons(json.loads(trajectory.read_text())['steps'], library(task))[0] \
                        if trajectory.exists() else ['trajectory_missing']
                if row.get('resolved') and not reasons:
                    if gen['student'] is None:  # The student's own tool declarations and template switches.
                        sample = next(p for p in sorted((run / 'actor/episodes').glob('*__g*/provider_logprobs.jsonl*')))
                        request = read_records(sample)[0]['request']
                        gen['student'] = (AutoTokenizer.from_pretrained(str(STUDENT_DIR)), request['tools'],
                                          (request['parameters'].get('extra_body') or {}).get('chat_template_kwargs') or {})
                    added = join_supervised(task, key, build_offpolicy(
                        directory, *gen['student'], thinking=bool(o['teacher_thinking']),
                        skip_first=bool(weighted and o['skip_first_call']), shell_edits=bool(o['teacher_shell_edits']),
                        **(note_ids(gen['student'][0]) if o['note_free'] else {})))
                    if added:
                        gen['solved'].add(task)
                record = dict(row, utc=now(), minutes=(time.monotonic() - began) / 60, quarantine=reasons,
                              added=bool(added), target_tokens=added and added['target_tokens'])
                append(run / 'teacher_episodes.jsonl', record)
                print(json.dumps(dict(teacher_episode={k: record.get(k) for k in (
                    'instance_id', 'status', 'resolved', 'tool_calls', 'minutes', 'quarantine', 'added')})), flush=True)

            def teacher_generation():
                """Keep --teacher-generate teacher episodes going on training tasks not yet solved by the teacher:
                first the tasks the student draws next, then the rest of the ready pool."""
                excluded = set(json.loads(Path(o['eval_tasks']).read_text())) if o['eval_tasks'] else set()
                if (run / 'teacher_episodes.jsonl').exists():
                    for line in (run / 'teacher_episodes.jsonl').read_text().splitlines():
                        row = json.loads(line)
                        if row.get('status') not in INFRA:  # An environment fault is not an attempt of the task.
                            gen['attempts'][row['instance_id']] = gen['attempts'].get(row['instance_id'], 0) + 1
                gen['solved'] |= {row['task'] for row in offpolicy_rows}
                seconds = int(o['teacher_task_minutes'] * 60)
                count = 0
                with ThreadPoolExecutor(o['teacher_generate']) as pool:
                    while not stop['requested']:
                        try:
                            for future, task in list(gen['running'].items()):
                                if future.done():
                                    del gen['running'][future]
                            ready = [t for t in external.ready(training_pool(), set(base_pool))
                                     if t in external.rows and t not in base_pool and t not in excluded
                                     and t not in gen['solved'] and t not in gen['running'].values()
                                     and gen['attempts'].get(t, 0) < o['teacher_attempts']]
                            if o['curriculum'] == 2:  # Verify the easiest stages first, in order-file order.
                                position = {t: i for i, t in enumerate(sampler.sequence())}
                                todo = sorted(ready, key=lambda t: ((order_rows.get(t) or {}).get('stage') or 9,
                                                                    position.get(t, 1e9)))
                            else:
                                upcoming = sampler.peek(set(ready), 4 * wave_size) if ready else []
                                rest = sorted(set(ready) - set(upcoming))
                                random.Random(f"{o['seed']}:tgen:{count}").shuffle(rest)
                                todo = upcoming + rest
                            for task in todo[:o['teacher_generate'] - len(gen['running'])]:
                                count += 1
                                gen['attempts'][task] = gen['attempts'].get(task, 0) + 1
                                key = f'{task}__t{count:05d}_{time.time_ns() % 10**6:06d}'
                                def one(task=task, key=key):
                                    began = time.monotonic()
                                    try:
                                        row = external.episode(
                                            run, o, task, key, seconds, teacher_config, cpus, NETWORK, o['extra_network'],
                                            lambda name: teacher_attempt(task, key, name, seconds), running, teacher_layout)
                                    except Exception as error:
                                        row = dict(episode_key=key, instance_id=task, status='infra_error', error=repr(error)[:500])
                                    if not stop['requested']:
                                        try:
                                            teacher_finished(task, key, row, began)
                                        except Exception as error:
                                            print(json.dumps(dict(teacher_episode_error=repr(error)[:300], key=key)), flush=True)
                                gen['running'][pool.submit(one)] = task
                        except Exception as error:  # A transient fault (docker, a status file being written).
                            print(json.dumps(dict(teacher_generation_error=repr(error)[:300])), flush=True)
                        time.sleep(15)
                    with gen_cond:
                        gen_cond.notify_all()
            if o['teacher_generate'] and external is not None:
                threading.Thread(target=teacher_generation, daemon=True).start()
            def score_episode(key, group, teacher, task=None):
                began = time.monotonic()
                teacher_calls = verified_tasks()[0].get(task) if task else None
                late_after = int(o['overrun_free'] * teacher_calls) if o['late_penalty'] and teacher_calls else 0
                try:
                    built = build_episode(run / 'actor/episodes' / key, student_tokenizer, teacher, o['repeat_penalty'],
                                           o['mask_thinking'], bool(o['joint_opener']), bool(o['unsorted_args']),
                                           bool(o['skip_first_call']),
                                           tuple(filter(None, (o['free_tool_choice'] or '').split(','))),
                                           o['sample_calls'], late_after, o['late_penalty'])
                except FileNotFoundError:  # The agent never reached a model call.
                    return dict(episode_key=key, sequences=0, calls=0, excluded={'no_model_calls': 1}), None
                path = group / 'examples' / (key + '.json')
                return dict(built['stats'], episode_key=key, score_seconds=time.monotonic() - began,
                            path=str(path)), built['sequences']

            def score_group(group, teacher, futures):
                """Teacher scores of a group's episodes, then (options) equal weight per episode and the test result
                as a reward beside the teacher signal; writes the examples the learner reads."""
                holdout = verified_tasks()[1]  # Held-out attempts are graded only: no teacher scores needed.
                scored = [score_episode(key, group['directory'], teacher, base_task(task))
                          for task, key in group['keys'].items()
                          if base_task(task) not in holdout]
                rows, sequences = [r for r, _ in scored], [s for _, s in scored]
                kept = [(row, seq) for row, seq in zip(rows, sequences) if seq]
                tokens = [row['supervised_tokens'] for row, _ in kept]
                needed = o['reward_weight'] or o['fail_weight'] != 1
                outcomes = [episode_reward(futures[row['episode_key']].result()) for row, _ in kept] \
                    if needed else [0.] * len(kept)
                if o['reward_weight'] and (o['reward_calls'] or o['reward_overrun'] or o['reward_order']):
                    task_of = {key: base_task(task) for task, key in group['keys'].items()}
                    shaped = []
                    for (row, _), solved in zip(kept, outcomes):
                        task = task_of.get(row['episode_key'])
                        calls = int(futures[row['episode_key']].result().get('tool_calls') or 0)
                        teacher_calls = verified_tasks()[0].get(task)
                        reward = shaped_reward(solved, calls, teacher_calls, o['reward_calls'], o['reward_floor'])
                        if o['reward_order'] and teacher_phases(task):
                            row['phase_similarity'] = phase_similarity(
                                episode_phases(run / 'actor/episodes' / row['episode_key']), teacher_phases(task))
                        similarity = row.get('phase_similarity')
                        if o['overrun_free'] and teacher_calls:
                            # Owner, 2026-12-01: every attempt may use the full budget (as in the competition), and
                            # every attempt, solved or not, loses up to --reward-overrun in proportion to its calls past
                            # --overrun-free x the teacher's, reaching the full loss at the budget.
                            # A solve falls evenly from 1 to --reward-floor at the budget (no plateau at the floor:
                            # r27 after D1 had whole tasks of long solves all at the floor, with no signal).
                            reward += overrun_penalty(calls, teacher_calls, (1. - o['reward_floor']) if solved
                                                      else o['reward_overrun'], start=o['overrun_free'],
                                                      end=max(o['overrun_end'] or o['max_tool_calls'] / teacher_calls,
                                                              o['overrun_free'] + .01))
                        if not solved:
                            # A failure is told apart too (owner, 2026-12-01): its calls past the teacher's count
                            # (all of the 1.3x budget and the turns after it cost the full penalty) and how far its
                            # step order is from the teacher's fewest-call solve. Earlier every failure scored 0,
                            # so 85% of episodes carried no count or order signal.
                            if not o['overrun_free']:
                                reward += overrun_penalty(calls, teacher_calls, o['reward_overrun'], start=1.0,
                                                          end=o['budget_teacher_factor'] or 1.3)
                            if similarity is not None:
                                reward -= o['reward_order'] * (1. - similarity)
                            if o['reward_partial']:
                                # Owner, 2026-12-01: failures should differ as much as possible. 76% of r27's
                                # attempts ran out of calls before any edit; these tell an edit, the teacher's files
                                # and passing tests apart.
                                directory = run / 'actor/episodes' / row['episode_key']
                                read = lambda name: (directory / name).read_text(errors='replace') \
                                    if (directory / name).exists() else ''
                                row['partial_credit'] = partial_credit(
                                    read('workspace.patch') or read('agent.patch'), teacher_patch(task),
                                    read('verification_pytest.log'))
                                reward -= o['reward_partial'] * (1. - row['partial_credit'])
                        elif similarity is not None:
                            reward *= 1. - o['reward_order'] + o['reward_order'] * similarity
                        if solved:  # A solve, however long or out of order, stays above every failure.
                            reward = max(reward, o['reward_floor'])
                        shaped.append(reward)
                    rewards = shaped
                else:
                    rewards = outcomes if o['reward_weight'] else [0.] * len(kept)
                mean_tokens, mean_reward = sum(tokens) / max(len(kept), 1), sum(rewards) / max(len(kept), 1)
                # --rollouts-per-task > 1: each attempt is measured against the other attempts at the same task.
                label_of = {key: base_task(label) for label, key in group['keys'].items()}
                same = {}
                for (row, _), reward in zip(kept, rewards):
                    same.setdefault(label_of.get(row['episode_key']), []).append(reward)
                if o['hints']:  # Each task's next hint level from this group's attempts at it.
                    results = {}
                    for (row, _), solved in zip(kept, outcomes):
                        override = run / 'actor/episodes' / row['episode_key'] / 'config_override.json'
                        row['hint_level'] = json.loads(override.read_text()).get('hint_level', 0) \
                            if override.exists() else 0
                        task = label_of.get(row['episode_key'])
                        calls = int(futures[row['episode_key']].result().get('tool_calls') or 0)
                        teacher_calls = verified_tasks()[0].get(task)
                        # With --overrun-free a solve counts for the hint only within F x the teacher's calls: a
                        # task solved only slowly is helped too (owner, 2026-12-01: no wasted calls).
                        fast = bool(solved) and not (o['overrun_free'] and teacher_calls
                                                     and calls > o['overrun_free'] * teacher_calls)
                        results.setdefault(task, []).append((fast, row['episode_key'], calls, bool(solved)))
                    levels = state.setdefault('hint_levels', {})
                    visits, queue = state.setdefault('hint_visits', {}), state.setdefault('hint_queue', [])
                    for task, attempts in results.items():
                        solved = [fast for fast, *_ in attempts]
                        if task is not None and teacher_patch(task):
                            before = levels.get(task, 0)
                            levels[task] = hint_level(before, sum(solved), len(solved))
                            if o['analyzer'] and levels[task] and not any(solved) and len(solved) > 1:
                                # Fresh skills from this group's attempts (PSP re-derives them at every gated visit).
                                state.setdefault('hint_pending', {})[task] = [a[1:] for a in attempts[:2]]
                            # A task that still needs a hint comes back in the next wave (at most 6 visits), not
                            # after a pass over the whole pool; one whose hint just faded comes back once without it
                            # (owner, 2026-12-01: add hints until it solves, then go back to no hint).
                            if (levels[task] or before) and visits.get(task, 0) < 6 and task not in queue:
                                queue.append(task)
                for (row, seq), size, reward, solved in zip(kept, tokens, rewards, outcomes):
                    scale = mean_tokens / size if o['episode_weighting'] and size else 1.
                    if needed and not solved:  # --fail-weight: the teacher's view of a failed attempt counts less.
                        scale *= o['fail_weight']
                    peers = same.get(label_of.get(row['episode_key']), [])
                    baseline = sum(peers) / len(peers) if o['rollouts_per_task'] > 1 and len(peers) > 1 else mean_reward
                    bonus = o['reward_weight'] * (reward - baseline)
                    reweight(seq, scale, bonus)
                    row.update(reward=reward, reward_advantage=reward - baseline, episode_scale=scale)
                if o['hindsight']:
                    def spans_sizes(t):
                        sizes = Counter(t['token_span'])
                        return [sizes[i] for i in range(len(t['teacher_span_logp']))]
                    total = sum(t['span_weight'][span] for row, seq in kept for s in seq for t in s['turns']
                                for span in t['token_span'])  # The group's weighted tokens.
                    added = []
                    for (row, seq), solved in zip(kept, outcomes):
                        found = hindsight_submit(run / 'actor/episodes' / row['episode_key'], student_tokenizer) \
                            if solved else None
                        if found:
                            prompt, target, index = found
                            n = len(target)  # Target log-probability 0 (A = -log p), behaviour 0 (ratio clipped).
                            turn = dict(call=index, start=len(prompt), stop=len(prompt) + n, behavior_logp=[0.] * n,
                                        token_span=list(range(n)), teacher_span_logp=[0.] * n, span_weight=[1.] * n,
                                        hindsight=True)
                            bonus = o['reward_weight'] * row['reward_advantage']
                            if bonus > 0:  # Turns from that state on did not change the patch: no credit for the solve.
                                for s in seq:
                                    for t in s['turns']:
                                        if t['call'] >= index:
                                            t['teacher_span_logp'] = [x - bonus * size for x, size in zip(
                                                t['teacher_span_logp'], spans_sizes(t))]
                            seq.append(dict(input_ids=list(prompt) + list(target), turns=[turn]))
                            added.append(turn)
                            row.update(hindsight_call=index, calls_saved=int(futures[row['episode_key']].result()
                                                                             .get('tool_calls') or 0) - index)
                    for turn in added:
                        weight = o['hindsight'] * total / (len(turn['token_span']) * len(added))
                        turn['span_weight'] = [weight] * len(turn['token_span'])
                for row, seq in kept:
                    Path(row['path']).write_text(json.dumps(dict(sequences=seq)))
                return rows

            def correct_group(group, teacher):
                """--corrections: the teacher's own next turn at states of each episode of the group, as supervised
                sequences under the group's corrections/ (with the teacher's replies); statistics into group.json.
                Never for a held-out or evaluation task."""
                from offpolicy import note_ids, build_corrections
                began = time.monotonic()
                barred = verified_tasks()[1] | (set(json.loads(Path(o['eval_tasks']).read_text())) if o['eval_tasks'] else set())
                (group['directory'] / 'corrections').mkdir(exist_ok=True)
                def one(key):
                    try:
                        built = build_corrections(
                            run / 'actor/episodes' / key, student_tokenizer,
                            lambda request: teacher.complete(request, note=o['corrections_note']),
                            o['corrections_per_episode'], shell_edits=bool(o['teacher_shell_edits']),
                            **(note_ids(student_tokenizer) if o['note_free'] else {}))
                    except FileNotFoundError:  # The agent never reached a model call.
                        return dict(episode_key=key, requested=0, calls=0, excluded={'no_model_calls': 1})
                    row = dict(built['stats'], episode_key=key)
                    if built['sequences']:
                        row['path'] = str(group['directory'] / 'corrections' / (key + '.json'))
                        Path(row['path']).write_text(json.dumps(dict(sequences=built['sequences'], calls=built['calls'])))
                    return row
                with ThreadPoolExecutor(CORRECTION_REQUESTS) as pool:  # An episode's requests go one after another.
                    rows = list(pool.map(one, [key for task, key in group['keys'].items() if base_task(task) not in barred]))
                total = lambda name: sum(row.get(name, 0) for row in rows)
                skipped = {}
                for row in rows:
                    for reason, count in row['excluded'].items():
                        skipped[reason] = skipped.get(reason, 0) + count
                built = total('calls')
                write(group['directory'] / 'group.json', json.loads((group['directory'] / 'group.json').read_text()) | dict(
                    corrections=dict(requested=total('requested'), built=built, skipped=skipped,
                                     target_tokens=total('target_tokens'), prompt_recorded=total('prompt_recorded'),
                                     prompt_rendered=total('prompt_rendered'),
                                     tool_name_differs_share=total('tool_name_differs') / max(built, 1),
                                     arguments_differ_share=total('arguments_differ') / max(built, 1),
                                     seconds=time.monotonic() - began, episodes=rows)))
                return rows
            def analyze_pending(teacher):
                """--analyzer: skills for each task in state['hint_pending'] from its failed attempts beside the
                teacher's fewest-call solve (PSP's analyzer), into state['hint_skills']; analyzer.jsonl keeps each."""
                pending = state.pop('hint_pending', None) or {}
                def one(item):
                    task, attempts = item
                    source = teacher_source(task)
                    if source is None or not (source / 'trajectory.json').exists():
                        return task, '', 'no_reference'
                    reference = json.loads((source / 'trajectory.json').read_text())
                    shown = [(json.loads(path.read_text()), calls, solved) for key, calls, solved in attempts
                             for path in [run / 'actor/episodes' / key / 'trajectory.json'] if path.exists()]
                    try:
                        choice = teacher.complete(analyzer_request(reference, verified_tasks()[0].get(task), shown),
                                                  max_tokens=3072)
                    except Exception as error:  # A failed request leaves the task's earlier skills in place.
                        return task, '', repr(error)[:300]
                    return task, parse_skills((choice.get('message') or {}).get('content')), choice.get('finish_reason')
                with ThreadPoolExecutor(ANALYZER_REQUESTS) as pool:
                    for task, skills, note in pool.map(one, pending.items()):
                        skills = general_skills(skills, teacher_patch(task))
                        if skills:
                            state.setdefault('hint_skills', {})[task] = skills
                        append(run / 'analyzer.jsonl', dict(utc=now(), update=published['update'], task=task,
                                                            skills=skills, note=note))
            pools = []
            recent = []  # Training rollouts graded lately; their solve rate is a coarse progress signal.
            def progress_state():
                if o['curriculum'] == 2:  # Everything but the draw counters changes with each graded episode.
                    return {k: v for k, v in sampler.state.items() if k != 'served'}
                return {k: sampler.state[k] for k in CURRICULUM_PROGRESS}
            def mastery_report():
                """Per verified task: the teacher's tool calls beside the student's attempts (mastery.json)."""
                verified, holdout = verified_tasks()
                s, out = sampler.state, {}
                held = {}
                for task, solved, calls in s['holdout_results']:
                    held.setdefault(task, []).append(['S' if solved else 'F', calls])
                for task, teacher_calls in sorted(verified.items(), key=lambda kv: (kv[1], kv[0])):
                    history = held.get(task, []) if task in holdout else s['history'].get(task, [])
                    status = ('holdout' if task in holdout else 'mastered' if task in s['mastered'] else 'active'
                              if task in s['active'] else 'parked' if task in s['parked'] else 'bad' if task in s['bad']
                              else 'waiting')
                    out[task] = dict(status=status, teacher_calls=teacher_calls, budget=budget_for(task),
                                     attempts=len(history), solved=sum(h[0] == 'S' for h in history),
                                     student_calls=[h[1] for h in history], outcomes=''.join(h[0] for h in history))
                write(run / 'mastery.json', dict(update=published['update'], utc=now(), stats=sampler.stats(),
                                                 counts={k: sum(v['status'] == k for v in out.values()) for k in
                                                         ('active', 'mastered', 'parked', 'holdout', 'waiting', 'bad')},
                                                 tasks=out))
            def grades():
                for future in [f for f in grading if f.done()]:
                    grading.remove(future)
                    row = future.result()
                    append(run / 'episodes.jsonl', row)
                    recent.append(bool(row['resolved']))
                    if o['own_solves'] and row['resolved'] and row.get('status') == 'complete':
                        own_solved(row)
                    if o['brake'] and row['episode_key'] in policy_of and row.get('status') not in (
                            'env_error', 'infra_error'):
                        policy, stage = policy_of[row['episode_key']]
                        tally = tallies.setdefault(policy, [0, 0, stage])
                        tally[0] += 1
                        tally[1] += bool(row['resolved'])
                        target = brake_target(tallies, shared['brake_floor'], o['brake_ratio'], o['brake_minimum'],
                                              o['brake_episodes'])
                        if target is not None and shared['rollback'] is None:
                            shared['rollback'] = target
                            print(json.dumps(dict(brake=target, tallies=tallies)), flush=True)
                    if o['curriculum'] and not row.get('tool_calls') and 'ContextWindowExceeded' in str(
                            row.get('error') or ''):  # The task text alone fills the context: not the student's fault.
                        sampler.unfit(row['instance_id'])
                        write(run / 'curriculum_state.json', progress_state())
                    elif o['curriculum'] and row.get('status') not in ('env_error', 'infra_error'):
                        unlocked = sampler.record(row['instance_id'], row['resolved'], row.get('tool_calls'),
                                                  'tool call budget' in str(row.get('error') or ''))
                        write(run / 'curriculum_state.json', progress_state())
                        if o['curriculum'] == 2:
                            mastery_report()
                        if unlocked:
                            append(run / 'curriculum.jsonl', dict(utc=now(), unlocked_stage=unlocked,
                                                                  update=published['update'], stats=sampler.stats()))
                            print(json.dumps(dict(curriculum_unlocked_stage=unlocked)), flush=True)
                        board.add_scalar('curriculum/active_stage', sampler.state['stage'], published['update'])
                        for stage, value in sampler.stats().items():
                            board.add_scalar(f'curriculum/stage{stage}_solve_rate', value['solve_rate'],
                                             published['update'])
                            if value['tool_calls'] is not None:
                                board.add_scalar(f'curriculum/stage{stage}_tool_calls', value['tool_calls'],
                                                 published['update'])
                            for name in ('parked', 'retired'):
                                board.add_scalar(f'curriculum/stage{stage}_{name}', value[name], published['update'])
                    del recent[:-48]
                    board.add_scalar('rollouts/resolved_last_48', sum(recent) / len(recent), published['update'])
                    record = run / 'actor/episodes' / row['episode_key'] / 'provider_logprobs.jsonl'
                    if record.exists():  # Raw requests/responses are the bulk of an episode; keep them compressed.
                        with record.open('rb') as source, gzip.open(str(record) + '.gz', 'wb', 6) as target:
                            shutil.copyfileobj(source, target)
                        record.unlink()

            def replace(groups, owner, futures, unfinished, key, pool, seconds):
                """The task's environment failed: skip it for the rest of the run and draw the next task."""
                g, row = owner[key], futures[key].result()
                task = row['instance_id']
                del g['keys'][next(label for label, k in g['keys'].items() if k == key)]
                g['tasks'].remove(task)
                unfinished.discard(key)
                new = runtime_skip(run, sampler, pool, g['tasks'], task, row.get('error') or 'env_error')
                if new is not None:
                    if external is not None:
                        external.claim([new])
                    new_key = f'{new}__g{g["index"]:06d}_{time.time_ns() % 10**6:06d}'
                    g['tasks'].append(new)
                    g['keys'][new] = new_key
                    owner[new_key] = g
                    futures[new_key] = grader.submit(attempt, new, new_key, seconds, call_budget(g['policy'], new))
                    unfinished.add(new_key)
                # Saved sampler states of this group and later ones: the task is bad, its replacement served.
                patch_saved_states([later['sampler'] for later in groups[groups.index(g):]], task,
                                   sampler.state['bad'][task], new)
                write(g['directory'] / 'group.json', json.loads((g['directory'] / 'group.json').read_text())
                      | dict(tasks=g['tasks'], episode_keys=g['keys']))

            def collect(first, count, policy):
                """One wave on the rollout GPU: rollouts for `count` groups from adapter `policy`, then teacher scores."""
                began, started = time.monotonic(), time.time()
                shared['wave_started'] = started
                try:  # The pool file may change while the run goes on; a bad edit keeps the previous pool.
                    pool = load_pool(o)
                    manifest(run, o, pool, policy)
                    pools.append(pool)
                except (OSError, ValueError, KeyError, SystemExit) as error:
                    if not pools:
                        raise
                    pool = pools[-1]
                    print(json.dumps(dict(pool_unchanged=str(error))), flush=True)
                known = json.loads((run / 'tasks.json').read_text())
                unhidden = {known[t]['repo'].split('/')[-1].lower().replace('-', '_') for t in pool} \
                    - set(config['cloak_task_libraries'])
                if unhidden:  # The actor hides libraries listed at its start: restart to include new ones.
                    print(json.dumps(dict(restart_for_libraries=sorted(unhidden))), flush=True)
                    shared['restart'] = True
                    stop['requested'] = True
                    return None
                if o['teacher_generate']:
                    gate_close()
                url = serve(policy)
                if orders or external is not None:  # External tasks (own actors) join the shared-actor pool.
                    if o['grow'] and orders:
                        refresh_pool()
                    pool = training_pool()
                    manifest(run, o, pool, policy, external)
                ready = external.ready(pool, set(base_pool)) if external is not None else pool
                if o['verified_only']:
                    solved_by_teacher = trainable()
                    ready = [t for t in ready if t in solved_by_teacher]
                plan = shared.get('plan')
                warm = set(external.warmed) | set(external.warming) | set(external.claimed) if external else set()
                # The warmer's ready set, while it holds warm actors (a task validated since joins the wave after).
                if plan and plan[0] == json.dumps(sampler.state, sort_keys=True) and warm & set(plan[1]):
                    present = set(ready)
                    ready = [t for t in plan[1] if t in present]
                while sum(not f.done() for f in grading) > 2 * wave_size:  # Verifiers hold fork slots.
                    time.sleep(2)
                groups, futures = [], {}
                seconds = int((o['task_minutes'] + 30) * 60)
                def launch(index):
                    """Start group `index`: draw its tasks, write group.json, submit its attempts."""
                    group = run / 'groups' / f'g{index:06d}'
                    (group / 'examples').mkdir(parents=True)
                    before = json.loads(json.dumps(sampler.state))
                    repeats = max(1, o['rollouts_per_task'])  # Several attempts at a task: their rewards compare.
                    wanted = max(1, o['group_size'] // repeats)
                    queue = state.get('hint_queue', []) if o['hints'] else []
                    again = [t for t in queue if t in ready][:max(1, wanted // 2)] if wanted > 1 else []
                    for task in again:  # --hints: half the group retries failed tasks with their hint.
                        queue.remove(task)
                        state.setdefault('hint_visits', {})[task] = state['hint_visits'].get(task, 0) + 1
                    drawn = again + sampler.next([t for t in ready if t not in again], wanted - len(again))
                    if external is not None:
                        external.claim(drawn)
                    after = json.loads(json.dumps(sampler.state))
                    tasks = [task for task in drawn for _ in range(repeats)]
                    keys = {(task if i == 0 else f'{task}@r{i + 1}'): f'{task}__g{index:06d}_{i}{time.time_ns() % 10**5:05d}'
                            for task in drawn for i in range(repeats)}
                    policy_of.update({key: (policy, before.get('stage') or 0) for key in keys.values()}
                                     if isinstance(before, dict) else {key: (policy, 0) for key in keys.values()})
                    write(group / 'group.json', dict(
                        group=index, policy_update=policy, policy_adapter=adapter_name(policy), tasks=tasks,
                        episode_keys=keys, pool_size=len(pool),
                        pool_sha256=hashlib.sha256(json.dumps(sorted(pool)).encode()).hexdigest(),
                        sampler_before=before, started_utc=now()))
                    futures.update({key: grader.submit(attempt, base_task(label), key, seconds,
                                                       call_budget(policy, base_task(label)))
                                    for label, key in keys.items()})
                    groups.append(dict(index=index, directory=group, tasks=tasks, keys=keys, policy=policy, sampler=after))
                    return groups[-1]
                for index in range(first, first + count):
                    launch(index)
                owner = {key: g for g in groups for key in g['keys'].values()}
                unfinished = set(futures)
                # --refill 1 (owner, 2026-12-01): a group's slots are free while its slowest attempts still run (slots
                # were 63% occupied over a wave). While the wave is young (under the last wave's median attempt time,
                # so the new attempts end about when its slowest do), a full group's free slots start one more group
                # from the same adapter.
                generating, window = time.monotonic(), shared.get('attempt_median', 150.)
                while unfinished:  # A rollout is ready for scoring when its agent returns; grading continues behind.
                    if (o['refill'] and not stop['requested'] and time.monotonic() - generating < window
                            and wave_size - len(unfinished) >= o['group_size']):
                        added = launch(first + len(groups))
                        owner.update({key: added for key in added['keys'].values()})
                        unfinished |= set(added['keys'].values())
                    for key in sorted(k for k in unfinished if futures[k].done()):
                        if futures[key].result().get('status') == 'env_error':
                            replace(groups, owner, futures, unfinished, key, set(ready), seconds)
                    unfinished = {key for key in unfinished if not futures[key].done()
                                  and not (run / 'actor/episodes' / key / 'actor_finished.json').exists()}
                    # A stop lets the wave finish and be scored: the next launch trains it at once instead of
                    # leaving the learner idle for a whole wave (a second signal aborts).
                    if not running(student) or not running(actor):
                        raise RuntimeError('student server or actor container exited during collection')
                    time.sleep(1)
                generated = time.monotonic()
                lengths = sorted(f.result().get('elapsed_seconds') or 0. for f in futures.values() if f.done())
                if lengths:
                    shared['attempt_median'] = lengths[len(lengths) // 2]
                grading.extend(futures.values())
                if not o['distill']:  # Rewards only: no teacher scores, so the groups are ready before any teacher.
                    for group in groups:
                        group['rows'] = score_group(group, None, futures) if o['lmbda'] > 0 else []
                if (o['lmbda'] > 0 and o['distill']) or o['teacher_generate'] or o['corrections'] or (
                        o['analyzer'] and state.get('hint_pending')):
                    # The card goes to the teacher alone (measured layout; this GPU has spare time for the restart).
                    resident = o['resident'] and not o['teacher_server']
                    if o['student_server'] or o['teacher_server'] or resident:
                        http(url + '/sleep?level=1', {})  # Weights to host memory, cache dropped: 0.4 s each way.
                    else:
                        with (run / 'opd-student.log').open('a') as stream:
                            subprocess.run(['docker', 'logs', '--tail', '40', student], stdout=stream,
                                           stderr=subprocess.STDOUT, timeout=60)
                        subprocess.run(['docker', 'rm', '-f', student], capture_output=True, timeout=120)
                    if resident and running(teacher_name):
                        card_free = time.monotonic()
                        admin(address(teacher_name, 30000) + '/resume_memory_occupation')
                    else:
                        if not o['teacher_server']:
                            subprocess.run(['docker', 'rm', '-f', teacher_name], capture_output=True)
                            while not resident and o['rollout_gpu'] in call(
                                    ['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader']):
                                time.sleep(1)
                        card_free = time.monotonic()
                        if not o['teacher_server']:
                            call(teacher_command(o, teacher_name, run))
                    teacher_url = address(teacher_name, 30000)
                    wait_http(teacher_url + '/health', teacher_name, 900)
                    teacher = Teacher(teacher_url, teacher_tokenizer, o['reasoning_effort'], o['teacher_context'])
                    teacher_ready = time.monotonic()
                    # One episode at a time: the teacher's prefix cache then covers 80% of the tokens. Eight at
                    # once evict each other's states and take seven times longer for the same work (measured).
                    for group in groups:
                        if o['distill']:
                            group['rows'] = score_group(group, teacher, futures) if o['lmbda'] > 0 else []
                        if o['corrections']:
                            group['corrections'] = correct_group(group, teacher)
                    if o['analyzer']:
                        analyze_pending(teacher)
                    if o['teacher_generate']:
                        gate_open(resident)  # The teacher stays awake for the generating episodes until the next wave.
                    elif resident:
                        admin(teacher_url + '/release_memory_occupation')
                    elif not o['teacher_server']:
                        with (run / 'opd-teacher.log').open('a') as stream:
                            subprocess.run(['docker', 'logs', '--tail', '60', teacher_name], stdout=stream,
                                           stderr=subprocess.STDOUT, timeout=60)
                        subprocess.run(['docker', 'rm', '-f', teacher_name], capture_output=True, timeout=120)
                else:  # No teacher work in this wave: the student keeps the card.
                    card_free = teacher_ready = time.monotonic()
                    if use_helper and o['resident']:  # Asleep, as after teacher work: the helper learner takes the card.
                        http(url + '/sleep?level=1', {})
                    for group in groups:
                        group.setdefault('rows', [])
                done = time.monotonic()
                grades()
                total = lambda name: sum(row.get(name, 0) for group in groups for row in group['rows'])
                wave = dict(first_group=first, groups=len(groups), policy_update=policy, started_epoch=started, utc=now(),
                            rollouts=len(futures), calls=total('calls'), generated_tokens=total('generated_tokens'),
                            teacher_tokens=total('teacher_tokens'),
                            seconds=dict(generate=generated - began, teacher_start=teacher_ready - generated,
                                         student_stop=card_free - generated, teacher_boot=teacher_ready - card_free,
                                         score=done - teacher_ready, total=done - began))
                append(run / 'waves.jsonl', wave)
                scalars('wave', wave, policy)
                print(json.dumps(dict(wave=wave)), flush=True)
                for g in groups:  # Scored and not yet trained: a restart trains these instead of drawing again.
                    write(g['directory'] / 'scored.json', {k: v for k, v in g.items() if k != 'directory'})
                return groups

            def more():
                """How many groups the next wave should hold, given what is trained and waiting."""
                if len(waiting) > o['wave_ahead']:
                    return 0
                if args.max_updates is None:
                    return o['wave_groups']
                return max(0, min(o['wave_groups'], args.max_updates - published['update'] - len(waiting)))
            def abandon_eval():
                """Kill a running evaluation: its driver, then its server and task containers."""
                process, output = shared.pop('eval', None) or (None, None)
                if process is None or process.poll() is not None:
                    return
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                for name in [f'e4b-eval-{process.pid}'] + call(
                        ['docker', 'ps', '-a', '-q', '--filter', f'label=inkling_rollouts={output.name}']).split():
                    subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=120)
            evals = [json.loads(line) for line in (run / 'evals.jsonl').read_text().splitlines()] \
                if (run / 'evals.jsonl').exists() else []
            evaluated = dict(update=max([row['update'] for row in evals if row.get('attempts')], default=0))  # Update 0: measured outside.
            def due():
                return bool(o['eval_every'] and o['rollout_gpu'] and not o['student_server']
                            and published['update'] - evaluated['update'] >= o['eval_every'])
            def evaluate(update):
                """The adapter of `update` on the external tasks (eval_e4b.py: Gemma's sampling, same harness
                prompt as training), on the rollout GPU while it would otherwise wait for the learner."""
                began = time.monotonic()
                evaluated['update'] = update
                output = run / 'evals' / f'{run.name}_eval_u{update:06d}_{tag}'
                output.parent.mkdir(exist_ok=True)
                # The tested weights stay beside the result: `adapters` keeps only the newest, and a checkpoint is
                # kept once per --keep-minutes (r18's update 35, its best test, was in neither afterwards).
                shutil.copytree(run / 'adapters' / adapter_name(update), output.with_name(output.name + '.adapter'),
                                dirs_exist_ok=True)
                if o['teacher_generate']:
                    gate_close()  # Generating episodes stay paused until the teacher is back after the next wave.
                if o['resident']:  # The evaluation's own server needs the card: the next wave starts both again.
                    for name in (student, teacher_name):
                        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=120)
                while o['rollout_gpu'] in call(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader']):
                    time.sleep(1)
                command = [sys.executable, str(HERE / 'eval_e4b.py'), '--gpu-uuid', o['rollout_gpu'], '--leased',
                           '--adapter', str(run / 'adapters' / adapter_name(update)),
                           '--concurrency', str(o['eval_concurrency']), '--output', str(output),
                           '--cpu-start', str((o['cpu_start'] + o['cpu_count']) % len(os.sched_getaffinity(0))),
                           '--cpu-count', str(o['cpu_count']), '--memory-gib', '48']
                if o['lmbda'] == 0 or o['overlay_dir']:  # The harness the rollouts use, not the driver's generated one.
                    source = run / 'submission-eval'  # Its agent.yaml sets the sampling: the evaluation's temperature.
                    eval_temperature = o['student_temperature'] if o['eval_temperature'] < 0 else o['eval_temperature']
                    shutil.rmtree(source, ignore_errors=True)
                    shutil.copytree(run / 'submission-source', source)
                    text = (source / 'agent.yaml').read_text()
                    (source / 'agent.yaml').write_text(re.sub(r'("temperature": )[0-9.]+', rf"\g<1>{eval_temperature}", text))
                    command += ['--overlay-dir', str(source), '--temperature',
                                str(eval_temperature), '--task-minutes', str(o['eval_task_minutes'] or o['task_minutes']),
                                '--max-tool-calls', str(o['eval_max_tool_calls'] or o['max_tool_calls']), '--rollouts', str(o['eval_rollouts'])]
                elif o['system_prompt']:
                    command += ['--system-prompt', o['system_prompt']]
                if o['eval_tasks']:
                    command += ['--task-ids', o['eval_tasks']]
                with (run / 'evals' / (output.name + '.log')).open('a') as log:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                shared['eval'] = (process, output)
                while process.poll() is None:
                    if stop['requested']:
                        return abandon_eval()
                    grades()  # Verifier results of the last waves: the learner's own-pass term needs them meanwhile.
                    time.sleep(2)
                shared['eval'] = None
                rows = [json.loads(line) for line in (output / 'progress.jsonl').read_text().splitlines()] \
                    if (output / 'progress.jsonl').exists() else []
                solved = sum(bool((row.get('verification') or {}).get('resolved')) for row in rows)
                result = dict(update=update, utc=now(), solved=solved, attempts=len(rows), exit_code=process.returncode,
                              errors=sum(row.get('status') != 'complete' for row in rows),
                              seconds=time.monotonic() - began, output=str(output))
                append(run / 'evals.jsonl', result)
                board.add_scalar('eval/solved', solved, update)
                board.add_scalar('eval/solve_rate', solved / max(len(rows), 1), update)
                print(json.dumps(dict(eval=result)), flush=True)
            def produce():
                try:
                    index = state['group'] + len(waiting)
                    if use_helper and o['resident'] and not more():  # Groups resumed: the helper starts at once.
                        http(address(student, 8000) + '/sleep?level=1', {})  # The next wave wakes it.
                        helper_start()
                    while True:
                        with cond:
                            soon = lambda: time.time() - shared.get('wave_started', 0) < o['wave_minutes'] * 60
                            while ((not more() or soon()) and not due() and not stop['requested']
                                   and not shared['done']):
                                cond.wait(1)
                            if stop['requested'] or shared['done']:
                                return
                            # --idle-training: the learner never waits and the rollout GPU never idles, so a due
                            # evaluation goes first (r27: none ran at update 5-7 while a group could still be drawn).
                            count, policy = 0 if due() and (o['idle_training'] or soon() or not more()) \
                                else more(), published['update']
                        # A wave falls due the moment an update ends, which is also when the next update leases
                        # the helper; let the helper take that update first, or it never takes part (r8: every
                        # update on the main learner alone while the rollout GPU idled up to 11 minutes).
                        # helper_stop then waits for its part.
                        with helper_cond:
                            deadline = time.monotonic() + 30
                            while (helper['trainer'] is not None and not helper['busy'] and waiting
                                   and not stop['requested'] and time.monotonic() < deadline):
                                helper_cond.wait(0.5)
                        helper_stop()
                        try:
                            if not count:
                                evaluate(policy)
                                continue
                            groups = collect(index, count, policy)
                        finally:
                            if not stop['requested']:
                                helper_start()
                        if groups is None:
                            return
                        index += len(groups)  # --refill may add groups to a wave.
                        with cond:
                            waiting.extend(groups)
                            cond.notify_all()
                except BaseException as error:
                    shared['error'] = error
                    with cond:
                        cond.notify_all()
            producer = threading.Thread(target=produce, daemon=True)
            producer.start()

            history, idled = [], False  # --idle-training: trained groups, newest last, with how often each was repeated.
            # A restart keeps the learner busy at once: the newest trained groups still on disk can be repeated
            # (their repeat counts start again; --replay-limit bounds each process's repeats).
            for path in sorted((run / 'groups').glob('g??????')):
                if o['idle_training'] and int(path.name[1:]) < state['group'] and (path / 'scored.json').exists():
                    kept = json.loads((path / 'scored.json').read_text())
                    if all(Path(row['path']).exists() for row in kept['rows'] if row.get('sequences')):
                        history.append(dict(item=dict(kept, directory=path), replays=0))
            del history[:-8]
            def idle_item():
                """What the learner trains on while no scored group is ready (--idle-training), or None."""
                for past in reversed(history):
                    if past['replays'] < o['replay_limit']:
                        return dict(past['item'], replay='group', past=past)
                if o['teacher_weight'] > 0 and offpolicy_rows:
                    return dict(directory=None, rows=[], tasks=[], policy=state['update'], index=None, sampler=None,
                                replay='teacher')
                return None
            while not stop['requested'] and (args.max_updates is None or state['update'] < args.max_updates):
                began, started = time.monotonic(), time.time()
                with cond:
                    idle = None
                    while not waiting and not shared['error'] and not stop['requested']:
                        # 30 s for a group about to arrive; none between idle updates.
                        if o['idle_training'] and time.monotonic() - began > (2 if idled else 30):
                            idle = idle_item()
                            if idle is not None:
                                break
                        cond.wait(1)
                    if shared['error']:
                        raise RuntimeError('rollout loop failed') from shared['error']
                    if stop['requested']:
                        break
                    item = waiting[0] if waiting else idle  # A group that arrived meanwhile goes first.
                replay = item.get('replay')
                idled = bool(replay)
                if shared['rollback'] is not None:
                    roll_back(shared['rollback'])
                    continue
                if not replay and item['policy'] < shared['brake_floor']:  # Sampled by a policy the brake rolled back.
                    with cond:
                        waiting.pop(0)
                        cond.notify_all()
                    append(run / 'events.jsonl', dict(event='discarded', group=item['index'], policy_update=item['policy'],
                                                      utc=now()))
                    continue
                group, rows, tasks = item['directory'], item['rows'], item['tasks']
                lag = state['update'] - item['policy']
                ready = time.monotonic()
                trainer('reset')
                inner = []  # --offpolicy-steps: optimizer steps on teacher episodes before the update's last one.
                for _ in range(o['offpolicy_steps'] - 1 if o['lmbda'] < 1 else 0):
                    more_rows = offpolicy_pick(o['offpolicy_episodes'], tasks)
                    if not more_rows:
                        break
                    trainer('accumulate_offpolicy', paths=[row['path'] for row in more_rows])
                    inner.append(dict(trainer('step'), tasks=[row['task'] for row in more_rows]))
                holdout = verified_tasks()[1]
                paths = [row['path'] for row in rows if row.get('sequences')
                         and row['episode_key'].rsplit('__g', 1)[0] not in holdout]
                # Episodes go one at a time, largest first, to whichever learner is free; the helper (rollout GPU)
                # joins whenever it becomes free, also in the middle of an update, and stops taking episodes when
                # the rollout GPU is wanted. A fixed split at the start left it idle for whole 20-minute updates.
                queue = sorted(paths, key=lambda p: -os.path.getsize(p))
                lock = threading.Lock()
                def take():
                    with lock:
                        return queue.pop(0) if queue else None
                mine, theirs, helped, share = [], [], dict(partner=None, error=None, done=threading.Event()), None
                sides = {}
                def help_out():
                    try:
                        while queue and not helped['done'].is_set():
                            partner = helper_lease() if len(paths) > 1 else None
                            if partner is None:
                                helped['done'].wait(5)
                                continue
                            helped['partner'] = partner
                            partner('load_adapter', path=str(run / 'adapters' / adapter_name(state['update'])))
                            while True:
                                with helper_cond:
                                    wanted = helper['wanted']
                                path = None if wanted else take()
                                if path is None:
                                    # Its part is done: hand the sum over and free the rollout GPU now, not when
                                    # the main learner finishes (r27, 2026-12-01: GPU0 idle for minutes per update
                                    # while the next wave waited for the helper's lease).
                                    if theirs:
                                        sides['helper'] = time.monotonic() - begun
                                        partner('export', path=str(helper_part))
                                        helped['exported'] = True
                                    helped['released'] = True
                                    helper_return()
                                    return
                                theirs.append(path)
                                helped.setdefault('memory', []).append(partner('accumulate', paths=[path]))
                    except Exception as error:
                        helped['error'] = error
                begun = time.monotonic()
                helping = threading.Thread(target=help_out, daemon=True)
                helping.start()
                memory = []
                while (path := take()) is not None:
                    mine.append(path)
                    memory.append(trainer('accumulate', paths=[path]))
                helped['done'].set()
                helping.join()
                partner = helped['partner']
                offpolicy = None
                picked = offpolicy_pick(o['offpolicy_episodes'] * (2 if replay == 'teacher' else 1), tasks) \
                    if o['lmbda'] < 1 or o['teacher_weight'] > 0 else []
                corrected = [row['path'] for row in item.get('corrections') or [] if row.get('path')]  # --corrections.
                if weighted:  # Each supervised source with its own coefficient (see DEFAULTS).
                    own = item.get('own', []) if replay else own_pick(o['own_episodes']) if o['own_weight'] > 0 else []
                    item['own'] = own  # A repeated group repeats its own passes too.
                    offpolicy = dict(tasks=[row['task'] for row in picked], own_tasks=[row['task'] for row in own],
                                     pool=len(offpolicy_rows), corrections=len(corrected), sources={})
                    for name, source, coefficient in (
                            ('corrections', corrected, o['corrections_weight'] if o['corrections'] else 0),
                            ('teacher', [row['path'] for row in picked], o['teacher_weight']),
                            ('own', [row['path'] for row in own], o['own_weight'])):
                        if source and coefficient > 0:
                            offpolicy['sources'][name] = dict(trainer(
                                'accumulate_offpolicy', paths=source, coefficient=coefficient,
                                cap=o['source_cap'] or None), coefficient=coefficient)
                elif picked or corrected:  # --lmbda < 1: teacher episodes beside the group, on the main learner.
                    offpolicy = trainer('accumulate_offpolicy', paths=[row['path'] for row in picked] + corrected)
                    offpolicy['tasks'] = [row['task'] for row in picked]
                    offpolicy['pool'] = len(offpolicy_rows)
                    offpolicy['corrections'] = len(corrected)
                if inner:
                    offpolicy = dict(offpolicy or {}, inner_nll=[step_['off_nll_per_unit'] for step_ in inner],
                                     inner_tasks=[t for step_ in inner for t in step_['tasks']])
                sides['main'] = time.monotonic() - begun
                if helped.get('released'):  # The helper exported (if it took any) and returned its lease.
                    if helped.get('exported'):
                        memory += helped.get('memory', [])
                        trainer('merge', path=str(helper_part))
                        sides['merge'] = time.monotonic() - begun - sides['helper']
                        helper_part.unlink(missing_ok=True)
                elif partner is not None and not theirs and helped['error'] is None:
                    helper_return()  # Joined after the last episode was taken: nothing to merge.
                elif partner is not None:
                    try:
                        if helped['error'] is not None:
                            raise helped['error']
                        memory += helped.get('memory', [])
                        sides['helper'] = time.monotonic() - begun
                        partner('export', path=str(helper_part))
                    except Exception as error:
                        helper_return(error)
                        lost = theirs  # The helper's part is redone here: its sum never reached the learner.
                        theirs = []
                        if lost:
                            memory.append(trainer('accumulate', paths=lost))
                    else:
                        trainer('merge', path=str(helper_part))
                        helper_return()
                        sides['merge'] = time.monotonic() - begun - sides['helper']
                    helper_part.unlink(missing_ok=True)
                # The server-against-learner check only means something for the adapter the learner still holds.
                step = trainer('step', max_behavior_gap=o['max_behavior_gap'] if lag == 0 else None)
                if 'skipped' in step and inner:  # Teacher episodes ran out before the last step: the update stands.
                    step = {k: v for k, v in inner[-1].items() if k != 'tasks'}
                if 'refused' in step:
                    raise RuntimeError(f'Update refused: {step}')
                trained = time.monotonic()
                excluded = {}
                for row in rows:
                    for reason, count in row.get('excluded', {}).items():
                        excluded[reason] = excluded.get(reason, 0) + count
                total = lambda name: sum(row.get(name, 0) for row in rows)
                ladder = None
                if 'skipped' not in step:
                    state['update'] += 1
                    ladder = ladder_step() if o['ladder_start'] else None
                elif replay:  # Nothing to train on while waiting: wait as before.
                    time.sleep(30)
                    continue
                probed = probe() if probe_paths and 'skipped' not in step and state['update'] % o['probe_every'] == 0 else None
                probe_done = time.monotonic()
                counts = state.setdefault('task_counts', {})  # Attempts trained per task; saved with the checkpoint.
                if replay:  # The run's place in the task order and its counts belong to first passes.
                    if replay == 'group':
                        item['past']['replays'] += 1
                else:
                    state.update(group=item['index'] + 1, sampler=item['sampler'],
                                 tokens=state['tokens'] + step.get('supervised_tokens', 0), episodes=state['episodes'] + len(rows))
                    for task in tasks:
                        counts[task] = counts.get(task, 0) + 1
                    history.append(dict(item=item, replays=0))
                    del history[:-8]
                if 'skipped' not in step:
                    write_adapter()
                checkpoint = save()
                with cond:
                    published['update'] = state['update']
                    if not replay:
                        waiting.pop(0)
                    cond.notify_all()
                done = time.monotonic()
                event = dict(
                    event='update', update=state['update'], group=item['index'], policy_update=item['policy'],
                    policy_lag=lag, replay=replay, utc=now(), **step, tasks=tasks, offpolicy=offpolicy, ladder=ladder,
                    calls=total('calls'), aligned_calls=total('aligned_calls'), excluded_calls=excluded,
                    generated_tokens=total('generated_tokens'), tool_call_turns=total('tool_call_turns'),
                    repeated_calls=total('repeated_calls'),
                    train_tokens_per_second=step.get('context_tokens', 0) / max(trained - ready, 1e-9),
                    teacher_tokens=total('teacher_tokens'), end_tokens_unscored=total('end_unscored'),
                    oom_sequence_tokens=[t for m in memory for t in m['oom_sequence_tokens']],
                    train_peak_gib=max([m['peak_bytes'] for m in memory] + [step.get('peak_bytes', 0)]) / 2**30,
                    probe_kl_per_token=probed and probed['kl_per_token'], started_epoch=started,
                    helper_episodes=len(theirs), helper_share=None,
                    accumulate_seconds=sides,
                    seconds=dict(wait=ready - began, train=trained - ready, probe=probe_done - trained,
                                 publish_checkpoint=done - probe_done, total=done - began),
                    total_supervised_tokens=state['tokens'], total_episodes=state['episodes'])
                append(run / 'events.jsonl', event)
                scalars('update', event, state['update'])
                if not replay:
                    write(group / 'group.json', json.loads((group / 'group.json').read_text()) | dict(
                        finished_utc=now(), episodes=rows, update_after=state['update'], step=step))
                write(run / 'status.json', dict(update=state['update'], utc=now(), last=event, checkpoint=str(checkpoint)))
                write(run / 'task_counts.json', dict(update=state['update'], tasks_trained=len(counts),
                                                     counts=dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))))
                board.add_scalar('tasks/distinct_trained', len(counts), state['update'])
                print(json.dumps({k: event.get(k) for k in ('update', 'policy_lag', 'replay', 'loss', 'aligned_score_gap_per_token',
                      'grad_norm', 'grad_norm_on', 'grad_norm_off', 'off_nll_per_unit', 'supervised_tokens', 'aligned_calls', 'calls', 'excluded_calls', 'train_peak_gib',
                      'probe_kl_per_token', 'seconds')}), flush=True)
            with cond:
                shared['done'] = True
                cond.notify_all()
            producer.join()
            if shared['error']:
                raise RuntimeError('rollout loop failed') from shared['error']
            for future in list(grading) if not stop['requested'] else []:  # Let verifiers finish their rows,
                with contextlib.suppress(Exception):                     # unless asked to stop (rows only).
                    future.result(timeout=900)
            grades()
        finally:
            # Cleanup is bounded by its timeouts; a second stop signal must not leave servers holding the GPUs.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            shutdown_began, signalled = time.monotonic(), stop['requested']
            def mark(step):  # Where a slow stop spends its time.
                print(json.dumps(dict(shutdown=step, seconds=round(time.monotonic() - shutdown_began, 1))), flush=True)
            if trainer is not None:  # A learner busy with an update reads "exit" only after it (close waited
                trainer.kill() if stop['requested'] else trainer.close()  # 120 s); every update is checkpointed.
            with contextlib.suppress(NameError):
                telemetry.terminate()
            with contextlib.suppress(NameError):
                for ended in (helper['booting'], helper['trainer']):
                    if ended is not None:
                        ended.kill()
            mark('learners')
            with contextlib.suppress(NameError):
                board.close()
            with contextlib.suppress(NameError):
                abandon_eval()
            mark('evaluation')
            if external is not None:
                stop['requested'] = True
                external.cool(set(), minutes=0)  # Warm actors not yet taken.
                for name in call(['docker', 'ps', '-a', '-q', '--filter', f'name=opd-tgen-{tag}-']).split():
                    subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=120)
            stop['requested'] = True  # Ends the rollout thread if it is still collecting.
            grader.shutdown(wait=False, cancel_futures=True)
            def remove(name):  # One container at a time took 2-4 minutes with ~35 task containers.
                with contextlib.suppress(Exception):
                    logs = subprocess.run(['docker', 'logs', '--tail', '2000', name], capture_output=True, timeout=60)
                    with (run / f'{name.rsplit("-", 1)[0]}.log').open('ab') as stream:
                        stream.write(logs.stdout + logs.stderr)
                with contextlib.suppress(Exception):
                    subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=120)
            with ThreadPoolExecutor(16) as pool:
                list(pool.map(remove, list(owned)))
            mark('containers')
            with contextlib.suppress(Exception):
                queue_status('completion')
            if signalled:  # Exit now: the abort's exception would otherwise end in the interpreter's exit, which
                print('OPD_STOPPED update=%d' % state['update'], flush=True)  # joins the episode threads (up to
                os._exit(0)  # the task time limit; restarts took 2-10 minutes).

    print('OPD_STOPPED update=%d' % state['update'], flush=True)
    # Containers are removed and the checkpoint is written; threads still attached to abandoned attempts would
    # otherwise hold the interpreter open at exit (for up to the task time limit).
    sys.stdout.flush()
    os._exit(75 if shared.get('restart') else 0)


if __name__ == '__main__':
    main()
