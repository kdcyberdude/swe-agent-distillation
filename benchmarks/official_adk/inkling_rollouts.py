"""Repeated public-train ADK rollouts of Inkling-2-Mini served by SGLang on one RTX 5090.

SGLang runs in its own GPU container. ADK actors run in the existing CPU-only ADK
image with per-task UIDs; both containers share an internal Docker network with
no outside access. Rollout r of every task is queued before rollout r+1, and a
task never has two rollouts active at once. Re-running with the same --output
resumes: finished episodes are kept, interrupted ones are preserved aside and
retried.

Validated external tasks (benchmarks/opd/external.py, checked by benchmarks/opd/task_env/validate.py): with
`--task-status FILE` (the validator's status.jsonl) and `--task-source DIR`, the cohort is the validated tasks
of `--task-order FILE` (default: every validated task), after the same preflight as OPD training (skipped
tasks go to skipped.json with a WARNING). Each such episode runs in its own actor built from the task's
image, loaded from its archive on /alex if it is not on this machine (never pulled), with `--task-cpus` CPUs
and `--task-memory-gib` GiB. `--stub-model` replaces SGLang with stub_model.py (CPU only, no GPU or lease):
a smoke run of the actors, tools and verification.
"""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = 'Inkling-2-Mini'
NETWORK = 'inkling-adk-net'
SERVER_DEAD = threading.Event()
SGLANG_IMAGE = 'lmsysorg/sglang:inkling-2-mini'
ACTOR_IMAGE = 'gemma-swe-adk-perf:0.30.0-split-v1'
SGLANG_ENV = ['SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1', 'SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1',
              'SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1', 'SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1',
              # Logprob rows are computed in 512-row chunks (default 2048 needs a ~1.6 GB vocab buffer and OOMed).
              'SGLANG_LOGPROB_CHUNK_SIZE=512']
SOURCES = ['runtime.py', 'agent_profiles.py', 'context_monitor.py', 'fork_worker.py', 'readonly_inputs.py',
           'setup_admission.py', 'source-lock.json', 'actor_isolation.py', 'single_gpu_runtime.py',
           'inkling_rollouts.py']


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temporary.replace(path)


def append(path, value):
    with path.open('a') as stream:
        stream.write(json.dumps(value, default=str) + '\n')


def call(command, timeout=30):
    return subprocess.check_output(command, text=True, timeout=timeout).strip()


def sglang_command(o, name):
    if o.stub_model:  # CPU stand-in on the same network alias; no GPU.
        return ['docker', 'run', '-d', '--name', name, '--label', 'inkling_rollouts=' + o.output.name,
                '--network', o.network, '--network-alias', 'inkling-sglang', '--cpus', '1', '--memory', '1g',
                '--cpuset-cpus', str(min(os.sched_getaffinity(0))),
                '-v', f'{HERE / "stub_model.py"}:/stub_model.py:ro', '--entrypoint', '/usr/bin/python3',
                'gemma-swe-train-env:20261123-v3', '/stub_model.py', '30000']
    command = ['docker', 'run', '-d', '--name', name, '--label', 'inkling_rollouts=' + o.output.name,
               '--gpus', 'device=' + o.gpu_uuid, '--ipc=host', '--ulimit', 'memlock=-1', '--network', o.network, '--network-alias', 'inkling-sglang',
               '-v', f'{o.model_dir}:/model:ro', '-e', 'HF_HUB_OFFLINE=1',
               # Persistent JIT/autotune caches (Triton, FlashInfer, DeepGEMM) shorten restarts.
               '-v', f'{o.output.parent / "sglang-cache"}:/root/.cache']
    for value in SGLANG_ENV:
        command += ['-e', value]
    command += [o.sglang_image, 'sglang', 'serve', '--model-path', '/model',
                '--served-model-name', MODEL, '--tp', '1', '--ep', '1', '--attention-backend', 'fa4',
                '--dtype', 'bfloat16', '--page-size', '128',
                *([] if o.no_speculative else ['--speculative-algorithm', 'DSPARK',
                                               '--speculative-num-draft-tokens', str(o.draft_tokens)]),
                '--context-length', '32768',
                '--max-running-requests', str(o.max_running_requests),
                *(['--mem-fraction-static', str(o.mem_fraction)] if o.mem_fraction else []),
                '--grammar-backend', 'xgrammar', '--reasoning-parser', 'inkling', '--tool-call-parser', 'inkling2',
                '--enable-metrics', '--host', '0.0.0.0', '--port', '30000', *o.sglang_arg]
    return command


def task_dir(o):
    """Directory with tasks.jsonl and snapshots/ (grader-only inputs): data/ or --task-source."""
    return o.task_source or ROOT / 'data'


def task_libraries(data):
    """Import names of the libraries the tasks repair (fastapi/fastapi -> fastapi)."""
    rows = map(json.loads, (data / 'tasks.jsonl').read_text().splitlines())
    return sorted({row['repo'].split('/')[-1].lower().replace('-', '_') for row in rows})


def wheels_dir(o):
    # Under /private-input the acting UID cannot open released wheels of the library it repairs.
    return '/private-input/wheels' if o.cloak_task_libraries else '/public-wheels'


def config_for(o, cpus):
    sys.path.insert(0, str(HERE))
    from local_settings import DEFAULTS
    # Organizer host settings (32K context, 14,336 trigger, interval 15, overlap 2,
    # retain 5, static output allowance unless --dynamic-output-budget) with submission budgets.
    return DEFAULTS | dict(
        repository_root=str(ROOT), model=MODEL, model_dir=str(o.model_dir), agent_profile='pi',
        builtin_submission=True, submission_dir='/submission-source', task_minutes=o.task_minutes,
        max_tool_calls=o.max_tool_calls,
        max_output_tokens=o.max_output_tokens, dynamic_output_budget=o.dynamic_output_budget,
        competition_settings=False, compaction_tokens=14336, context_length=32768,
        tensor_parallel=1, pipeline_parallel=1, data_parallel=1,
        tool_call_parser='inkling2', reasoning_parser='inkling',
        external_server=dict(host=o.server_name or 'inkling-sglang', port=30000), record_logprobs=True,
        extra_body=dict(chat_template_kwargs=dict(reasoning_effort=o.reasoning_effort),
                        logprobs=True, top_logprobs=o.top_logprobs),
        cpu_threads=len(cpus), memory_gib=o.memory_gib, workspace_setup_slots=o.setup_slots,
        isolate_actor=True, wheels_dir=wheels_dir(o), startup_timeout=1800,
        cloak_task_libraries=task_libraries(task_dir(o)) if o.cloak_task_libraries else [],
        package_validation_names=['swegemma', 'adk-submission', 'adk-eval-core', 'google-adk', 'google-genai'],
        concurrent_tasks=o.concurrency)


def external_cohort(o):
    """(ExternalTasks, cohort, skipped) for --task-status: the usable tasks of the order, preflighted."""
    sys.path.insert(0, str(ROOT / 'benchmarks/opd'))
    from external import ExternalTasks, preflight, read_order
    from common import RUNTIME, image_id
    ext = ExternalTasks(o.task_source, o.task_status, o.task_runtime or RUNTIME)
    pool = {json.loads(line)['instance_id']: json.loads(line)
            for line in (ROOT / 'data/tasks.jsonl').read_text().splitlines() if line.strip()}
    order = read_order(o.task_order) if o.task_order else [t for t in ext.rows if t in ext.ok()]
    usable, skipped, _ = preflight(order, set(pool), ext.rows, ext.status, ext.source, image_id,
                                   archives=ext.archives)
    ids = json.loads((ROOT / 'benchmarks/task_ids.json').read_text())
    cohort = [dict(number=ids.index(t) + 1 if t in ids else None, instance_id=t,
                   repo=(pool.get(t) or ext.rows[t])['repo'], external=t not in pool) for t in usable]
    return ext, cohort, skipped


def prepare(o, base):
    source = base / 'sources'
    # Refresh container sources on every launch so fixes apply on resume;
    # launches.jsonl records their hashes.
    base.mkdir(parents=True, exist_ok=True)
    source.mkdir(mode=0o700, exist_ok=True)
    for name in SOURCES:
        shutil.copyfile(HERE / name, source / name)
    shutil.rmtree(source / 'profiles', ignore_errors=True)
    shutil.copytree(HERE / 'profiles', source / 'profiles')
    if o.task_status:
        shutil.rmtree(source / 'task_env', ignore_errors=True)
        shutil.copytree(ROOT / 'benchmarks/opd/task_env', source / 'task_env',
                        ignore=shutil.ignore_patterns('__pycache__'))
        ext, cohort, skipped = external_cohort(o)
        for row in skipped:
            print(f"WARNING: skip {row['instance_id']}: {row['reason']}", flush=True)
        if (base / 'cohort.json').exists():
            return ext, json.loads((base / 'cohort.json').read_text())
        write(base / 'cohort.json', cohort)
        write(base / 'skipped.json', skipped)
        write(base / 'cohort_provenance.json', dict(count=len(cohort), skipped=len(skipped), rollouts=o.rollouts,
              task_source=str(o.task_source), task_status=str(o.task_status), task_order=str(o.task_order),
              order='rollout-major, task order'))
        return ext, cohort
    if (base / 'cohort.json').exists():
        recorded = json.loads((base / 'cohort_provenance.json').read_text()).get('task_source')
        if recorded != (str(o.task_source) if o.task_source else None):
            raise SystemExit(f'{base} was created with task source {recorded}')
        return None, json.loads((base / 'cohort.json').read_text())
    ids = json.loads((ROOT / 'benchmarks/task_ids.json').read_text())
    raw = (task_dir(o) / 'tasks.jsonl').read_bytes()
    tasks = [json.loads(line) for line in raw.splitlines() if line.strip()]
    # External tasks have no canonical number (benchmarks/task_ids.json covers data/tasks.jsonl only).
    cohort = [dict(number=None if o.task_source else ids.index(t['instance_id']) + 1,
                   instance_id=t['instance_id'], repo=t['repo']) for t in tasks]
    write(base / 'cohort.json', cohort)
    write(base / 'cohort_provenance.json', dict(count=len(cohort), tasks_sha256=hashlib.sha256(raw).hexdigest(),
          task_source=str(o.task_source) if o.task_source else None,
          rollouts=o.rollouts, order='rollout-major, published task order'))
    return None, cohort


def episode_key(task, rollout):
    return f"{task['instance_id']}__r{rollout}"


def finished(base, key):
    path = base / 'run' / 'episodes' / key / 'result.json'
    if not path.exists():
        return False
    return json.loads(path.read_text()).get('status') not in ('infrastructure_error', 'wrapper_timeout', None)


def run_episode(o, base, actor, task, rollout, records, server=None):
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    import retain_inference
    retain_inference.RECORDS = records
    run = base / 'run'
    key = episode_key(task, rollout)
    ep = run / 'episodes' / key
    if ep.exists():  # Preserve an interrupted attempt before retrying.
        aside = base / 'interrupted' / f'{key}-{time.time_ns()}'
        aside.parent.mkdir(exist_ok=True)
        shutil.move(str(ep), str(aside))
    ep.mkdir(parents=True)
    seconds = (o.task_minutes + 30) * 60
    began = time.monotonic()
    command = ['docker', 'exec', actor, '/opt/adk/bin/python', '/reproduction/fork_worker.py', 'task',
               '--instance', task['instance_id'], '--episode-key', key, '--seconds', str(seconds)]
    try:
        with (ep / 'cli_stderr.log').open('w') as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=seconds + 60).returncode
    except subprocess.TimeoutExpired:
        code = 124
    output = ep / 'result.json'
    row = json.loads(output.read_text()) if output.exists() else dict(
        status='infrastructure_error', error='Worker exited without official result')
    if code:
        row.update(worker_exit_code=code, **({'status': 'wrapper_timeout'} if code == 124 else {}))
    if row.get('status') != 'complete' and not SERVER_DEAD.is_set():
        time.sleep(15)  # SGLang takes a few seconds to exit after a scheduler crash.
        if subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', server or o.server_name or actor.replace('actors', 'sglang')],
                          capture_output=True, text=True).stdout.strip() != 'true':
            SERVER_DEAD.set()
    message = str((row.get('official_result') or {}).get('error_message') or '')
    if row.get('status') == 'error' and ('Connection error' in message or 'InternalServerError' in message):
        row.update(status='infrastructure_error', infrastructure_cause='Model server connection error')
    if SERVER_DEAD.is_set():  # Model calls failed because SGLang died: rerun rather than count as a model error.
        row.update(status='infrastructure_error', infrastructure_cause='SGLang server exited mid-episode')
    row.update(instance_id=task['instance_id'], task_number=task['number'], model=MODEL, rollout=rollout,
               episode_key=key, elapsed_seconds=time.monotonic() - began,
               finished_utc=datetime.now(timezone.utc).isoformat())
    write(output, row)
    retained = retain_inference.retain_episode(ep)
    row['retained_directory'] = str(retained) if retained else None
    return row


def running(name):
    return subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', name], capture_output=True,
                          text=True).stdout.strip() == 'true'


def served(server):
    probe = "import urllib.request;urllib.request.urlopen('http://127.0.0.1:30000/v1/models',timeout=5)"
    return subprocess.run(['docker', 'exec', server, 'python3', '-c', probe], capture_output=True).returncode == 0


def run_external(o, base, ext, server, task, rollout, records, config, slots):
    """One episode of a validated external task in its own actor (external.ExternalTasks.episode)."""
    key = episode_key(task, rollout)
    cpus = slots.get()
    began = time.monotonic()
    try:
        row = ext.episode(base, dict(task_cpus=o.task_cpus, task_memory_gib=o.task_memory_gib), task['instance_id'],
                          key, (o.task_minutes + 30) * 60, config, cpus, o.network, o.extra_network,
                          lambda name: run_episode(o, base, name, task, rollout, records, server=server), running,
                          layout=dict(sources=base / 'sources', episodes=base / 'run/episodes',
                                      submission=base / 'submission-source', ext=base / 'ext',
                                      label='inkling_rollouts=' + base.name))
    finally:
        slots.put(cpus)
    if row.get('status') == 'env_error':
        print(f"WARNING: {task['instance_id']} environment failed: {row.get('error')}", flush=True)
        row.update(task_number=task['number'], model=MODEL, rollout=rollout, episode_key=key,
                   elapsed_seconds=time.monotonic() - began)
    return row


def reconcile(base, records):
    """Add finished episodes whose progress row was lost to an interrupted driver."""
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    import retain_inference
    retain_inference.RECORDS = records
    progress = base / 'progress.jsonl'
    known = {json.loads(l)['episode_key'] for l in progress.read_text().splitlines() if l.strip()} \
        if progress.exists() else set()
    for ep in sorted((base / 'run' / 'episodes').iterdir()):
        if ep.name in known or not finished(base, ep.name):
            continue
        row = json.loads((ep / 'result.json').read_text())
        if 'episode_key' not in row:  # Worker finished but the driver stopped before annotating the row.
            instance, _, rollout = ep.name.rpartition('__r')
            row.update(instance_id=instance, rollout=int(rollout), episode_key=ep.name, model=MODEL,
                       finished_utc=datetime.fromtimestamp((ep / 'result.json').stat().st_mtime,
                                                           timezone.utc).isoformat())
            write(ep / 'result.json', row)
        retained = retain_inference.retain_episode(ep)
        row.update(retained_directory=str(retained) if retained else None, reconciled=True)
        append(progress, row)


def telemetry(o, base, server, stop):
    probe = ("import urllib.request;print(urllib.request.urlopen("
             "'http://127.0.0.1:30000/metrics',timeout=5).read().decode())")
    while not stop.wait(60):
        with contextlib.suppress(Exception):
            text = call(['docker', 'exec', server, 'python3', '-c', probe], timeout=20)
            metrics = {}
            for line in text.splitlines():
                if line.startswith('sglang:') and not line.startswith('#'):
                    name, _, value = line.rpartition(' ')
                    if '{' in name and 'bucket' not in name:
                        metrics[name.split('{')[0]] = float(value)
            append(base / 'telemetry.jsonl', dict(utc=datetime.now(timezone.utc).isoformat(), **metrics))


def summarize(base, cohort, rollouts):
    rows = [json.loads(line) for line in (base / 'progress.jsonl').read_text().splitlines() if line.strip()] \
        if (base / 'progress.jsonl').exists() else []
    latest = {r['episode_key']: r for r in rows}
    per = {}
    for r in range(1, rollouts + 1):
        done = [latest[episode_key(t, r)] for t in cohort if episode_key(t, r) in latest]
        per[r] = dict(attempted=len(done), resolved=sum(bool((x.get('verification') or {}).get('resolved')) for x in done),
                      errors=sum(x.get('status') != 'complete' for x in done), cohort=len(cohort))
    write(base / 'summary.json', dict(model=MODEL, rollouts=per, updated_utc=datetime.now(timezone.utc).isoformat()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu-uuid', help='RTX 5090 to start a server on (not with --server-name)')
    p.add_argument('--server-name', help='Reuse this running SGLang container on the rollout network (its network alias '
                   'is the same name); it is not started, leased or removed here')
    p.add_argument('--model-dir', type=Path, default=Path('/alex/gemma_swe_artifacts/models/Inkling-2-Mini'))
    p.add_argument('--rollouts', type=int, default=4, help='Last rollout number to run')
    p.add_argument('--first-rollout', type=int, default=1, help='First rollout number to run')
    p.add_argument('--unresolved-only', action='store_true',
                   help='Run only tasks no rollout before --first-rollout has resolved')
    p.add_argument('--cloak-task-libraries', action='store_true',
                   help='Hide installed copies and wheels of the library a task repairs from its agent')
    p.add_argument('--skip-ids', type=Path,
                   help='With --unresolved-only: JSON list of ids to leave out (e.g. reference fix fails the grader)')
    p.add_argument('--task-source', type=Path,
                   help='Directory with tasks.jsonl and snapshots/ to run instead of data/ (e.g. the external '
                   'evaluation set); it also supplies the cloaked library names')
    p.add_argument('--task-ids', type=Path, help='JSON list of ids to run; other tasks are left out')
    p.add_argument('--system-prompt', type=Path, help='Agent system prompt file; default: profiles/pi/system.md')
    p.add_argument('--overlay-dir', type=Path,
                   help='Copy this directory over the written submission (agent.yaml, prompts/, skills/), after --system-prompt')
    p.add_argument('--extra-network', help='Additional Docker network to attach to the actor container')
    p.add_argument('--concurrency', type=int, default=16, help='Concurrent ADK task actors')
    p.add_argument('--max-running-requests', type=int, default=16)
    p.add_argument('--mem-fraction', type=float, help="SGLang --mem-fraction-static; default: SGLang's own")
    p.add_argument('--draft-tokens', type=int, default=8)
    p.add_argument('--no-speculative', action='store_true', help='Serve without DSpark speculative decoding')
    p.add_argument('--sglang-arg', action='append', default=[], help='Extra SGLang server argument (repeatable)')
    p.add_argument('--reasoning-effort', type=float, default=0.0)
    p.add_argument('--top-logprobs', type=int, default=5)
    p.add_argument('--max-output-tokens', type=int, default=8192,
                   help='Static per-call output allowance, as in the submission')
    p.add_argument('--dynamic-output-budget', action='store_true',
                   help='Clamp each call to 32768 minus its input (not available to submissions)')
    p.add_argument('--task-minutes', type=float, default=60)
    p.add_argument('--max-tool-calls', type=int, default=200, help='Per-task tool-call budget (submission: 200)')
    p.add_argument('--cpu-count', type=int, default=24)
    p.add_argument('--cpu-start', type=int, default=0, help='First CPU (in affinity order) for the actor container')
    p.add_argument('--memory-gib', type=int, default=96)
    p.add_argument('--setup-slots', type=int, default=4)
    p.add_argument('--stop-after-minutes', type=float, help='Stop admitting work after this long (tuning windows)')
    p.add_argument('--sglang-image', default=SGLANG_IMAGE)
    p.add_argument('--actor-image', default=ACTOR_IMAGE)
    p.add_argument('--network', default=NETWORK, help='internal Docker network of the server and actors')
    p.add_argument('--task-status', type=Path, help='validator status.jsonl: run the validated tasks of '
                   '--task-source, each in its own actor (benchmarks/opd/external.py)')
    p.add_argument('--task-runtime', type=Path, help='ADK runtime bundle (default: task_env/common.py RUNTIME)')
    p.add_argument('--task-order', type=Path, help='order file (task_id/instance_id rows); default: all validated')
    p.add_argument('--task-cpus', type=int, default=2, help='CPUs per external task actor')
    p.add_argument('--task-memory-gib', type=int, default=8, help='memory per external task actor')
    p.add_argument('--stub-model', action='store_true', help='CPU smoke run: stub_model.py instead of SGLang, no GPU')
    o = p.parse_args()
    if o.task_status and not o.task_source:
        p.error('--task-status needs --task-source')
    if o.task_source:
        o.task_source = o.task_source.resolve()
    base = o.output.resolve()
    if not base.is_relative_to(Path('/alex/gemma_swe_artifacts')):
        p.error('Store rollout outputs on the artifact disk')
    inventory = '' if o.stub_model else call(['nvidia-smi', '--query-gpu=uuid,name', '--format=csv,noheader'])
    if o.stub_model:
        pass
    elif o.server_name:
        if call(['docker', 'inspect', '-f', '{{.State.Running}}', o.server_name]) != 'true':
            p.error(f'{o.server_name} is not running')
    elif not any(line.split(',')[0].strip() == o.gpu_uuid and 'RTX 5090' in line for line in inventory.splitlines()) \
            or o.gpu_uuid == 'GPU-de4ab831-1ea8-9d1b-1077-336952bb134c':
        p.error('Select an allowed RTX 5090 by exact UUID')
    ext, cohort = prepare(o, base)
    shared = any(not t.get('external') for t in cohort)  # Other tasks run in the shared actor.
    records = ROOT / 'benchmarks/inference_records' / base.name
    records.mkdir(parents=True, exist_ok=True)
    run = base / 'run'
    run.mkdir(exist_ok=True)
    (run / 'episodes').mkdir(exist_ok=True)
    reconcile(base, records)
    for name in ['tmp', 'cache']:
        (run / name).mkdir(exist_ok=True)
    cpus = sorted(os.sched_getaffinity(0))[o.cpu_start:o.cpu_start + o.cpu_count]
    config = config_for(o, cpus)
    submission = base / 'submission-source'
    shutil.rmtree(submission, ignore_errors=True)  # Rewritten per launch; launches.jsonl keeps its agent.yaml.
    sys.path.insert(0, str(HERE))
    from agent_profiles import write_mini_submission
    write_mini_submission(submission, config, 'pi')
    if o.system_prompt:
        shutil.copyfile(o.system_prompt, submission / 'prompts/system.md')
    if o.overlay_dir:
        shutil.copytree(o.overlay_dir, submission, dirs_exist_ok=True)
    write(run / 'config.json', config)
    tag = str(os.getpid())
    server, actor = o.server_name or f'inkling-sglang-{tag}', f'inkling-actors-{tag}'
    with contextlib.suppress(subprocess.CalledProcessError):
        call(['docker', 'network', 'create', '--internal', o.network])
    if not o.server_name and not o.stub_model and o.gpu_uuid in call(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader']):
        raise RuntimeError('Selected GPU has a live compute owner')
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    spec = importlib.util.spec_from_file_location('uuid_lease_launcher', ROOT / 'benchmarks/training_perf/run.py')
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    lab = ROOT / 'grpo_workstation_lab/orchestration'
    stop = threading.Event()
    queue = [None]
    for stale in ('fork.sock', 'fork_ready.json', 'server-ready.json', 'submission.zip'):
        with contextlib.suppress(FileNotFoundError):
            (run / stale).unlink()
    launch = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                  sglang=f'reused {server}' if o.server_name else sglang_command(o, server),
                  agent_yaml=(submission / 'agent.yaml').read_text(),
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted((base / 'sources').glob('*.py'))},
                  options={k: str(v) for k, v in vars(o).items()})
    append(base / 'launches.jsonl', launch)
    slots = __import__('queue').Queue()
    for start in range(0, len(cpus) - o.task_cpus + 1, o.task_cpus):
        slots.put(cpus[start:start + o.task_cpus])
    with contextlib.nullcontext() if o.server_name or o.stub_model else launcher.gpu_leases(lab, [o.gpu_uuid]):
        try:
            if not o.server_name:
                call(launch['sglang'])
            actor_command = [
                'docker', 'run', '-d', '--name', actor, '--label', 'inkling_rollouts=' + base.name,
                '--network', o.network, '--cpuset-cpus', ','.join(map(str, cpus)), '--cpus', str(len(cpus)),
                '--memory', f'{o.memory_gib}g', '--memory-swap', f'{o.memory_gib}g', '--shm-size', '8g',
                '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'GEMMA_SWE_DATA_DIR=/private-input/data',
                '-e', f'GEMMA_SWE_WHEELS_DIR={wheels_dir(o)}', '-e', 'PYTHONDONTWRITEBYTECODE=1',
                '-e', 'TMPDIR=/kaggle/working/tmp', '-e', 'HF_HUB_OFFLINE=1',
                '-v', f'{base / "sources"}:/reproduction:ro', '-v', f'{run}:/kaggle/working',
                # Grader-only task inputs; /private-input is unreadable to acting UIDs.
                *(['-v', f'{o.task_source / "tasks.jsonl"}:/private-input/data/tasks.jsonl:ro',
                   '-v', f'{o.task_source / "snapshots"}:/private-input/data/snapshots:ro']
                  if o.task_source and not o.task_status
                  else ['-v', f'{ROOT / "data"}:/private-input/data:ro']),
                '-v', f'{ROOT / "data/wheels"}:{wheels_dir(o)}:ro',
                '-v', f'{submission}:/submission-source:ro',
                '--entrypoint', '/opt/adk/bin/python', o.actor_image, '/reproduction/single_gpu_runtime.py', 'serve']
            with contextlib.suppress(FileNotFoundError):
                (run / 'server-ready.json').unlink()
            if shared:
                call(actor_command)
            if shared and o.extra_network:
                call(['docker', 'network', 'connect', o.extra_network, actor])
            ready_by = time.monotonic() + 1800
            while not shared and not served(server):  # External actors only: wait for the model server here.
                if not running(server):
                    raise RuntimeError(f'{server} exited before readiness')
                if time.monotonic() > ready_by:
                    raise TimeoutError('SGLang readiness budget exhausted')
                time.sleep(5)
            while shared and not (run / 'server-ready.json').exists():
                for name in (server, actor):
                    if call(['docker', 'inspect', '-f', '{{.State.Running}}', name]) != 'true':
                        raise RuntimeError(f'{name} exited before readiness')
                if time.monotonic() > ready_by:
                    raise TimeoutError('SGLang readiness budget exhausted')
                time.sleep(5)
            print('SERVER_READY', flush=True)
            with contextlib.suppress(FileNotFoundError):
                (run / 'fork_ready.json').unlink()
            if shared:
                parent = subprocess.Popen(['docker', 'exec', actor, '/opt/adk/bin/python',
                                           '/reproduction/fork_worker.py', 'serve', '--capacity', str(o.concurrency),
                                           '--seconds', str(30 * 24 * 3600)],
                                          stdout=(base / 'fork_server.log').open('a'), stderr=subprocess.STDOUT)
                ready_by = time.monotonic() + 120
                while not (run / 'fork_ready.json').exists():
                    if parent.poll() is not None or time.monotonic() > ready_by:
                        raise RuntimeError('ADK preload failed')
                    time.sleep(.2)
            threading.Thread(target=telemetry, args=(o, base, server, stop), daemon=True).start()
            tasks = cohort
            if o.task_ids:
                wanted = set(json.loads(o.task_ids.read_text()))
                tasks = [t for t in cohort if t['instance_id'] in wanted]
            if o.unresolved_only:  # Retry passes: only tasks never resolved by any earlier rollout.
                progress = base / 'progress.jsonl'  # Absent on a fresh output that only uses --skip-ids.
                rows = [json.loads(l) for l in progress.read_text().splitlines() if l.strip()] \
                    if progress.exists() else []
                solved = {r['instance_id'] for r in rows if (r.get('verification') or {}).get('resolved')
                          and int(r['rollout']) < o.first_rollout}
                if o.skip_ids:
                    solved |= set(json.loads(o.skip_ids.read_text()))
                tasks = [t for t in tasks if t['instance_id'] not in solved]
                print(f'UNRESOLVED_ONLY {len(tasks)}/{len(cohort)} tasks', flush=True)
            queue = [(r, t) for r in range(o.first_rollout, o.rollouts + 1) for t in tasks
                     if not finished(base, episode_key(t, r))]
            deadline = time.monotonic() + o.stop_after_minutes * 60 if o.stop_after_minutes else None
            pending, active = {}, set()
            with ThreadPoolExecutor(max_workers=o.concurrency) as pool:
                while queue or pending:
                    admit = deadline is None or time.monotonic() < deadline
                    while admit and len(pending) < o.concurrency:
                        pick = next((item for item in queue if item[1]['instance_id'] not in active), None)
                        if pick is None:
                            break
                        queue.remove(pick)
                        active.add(pick[1]['instance_id'])
                        if pick[1].get('external'):
                            pending[pool.submit(run_external, o, base, ext, server, pick[1], pick[0], records, config,
                                                slots)] = pick
                        else:
                            pending[pool.submit(run_episode, o, base, actor, pick[1], pick[0], records)] = pick
                    if not pending:
                        break
                    done, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                    if not done and subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', server],
                                                   capture_output=True, text=True).stdout.strip() != 'true':
                        SERVER_DEAD.set()
                        subprocess.run(['docker', 'rm', '-f', actor], capture_output=True, timeout=60)
                        raise RuntimeError(f'{server} exited during the campaign')
                    for future in done:
                        rollout, task = pending.pop(future)
                        active.discard(task['instance_id'])
                        row = future.result()
                        append(base / 'progress.jsonl', row)
                        if ext is not None:  # Images this run loaded and no longer needs leave the root disk.
                            ext.evict({t['instance_id'] for _, t in queue[:2 * o.concurrency]} | active)
                        summarize(base, cohort, o.rollouts)
                        print(json.dumps({k: row.get(k) for k in ('task_number', 'instance_id', 'rollout', 'status', 'verification',
                                                                  'elapsed_seconds')}, default=str), flush=True)
            write(base / ('completion.json' if not queue else 'window.json'),
                  dict(utc=datetime.now(timezone.utc).isoformat(), remaining=len(queue)))
        finally:
            stop.set()
            # Actor first: stopping SGLang under live episodes would record connection errors as model errors.
            for name, log in ((actor, 'actors.log'),)[0 if shared else 1:] + (() if o.server_name else ((server, 'sglang.log'),)):
                with (base / log).open('a') as stream:
                    subprocess.run(['docker', 'logs', name], stdout=stream, stderr=subprocess.STDOUT, timeout=60)
                subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=60)
            for name in ['summary.json', 'progress.jsonl', 'cohort.json', 'launches.jsonl', 'telemetry.jsonl',
                         'cohort_provenance.json', 'completion.json']:
                if (base / name).is_file():
                    shutil.copyfile(base / name, records / name)
    print('ROLLOUTS_DONE' if not queue else 'WINDOW_DONE', flush=True)


if __name__ == '__main__':
    main()
