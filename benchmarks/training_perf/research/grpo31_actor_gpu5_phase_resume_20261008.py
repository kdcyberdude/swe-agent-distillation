"""Default-off GPU5 PP1 startup/capacity/sampler phase; no GRPO cycle claim."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import grpo31_actor_gpu5_service_resume_20261008 as actor
d = actor.d
TEMPLATE = Path(__file__).with_name('grpo31-actor-gpu5-resume-20261008-service-template-v1.json')
SETUP_SECONDS, CAPACITY_SECONDS, SHORT_SECONDS, CLEANUP_SECONDS = 220, 530, 45, 45


PREPARATION = Path(__file__).with_name('grpo31-actor-gpu5-resume-20261008-preparation-v1.json')


def admit(path):
    plan = d.read(path); prepared = d.read(PREPARATION)
    d.require(path == PREPARATION.with_name('grpo31-actor-gpu5-resume-20261008-admitted-plan-v2.json')
        and plan['dispatch_admitted'] is True and plan['default_off'] is False,
        'Explicit root-admitted bounded GPU5 phase required')
    allowed = {'root_source_admission'}
    d.require(set(plan) - set(prepared) <= allowed, 'Unexpected admission fields')
    for key, value in prepared.items():
        if key not in ('dispatch_admitted', 'default_off', 'source_sha256'):
            d.require(plan[key] == value, 'Protected preparation changed: ' + key)
    d.require(all(plan['source_sha256'].get(name) == digest for name, digest in prepared['source_sha256'].items()),
        'Complete source closure retained')
    review = plan['root_source_admission']
    d.require(set(review) == {'path', 'sha256'} and d.sha(review['path']) == review['sha256'],
        'Exact root source admission required')
    for name, digest in plan['source_sha256'].items():
        d.require(d.sha(name) == digest, 'Root-admitted source changed: ' + name)
    return dict(path=str(path), sha256=d.sha(path))


def support():
    sys.path.insert(0, str(d.LAB / 'orchestration'))
    import qatservicev90_eval_parent_support_v1 as p
    import lease_run
    return p, lease_run


def inherited_queue_lease(output):
    """Use inherited queue lock descriptions; never call a second lab launcher."""
    job = d.read(output.parent / 'job.json')
    d.require(job['gpus'] == [5] and job['kind'] == 'diagnostic'
        and job['timeout_seconds'] == 900 and job['cpu_threads'] == 9 and job['max_ram_gib'] == 68
        and job['root_authorized_once'] is True and str(Path(__file__).resolve()) in job['source_sha256'],
        'Explicit actor-only root queue admission')
    d.require(job.get('diagnostic_timing') is True and job.get('environment') == {}
        and job['max_gpu_memory_mib'] == {'5': 30000}
        and admitted_plan['path'] in job['source_sha256']
        and job['source_sha256'][admitted_plan['path']] == admitted_plan['sha256']
        and job['command'] == [str(d.ROOT / 'benchmarks/.venv/bin/python'), str(Path(__file__).resolve()),
            '--run', '--plan', admitted_plan['path'], '--output', '{output}'],
        'Exact admitted diagnostic command/resources')
    for path, digest in job['source_sha256'].items():
        d.require(d.sha(path) == digest, 'Queue source changed: ' + path)
    gpu = d.read(d.LAB / 'inventory/hardware.json')['gpus'][5]['uuid']
    wanted = {str(d.LAB / 'orchestration/lease.lock'): fcntl.LOCK_SH,
              str(d.LAB / 'orchestration/gpu-leases' / (gpu + '.lock')): fcntl.LOCK_EX}
    found = {}
    for path in Path('/proc/self/fd').iterdir():
        try: target = os.readlink(path)
        except FileNotFoundError: continue
        if target in wanted:
            descriptor = int(path.name)
            fcntl.flock(descriptor, wanted[target] | fcntl.LOCK_NB)
            found[target] = descriptor
    d.require(set(found) == set(wanted), 'Inherited global/UUID queue lease descriptors required')
    d.require(d.read(d.LAB / 'orchestration/state.json')['active_lab_jobs'] == [], 'No legacy live job')
    return dict(job_sha256=d.sha(output.parent / 'job.json'), admitted_plan=admitted_plan, inherited_lock_descriptors=found,
                lifetime='Controller owns queue locks through exact child cleanup; child has an independent hard stop')


def service_argv(manifest, cpus):
    _, lease = support()
    values = lease.systemd_command(manifest)
    # systemd child is outside the controller process group: hard limits and affinity are explicit.
    index = values.index(manifest['command'][0])
    values[index:index] = ['--property=AllowedCPUs=' + ','.join(map(str, cpus)),
        '--setenv=OMP_NUM_THREADS=8', '--setenv=MKL_NUM_THREADS=8', '--setenv=OPENBLAS_NUM_THREADS=8',
        '--setenv=PYTHONDONTWRITEBYTECODE=1']
    return values


def cleanup(p, owner, manifest, deadline):
    """Signal only the exact saved process epoch; retain terminal/cgroup/TMP proofs."""
    ops = p.Ops()
    if ops.show(owner['unit']).get('ActiveState') in ('active', 'activating'):
        now = p.identity(ops, owner['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
        d.require(all(now[k] == owner[k] for k in ('main_pid', 'main_start_ticks', 'control_group')), 'Cleanup epoch changed')
        ops.terminate_exact_pid(owner['main_pid'], owner['main_start_ticks'])
    terminal = None
    while time.monotonic() < deadline:
        try:
            terminal = p.terminal_owned(ops, owner); break
        except RuntimeError: time.sleep(.2)
    d.require(terminal is not None, 'Owned service did not drain within cleanup budget')
    out = Path(manifest['resource_request']['artifact_root'])
    identity_path = out / 'private_TMP_identity.json'
    tmp_closed = {'created': identity_path.exists(), 'removed': False}
    if identity_path.exists():
        row = d.read(identity_path); path = Path(row['path']); stat = path.lstat()
        d.require(path == actor.private_tmp(manifest['id']) and not path.is_symlink()
            and row['unit'] == owner['unit'] and row['invocation_id'] == owner['invocation_id']
            and stat.st_dev == row['device'] and stat.st_ino == row['inode'] and stat.st_uid == os.getuid(),
            'Exact private TMP identity before removal')
        shutil.rmtree(path); tmp_closed.update(removed=True, witness=row)
    return dict(terminal=terminal, private_TMP=tmp_closed)


def short_body():
    return dict(model=d.MODEL.name, messages=[{'role': 'user', 'content': 'Reply with only the word OK.'}],
        n=1, max_tokens=8, stream=False, ignore_eos=False, temperature=1.0, top_p=1.0, top_k=0,
        min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
        seed=42, logprobs=True, top_logprobs=0, return_token_ids=True,
        chat_template_kwargs={'enable_thinking': True})


def raw_short_gate(out, manifest):
    value = d.read(out / 'response.json'); body = d.read(out / 'request.json')
    choices = value.get('choices', [])
    d.require(body == short_body() and value['model'] == d.MODEL.name and len(choices) == 1,
              'Actual unchanged short diagnostic request/model')
    choice = choices[0]; prompt = value.get('prompt_token_ids'); tokens = choice.get('token_ids')
    entries = choice.get('logprobs', {}).get('content')
    vocabulary = d.read(d.MODEL / 'config.json')['text_config']['vocab_size']
    d.require(isinstance(prompt, list) and prompt and isinstance(tokens, list) and 0 < len(tokens) <= 8
        and isinstance(entries, list) and len(entries) == len(tokens)
        and all(type(token) is int and 0 <= token < vocabulary for token in prompt + tokens)
        and all(type(row['logprob']) in (int, float) and math.isfinite(row['logprob']) and row['logprob'] <= 0 for row in entries)
        and value['usage']['prompt_tokens'] == len(prompt)
        and value['usage']['completion_tokens'] == len(tokens), 'Finite raw action density/token/usage evidence')
    return dict(response_id=value['id'], prompt_tokens=len(prompt), output_tokens=len(tokens),
        raw_behavior_logprobs=[row['logprob'] for row in entries], optimizer_admission=False,
        strict_native_density_qualified=False, original_mean_max_limits=[.02, .10],
        scope='Raw request and unchanged sampler/head capture only; full source/token/density audit remains required')


def execute(output):
    began = time.monotonic(); p, _ = support()
    output.mkdir(mode=0o700)
    lease = inherited_queue_lease(output)
    template = d.read(TEMPLATE)
    expected = actor.build('actor', template['id'], template['resource_request']['ports'][0], False)
    d.require(template == expected, 'Current sealed actor template/source/model/boot differs')
    manifest = dict(template, root_authorized_once=True)
    out = Path(manifest['resource_request']['artifact_root']); out.mkdir(mode=0o700)
    d.write(out / 'manifest.json', manifest)
    d.preflight(out / 'manifest.json', 'actor')
    d.write(out / 'parent_admission_v1.json', dict(root_authorized_once=True, optimizer_admission=False,
        manifest_sha256=d.sha(out / 'manifest.json'), queue_lease=lease, diagnostic_only=True))
    d.require(not actor.private_tmp(manifest['id']).exists(), 'Fresh private TMP required')
    with socket.socket() as sock: sock.bind(('127.0.0.1', manifest['resource_request']['ports'][0]))
    d.require(p.Ops().show(manifest['unit']).get('ActiveState') not in ('active', 'activating'), 'Target service already owned')
    cpus = sorted(os.sched_getaffinity(0)); d.require(len(cpus) == 9, 'Eight service CPUs plus one controller CPU')
    argv = service_argv(manifest, cpus[:8])
    os.sched_setaffinity(0, {cpus[8]})
    d.write(out / 'parent_launch_attempt_v2.json', dict(argv=argv, queue_lease=lease, service_CPU_affinity=cpus[:8],
        controller_CPU_affinity=cpus[8:], controller_and_HTTP_child_address_space_cap_each_bytes=2**30,
        child_memory_limit_bytes=64 * 2**30, child_RSS_outside_parent_process_group=True,
        hard_service_lifetime_seconds=840, hard_stop_seconds=20))
    owner = None; result = None; error = None; closed = None; launch_attempted = False
    def interrupted(signum, frame): raise RuntimeError('Controller interrupted: ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    try:
        launch_attempted = True
        launched = subprocess.run(argv, capture_output=True, text=True, timeout=15, check=False)
        d.write(out / 'parent_launch_return_v2.json', dict(returncode=launched.returncode, stdout=launched.stdout, stderr=launched.stderr))
        d.require(launched.returncode == 0, 'Owned systemd launch failed')
        invocation = p._returned_invocation(manifest['unit'], launched.stderr)
        allowed = [manifest['command'][2:], manifest['actor_argv'],
                   [str(d.ROOT / 'benchmarks/.venv/bin/python'), *manifest['actor_argv']]]
        owner = p.identity(p.Ops(), manifest['unit'], allowed, invocation=invocation)
        owner['allowed_cmdlines'] = allowed
        d.write(out / 'parent_owned_v1.json', owner)
        startup_deadline = began + SETUP_SECONDS
        while time.monotonic() < startup_deadline:
            actor.owned(out / 'manifest.json')
            try:
                with urllib.request.urlopen('http://127.0.0.1:' + str(manifest['resource_request']['ports'][0]) + '/health', timeout=2) as response:
                    if response.status == 200: break
            except (OSError, urllib.error.URLError): time.sleep(.3)
        else: raise TimeoutError('Current actor setup exceeded 220 seconds')
        d.write(out / 'ready_v2.json', dict(owner=owner, elapsed_seconds=time.monotonic() - began))
        command = [sys.executable, str(Path(__file__).resolve()), '--run', '--request-kind', 'capacity',
                   '--manifest', str(out / 'manifest.json'), '--output', str(out / 'capacity')]
        subprocess.run(command, timeout=CAPACITY_SECONDS, check=True)
        capacity = d.balanced_gate({'path': str(out / 'capacity/result.json'), 'sha256': d.sha(out / 'capacity/result.json')}, out / 'manifest.json')
        short_command = list(command)
        short_command[4] = 'short'; short_command[-1] = str(out / 'short')
        subprocess.run(short_command, timeout=SHORT_SECONDS, check=True)
        short = raw_short_gate(out / 'short', manifest)
        result = dict(status='current31b_balanced_capacity_and_raw_short_request_complete', capacity=capacity,
            short=short, strict_native_density_qualified=False, optimizer_admission=False, K6_admission=False)
    except BaseException as exc:
        error = dict(type=type(exc).__name__, message=str(exc))
    finally:
        if owner is not None:
            try: closed = cleanup(p, owner, manifest, min(began + 880, time.monotonic() + CLEANUP_SECONDS))
            except BaseException as exc: error = dict(prior_error=error, cleanup_error=repr(exc))
        elif launch_attempted:
            # An unresolved launch must retain the inherited lease while the
            # independently capped child drains. No unverified PID is signalled.
            ops = p.Ops(); observed = None
            while time.monotonic() < began + 880:
                observed = ops.show(manifest['unit'])
                group = observed.get('ControlGroup', '')
                if observed.get('ActiveState') not in ('active', 'activating', 'deactivating') \
                        and int(observed.get('MainPID', '0')) == 0 \
                        and (not group or not ops.cgroup_pids(group)):
                    break
                time.sleep(.2)
            d.write(out / 'unresolved_launch_drain.json', dict(observed=observed,
                elapsed_seconds=time.monotonic() - began, no_unverified_signal=True,
                inherited_queue_lease_retained_through_wait=True, admission=False))
        d.write(output / 'result.json', dict(schema='grpo31_actor_gpu5_phase_result_v1', elapsed_seconds=time.monotonic() - began,
            service_artifact_root=str(out), queue_lease=lease, result=result, error=error, cleanup=closed,
            optimizer_admission=False, K6_admission=False, strict_native_density_qualified=False,
            unresolved_launch_uses_hard_child_auto_stop=owner is None))
    d.require(error is None and closed is not None, 'Diagnostic failed; retain exact failure and child hard-stop bounds')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--request-kind', choices=('capacity', 'short'))
    parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(dict(status='DEFAULT_OFF', GPU_calls=0, service_launches=0)))
        raise SystemExit(0)
    d.require(args.output is not None, 'Explicit output required')
    # The systemd actor has its own 64 GiB MemoryMax. Controller/request/helper
    # subprocesses inherit 1 GiB address-space limits; at most three are live.
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    if args.request_kind:
        if args.request_kind == 'short':
            body_path = args.output.parent / 'short-request-body.json'
            d.write(body_path, short_body())
            actor.request(args.manifest, args.output, body_path=body_path)
        else: actor.request(args.manifest, args.output, capacity=True)
    else:
        d.require(args.manifest is None and args.plan is not None, 'Execution uses only the sealed service template and admitted plan')
        admitted_plan = admit(args.plan.resolve())
        execute(args.output.resolve())
