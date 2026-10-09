"""Default-off prospective E2B cycle parent; root must supply runtime proofs.

Only inherited GPU0/2 leases are used. Collection, original core objective,
learner export and fresh restore stay in their existing callbacks. Import and
CPU tests create no CUDA contexts, HTTP requests, Docker containers or services.
"""
import argparse
import importlib.util
import math
from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.error
from urllib.request import Request, urlopen
import uuid

import e2b_actor_density_v1 as owner
import e2b_owner_snapshot_v1 as owner_evidence
import e2b_full_cycle_learner_v1 as learner
from e2b_public_episode_v1 import require, sha
from e2b_cycle_runtime_witness_v1 import check_realized

HERE, ROOT, UUIDS = owner.HERE, owner.ROOT, owner.UUIDS
PYTHON = ROOT/'benchmarks/.venv/bin/python'
ENTRY = HERE/'e2b_actor_chat_entry_v1.py'
COLLECTOR = HERE/'e2b_public_episode_worker_v1.py'
LEARNER = HERE/'e2b_full_cycle_learner_v1.py'
ENERGY = HERE.parent/'energy.py'
DOCKER = '/usr/bin/docker'
LABEL = 'codex.e2b_cycle_owner'


def read(path):
    return json.loads(Path(path).read_text())


def pinned(link):
    require(sha(link['path']) == link['sha256'], 'Pinned proof changed')
    return read(link['path'])


def recipe_digest(packet):
    value = {k: packet[k] for k in ('actor', 'actor_overrides', 'actor_extra_environment')}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def head_gate(fields, sources):
    check_realized(fields)
    require(fields['CUDA_VISIBLE_DEVICES'] == UUIDS[0]
            and fields['base_model_path'] == str(ROOT/'models/gemma-4-E2B-it')
            and type(fields['worker_pid']) is int and fields['worker_pid'] > 0
            and sources.get(fields['processor_source']) == fields['processor_source_sha256'],
            'Actual actor head UUID/base/source binding differs')
    return fields


def admission(packet):
    # The existing learner gate rejects the currently failed density proof before
    # any runtime action; no local constructor can manufacture admission.
    learner.preflight(packet, {'actor_identity': packet['identity'], 'cycle_id': packet['cycle_id'], 'rollouts': []})
    density = pinned(packet['density_packet'])
    proof = pinned(packet['density_qualification'])
    for path in (HERE/'analyze_e2b_actor_density_v4.py', HERE/'analyze_e2b_actor_density_v5.py'):
        require(packet['source_sha256'].get(str(path)) == sha(path), 'Independent density reader source absent/changed')
    from analyze_e2b_actor_density_v5 import detailed
    runtime_path = Path(packet['density_qualification']['path'])
    require(runtime_path.name == 'density-diagnostic.json' and runtime_path.parent.name == 'worker',
            'Original retained density job output required')
    reviewed = detailed(runtime_path.parent.parent)
    require(reviewed['status'] == 'density_pilot_pass' and reviewed['runtime_witness_complete']
            and reviewed['cleanup_owned_PIDs_absent_final_GPU_snapshot']
            and all(row['passed'] for row in reviewed['density_checks']), 'Original actor/native evidence not independently complete')
    require(proof['server_recipe'] == density['actor']
            and proof['server_recipe_override'] == density['actor_overrides']
            and proof['sources'] == density['source_sha256'] and bool(proof['sources']),
            'Passing density proof is not bound to the original actor recipe/sources')
    for path, digest in density['source_sha256'].items():
        require(sha(path) == digest, 'Qualified actor dependency changed: '+path)
    head_gate(proof['realized_head_witness'], packet['source_sha256'])
    require(proof['realized_head_after_requests'] == proof['realized_head_witness'],
            'Qualified actor realized head changed during density requests')
    require(all(r['passed'] for r in proof['native']['rows']) and len(proof['native']['rows']) == 4,
            'Complete actual native density rows required')
    require(packet['gpus'] == [0, 2] and packet['server_cores'] == list(range(8))
            and packet['learner_cores'] == list(range(8, 12)) and packet['collector_cores'] == [12, 13]
            and packet['task_id'] == 'fastapi_14301' and packet['episode_timeout_seconds'] == 120
            and packet['update_timeout_seconds'] == packet['restore_timeout_seconds'] == 120
            and packet['parent_timeout_seconds'] == 1200,
            'Prepared GPU/CPU/task/phase bounds changed')
    require(len(packet['seeds']) == 6 and len(set(packet['seeds'])) == 6
            and all(type(seed) is int for seed in packet['seeds'])
            and re.fullmatch(r'[A-Za-z0-9_-]+', packet['cycle_id']), 'Fresh K6 seeds/cycle required')
    adapter = packet['initial_adapter']
    require(Path(adapter['path']) == Path(adapter['directory'])/'adapter_model.safetensors'
            and sha(adapter['path']) == packet['identity']['adapter_sha256']
            == density['adapter']['export']['safetensors_file_sha256'], 'Qualified acting adapter bytes differ')
    chat = pinned(packet['chat_transport_qualification'])
    require(chat['status'] == 'chat_transport_pass' and chat['request_max_tokens'] == 512
            and chat['engine_terminal_verified'] and chat['all_actions_captured']
            and chat['native_density_passed'] and chat['actor_recipe_sha256'] == recipe_digest(packet)
            and chat['adapter_sha256'] == packet['identity']['adapter_sha256']
            and bool(chat['source_sha256']) and all(packet['source_sha256'].get(path) == digest
                for path, digest in chat['source_sha256'].items()),
            'Actual separately qualified chat512 transport required before K6')
    require(bool(chat['evidence_sha256']), 'Original chat transport evidence required')
    for path, digest in chat['evidence_sha256'].items():
        require(sha(path) == digest, 'Original chat transport evidence changed')
    require(all(chat['source_sha256'].get(str(path)) == sha(path) for path in
        (ENTRY, HERE/'e2b_chat_sampler_witness_v1.py', HERE/'e2b_cycle_runtime_witness_v1.py')),
        'Actual chat observer/source fingerprint incomplete')
    # Read-only observer changes need their own chat proof; all math/server flags
    # and extra environment must agree with the completed density configuration.
    def math_flags(flags):
        result, skip = [], False
        for flag in flags:
            if skip:
                skip = False
            elif flag == '--worker-extension-cls':
                skip = True
            else:
                result.append(flag)
        return result
    require(packet['actor'] == density['actor']
            and math_flags(packet['actor_overrides']) == math_flags(density['actor_overrides'])
            and packet['actor_extra_environment'] == density['actor_extra_environment']
            and packet['actor_overrides'][packet['actor_overrides'].index('--worker-extension-cls')+1]
                == 'e2b_cycle_runtime_witness_v1.CycleWitness', 'Qualified arithmetic/server flags changed')
    require(sha(learner.CORE) == learner.CORE_SHA, 'Immutable cycle core changed')
    mandatory = (Path(__file__), ENTRY, COLLECTOR, LEARNER, learner.CORE, HERE/'e2b_actor_density_v1.py',
                 HERE/'e2b_public_episode_v1.py', HERE/'e2b_chat_capture_v1.py',
                 HERE/'e2b_chat_sampler_witness_v1.py', HERE/'e2b_cycle_runtime_witness_v1.py',
                 HERE/'e2b_owner_snapshot_v1.py', ENERGY)
    require(all(packet['source_sha256'].get(str(path)) == sha(path) for path in mandatory),
            'Parent/callback/observer source fingerprint incomplete')
    return density


def docker_intent(args, directory, token, index, workspace_directory):
    """Record exact child invocation before Docker may create a container."""
    require(args[:2] in (['docker', 'run'], [DOCKER, 'run']), 'Unexpected container command')
    require('--name' in args and '--mount' in args and '--label' not in args and '--cidfile' not in args
            and not any(value.startswith('--cpuset-cpus') for value in args),
            'Original named workspace Docker command required')
    name = args[args.index('--name')+1]
    require(re.fullmatch(r'minisweagent-[0-9a-f]{8}|verify-'+str(os.getpid())+'-fastapi_14301', name),
            'Original collector-specific container name required')
    mounts = [args[i+1] for i, value in enumerate(args) if value == '--mount']
    workspaces = [x.split('src=', 1)[1].split(',', 1)[0] for x in mounts if 'dst=/workspace' in x]
    allowed = {str((workspace_directory/'workspace').resolve()),
               str((workspace_directory/'verification/workspace').resolve())}
    require(len(workspaces) == 1 and str(Path(workspaces[0]).resolve()) in allowed,
            'Container workspace is not owned by this fresh collector')
    require('--memory=8g' in args and '--cpus=2' in args and '--pids-limit=256' in args,
            'Original bounded Docker limits required')
    cid = directory/f'docker{index}.cid'
    intent = {'token': token, 'collector_pid': os.getpid(), 'name': name,
        'workspace': str(Path(workspaces[0]).resolve()), 'cidfile': str(cid),
        'created_after_unix': time.time(), 'original_command': list(args)}
    owner.write(directory/f'docker{index}.intent.json', intent)
    return intent, [args[0], 'run', '--cpuset-cpus=12,13', '--label', LABEL+'='+token,
        '--label', 'codex.e2b_collector_pid='+str(os.getpid()), '--cidfile', str(cid), *args[2:]]


def container_owned(value, intent):
    labels = value['Config'].get('Labels') or {}
    mounts = {str(Path(x['Source']).resolve()) for x in value['Mounts'] if x['Destination'] == '/workspace'}
    require(labels.get(LABEL) == intent['token']
            and labels.get('codex.e2b_collector_pid') == str(intent['collector_pid'])
            and value['Name'].removeprefix('/') == intent['name'] and mounts == {intent['workspace']},
            'Container ownership/workspace differs; refuse removal')
    return value['Id']


def container_compliant(value):
    return (value['Config']['Image'] == 'gemma-swe-sandbox:public'
        and value['HostConfig']['Memory'] == 8*2**30 and value['HostConfig']['NanoCpus'] == 2*10**9
        and value['HostConfig']['PidsLimit'] == 256 and value['HostConfig']['CpusetCpus'] == '12,13'
        and not value['HostConfig']['Privileged'])


def cleanup_containers(directory, token, run=subprocess.run):
    """Only exact recorded CID/name plus labels/workspace may earn cleanup."""
    closed = []
    for path in sorted(Path(directory).glob('docker*.intent.json')):
        intent = read(path)
        require(intent['token'] == token, 'Foreign container intent in owned directory')
        cid = Path(intent['cidfile'])
        identifier = cid.read_text().strip() if cid.exists() else intent['name']
        result = run([DOCKER, 'container', 'inspect', identifier], capture_output=True, text=True, timeout=5)
        if result.returncode:
            require('No such' in result.stderr, 'Cannot verify container closure')
            closed.append({'intent': str(path), 'already_absent': True})
            continue
        values = json.loads(result.stdout)
        require(len(values) == 1, 'One owned container expected')
        identifier = container_owned(values[0], intent)
        compliant = container_compliant(values[0])
        removed = run([DOCKER, 'rm', '-f', identifier], capture_output=True, text=True, timeout=10)
        require(removed.returncode == 0 or 'No such' in removed.stderr, 'Owned container cleanup failed')
        check = run([DOCKER, 'container', 'inspect', identifier], capture_output=True, text=True, timeout=5)
        require(check.returncode != 0 and 'No such' in check.stderr, 'Owned container remains')
        closed.append({'intent': str(path), 'container_id': identifier, 'removed': True, 'resource_compliant': compliant})
        require(compliant, 'Owned container removed after resource/recipe violation; reject job')
    return closed


@contextmanager
def collector_docker_receipts(directory, token, workspace_directory):
    # Scoped to this fresh collector process; shared runner source stays intact.
    original, index = subprocess.run, 0
    def recorded(args, *positional, **kwargs):
        nonlocal index
        if isinstance(args, (list, tuple)) and list(args[:2]) in (['docker', 'run'], [DOCKER, 'run']):
            directory.mkdir(parents=True, exist_ok=True)
            # mini-SWE cleanup is asynchronous: close our previous container
            # before the verifier creates its next one; never overlap two8GiB.
            cleanup_containers(directory, token, original)
            _, args = docker_intent(list(args), directory, token, index, workspace_directory)
            index += 1
        return original(args, *positional, **kwargs)
    subprocess.run = recorded
    try:
        yield
    finally:
        subprocess.run = original


def stop_process(process, known=None):
    """Stop a selected role; final global drain also catches adopted children."""
    identities = {**(known or {}), **owner.tree(process.pid)}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        identities.update(owner.tree(process.pid))
        for pid, row in identities.items():
            try:
                fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
                if int(fields[19]) == row['ticks']:
                    os.kill(pid, sig)
            except (FileNotFoundError, ProcessLookupError):
                pass
        if sig == signal.SIGTERM:
            time.sleep(.2)
    process.wait(timeout=2)
    deadline = time.monotonic()+2
    for pid, row in identities.items():
        try:
            while True:
                fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
                if int(fields[19]) != row['ticks'] or fields[0] == 'Z':
                    break
                require(time.monotonic() < deadline, 'Owned descendant remains after termination')
                time.sleep(.02)
            if fields[0] == 'Z':
                try:
                    os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pass
        except FileNotFoundError:
            pass


def drain_owned(processes):
    stopped = owner.stop_owned(processes)
    deadline = time.monotonic()+2
    while set(owner.tree(os.getpid()))-{os.getpid()} and time.monotonic() < deadline:
        try:
            os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            pass
        time.sleep(.02)
    require(not (set(owner.tree(os.getpid()))-{os.getpid()}), 'Owned descendant remains after final drain')
    return stopped



class PhaseEnergy:
    """Exclusive board-counter intervals; semantic completion is separate."""
    def __init__(self, sampler, uuids, output, initialization_error=None):
        self.sampler, self.uuids = sampler, tuple(uuids)
        self.boundaries, self.phases, self.errors = [], [], []
        self.active = None
        self.path = Path(output)/'board-energy-boundaries.jsonl'
        with self.path.open('x'):
            pass
        if initialization_error:
            self.errors.append({'kind': 'initialization', 'error': initialization_error})
        self.capture('runtime_cycle_begin')

    def capture(self, label):
        wall_before = time.monotonic()
        error = None
        try:
            require(self.sampler is not None, 'BoardEnergy initialization unavailable')
            raw = self.sampler.snapshot()
            require(isinstance(raw, dict), 'BoardEnergy snapshot is not a mapping')
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            raw = {'monotonic_seconds': time.perf_counter(), 'millijoules': {u: None for u in self.uuids}}
            self.errors.append({'kind': 'snapshot', 'boundary': label, 'error': error})
        event = {'index': len(self.boundaries), 'boundary': label, 'counter_snapshot': raw,
                 'wall_before_monotonic': wall_before, 'wall_after_monotonic': time.monotonic(), 'error': error}
        self.boundaries.append(event)
        with self.path.open('a') as stream:
            stream.write(json.dumps(event)+'\n')
        return event

    def interval(self, events):
        before, after = events[0]['counter_snapshot'], events[-1]['counter_snapshot']
        unavailable = {u: [] for u in self.uuids}
        for a, b in zip(events, events[1:]):
            for u in self.uuids:
                x = a['counter_snapshot'].get('millijoules', {}).get(u)
                y = b['counter_snapshot'].get('millijoules', {}).get(u)
                if type(x) is not int or type(y) is not int or x < 0 or y < 0:
                    unavailable[u].append({'from_boundary': a['index'], 'to_boundary': b['index'], 'reason': 'missing_or_invalid_counter'})
                elif y < x:
                    unavailable[u].append({'from_boundary': a['index'], 'to_boundary': b['index'], 'reason': 'counter_reset'})
        result = {'method': 'NVML cumulative GPU board energy', 'seconds': None,
                  'per_gpu_joules': {u: None for u in self.uuids}, 'joules': None}
        try:
            require(self.sampler is not None, 'BoardEnergy initialization unavailable')
            normalized = [{**value, 'millijoules': {u: value.get('millijoules', {}).get(u) for u in self.uuids}}
                          for value in (before, after)]
            result = self.sampler.interval(*normalized)
            require(math.isfinite(result['seconds']) and result['seconds'] > 0,
                    'Counter interval has missing/nonpositive duration')
            for a, b in zip(events, events[1:]):
                require(math.isfinite(a['counter_snapshot']['monotonic_seconds'])
                        and b['counter_snapshot']['monotonic_seconds'] > a['counter_snapshot']['monotonic_seconds'],
                        'Counter timestamps did not advance at every boundary')
            for u in self.uuids:
                if unavailable[u]:
                    result['per_gpu_joules'][u] = None
            result['joules'] = (sum(result['per_gpu_joules'].values())
                               if all(v is not None for v in result['per_gpu_joules'].values()) else None)
        except Exception as exc:
            self.errors.append({'kind': 'interval', 'from_boundary': events[0]['index'],
                                'to_boundary': events[-1]['index'], 'error': f'{type(exc).__name__}: {exc}'})
            result.update(per_gpu_joules={u: None for u in self.uuids}, joules=None)
        seconds = result['seconds']
        result['per_gpu_mean_board_watts'] = {
            u: j/seconds if j is not None and seconds is not None and seconds > 0 else None
            for u, j in result['per_gpu_joules'].items()}
        result['mean_gpu_board_watts'] = (result['joules']/seconds
            if result['joules'] is not None and seconds is not None and seconds > 0 else None)
        result.update(counter_coverage_complete=all(j is not None for j in result['per_gpu_joules'].values()),
            unavailable_counter_intervals=unavailable,
            scope='Selected GPU0/2 boards, including idle/waits and baseline graphics; excludes CPU/RAM/PSU losses')
        return result

    def begin(self, phase):
        require(self.active is None, 'Board-energy phases must not overlap')
        self.active = (phase, self.capture(phase+':begin'))

    def end(self, completed, error=None):
        phase, before = self.active
        after = self.capture(phase+':end')
        self.active = None
        row = {'phase': phase, 'completed': completed, 'error': error,
               'wall_seconds': after['wall_after_monotonic']-before['wall_before_monotonic'],
               'before': before, 'after': after, 'measured_board_energy': self.interval([before, after]),
               'timing_scope': 'Exclusive parent callback interval; counter samples bracket its work and waits'}
        self.phases.append(row)
        return row

    @contextmanager
    def phase(self, name):
        self.begin(name)
        completed, error = False, None
        try:
            yield
            completed = True
        except BaseException as exc:
            error = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            self.end(completed, error)

    def finish(self, completed, preflight_seconds):
        require(self.active is None, 'Final energy boundary must follow cleanup')
        self.capture('runtime_cycle_end')
        measured = self.interval(self.boundaries)
        phase_pairs = {(p['before']['index'], p['after']['index']): p['phase'] for p in self.phases}
        partition = [{'phase': phase_pairs.get((a['index'], b['index']), 'parent_handoff_validation_wait'),
                      'from_boundary': a['index'], 'to_boundary': b['index'],
                      'measured_board_energy': self.interval([a, b])}
                     for a, b in zip(self.boundaries, self.boundaries[1:])]
        return {'method': 'NVML cumulative GPU board energy', 'gpu_uuids': self.uuids,
                'completed': completed, 'measured_runtime_cycle_energy': measured,
                'complete_parent_energy': None, 'parent_wall_before_first_counter_seconds': preflight_seconds,
                'phases': self.phases, 'nonoverlapping_interval_partition': partition,
                'raw_boundaries': self.boundaries, 'raw_boundary_file': str(self.path), 'measurement_errors': self.errors,
                'scope': 'First counter after admission/resource baseline/NVML initialization through final owned cleanup; includes both actor startups and idle/waits. Admission/baseline/init and final report serialization are not covered.',
                'completion_scope': 'completed describes the full-cycle semantic result, independent of valid physical energy for a failed execution prefix',
                'reset_scope': 'Counter failures and resets visible at captured boundaries invalidate coverage; no reset detection between boundaries is claimed',
                'original_phase_rows': 'Existing wait/startup timing rows remain inclusive, may overlap this exclusive ledger, and must not be summed with it'}


class Parent:
    def __init__(self, packet, output):
        self.packet, self.output = packet, Path(output)
        self.processes, self.roles, self.attempts, self.phases = [], {}, [], []
        self.pid_roles = {}
        self.actor, self.actor_index, self.rpc_index = None, 0, 0
        self.board = None
        self.began, self.token = time.monotonic(), uuid.uuid4().hex


    def start_board_energy(self):
        sampler, error = None, None
        try:
            spec = importlib.util.spec_from_file_location('e2b_cycle_board_energy', ENERGY)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sampler = module.BoardEnergy([UUIDS[i] for i in (0, 2)])
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        self.board = PhaseEnergy(sampler, [UUIDS[i] for i in (0, 2)], self.output, error)
        self.energy_preflight_seconds = self.board.boundaries[0]['wall_before_monotonic']-self.began

    @contextmanager
    def energy_phase(self, name):
        if self.board is None:
            yield
        else:
            with self.board.phase(name):
                yield

    def collect(self, index, identity, cycle_id):
        with self.energy_phase(f'collector{index}'):
            return self._collect(index, identity, cycle_id)

    def learn(self, rollouts, document):
        with self.energy_phase('learner_update_export'):
            return self._learn(rollouts, document)

    def learner_phase(self, phase, export=None):
        if phase == 'restore':
            with self.energy_phase('fresh_learner_restore'):
                return self._learner_phase(phase, export)
        return self._learner_phase(phase, export)

    def reload_actor(self, export):
        with self.energy_phase('actor_stop_fresh_reload_activation'):
            return self._reload_actor(export)

    def gate(self):
        require(time.monotonic()-self.began < 1170, 'Parent1200s budget must retain cleanup room')
        # Refresh ancestry after NVML: a just-created owned worker must be visible.
        snapshot, rows = owner_evidence.check_owners(os.getpid(), (0, 2), self.baseline, self.output)
        require(not snapshot['active_lab_jobs'], 'Lab admission changed')
        for process in self.processes:
            for pid, row in owner.tree(process.pid).items():
                self.pid_roles[(pid, row['ticks'])] = self.roles[process.pid]
        rss = sum(x['rss'] for x in rows.values())
        self.peak_RSS = max(self.peak_RSS, rss)
        require(rss <= 56*2**30, 'Owned processes exceed56GiB; Docker separately capped8GiB')
        for pid in rows:
            for task in Path(f'/proc/{pid}/task').glob('*'):
                try:
                    cores = [12, 13] if pid == os.getpid() else self.pid_roles.get((pid, rows[pid]['ticks']))
                    require(cores is not None and os.sched_getaffinity(int(task.name)) <= set(cores),
                            'Owned thread escaped actor/learner/collector CPU partition')
                except ProcessLookupError:
                    pass
        for i, cap in ((0, 30000), (2, 22528)):
            require(snapshot['gpus'][i]['memory_mib']-self.baseline['gpus'][i]['memory_mib'] <= cap,
                    'Added actor/learner GPU memory cap exceeded')

    def spawn(self, command, cores, gpu, label, environment=None):
        self.gate()
        env = {k: v for k, v in owner.clean_env().items() if not k.startswith('VLLM_')}
        env.update(CUDA_VISIBLE_DEVICES=UUIDS[gpu] if gpu is not None else '', HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        env.update(environment or {})
        parent = os.getpid()
        with (self.output/(label+'.log')).open('x') as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=self.fds, preexec_fn=lambda: owner.child_caps(cores, parent))
        self.processes.append(process)
        self.roles[process.pid] = cores
        return process

    def wait(self, process, seconds, label):
        began = time.monotonic()
        try:
            while process.poll() is None:
                self.gate()
                require(time.monotonic()-began < seconds, label+' child deadline exceeded')
                time.sleep(.2)
            require(process.returncode == 0, label+' child failed')
        finally:
            if process.poll() is None:
                stop_process(process)
            self.phases.append({'phase': label, 'seconds': time.monotonic()-began, 'exit_code': process.returncode})

    def http(self, path, body=None, timeout=5):
        self.gate()
        base = self.packet['actor']['endpoint'].removesuffix('/v1') if path == '/collective_rpc' else self.packet['actor']['endpoint']
        raw = None if body is None else json.dumps(body).encode()
        request = Request(base+path, data=raw, headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=timeout) as response:
            text = response.read().decode()
        return json.loads(text), text

    def rpc(self, method, args):
        body = {'method': method, 'args': args, 'kwargs': {}, 'timeout': 30}
        value, raw = self.http('/collective_rpc', body, 35)
        path = self.output/f'rpc{self.rpc_index}.json'
        self.rpc_index += 1
        owner.write(path, {'method': method, 'args': args, 'response_utf8': raw,
                         'response_sha256': hashlib.sha256(raw.encode()).hexdigest()})
        require(len(value['results']) == 1 and isinstance(value['results'][0], dict), 'One actual actor worker required')
        return value['results'][0]

    def start_actor(self, directory, digest, alias):
        from e2b_chat_capture_v1 import parse_chat
        from e2b_actor_chat_entry_v1 import SERVING_SHA
        if self.actor is not None:
            known = {pid: row for pid, row in owner.tree(os.getpid()).items()
                     if self.pid_roles.get((pid, row['ticks'])) == self.roles[self.actor.pid]}
            stop_process(self.actor, known)
        index = self.actor_index
        self.actor_index += 1
        terminals = self.output/f'engine-terminals{index}'
        recipe = self.packet['actor']
        command = [str(PYTHON), str(ENTRY), *recipe['argv'][1:], *self.packet['actor_overrides'],
                   '--lora-modules', alias+'='+directory]
        environment = {**recipe['environment'], **self.packet['actor_extra_environment'], 'E2B_ACTOR_TERMINAL_DIR': str(terminals)}
        self.actor = self.spawn(command, list(range(8)), 0, f'actor{index}', environment)
        began = time.monotonic()
        while True:
            require(self.actor.poll() is None and time.monotonic()-began < 180, 'Owned actor startup failed/expired')
            try:
                models, _ = self.http('/models')
            except (urllib.error.URLError, TimeoutError):
                time.sleep(.2)
                continue
            require(alias in {x['id'] for x in models['data']}, 'Exported alias absent')
            break
        realized = self.rpc('e2b_cycle_runtime_witness_v1', [])
        head_gate(realized, self.packet['source_sha256'])
        require(realized['observer_source_sha256'] == sha(HERE/'e2b_cycle_runtime_witness_v1.py'), 'Runtime observer source differs')
        # A fresh diagnostic chat activates the actual selected adapter slot.
        request_id = 'e2b-'+uuid.uuid4().hex
        body = {'model': alias, 'messages': [{'role': 'user', 'content': 'Say hello.'}],
            'request_id': request_id, 'max_tokens': 1, 'temperature': 1., 'top_p': 1., 'top_k': 0,
            'seed': self.packet['seeds'][0], 'n': 1, 'stream': False, 'logprobs': True, 'top_logprobs': 0,
            'return_token_ids': True, 'return_tokens_as_token_ids': True, 'chat_template_kwargs': {'enable_thinking': True}}
        tokenized, _ = self.http('/tokenize', {k: body[k] for k in ('model', 'messages', 'chat_template_kwargs')})
        external = 'chatcmpl-'+request_id
        armed = self.rpc('e2b_begin_distribution_witness', [external,
            hashlib.sha256(json.dumps(tokenized['tokens'], separators=(',', ':')).encode()).hexdigest(), alias, directory, 1])
        response, raw = self.http('/chat/completions', body, 60)
        owner.write(self.output/f'actor{index}-activation.json', {'request': body, 'response_utf8': raw})
        witness = self.rpc('e2b_take_distribution_witness', [external])
        terminal = read(terminals/(external+'.json'))
        prompt, tokens, scores = parse_chat(body, response, terminal)
        require(terminal['API_server_pid'] == self.actor.pid and terminal['observer_source_sha256'] == sha(ENTRY)
                and terminal['serving_source_sha256'] == SERVING_SHA and prompt == tokenized['tokens'], 'Owned original API terminal differs')
        identity = {**self.packet['identity'], 'actor_alias': alias, 'adapter_sha256': digest,
                    'actor_worker_pid': realized['worker_pid'], 'adapter_id': witness['steps'][0]['lora_id']}
        require(armed['worker_pid'] == realized['worker_pid'], 'Runtime/armed worker differs')
        learner.core().validate_observed_density(witness=witness, prompt_ids=prompt, returned_ids=tokens,
            old_logprobs=scores, finish_reason=terminal['finish_reason'], stop_reason=terminal['stop_reason'],
            seed=body['seed'], identity=identity, request_id=external)
        resident = self.rpc('e2b_resident_adapter_witness', [directory, digest, identity['adapter_id']])
        from e2b_public_episode_worker_v1 import resident_matches
        resident_matches(resident, identity)
        self.phases.append({'phase': f'actor{index}_startup_activation', 'seconds': time.monotonic()-began,
            'diagnostic_only': True, 'worker_pid': realized['worker_pid']})
        return identity, resident, terminals

    def _collect(self, index, identity, cycle_id):
        directory = self.output/f'attempt{index}'
        receipts = self.output/f'containers{index}'
        receipts.mkdir()
        self.attempts.append(receipts)
        command = [str(PYTHON), str(Path(__file__).resolve()), '--collector', '--packet', str(self.runtime_packet),
            '--attempt', str(index), '--output', str(directory), '--container-receipts', str(receipts), '--owner-token', self.token]
        process = self.spawn(command, [12, 13], None, f'collector{index}')
        try:
            self.wait(process, 120, f'collector{index}')
        finally:
            self.container_closures.extend(cleanup_containers(receipts, self.token))
        record = read(directory/'e2b-episode.json')
        require(record['attempt_index'] == index and record['cycle_id'] == cycle_id and record['actor_identity'] == identity,
                'Fresh collector returned a different actor/group/attempt')
        learner.preflight(self.packet, {'actor_identity': identity, 'cycle_id': cycle_id, 'rollouts': [record]})
        return record

    def _learn(self, rollouts, document):
        self.group = self.output/'fresh-group.json'
        owner.write(self.group, document)
        return self.learner_phase('update')

    def _learner_phase(self, phase, export=None):
        output = self.output/phase
        command = [str(PYTHON), str(LEARNER), '--phase', phase, '--packet', str(self.runtime_packet),
                   '--group', str(self.group), '--output', str(output)]
        if export is not None:
            command.extend(['--export-input', str(self.output/'update/learner-result.json')])
        process = self.spawn(command, list(range(8, 12)), 2, phase)
        self.wait(process, 120, phase)
        return read(output/'learner-result.json')

    def _reload_actor(self, export):
        require(sha(Path(export['adapter_directory'])/'adapter_model.safetensors') == export['adapter_sha256'], 'Learner export changed')
        _, resident, _ = self.start_actor(export['adapter_directory'], export['adapter_sha256'], self.packet['identity']['actor_alias']+'-updated')
        return resident

    def run(self):
        admission(self.packet)
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == ','.join(UUIDS[i] for i in (0, 2))
                and set(range(14)) <= os.sched_getaffinity(0), 'Queue must own exact UUIDs/CPU0-13')
        self.fds = owner.inherited_leases((0, 2))
        require(ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0, 'Owned child subreaper setup failed')
        os.sched_setaffinity(0, [12, 13])
        self.output.mkdir(parents=True, exist_ok=False)
        self.baseline = owner.sample(owner.LAB)
        self.peak_RSS, self.container_closures = 0, []
        self.start_board_energy()
        result = {'kind': 'e2b_full_cycle_parent_v3', 'status': 'failed', 'cycle_id': self.packet['cycle_id']}
        def terminate(sig, frame):
            raise RuntimeError('Parent termination requested')
        old_handler = signal.signal(signal.SIGTERM, terminate)
        try:
            adapter = self.packet['initial_adapter']
            with self.energy_phase('initial_actor_startup_activation'):
                identity, _, terminals = self.start_actor(adapter['directory'], self.packet['identity']['adapter_sha256'], self.packet['identity']['actor_alias'])
            self.packet = {**self.packet, 'identity': identity, 'endpoint': self.packet['actor']['endpoint'],
                'API_server_pid': self.actor.pid, 'terminal_directory': str(terminals), 'observer_sha256': sha(ENTRY)}
            self.runtime_packet = self.output/'runtime-packet.json'
            owner.write(self.runtime_packet, self.packet)
            cycle = learner.core().full_cycle(collect_attempt=self.collect, identity=identity, cycle_id=self.packet['cycle_id'],
                learn_export=self.learn, actor_reload=self.reload_actor,
                fresh_learner_reload=lambda export: self.learner_phase('restore', export))
            result.update(status='full_cycle_pass', cycle=cycle)
        except Exception as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            self.board.begin('cleanup')
            cleanup_errors = []
            for directory in self.attempts:
                try:
                    self.container_closures.extend(cleanup_containers(directory, self.token))
                except Exception as exc:
                    cleanup_errors.append(str(exc))
            try:
                result['stopped_owned_processes'] = drain_owned(self.processes)
                result['final_resource_snapshot'] = owner.sample(owner.LAB)
                stopped = {row['pid'] for row in result['stopped_owned_processes']}
                require(not any(row['pid'] in stopped for i in (0, 2)
                    for row in result['final_resource_snapshot']['gpus'][i]['owners']),
                    'Owned GPU owner remains after final drain')
                require(time.monotonic()-self.began <= 1200, 'Complete parent cleanup exceeded1200s')
            except Exception as exc:
                cleanup_errors.append(str(exc))
            self.board.end(not cleanup_errors, '; '.join(cleanup_errors) or None)
            result['board_energy'] = self.board.finish(result['status'] == 'full_cycle_pass' and not cleanup_errors, self.energy_preflight_seconds)
            result.update(owned_container_closures=self.container_closures, cleanup_errors=cleanup_errors,
                complete_parent_wall_seconds=time.monotonic()-self.began, phases=self.phases, peak_process_RSS_bytes=self.peak_RSS,
                Docker_memory_cap_bytes=8*2**30,
                source_sha256=self.packet['source_sha256'], training_quality_qualified=False, balanced32k_qualified=False,
                six_gpu_training_dram_gb_s=None, scope='Includes both actor startups, six fresh public episodes/tools/real grader, all-action density audit, zero-variance no-step or one update, export, actor resident bytes and fresh native adapter/Adam/RNG restore. Diagnostic cap8k learner; no32k/quality claim.')
            if cleanup_errors:
                result['status'] = 'cleanup_failed'
            owner.write(self.output/'full-cycle-parent.json', result)
            signal.signal(signal.SIGTERM, old_handler)
        return result['status'] == 'full_cycle_pass'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--collector', action='store_true')
    parser.add_argument('--attempt', type=int)
    parser.add_argument('--container-receipts', type=Path)
    parser.add_argument('--owner-token')
    args = parser.parse_args()
    if args.collector:
        from e2b_public_episode_worker_v1 import run
        require(args.attempt in range(6) and re.fullmatch(r'[0-9a-f]{32}', args.owner_token), 'Owned collector invocation required')
        with collector_docker_receipts(args.container_receipts, args.owner_token, args.output):
            run(read(args.packet), args.attempt, args.output)
    else:
        require(args.run, 'Default off; root must explicitly admit --run')
        raise SystemExit(0 if Parent(read(args.packet), args.output).run() else 1)


if __name__ == '__main__':
    main()
