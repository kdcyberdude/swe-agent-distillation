"""Actual original execute through real builds and both known owner captures; passive launch boundaries."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

import grpo31_base_epoch_remaining_binder_seed5_supervisor_v5_resume_20261008 as worker

HERE = Path(__file__).resolve().parent


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3)); checks = []; events = []; written = {}
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append({'name': name, 'PASS': True})
    runtime = worker.prepared(5); authority = runtime['d']; prefix = worker.prior.names(5)
    plan = json.loads((HERE / (prefix + '-preparation-v5.json')).read_text())
    sys.path.insert(0, str(HERE.parents[2] / 'grpo_workstation_lab/orchestration'))
    import qatservicev90_eval_parent_support_v1 as original_p
    manifests = {name: json.loads(Path(link['path']).read_text()) for name, link in plan['service_templates'].items()}
    states = {value['unit']: {'manifest': value, 'shows': 0, 'launched': False,
        'pid': 10000 + index, 'start': 90000 + index, 'invocation': str(index + 1) * 32,
        'bad_shows': 2 if name == 'summary' else 0} for index, (name, value) in enumerate(manifests.items())}
    class FakeOps(original_p.Ops):
        def run(self, command, *, timeout):
            unit = command[3]; state = states[unit]; state['shows'] += 1
            row = {'ActiveState': 'active' if state['launched'] else 'inactive',
                'InvocationID': state['invocation'] if state['launched'] else '',
                'MainPID': str(state['pid']) if state['launched'] else '0', 'ControlGroup': '/passive/' + unit}
            return SimpleNamespace(returncode=0, stdout='\n'.join(key + '=' + value for key, value in row.items()), stderr='')
        def cmdline(self, pid):
            state = next(value for value in states.values() if value['pid'] == pid)
            return ['/passive/taskset'] if state['shows'] <= state['bad_shows'] else state['manifest']['command'][2:]
        def start_ticks(self, pid): return next(value['start'] for value in states.values() if value['pid'] == pid)
    p = SimpleNamespace(Ops=FakeOps, identity=original_p.identity, _returned_invocation=original_p._returned_invocation)
    class PassivePath:
        def __init__(self, value): self.value = Path(value.value if isinstance(value, PassivePath) else value)
        def resolve(self): return self
        def mkdir(self, *, mode): events.append(('passive_mkdir', str(self.value)))
        def __truediv__(self, name): return self.value / name
        def __str__(self): return str(self.value)
    class PassiveSocket:
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def bind(self, value): events.append(('passive_bind', value))
    class StopAfterBothOwners(Exception): pass
    old_write, old_preflight, old_sha = authority.write, authority.preflight, authority.sha
    old_owned = runtime['service'].owned
    saved_handlers = {kind: signal.getsignal(kind) for kind in (signal.SIGTERM, signal.SIGINT)}
    with tempfile.TemporaryDirectory(prefix='grpo31-base-remaining-execute-identity-proof-') as temporary:
        temporary = Path(temporary)
        try:
            authority.write = lambda path, value: written.__setitem__(str(path), value)
            authority.preflight = lambda path, role: events.append(('passive_manifest_preflight', role))
            authority.sha = lambda path: hashlib.sha256(json.dumps(written[str(path)], sort_keys=True).encode()).hexdigest() if str(path) in written else old_sha(path)
            runtime.update(support=lambda: (p, None), queue_admission=lambda output, path: (plan, {'passive_root_queue': True}),
                Path=PassivePath, os=SimpleNamespace(sched_getaffinity=lambda _: set(range(21)), sched_setaffinity=lambda *args: events.append(('passive_affinity', args[1]))),
                socket=SimpleNamespace(socket=PassiveSocket),
                resource=SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS, RUSAGE_SELF=resource.RUSAGE_SELF,
                    setrlimit=lambda *args: events.append(('original_resource_limit', args)), getrlimit=lambda _: (4 * 2**30, 4 * 2**30), getrusage=resource.getrusage),
                cleanup_service=lambda support, owner, manifest, deadline: {'passive_original_cleanup_boundary': True, 'signals': 0})
            def launch(command, **kwargs):
                unit = next(value.split('=', 1)[1] for value in command if value.startswith('--unit='))
                state = states[unit]; state['launched'] = True; events.append(('passive_launch', unit))
                return SimpleNamespace(returncode=0, stdout='', stderr='Running as unit: ' + unit + '; invocation ID: ' + state['invocation'] + '\n')
            runtime['subprocess'] = SimpleNamespace(run=launch)
            runtime['launch_command'] = lambda manifest, cpus: ['systemd-run', '--unit=' + manifest['unit'], *manifest['command']]
            runtime['known_launch_identity'] = lambda support, unit, allowed, *, invocation, deadline, audit_path: worker.known_launch_identity(
                support, unit, allowed, invocation=invocation, deadline=deadline, audit_path=temporary / (unit + '.json'))
            runtime['service'].owned = lambda path: (_ for _ in ()).throw(StopAfterBothOwners())
            output = HERE / 'synthetic-no-write-seed5B-execute'
            try: runtime['execute'](PassivePath(output), HERE / 'synthetic-no-read-seed5B-plan.json')
            except ValueError as error:
                check('original execute retains controlled source sentinel failure', str(error) == 'Bounded genuine phase failed; retained failure cannot qualify full cycle')
            else: raise AssertionError('Actual execute should stop before HTTP/capacity/episode')
            result = written[str(output / 'result.json')]
            check('actual original full builds/template equalities accepted both freshB services', set(result['service_manifests']) == {'acting', 'summary'}
                and all(value['id'].endswith('SEED5B') for value in result['service_manifests'].values()))
            check('actual execute captured both exact owners before controlled health boundary ' + json.dumps(result['error']), set(result['service_owners']) == {'acting', 'summary'}
                and result['error']['type'] == 'StopAfterBothOwners' and result['episode_directory'] is None)
            actor_capture = json.loads((temporary / (manifests['acting']['unit'] + '.json')).read_text())
            summary_capture = json.loads((temporary / (manifests['summary']['unit'] + '.json')).read_text())
            check('actual original p.identity immediate ACTING and transient SUMMARY covered', actor_capture['identity_ambiguity_count'] == 0
                and summary_capture['identity_ambiguity_count'] == 1 and summary_capture['owner']['invocation_id'] == states[manifests['summary']['unit']]['invocation'])
            check('actual caller stores original allowed-owner receipt for SUMMARY', written[str(Path(manifests['summary']['resource_request']['artifact_root']) / 'parent_owned_v1.json')]
                == result['service_owners']['summary'])
            check('both capture deadlines remain in original15 launch and100 prelaunch bounds', all(
                capture['finished_monotonic'] <= capture['deadline_monotonic']
                and capture['deadline_monotonic'] <= result['service_launch_monotonic'][name] + 15
                for name, capture in (('acting', actor_capture), ('summary', summary_capture))))
            check('real earned prefix5/seed5 still precedes all launches', written[str(output / 'prior-partial-handoff.json')]['prescribed_seed'] == 2026092905)
            check('no new artifact/service/socket/HTTP/GPU/episode actually created', not output.exists()
                and all(not Path(value['resource_request']['artifact_root']).exists() for value in manifests.values())
                and len([event for event in events if event[0] == 'passive_launch']) == 2
                and set(result['closures']) == {'acting', 'summary'})
        finally:
            authority.write, authority.preflight, authority.sha = old_write, old_preflight, old_sha
            runtime['service'].owned = old_owned
            for kind, value in saved_handlers.items(): signal.signal(kind, value)
    check('all authority/service/signal external boundaries restored', authority.write is old_write and runtime['service'].owned is old_owned
        and all(signal.getsignal(kind) == value for kind, value in saved_handlers.items()))
    check('no framework imported', not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton', 'litellm', 'minisweagent')))
    result = {'schema': 'grpo31_seed5B_actual_execute_known_launch_CPU_proof_v1', 'status': 'PASS', 'checks': checks, 'check_count': len(checks),
        'scope': 'Actual original execute/resources/partial gate/full service builds/both owner captures; passive launch/OS/manifest/health/cleanup boundaries. No actual service/HTTP/GPU/episode.',
        'source_sha256': {str(path): old_sha(path) for path in (Path(__file__), Path(worker.__file__), HERE / (prefix + '-preparation-v5.json'))},
        'GPU_HTTP_framework_service_launches': 0, 'model_payload_bytes_read': 0,
        'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}
    output = HERE / 'grpo31-base-remaining-seed5-retry-execute-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream: stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'path': str(output), 'sha256': old_sha(output), 'check_count': len(checks), 'resources': result['resources']}, indent=2))


if __name__ == '__main__': main()
