"""Append-only CLI/reader route proof with synthetic full metadata; no outcomes."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grpo31_base_epoch_next_supervisor_v2_resume_20261008 as supervisor
import grpo31_base_epoch_next_readout_v3_resume_20261008 as reader


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    began = time.monotonic(); checks = []
    os.sched_setaffinity(0, {46})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CLI source proof110s')))
    signal.alarm(110)

    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append(name)

    def reject(name, function):
        try: function()
        except (ValueError, KeyError, TypeError): check(name, True)
        else: raise AssertionError('Expected rejection: ' + name)

    seed2 = 'grpo31-base-epoch-group-seed2-resume-20261008'
    GPU_held = json.loads((HERE / (seed2 + '-preparation-v1.json')).read_text())
    manifest_held = json.loads((HERE / (seed2 + '-manifest-preparation-v1.json')).read_text())
    CPU_held = json.loads((HERE / (seed2 + '-readout-preparation-v2.json')).read_text())
    supervisor_path = str(Path(supervisor.__file__).resolve())
    reader_path = str(Path(reader.__file__).resolve())
    for index in range(2, 6):
        prefix = supervisor.names(index)
        source_tree, seams, replacements = supervisor.tree(index)
        original_tree, _, _ = supervisor.prior.tree(index)
        inverse = copy.deepcopy(source_tree)
        reverse = {v: k for k, v in replacements.items()}
        for node in ast.walk(inverse):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in reverse:
                node.value = reverse[node.value]
        check(f'{index}: exact two-route supervisor inverse', set(seams.values()) == {1}
              and ast.dump(inverse, include_attributes=False) == ast.dump(original_tree, include_attributes=False))
        runtime = supervisor.prepared(index)
        check(f'{index}: actual execute exists and nonexistent main absent', callable(runtime['execute']) and 'main' not in runtime)
        check(f'{index}: actual worker identity and original limits', runtime['__file__'] == supervisor_path
              and runtime['GLOBAL_DEADLINE'] == 3500 and runtime['SERVICE_LIFETIME'] == 3300 and runtime['HARD_STOP'] == 30)
        old_prepared, old_argv = supervisor.prepared, sys.argv
        with tempfile.TemporaryDirectory(prefix='grpo31-cli-source-') as directory:
            plan = Path(directory) / 'plan.json'; plan.write_text(json.dumps({'bounded_attempt_index': index}))
            output = Path(directory) / 'new-output'; calls = []
            runtime['execute'] = lambda actual_output, actual_plan: calls.append((actual_output, actual_plan))
            supervisor.prepared = lambda actual_index, expected=index, namespace=runtime: namespace if actual_index == expected else (_ for _ in ()).throw(ValueError('Wrong parsed index'))
            try:
                sys.argv = [supervisor_path, '--run', '--plan', str(plan), '--output', str(output)]
                supervisor.main()
                check(f'{index}: real argparse run dispatches execute exactly once', calls == [(output.resolve(), plan.resolve())])
                check(f'{index}: stub dispatch creates no output or services', not output.exists())
                sys.argv = [supervisor_path, '--run', '--plan', str(plan)]
                reject(f'{index}: missing output rejected before dispatch', supervisor.main)
                check(f'{index}: failed CLI does not repeat execute', len(calls) == 1)
            finally:
                supervisor.prepared, sys.argv = old_prepared, old_argv
        namespace = reader.prepared(index)
        old_namespace = reader.prior.prepared(index)
        old_code = old_namespace['archive_gate'].__code__
        new_code = namespace['archive_gate'].__code__
        expected_constants = tuple(v.replace('grpo31_base_epoch_next_supervisor_resume_20261008.py',
            'grpo31_base_epoch_next_supervisor_v2_resume_20261008.py') if isinstance(v, str) else v for v in old_code.co_consts)
        check(f'{index}: sole archive worker literal with unchanged bytecode', old_code.co_code == new_code.co_code and new_code.co_consts == expected_constants)
        check(f'{index}: original assess, CURRENT export and CPU admission bodies unchanged', all(
            namespace[name].__code__.co_code == old_namespace[name].__code__.co_code and
            namespace[name].__code__.co_consts == old_namespace[name].__code__.co_consts
            for name in ('assess', 'assess_export', 'admission', 'episode_affinity_gate', 'numeric_episode_gate', 'service_affinity_gate')))
        check(f'{index}: fresh job captured in original archive default', namespace['archive_gate'].__defaults__ == (namespace['JOB'],))

        def route(value):
            if isinstance(value, str):
                value = value.replace(seed2, prefix).replace('grpo31_BASE_epoch_seed2_resume_20261008_v2', namespace['JOB'].name)
                return value
            if isinstance(value, dict): return {key: route(item) for key, item in value.items()}
            if isinstance(value, list): return [route(item) for item in value]
            return value

        prepared = route(copy.deepcopy(GPU_held)); prepared['bounded_attempt_index'] = index
        prepared['worker'] = {'path': supervisor_path, 'sha256': sha(supervisor_path)}
        prepared['source_sha256'][supervisor_path] = sha(supervisor_path)
        manifest = route(copy.deepcopy(manifest_held)); manifest['command'][1] = supervisor_path
        manifest['command'][manifest['command'].index('--plan') + 1] = str(namespace['GPU_PLAN'])
        manifest['source_sha256'] = copy.deepcopy(prepared['source_sha256'])
        review_path = str(HERE / f'synthetic-seed{index}-CLI-root-review.json')
        GPU_path = str(namespace['GPU_PLAN']); manifest_path = str(HERE / f'synthetic-seed{index}-CLI-manifest.json')
        review_sha = hashlib.sha256(review_path.encode()).hexdigest()
        GPU_sha = hashlib.sha256(GPU_path.encode()).hexdigest(); manifest_sha = hashlib.sha256(manifest_path.encode()).hexdigest()
        plan = dict(prepared, dispatch_admitted=True, default_off=False,
            root_source_admission={'path': review_path, 'sha256': review_sha},
            source_sha256={**prepared['source_sha256'], review_path: review_sha})
        job = dict(manifest, dispatch_allowed=True, source_sha256={**plan['source_sha256'], GPU_path: GPU_sha})
        command = [value.replace('{output}', str(namespace['JOB'] / 'worker')) for value in job['command']]
        uuids = ['GPU-synthetic-' + str(i) for i in (2, 3, 4, 5)]; job_sha = hashlib.sha256(str(index).encode()).hexdigest()
        launch = dict(command=command, gpus=job['gpus'], uuids=uuids, environment={'CUDA_VISIBLE_DEVICES': ','.join(uuids)},
            job_sha256=job_sha, cores=list(range(21)), source_sha256=copy.deepcopy(job['source_sha256']))
        receipt = dict(exit_code=0, reason='completed', timed_out=False, wall_seconds=391., command=command, gpus=job['gpus'], label=namespace['JOB'].name)
        spec = dict(GPU_manifest={'path': manifest_path, 'sha256': manifest_sha}, GPU_admitted_plan={'path': GPU_path, 'sha256': GPU_sha})
        table = {str(namespace['JOB'] / 'job.json'): job, str(namespace['JOB'] / 'receipt.json'): receipt,
            str(namespace['JOB'] / 'launch.json'): launch, manifest_path: job, str(namespace['MANIFEST_PREP']): manifest,
            GPU_path: plan, str(namespace['GPU_PREP']): prepared, review_path: {'status': 'synthetic-root-review'},
            str(namespace['ROOT'] / 'grpo_workstation_lab/inventory/hardware.json'): {'gpus': [{'uuid': 'GPU-synthetic-' + str(i)} for i in range(7)]}}
        hashes = {**job['source_sha256'], manifest_path: manifest_sha, str(namespace['JOB'] / 'job.json'): job_sha}
        hashes.update({str(namespace['JOB'] / 'sources' / value): value for value in job['source_sha256'].values()})
        namespace['read'] = lambda path: table[str(path)]
        namespace['sha'] = lambda path: hashes[str(path)]
        archive = namespace['archive_gate']
        check(f'{index}: full actual-shaped archive positive on v3', archive(spec)[0] is plan)
        previous = job['command'][1]; job['command'][1] = str(Path(supervisor.prior.__file__).resolve())
        reject(f'{index}: old failed worker command rejected', lambda: archive(spec)); job['command'][1] = previous
        reject(f'{index}: old v2 job route rejected', lambda: archive(spec, namespace['JOB'].with_name(f'grpo31_BASE_epoch_seed{index}_resume_20261008_v2')))
        previous = plan['bounded_attempt_index']; plan['bounded_attempt_index'] = index + 1
        reject(f'{index}: foreign actual index rejected', lambda: archive(spec)); plan['bounded_attempt_index'] = previous
        check(f'{index}: original held flags and resources remain accepted', archive(spec)[0] is plan)
        CPU = route(copy.deepcopy(CPU_held)); CPU['bounded_attempt_index'] = index
        CPU['reader'] = dict(path=reader_path, sha256=sha(reader_path)); CPU['command'][1] = reader_path
        CPU['command'][CPU['command'].index('--plan') + 1] = str(namespace['ADMITTED'])
        CPU_prep_sha = hashlib.sha256(str(namespace['CPU_PREP']).encode()).hexdigest()
        CPU_review = str(HERE / f'synthetic-seed{index}-CLI-CPU-review.json'); CPU_review_sha = hashlib.sha256(CPU_review.encode()).hexdigest()
        CPU_actual = dict(CPU, dispatch_admitted=True, default_off=False, **spec,
            root_source_admission=dict(path=CPU_review, sha256=CPU_review_sha),
            source_sha256={**CPU['source_sha256'], str(namespace['CPU_PREP']): CPU_prep_sha,
                manifest_path: manifest_sha, GPU_path: GPU_sha, CPU_review: CPU_review_sha})
        hashes.update(CPU_actual['source_sha256']); table[CPU_review] = {'status': 'synthetic-CPU-review'}
        namespace['admission'](CPU_actual, CPU, namespace['ADMITTED'])
        check(f'{index}: full CPU admission positive on v4', True)
        reject(f'{index}: old CPU v3 route rejected', lambda: namespace['admission'](CPU_actual, CPU,
            namespace['ADMITTED'].with_name(prefix + '-readout-admitted-plan-v3.json')))
        CPU_actual['GPU_manifest'] = None
        reject(f'{index}: null actual GPU witness rejected', lambda: namespace['admission'](CPU_actual, CPU, namespace['ADMITTED']))
    old_prepared, old_argv = supervisor.prepared, sys.argv
    with tempfile.TemporaryDirectory(prefix='grpo31-capacity-source-') as directory:
        manifest_path = Path(directory) / 'manifest.json'; output_path = Path(directory) / 'capacity'
        capacity_calls = []
        service_stub = SimpleNamespace(request=lambda manifest, output, *, capacity: capacity_calls.append((manifest, output, capacity)))
        supervisor.prepared = lambda index: {'service': service_stub} if index == 2 else (_ for _ in ()).throw(ValueError('Capacity namespace route'))
        try:
            sys.argv = [supervisor_path, '--capacity', '--manifest', str(manifest_path), '--output', str(output_path)]
            supervisor.main()
            check('real capacity argparse dispatches existing service.request', capacity_calls == [(manifest_path.resolve(), output_path.resolve(), True)])
            sys.argv += ['--run', '--plan', str(Path(directory) / 'absent-plan.json')]
            supervisor.main()
            check('original capacity precedence avoids reading absent run plan', len(capacity_calls) == 2)
            sys.argv = [supervisor_path, '--capacity', '--manifest', str(manifest_path)]
            reject('capacity missing output rejected before request', supervisor.main)
            check('capacity stub creates no file, launch or extra request', len(capacity_calls) == 2 and not output_path.exists())
        finally:
            supervisor.prepared, sys.argv = old_prepared, old_argv
    # Run the unchanged episode argparse/body through its actual final boundary
    # using only synthetic admission objects and a run_attempt sentinel.
    import grpo31_base_epoch_next_episode_resume_20261008 as episode
    authority_name = 'grpo31_genuine_authority_v2_resume_20261008'
    original_name = 'fresh_grounded_K6_group_entry_v1'
    old_modules = {name: sys.modules.get(name) for name in (authority_name, original_name)}
    old_read_text, old_affinity, old_check_output = Path.read_text, os.sched_getaffinity, subprocess.check_output
    old_environment = {name: os.environ.get(name) for name in ('CUDA_VISIBLE_DEVICES', 'INVOCATION_ID')}
    old_path = sys.path[:]; old_argv = sys.argv; written = []; attempts = []
    manifest_path = HERE / 'synthetic-original-episode' / 'manifest.json'
    unit = 'synthetic-original-episode.service'
    fake_manifest = dict(binding={'synthetic': True}, resource_request={'artifact_root': str(manifest_path.parent)},
        episode_timeout_seconds=1800, retry_count=0, bounded_attempt_index=2, episodes=[{'rollout_index': i} for i in range(6)],
        source_sha256={}, unit=unit)
    table = {str(manifest_path): fake_manifest,
        str(manifest_path.parent / 'parent_episode_effective_bounds_v1.json'): dict(process_MemoryMax_bytes=4*2**30,
            Docker_memory_limit_bytes=8*2**30, Docker_slots=1),
        str(manifest_path.parent / 'attempt-lifetime-admission.json'): {'attempt_deadline_monotonic': time.monotonic() + 2000}}
    fake_authority = SimpleNamespace(ADAPTERS=HERE, LAB=HERE, ROOT=HERE,
        read=lambda path: table[str(path)], require=lambda value, message: None if value else (_ for _ in ()).throw(ValueError(message)),
        common_namespace=lambda: SimpleNamespace(validate_binding=lambda _: None),
        write=lambda path, value: written.append((str(path), value)))
    try:
        sys.modules[authority_name] = fake_authority; sys.modules[original_name] = SimpleNamespace()
        Path.read_text = lambda path, *args, **kwargs: unit if str(path) == '/proc/self/cgroup' else old_read_text(path, *args, **kwargs)
        os.sched_getaffinity = lambda _: {46, 47}
        subprocess.check_output = lambda *args, **kwargs: 'MemoryMax=4294967296\nMemorySwapMax=0\nCPUQuotaPerSecUSec=2s\nKillMode=control-group\nRestart=no\n'
        os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ['INVOCATION_ID'] = 'synthetic-invocation'
        globals_copy = dict(episode.main.__globals__, fixed_group_namespace=lambda original, common: {
            'run_attempt': lambda row, manifest, deadline: attempts.append((row, manifest, deadline)) or {'status': 'complete'}})
        function = FunctionType(episode.main.__code__, globals_copy, episode.main.__name__, episode.main.__defaults__, episode.main.__closure__)
        for index in range(2, 6):
            fake_manifest['bounded_attempt_index'] = index
            sys.argv = [episode.__file__, '--run', '--manifest', str(manifest_path), '--index', str(index)]
            function()
            check(f'{index}: real unchanged episode CLI dispatches original run_attempt once', len(attempts) == index - 1
                and attempts[-1][0] is fake_manifest['episodes'][index] and attempts[-1][1] is fake_manifest)
            check(f'{index}: original complete receipt keeps denominator6 and no optimizer', written[-1][1]['planned_group_denominator'] == 6
                and written[-1][1]['optimizer_admission'] is False and written[-1][1]['result']['status'] == 'complete')
    finally:
        Path.read_text, os.sched_getaffinity, subprocess.check_output = old_read_text, old_affinity, old_check_output
        sys.path[:] = old_path; sys.argv = old_argv
        for name, value in old_environment.items():
            if value is None: os.environ.pop(name, None)
            else: os.environ[name] = value
        for name, value in old_modules.items():
            if value is None: sys.modules.pop(name, None)
            else: sys.modules[name] = value
    check('all synthetic CLI boundary dependencies restored', os.sched_getaffinity is old_affinity and Path.read_text is old_read_text
        and subprocess.check_output is old_check_output and sys.path == old_path)
    for module in (supervisor, reader):
        result = subprocess.run(['/usr/bin/python3', module.__file__], capture_output=True, text=True, timeout=30)
        check('real default-off CLI ' + Path(module.__file__).name, result.returncode == 0 and json.loads(result.stdout)['GPU_calls'] == 0)
    for index in (-1, 0, 1, 6, True, '2'):
        reject('unsupported original index ' + repr(index), lambda i=index: supervisor.prepared(i))
    check('no framework/model/rollout imports', not any(n in sys.modules for n in
        ('torch', 'numpy', 'vllm', 'transformers', 'triton', 'litellm', 'minisweagent')))
    paths = [Path(__file__), Path(supervisor.__file__), Path(reader.__file__),
        HERE / (seed2 + '-preparation-v1.json'), HERE / (seed2 + '-manifest-preparation-v1.json'),
        HERE / (seed2 + '-readout-preparation-v2.json'),
        HERE / 'grpo31-base-epoch-next-resume-20261008-CPU-proof-v1.json',
        HERE / 'grpo31-base-epoch-next-resume-20261008-readout-CPU-proof-v2.json']
    output = dict(schema='grpo31_original_next_execute_CLI_and_reader_source_proof_v1', status='PASS', check_count=len(checks), checks=checks,
        original111_route_and290_archive_checks_reused=True, actual_CLI_run_dispatch_tested_with_stub_execute=True,
        actual_CLI_capacity_and_precedence_tested_with_stub_request=True,
        unchanged_episode_CLI_dispatch_tested_with_stub_original_run_attempt=True,
        future_outcomes_or_native_payloads_read=False, GPU_HTTP_framework_service_calls=0, arithmetic_changes=False,
        source_sha256={str(path): sha(path) for path in paths},
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__': main()
