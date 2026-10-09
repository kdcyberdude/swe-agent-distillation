"""Default-off canonical regrade of one immutable completed patch; no rollout."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import time
import uuid

HERE = Path(__file__).resolve().parent
POLICY = {'task_id': 'fastapi_14301', 'attempt_index': 4, 'seed': 731735,
          'CPU_threads': 1, 'Docker_CPU_threads': 1, 'host_RAM_GiB': 8,
          'Docker_RAM_GiB': 7, 'work_seconds': 130, 'cleanup_seconds': 20,
          'worker_seconds': 150, 'external_seconds': 180, 'new_rollouts': 0,
          'new_GPU_or_HTTP_or_optimizer_calls': 0}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def classify(verification, log):
    """Specific prospective changed-line failure; never generic exit2 acceptance."""
    require(verification.get('resolved') is False and verification.get('failure_stage') == 'pytest'
            and verification.get('pytest_exit_code') == 2, 'Actual canonical collection-failure result required')
    require(all(word not in log for word in ('KeyboardInterrupt', 'INTERNALERROR', 'Fatal Python error',
            'ModuleNotFoundError', 'ImportError:', 'TimeoutError', 'No space left on device')),
            'Interruption/internal/environment failure cannot become reward')
    require('ERROR collecting tests/test_dependency_yield_scope.py' in log
            and 'fastapi/dependencies/utils.py:125: in get_parameterless_sub_dependant' in log
            and "security_scopes=use_security_scopes" in log
            and "UnboundLocalError: cannot access local variable 'use_security_scopes'" in log
            and '1 error during collection' in log,
            'Same generated-line deterministic collection traceback required')
    return {'kind': 'reproduced_generated_patch_UnboundLocalError_during_collection',
            'canonical_resolved': False, 'canonical_reward': 0., 'pytest_exit_code': 2,
            'interrupted_footer_is_pytest_collection_stop_not_KeyboardInterrupt': True,
            'qualification_scope': 'Only this exact immutable fastapi14301 attempt4 patch and original grader receipt.'}


def admit(plan, affinity, environment):
    require(plan.get('dispatch_allowed') is True and plan.get('default_off') is False,
            'Explicit root CPU/Docker admission required')
    require(plan['policy'] == POLICY and len(affinity) == 1
            and environment.get('CUDA_VISIBLE_DEVICES', '') == '', 'OneCPU/noCUDA/exact bounded regrade required')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Canonical task/patch/source changed: ' + path)
    require(plan['original_GPU_receipt_failed_retained'] is True
            and plan['old_qualification_guard_failed_retained'] is True
            and plan['genuine_K6_update_or_quality_qualified'] is False,
            'Offline regrade cannot promote original failed collection or incomplete group')
    require(plan['old_pytest_exit_code'] is None, 'Old log did not archive an actual pytest return code')
    image_id = plan['grader_image']['id']
    require(isinstance(image_id, str) and image_id.startswith('sha256:') and len(image_id) == 71
            and all(c in '0123456789abcdef' for c in image_id[7:]),
            'Root must pin the actual canonical grader image before Docker execution')


def owned_container(document, name, nonce, workspace, image, recorded_id=None):
    require(len(document) == 1, 'Unique owned regrade container required')
    current = document[0]
    cid = current['Id']
    require(len(cid) == 64 and all(c in '0123456789abcdef' for c in cid)
            and (recorded_id is None or recorded_id == cid)
            and current['Name'] == '/'+name and current['Config']['Image'] == image
            and current['Config'].get('Labels', {}).get('e2b.regrade_nonce') == nonce
            and any(m.get('Source') == str(workspace) and m.get('Destination') == '/workspace'
                    for m in current['Mounts']), 'Foreign/recycled regrade container identity')
    host = current['HostConfig']
    command = current['Config']['Cmd']
    require(host['Memory'] == 7*2**30 and host['NanoCpus'] == 10**9
            and host['CpusetCpus'] == ','.join(map(str, sorted(os.sched_getaffinity(0))))
            and host['NetworkMode'] == 'none' and host.get('DeviceRequests') in (None, [])
            and host.get('Devices') in (None, []) and host['Privileged'] is False
            and len(command) == 2 and command[0] == 'sleep'
            and command[1].isdigit() and 0 < int(command[1]) <= 140,
            'Actual Docker CPU/RAM/noCUDA/network/lifetime envelope changed')
    return cid


def run(plan_path, output):
    began = time.monotonic()
    plan = json.loads(plan_path.read_text())
    admit(plan, os.sched_getaffinity(0), os.environ)
    require(not output.exists(), 'Fresh immutable regrade output required')
    output.mkdir(parents=True)
    write(output/'executed-plan.json', plan)
    spec = importlib.util.spec_from_file_location('_same_original_public_grader', plan['runner']['path'])
    runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    require(sha(plan['runner']['path']) == plan['runner']['sha256'], 'Original grader source changed')
    task = runner.load_task('fastapi_14301')
    require(hashlib.sha256(json.dumps(task, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            == plan['full_original_task_sha256'], 'Original task/hidden test patch changed')
    require(runner.GRADER_VERSION == plan['grader_version'] and runner.IMAGE == plan['grader_image']['name'],
            'Original public grader version/image alias changed')
    image = subprocess.run(['docker', 'image', 'inspect', runner.IMAGE, '--format', '{{.Id}}'],
                           capture_output=True, text=True, timeout=5, check=True)
    require(image.stdout.strip() == plan['grader_image']['id'], 'Frozen grader image ID changed')
    old_log = Path(plan['old_pytest_log']['path']).read_text()
    # Only compare the predeclared traceback pattern; this is not an old exit-code receipt.
    classify({'resolved': False, 'failure_stage': 'pytest', 'pytest_exit_code': 2}, old_log)
    patch = Path(plan['patch']['path']).read_text()
    commands = []
    nonce = uuid.uuid4().hex
    container_name = 'e2b-regrade-'+str(os.getpid())+'-'+nonce
    container_id = None
    launched = False
    cleanup = {'attempted': False, 'verified_closed': False}
    original_command = runner.command
    original_docker_args = runner.docker_args
    def command(args, *, cwd=None, timeout=None):
        nonlocal container_id, launched
        args = list(args)
        launch = args[:3] == ['docker', 'run', '-d']
        if launch:
            require(not launched and args.count('--name') == 1 and args[-2:] == ['sleep', '365d'],
                    'Sole original verification container launch seam required')
            # Resource lifetime/name only; original mounts, setup/tests and reward are untouched.
            args[args.index('--name')+1] = container_name
            args[3:3] = ['--label', 'e2b.regrade_nonce='+nonce]
            lifetime = int(began+140-time.monotonic())
            require(lifetime > 5, 'No room for bounded verification-container lifetime')
            args[-1] = str(lifetime)
            write(output/'owned-container-intent.json', {'name': container_name, 'nonce': nonce,
                  'workspace': str(output/'canonical-regrade/verification/workspace'),
                  'argv': args, 'sleep_seconds': lifetime,
                  'latest_expected_sleep_expiry_from_worker_began_seconds': 145,
                  'launch_client_timeout_seconds': 5})
            launched = True
        cleanup = args[:3] == ['docker', 'rm', '-f'] or (args[:2] == ['docker', 'exec'] and 'chown' in args)
        deadline = began + (150 if cleanup else 130)
        remaining = deadline-time.monotonic()
        require(remaining > 0, 'Regrade phase deadline exhausted')
        actual_timeout = min(remaining, timeout) if timeout is not None else remaining
        if launch:
            actual_timeout = min(actual_timeout, 5)
        started = time.monotonic()
        result = original_command(args, cwd=cwd, timeout=actual_timeout)
        if launch and result.returncode == 0:
            container_id = result.stdout.strip()
            require(len(container_id) == 64 and all(c in '0123456789abcdef' for c in container_id),
                    'Creation returned no immutable Docker ID')
            write(output/'owned-container-creation.json', {'Id': container_id, 'name': container_name, 'nonce': nonce})
            inspected = original_command(['docker', 'inspect', container_id], timeout=2)
            require(inspected.returncode == 0, 'Actual created container identity inspection failed')
            owned_container(json.loads(inspected.stdout), container_name, nonce,
                            output/'canonical-regrade/verification/workspace', runner.IMAGE, container_id)
            write(output/'owned-container-resource-inspection.json', json.loads(inspected.stdout))
        commands.append({'argv': args, 'cwd': str(cwd) if cwd else None, 'timeout_seconds': actual_timeout,
                         'exit_code': result.returncode, 'seconds': time.monotonic()-started,
                         'stdout_sha256': hashlib.sha256(result.stdout.encode()).hexdigest(),
                         'stderr_sha256': hashlib.sha256(result.stderr.encode()).hexdigest()})
        return result
    def docker_args(workspace, network='none'):
        require(network == 'none', 'Original FastAPI grader must remain network-isolated')
        args = original_docker_args(workspace, network=network)
        require(args.count('--memory=8g') == 1, 'Original grader memory seam changed')
        args = [('--memory=7g' if x == '--memory=8g' else '--cpus=1' if x == '--cpus=2' else x) for x in args]
        return args + ([] if '--cpus=1' in args else ['--cpus=1']) + ([] if '--pids-limit=256' in args else ['--pids-limit=256']) + ['--cpuset-cpus='+','.join(map(str, sorted(os.sched_getaffinity(0))))]
    runner.command, runner.docker_args = command, docker_args
    result = None
    try:
        verification = runner.verify(task, patch, output/'canonical-regrade')
        log_path = output/'canonical-regrade/verification_pytest.log'
        qualification = classify(verification, log_path.read_text())
        require(sha(plan['patch']['path']) == plan['patch']['sha256']
                and sha(plan['old_pytest_log']['path']) == plan['old_pytest_log']['sha256'],
                'Original immutable attempted patch/log changed')
        require(time.monotonic()-began <= 150 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= 2**30,
                'Parent host/time budget exceeded')
        result = {'schema': 'e2b_immutable_patch_canonical_regrade_readout_v1',
                  'status': 'CANONICAL_FALSE_REWARD_DETERMINISTIC_PATCH_COLLECTION_REPRODUCED',
                  'plan_sha256': sha(plan_path), 'worker_sha256': sha(__file__),
                  'original_patch': plan['patch'], 'old_pytest_log': plan['old_pytest_log'],
                  'old_actual_pytest_exit_code_not_retained': None,
                  'actual_canonical_verification': verification, 'classification': qualification,
                  'new_pytest_log': {'path': str(log_path), 'sha256': sha(log_path)},
                  'grader_image': plan['grader_image'], 'full_original_task_sha256': plan['full_original_task_sha256'],
                  'commands': commands, 'worker_seconds': time.monotonic()-began,
                  'CPU_affinity': sorted(os.sched_getaffinity(0)),
                  'parent_peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  'old_GPU_and_exit1_only_guard_failures_retained': True,
                  'raw_density_and_episode_record_recovery_required_before_reuse': True,
                  'new_rollouts': 0, 'GPU_HTTP_optimizer_calls': 0,
                  'K6_update_or_quality_qualified': False, 'automatic_promotion': False}
    finally:
        runner.command, runner.docker_args = original_command, original_docker_args
        # Independent outer cleanup; original verifier chown errors cannot skip this.
        if launched:
            cleanup['attempted'] = True
            try:
                remaining = began+150-time.monotonic()
                require(remaining > 0, 'Original regrade envelope exhausted during cleanup')
                inspection = original_command(['docker', 'inspect', container_name], timeout=min(2, remaining))
                if inspection.returncode:
                    require('no such object' in inspection.stderr.lower() or 'no such container' in inspection.stderr.lower(),
                            'Inspection error is not proof of container closure')
                else:
                    cid = owned_container(json.loads(inspection.stdout), container_name, nonce,
                            output/'canonical-regrade/verification/workspace', runner.IMAGE, container_id)
                    removed = original_command(['docker', 'rm', '-f', cid], timeout=min(5, began+150-time.monotonic()))
                    require(removed.returncode == 0, 'Owned regrade container removal failed')
                    closed = original_command(['docker', 'inspect', cid], timeout=min(2, began+150-time.monotonic()))
                    require(closed.returncode and ('no such object' in closed.stderr.lower() or 'no such container' in closed.stderr.lower()),
                            'Owned regrade container still exists')
                cleanup['verified_closed'] = True
            except Exception as error:
                cleanup['error'] = type(error).__name__+': '+str(error)
                cleanup['hard_container_lifetime_fallback_retained'] = True
        write(output/'canonical-regrade-command-receipt.json', {'commands': commands,
              'worker_seconds': time.monotonic()-began, 'original_methods_restored': True,
              'canonical_result_exported': result is not None, 'owned_cleanup': cleanup})
    require(not launched or cleanup['verified_closed'], 'Canonical result cannot qualify without owned container closure')
    result['owned_container_cleanup_verified'] = cleanup['verified_closed']
    result['command_receipt'] = {'path': str(output/'canonical-regrade-command-receipt.json'),
                               'sha256': sha(output/'canonical-regrade-command-receipt.json')}
    result['worker_seconds'] = time.monotonic()-began
    require(result['worker_seconds'] <= 150, 'Complete regrade and cleanup exceeded original cost cap')
    write(output/'canonical-regrade-result.json', result)
    print(json.dumps({'status': result['status'], 'worker_seconds': result['worker_seconds']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path); args = parser.parse_args()
    if args.run:
        require(args.plan and args.output, 'Exact root admitted plan/output required')
        run(args.plan, args.output)
    else:
        print(json.dumps({'dispatch_allowed': False, 'GPU_HTTP_Docker_framework_calls': 0}))
