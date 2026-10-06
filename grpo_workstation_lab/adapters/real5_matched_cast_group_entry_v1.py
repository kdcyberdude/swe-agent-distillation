"""Collect six entirely fresh genuine episodes from matched-cast actor93."""
import argparse
import json
import os
from pathlib import Path
import time
from types import FunctionType

import real5_live_group_entry_v3 as frozen
import qatservicev93_launcher as launcher
from qatservicev93_witness import ServiceWitness
from real5_complete_capture_v2 import AttemptValidator

controller = frozen.controller
DockerWitness, AttemptDockerCleanup = frozen.DockerWitness, frozen.AttemptDockerCleanup
require = frozen.require
LAB, SELECTION, RUNNER = frozen.LAB, frozen.SELECTION, frozen.RUNNER
EXPERIMENT = 'REAL5K6MATCHEDCASTV1'
UNIT = 'grpo-lab-real5k6matchedcastv1.service'
SOURCE_PATHS = (*frozen.SOURCE_PATHS,
    'adapters/real5_matched_cast_group_entry_v1.py', 'adapters/qatservicev93_witness.py',
    'adapters/qatservicev93_launcher.py', 'adapters/qatservicev93_tmp.py',
    'adapters/qatservicev93_activation_site/sitecustomize.py',
    'adapters/real5_complete_capture_v2.py', 'adapters/live_sampler_binding_v2.py')
_preflight = FunctionType(frozen.preflight.__code__, {**frozen.__dict__, **globals()})


def preflight(path, *, now=None):
    manifest, group, config = _preflight(path, now=now)
    require(Path(path).resolve().parent == LAB / 'experiments' / EXPERIMENT
        and group == LAB / 'experiments' / EXPERIMENT / 'group'
        and manifest.get('actor_arithmetic_candidate') == 'QATSERVICEV93_emulate_precision_casts_true'
        and manifest.get('requires_entirely_fresh_group') is True
        and not any(key in manifest for key in ('recovered_completion_snapshot', 'immutable_recovery_baseline')),
        'separate entirely fresh actor93 group required')
    owner_path = Path(manifest['actor_parent_owned_path'])
    require(owner_path == launcher.ARTIFACT / 'parent_owned_v1.json'
        and controller.prior.sha256(owner_path) == manifest['actor_parent_owned_sha256'],
        'original actor93 root owner proof differs')
    owner = json.loads(owner_path.read_text())
    require(owner['unit'] == launcher.UNIT
        and all(owner.get('control_group' if key == 'cgroup' else key) == value
            for key, value in manifest['original_service_owner'].items()),
        'actor93 parent owner association differs')
    return manifest, group, config


def save_new(path, value):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'w') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def owner_gate(directory):
    path = directory / 'parent_owned_v1.json'
    deadline = time.monotonic() + 30
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(.1)
    owner = json.loads(path.read_text())
    stat = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    cgroups = [row.split(':', 2)[-1] for row in Path('/proc/self/cgroup').read_text().splitlines()]
    command = [value.decode() for value in Path('/proc/self/cmdline').read_bytes().split(b'\0') if value]
    require(owner.get('unit') == UNIT and owner.get('main_pid') == os.getpid()
        and owner.get('main_start_ticks') == int(stat[19])
        and owner.get('invocation_id') == os.environ.get('INVOCATION_ID')
        and owner.get('control_group') in cgroups
        and UNIT in Path(owner['control_group']).parts
        and command in owner.get('allowed_cmdlines', []), 'exact original root-owned collector required')
    admission = json.loads((directory / 'parent_admission_v1.json').read_text())
    require(admission.get('root_authorized_once') is True
        and admission.get('manifest_sha256') == controller.prior.sha256(directory / 'manifest.json'),
        'root launch admission association differs')


def run(path):
    manifest, group, config = preflight(path)
    service = ServiceWitness(unit=launcher.UNIT, config_path=config, base_url=manifest['base_url'],
        expected_gpu_uuids=manifest['expected_gpu_uuids'])
    live = service()
    require(all(live.get(key) == value for key, value in manifest['original_service_owner'].items()),
        'actual service differs from original actor93 owner')
    save_new(Path(path).parent / 'collector_admission_service_snapshot_v1.json',
        {'observed_live': live, 'selected': service.selected,
         'actor_arithmetic_candidate': manifest['actor_arithmetic_candidate'], 'optimizer_admission': False})
    # Fresh mode rejects any native/PP request receipts predating admission.
    validate = AttemptValidator(artifact=launcher.ARTIFACT, service=service)

    def runner(argv, run_dir, timeout, environment):
        require(argv[:2] == [str(controller.prior.AGENT_PYTHON), str(controller.prior.RUNNER)],
            'original rollout runner invocation changed')
        actual = [argv[0], str(RUNNER), *argv[2:]]
        controller.prior.save(run_dir / 'actual_capture_runner_command_v3.json',
            {'command': actual, 'original_controller_command': argv,
             'capture_runner_sha256': manifest['source_sha256']['adapters/real5_capture_runner_v3.py']})
        environment = {**environment, 'GRPO_LAB_K6_EXPECTED_BASE_URL': manifest['base_url']}
        return controller.run_bounded(actual, run_dir, timeout, environment)

    result = controller.collect(group_dir=group, base_url=manifest['base_url'], server_config=config,
        service_witness=service, docker_witness=DockerWitness(), docker_cleanup=AttemptDockerCleanup(),
        runner=runner, validate=validate)
    save_new(group / 'collection_binding_matched_cast_v1.json',
        {'schema_version': 1, 'kind': 'real5_K6_matched_cast_collection_binding_v1', 'status': result['status'],
         'parent_manifest_path': str(Path(path).resolve()),
         'parent_manifest_sha256': controller.prior.sha256(Path(path)),
         'actor_arithmetic_candidate': manifest['actor_arithmetic_candidate'],
         'entirely_fresh_group_no_recovery': True, 'optimizer_admission': False,
         'original_service_owner': manifest['original_service_owner'],
         'full_resident_weight_equivalence_verified': False, 'numerical_actor_qualification': False})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    arguments = parser.parse_args()
    owner_gate(arguments.manifest.resolve().parent)
    print(json.dumps(run(arguments.manifest)), flush=True)
