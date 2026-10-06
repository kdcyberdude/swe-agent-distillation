"""Genuine six-episode collection candidate; grants no optimizer admission."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re

import group_rollout_real5_v1 as controller
import qatservicev92_launcher as launcher
from qatservicev92_witness import ServiceWitness
from real5_live_witness_v1 import DockerWitness
from real5_cleanup_v1 import AttemptDockerCleanup
from real5_complete_capture_v1 import AttemptValidator

LAB = launcher.LAB
SELECTION = LAB / 'configs/next_group_selection_32k_v2.json'
RUNNER = LAB / 'adapters/real5_capture_runner_v3.py'
UNIT = 'grpo-lab-real5k6capture-v3.service'
SOURCE_PATHS = (
    'adapters/real5_live_group_entry_v3.py', 'adapters/real5_capture_runner_v3.py',
    'adapters/real5_live_group_entry_v2.py', 'adapters/real5_capture_runner_v2.py',
    'adapters/real5_capture_runner_v1.py', 'adapters/real5_complete_capture_v1.py',
    'adapters/qatservicev92_witness.py', 'adapters/qatservicev92_launcher.py',
    'adapters/group_rollout_real5_v1.py', 'adapters/group_rollout.py',
    'adapters/real5_live_witness_v1.py', 'adapters/real5_cleanup_v1.py',
    'configs/evaluation_contract.json',
    'configs/next_group_selection.json', 'configs/next_group_selection_32k_v2.json',
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def preflight(path, *, now=None):
    manifest = json.loads(Path(path).read_text())
    require(manifest.get('schema_version') == 3 and manifest.get('kind') == 'real5_K6_capture_parent_manifest_v3'
            and manifest.get('root_launch_authorized') is True and manifest.get('optimizer_admission') is False,
            'root collection admission required; optimizer remains closed')
    require(manifest.get('task_number') == 5 and manifest.get('instance_id') == controller.TASK
            and manifest.get('seeds') == list(controller.SEEDS) and manifest.get('docker_slots') == 1,
            'canonical task/seeds/one Docker mismatch')
    pins = manifest.get('source_sha256', {})
    require(set(pins) == set(SOURCE_PATHS), 'collector source pins incomplete')
    for relative, digest in pins.items():
        require(re.fullmatch('[0-9a-f]{64}', str(digest)) is not None
                and controller.prior.sha256(LAB / relative) == digest, f'source drift: {relative}')
    repo_pins = manifest.get('repository_source_sha256', {})
    require(set(repo_pins) == {'benchmarks/run_one.py', 'benchmarks/resum_context.py', 'benchmarks/telemetry_proxy.py',
        'benchmarks/vendor/mini-swe-agent/src/minisweagent/models/litellm_model.py',
        'benchmarks/vendor/mini-swe-agent/src/minisweagent/models/utils/actions_toolcall.py',
        'benchmarks/agent-env/lib/python3.12/site-packages/litellm/llms/hosted_vllm/chat/transformation.py',
        'benchmarks/agent-env/lib/python3.12/site-packages/litellm/litellm_core_utils/prompt_templates/common_utils.py',
        'models/gemma-4-31b-it-qat-w4a16-ct/chat_template.jinja', 'benchmarks/task_ids.json'},
            'frozen runner/context/HTTP proxy pins missing')
    for relative, digest in repo_pins.items():
        require(controller.prior.sha256(launcher.ROOT / relative) == digest, f'repository source drift: {relative}')
    require(json.loads((launcher.ROOT / 'benchmarks/task_ids.json').read_text())[4] == controller.TASK,
            'canonical one-based #5 index differs')
    selection = json.loads(SELECTION.read_text())
    require(selection['primary'] == json.loads((LAB / 'configs/next_group_selection.json').read_text())['primary']
            and (selection['primary']['input_tokens_per_call'], selection['primary']['output_tokens_per_call'],
                 selection['primary']['combined_tokens_per_call']) == (30720, 2048, 32768),
            'corrected combined 32k selection differs')
    config = launcher.ARTIFACT / 'server_config.json'
    require(str(config) == manifest.get('server_config')
            and controller.prior.sha256(config) == manifest.get('server_config_sha256'), 'live config pin differs')
    server = json.loads(config.read_text())
    require(server.get('argv') == launcher.argv() and all(server.get('environment', {}).get(key) == value
                for key, value in launcher.launch_env({}).items())
            and server.get('strict_training_capture_enabled') is True
            and server.get('checkpoint_full_hash_proof_sha256') == launcher.FULL_HASH_PROOF_SHA,
            'training service configuration differs')
    require(manifest.get('base_url') == 'http://127.0.0.1:8023/v1'
            and manifest.get('service_unit') == launcher.UNIT
            and manifest.get('collector_unit') == UNIT
            and manifest.get('expected_gpu_uuids') == list(__import__('qatservicev92_witness').resident.UUIDS),
            'exact PP3 loopback/unit/GPU binding missing')
    require(manifest.get('lease_id') and manifest.get('holder_id')
            and isinstance(manifest.get('parent_stop_command'), list) and manifest['parent_stop_command'],
            'root one-Docker lease/holder/stop record required')
    original = manifest.get('original_service_owner', {})
    require(set(original) == {'invocation_id', 'main_pid', 'main_start_ticks', 'cgroup'}
            and re.fullmatch('[0-9a-f]{32}', str(original['invocation_id']))
            and type(original['main_pid']) is int and original['main_pid'] > 1
            and type(original['main_start_ticks']) is int and original['main_start_ticks'] > 0,
            'original service owner required')
    deadline = datetime.fromisoformat(manifest['lease_deadline_utc'].replace('Z', '+00:00'))
    require(deadline.tzinfo is not None and deadline.utcoffset() == timedelta(0)
            and deadline - (now or datetime.now(timezone.utc)) >= timedelta(seconds=controller.GROUP_SECONDS + 120),
            'remaining lease too short')
    group = Path(manifest['group_dir']).resolve()
    require(LAB / 'experiments' in group.parents and not group.exists(), 'fresh lab group directory required')
    launcher.verify_sources()
    return manifest, group, config


def run(path):
    manifest, group, config = preflight(path)
    service = ServiceWitness(unit=launcher.UNIT, config_path=config, base_url=manifest['base_url'],
                             expected_gpu_uuids=manifest['expected_gpu_uuids'])
    live = service()
    require(all(live.get(key) == value for key, value in manifest['original_service_owner'].items()),
            'actual service differs from original parent owner')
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
    controller.prior.save(group / 'collection_binding_v3.json',
        {'schema_version': 3, 'kind': 'real5_K6_collection_binding_v3', 'status': result['status'],
         'parent_manifest_path': str(Path(path).resolve()), 'parent_manifest_sha256': controller.prior.sha256(Path(path)),
         'corrected_selection_sha256': controller.prior.sha256(SELECTION),
         'selected_resident_evidence_scope': 'selected_bytes_and_quant_structure',
         'full_resident_weight_equivalence_verified': False, 'numerical_actor_qualification': False,
         'optimizer_admission': False, 'original_service_owner': manifest['original_service_owner']})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    require(os.environ.get('INVOCATION_ID') and any(UNIT in Path(row.split(':', 2)[-1]).parts
            for row in Path('/proc/self/cgroup').read_text().splitlines()), 'exact parent-owned collector cgroup required')
    print(json.dumps(run(args.manifest)), flush=True)


if __name__ == '__main__':
    main()
