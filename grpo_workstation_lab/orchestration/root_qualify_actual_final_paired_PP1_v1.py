"""ROOT-only two-arm warmup; default dry never imports or invokes runtime code."""
import argparse
import concurrent.futures
import copy
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
ARMS = ('unchanged_BASE', 'final_verified_six_iteration_checkpoint')
ACTORS = ('RESUMHEADPP1FINALBASE1', 'RESUMHEADPP1FINALCURRENT1')
PORTS, GPUS, SEEDS = (8051, 8050), (1, 0), (2026100691, 2026100690)
FROZEN, FROZEN_PORT = 'RESUMFROZENFINALPAIR1', 8040
OUTPUT = LAB / 'orchestration/actual_final_six_iteration_paired_internal_bindings_v1.json'
SOURCE_SHA256 = {
    'orchestration/root_qualify_actual_PP1_pool_v2.py': 'e49d569214f6b6b9eae5aec808cfddd3016e0ec2019674f924370b1bc21c239a',
    'orchestration/single5090_native_policy_actor_parent_v4.py': 'ed7a9fc79bb3df3da94652272d88d99114af852626d7be6e83e71e3b23da8504',
    'orchestration/launch_paired_internal_validation_parent_v1.py': '4bdc8c74028da8deba7b9c4c45b7a9df499d3100e31b4b9c355b728b62db1a3b',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def dry():
    return {'status': 'CPU_template_only_final_actual_export_pending',
        'GPU_actions': 0, 'HTTP_requests': 0, 'runtime_actions': 0,
        'actors': [{'arm': arm, 'id': identity, 'port': port, 'gpu': gpu, 'seed': seed}
            for arm, identity, port, gpu, seed in zip(ARMS, ACTORS, PORTS, GPUS, SEEDS)],
        'frozen': {'id': FROZEN, 'port': FROZEN_PORT, 'gpus': [2, 3, 4]},
        'output': str(OUTPUT), 'final_actual_export_required': True,
        'six_iteration_completion_or_native_qualification_claimed': False}


def metadata_guard(configs, manifests, servers, normalized):
    """Saved metadata only; original qualifier/live/completion gates remain authoritative."""
    base, final = configs
    assert base['policy_version'] == 'base' and 'adapter_directory' not in base
    assert final['policy_version'] != 'base' and final['policy_alias'] != base['policy_alias']
    assert re.fullmatch(r'[0-9a-f]{64}', final['policy_checkpoint'])
    assert final['adapter_lora_id'] == 1 and Path(final['adapter_directory']).is_absolute()
    assert set(final['adapter_files_sha256']) == {
        'adapter_config.json', 'adapter_manifest.json', 'adapter_model.safetensors', 'training_state.json'}
    assert all(re.fullmatch(r'[0-9a-f]{64}', digest) for digest in final['adapter_files_sha256'].values())
    for name in ('enabled', 'density_basis', 'base_checkpoint_sha256', 'single_update_only', 'combined_token_ceiling'):
        assert final[name] == base[name]
    assert base['enabled'] is True and base['combined_token_ceiling'] == 32768
    for index, (config, manifest, server) in enumerate(zip(configs, manifests[:2], servers[:2])):
        identity, port, gpu = ACTORS[index], PORTS[index], GPUS[index]
        assert manifest['id'] == identity and manifest['unit'] == 'grpo-lab-' + identity.lower() + '.service'
        assert manifest['actor_manifest_kind'] == 'single5090_native_current_head_actor_v1'
        assert manifest['current_head_capture'] == config
        req = manifest['resource_request']
        assert (req['ports'], req['physical_gpu_indices'], req['host_ram_peak_gib_estimate'],
            req['cpu_threads'], req['timeout_seconds'], req['per_gpu_reserve_gib']) == ([port], [gpu], 48, 8, 12000, 2)
        argv = server['argv']
        assert argv == manifest['actor_argv'] and server['physical_gpu_indices'] == [gpu]
        assert server['max_model_len'] == 32768 and argv[argv.index('--port') + 1] == str(port)
        if index == 0:
            assert manifest['actual_export_identity'] is None and server['adapter_state'] == 'none_loaded'
            assert '--lora-modules' not in argv
        else:
            exported = manifest['actual_export_identity']
            assert exported['path'] == config['adapter_directory'] and exported['policy_version'] == config['policy_version']
            assert exported['alias'] == config['policy_alias'] and exported['adapter_tensor_sha256'] == config['policy_checkpoint']
            assert server['adapter_state'] == 'configured_id1_actual_selection_pending'
            assert argv.count('--lora-modules') == 1
            assert argv[argv.index('--lora-modules') + 1] == config['policy_alias'] + '=' + config['adapter_directory']
    assert normalized(servers[0]['argv']) == normalized(servers[1]['argv'])
    frozen, server = manifests[2], servers[2]
    assert frozen['id'] == FROZEN and frozen['unit'] == 'grpo-lab-' + FROZEN.lower() + '.service'
    assert frozen['actor_manifest_kind'] == 'resum_frozen_compactor_actor_v1'
    assert frozen['frozen_policy'] is True and frozen['current_head_capture_enabled'] is False
    assert 'current_head_capture' not in frozen and '--lora-modules' not in server['argv']
    req = frozen['resource_request']
    assert (req['ports'], req['physical_gpu_indices'], req['host_ram_peak_gib_estimate'],
        req['cpu_threads'], req['timeout_seconds'], req['per_gpu_reserve_gib']) == ([FROZEN_PORT], [2, 3, 4], 48, 8, 12000, 1)
    assert server['argv'] == frozen['actor_argv'] and server['physical_gpu_indices'] == [2, 3, 4]
    assert server['max_model_len'] == 32768
    assert server['argv'][server['argv'].index('--port') + 1] == str(FROZEN_PORT)
    assert server['argv'][server['argv'].index('--pipeline-parallel-size') + 1] == '3'


def qualify_two(configs, skeleton, qualifier):
    bindings = []
    for config in configs:
        binding = copy.deepcopy(skeleton)
        # Retain the original qualification key: original qualify pops it itself.
        binding['policy'] = {name: config['policy_' + name] for name in ('version', 'alias', 'checkpoint')}
        bindings.append(binding)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(qualifier, identity, port, seed, binding, FROZEN, FROZEN_PORT)
            for identity, port, seed, binding in zip(ACTORS, PORTS, SEEDS, bindings)]
        actual = [future.result() for future in futures]
    return {'policy_bindings': dict(zip(ARMS, actual)), 'native_qualifications': {
        arm: copy.deepcopy(binding['updated_policy_current_head_qualification'])
        for arm, binding in zip(ARMS, actual)}}


def execute(config_path, config_sha):
    assert config_path is not None and config_sha is not None, 'Exact actual final config and SHA required'
    config_path = config_path.resolve()
    assert config_path.is_relative_to(LAB / 'reports') and config_path.suffix == '.json'
    assert re.fullmatch(r'[0-9a-f]{64}', config_sha) and sha(config_path) == config_sha
    for relative, digest in SOURCE_SHA256.items():
        assert sha(LAB / relative) == digest, 'Original qualification/source boundary changed'
    import root_qualify_actual_PP1_pool_v2 as original
    import single5090_native_policy_actor_parent_v4 as actor
    import launch_paired_internal_validation_parent_v1 as paired
    configs = (actor.policy_config(None), load(config_path))
    roots = [LAB / 'experiments' / identity for identity in (*ACTORS, FROZEN)]
    metadata_guard(configs, [load(path / 'manifest.json') for path in roots],
        [load(path / 'server_config.json') for path in roots], paired.normalized_serving_argv)
    bundle = qualify_two(configs, load(LAB / 'orchestration/native_p1_actual_qualified_binding_v1.json'), original.qualify)
    paired.v.paired_bindings(bundle['policy_bindings'])
    for arm in ARMS:
        paired.v.strict_saved_qualification(bundle['policy_bindings'][arm], bundle['native_qualifications'][arm])
    original.owned.create(OUTPUT, bundle)
    return {'status': 'actual_two_arm_native_qualification_saved', 'bundle': original.spec(OUTPUT),
        'six_iteration_completion_or_evaluation_admission_claimed': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-config', type=Path)
    parser.add_argument('--final-config-sha')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    result = execute(args.final_config, args.final_config_sha) if args.execute else dry()
    print(json.dumps(result)); return result


if __name__ == '__main__':
    main()
