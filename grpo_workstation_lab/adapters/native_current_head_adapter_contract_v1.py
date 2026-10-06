"""One root-pinned updated-policy export, with independent identity and file guards."""
import hashlib
import json
import os
from pathlib import Path
import re
from functools import lru_cache

import native_current_density_probe_v1 as source
from fresh_grounded_K6_common_v1 import MODEL_SHA256 as BASE_SHA
from native_current_head_capture_v1 import BASIS

FILES = ('adapter_model.safetensors', 'adapter_config.json', 'adapter_manifest.json', 'training_state.json')


def file_identities(directory):
    return {name: tuple(getattr((directory / name).stat(), key) for key in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns'))
        for name in FILES}


def require_immutable_export(identity):
    source.require(file_identities(Path(identity['path'])) == identity['file_identities'],
        'Updated policy export changed within its single-update capture epoch')


def _read_export_identity(manifest):
    """Validate full BF16 adapter bytes once; no whole base/model hash replay."""
    import torch
    from safetensors import safe_open
    from check_nonzero_lora import expected_shapes
    config = manifest['current_head_capture']
    source.require(config['policy_version'] != 'base' and config['policy_alias'] != source.MODEL
        and re.fullmatch('[0-9a-f]{64}', config['policy_checkpoint'])
        and config['base_checkpoint_sha256'] == BASE_SHA and config['adapter_lora_id'] == 1,
        'Exact nonzero updated version/alias/checkpoint/id required')
    directory = Path(config['adapter_directory'])
    source.require(directory.is_absolute() and directory.resolve() == directory
        and directory.is_relative_to(source.LAB / 'experiments') and not directory.is_symlink(),
        'Exact published lab adapter directory required')
    before = file_identities(directory)
    source.require(set(config['adapter_files_sha256']) == set(FILES)
        and all(source.sha(directory / name) == config['adapter_files_sha256'][name] for name in FILES),
        'Root-pinned updated export files changed')
    peft, adapter, state = [source.load(directory / name) for name in FILES[1:]]
    contract = state['contract']
    source.require((peft.get('r'), peft.get('lora_alpha'), contract.get('rank'), contract.get('alpha')) == (32, 64, 32, 64)
        and peft.get('target_modules') == ['q_proj', 'v_proj'] and peft.get('bias') == 'none'
        and peft.get('lora_dropout') == 0 and peft.get('peft_type') == 'LORA'
        and Path(peft['base_model_name_or_path']).resolve() == source.ROOT / 'models' / source.MODEL
        and contract.get('kind', '').startswith('resum_grpo_training_native_value_v')
        and contract.get('base_model') == source.MODEL and contract.get('group_size') == 6
        and contract.get('world_size') == 6 and contract.get('combined_token_ceiling') == 32768
        and contract.get('steps_per_fresh_complete_group') == 1 and contract.get('same_group_reuse') is False
        and contract.get('native_exact_backward_claim') is False
        and state.get('base_sha256') == BASE_SHA and state.get('policy_version') == config['policy_version']
        and state.get('adapter_sha256') == config['policy_checkpoint']
        and adapter.get('adapter_dtype') == 'bfloat16'
        and state.get('status') == 'update_export_reload_complete_gpu_resume_evaluation_still_required',
        'Published native-value rank32 BF16 single-step export identity differs')
    consumed = state['applied_prepared_sha256']
    source.require(type(state['updates_completed']) is int and state['updates_completed'] >= 1
        and len(consumed) == state['updates_completed'] and len(set(consumed)) == len(consumed)
        and all(re.fullmatch('[0-9a-f]{64}', value) for value in consumed)
        and set(state['rank_state_sha256']) == set(map(str, range(6)))
        and all(set(row) == {'optimizer', 'rng'} and all(re.fullmatch('[0-9a-f]{64}', value)
            for value in row.values()) for row in state['rank_state_sha256'].values()),
        'Complete fresh-group update history required')
    shapes = expected_shapes(source.load(source.ROOT / 'models' / source.MODEL / 'config.json')['text_config'], 32)
    digest, nonzero = hashlib.sha256(), 0
    with safe_open(directory / FILES[0], framework='pt', device='cpu') as reader:
        source.require(set(reader.keys()) == set(shapes), 'Complete q/v BF16 adapter tensor set required')
        for name in sorted(shapes):
            tensor = reader.get_tensor(name)
            source.require(tensor.dtype == torch.bfloat16 and tuple(tensor.shape) == shapes[name]
                and bool(torch.isfinite(tensor).all()), 'Adapter shape/dtype/finite differs: ' + name)
            if name.endswith('lora_B.weight'):
                nonzero += int(torch.count_nonzero(tensor).item())
            digest.update(name.encode())
            digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    source.require(nonzero > 0 and digest.hexdigest() == config['policy_checkpoint'] == adapter['tensor_sha256']
        and config['adapter_files_sha256'][FILES[0]] == adapter['safetensors_file_sha256']
        and before == file_identities(directory), 'Exact nonzero adapter checksum/export immutability differs')
    return {'path': str(directory), 'policy_version': config['policy_version'], 'alias': config['policy_alias'],
        'rank': 32, 'alpha': 64, 'adapter_tensor_sha256': digest.hexdigest(),
        'adapter_file_sha256': config['adapter_files_sha256'][FILES[0]],
        'files_sha256': {name: config['adapter_files_sha256'][name] for name in FILES[1:]},
        'tensor_count': len(shapes), 'nonzero_B_elements': nonzero, 'file_identities': before,
        'updates_completed': state['updates_completed'], 'consumed_prepared_sha256': consumed,
        'runtime_loaded_adapter_verified': False}


@lru_cache(maxsize=2)
def _cached_export_identity(configuration):
    return _read_export_identity({'current_head_capture': json.loads(configuration)})


def export_identity(manifest):
    identity = _cached_export_identity(json.dumps(manifest['current_head_capture'], sort_keys=True, separators=(',', ':')))
    require_immutable_export(identity)
    return identity


def admission(module_path):
    path = Path(os.environ['GRPO_LAB_CURRENT_HEAD_MANIFEST']).resolve()
    manifest = source.load(path)
    artifact = path.parent
    source.require(path.name == 'manifest.json' and artifact.is_relative_to(source.LAB / 'experiments')
        and manifest['id'] == artifact.name and manifest.get('root_authorized_once') is True
        and manifest['unit'] in Path('/proc/self/cgroup').read_text() and os.environ.get('INVOCATION_ID')
        and os.environ['GRPO_LAB_CAPTURE_DIR'] == str(artifact / 'capture')
        and os.environ['GRPO_LAB_V2_IMPORT_DIR'] == str(artifact / 'imports')
        and os.environ['GRPO_LAB_V2_RESIDENT_DIR'] == str(artifact / 'resident'), 'Exact updated actor epoch required')
    config = manifest['current_head_capture']
    source.require(config['enabled'] is True and config['density_basis'] == BASIS
        and config['single_update_only'] is True and config['combined_token_ceiling'] == 32768,
        'Shared-native-head unchanged-policy single-update contract required')
    for pinned in (Path(module_path).resolve(), Path(__file__).resolve(),
        source.LAB / 'adapters/native_current_head_capture_v1.py',
        source.LAB / 'adapters/postupdate27_resident_hook_v1.py',
        source.LAB / 'adapters/vllm30_v2_capture_tap_v2.py',
        source.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/sampler.py'):
        source.require(manifest['source_sha256'].get(str(pinned.relative_to(source.ROOT))) == source.sha(pinned),
            'Updated current-head source changed: ' + str(pinned))
    return manifest, artifact
