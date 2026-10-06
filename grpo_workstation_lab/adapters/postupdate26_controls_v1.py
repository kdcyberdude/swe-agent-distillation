"""Frozen export and paired-validation controls; no runtime dispatch."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
MODEL = 'gemma-4-31b-it-qat-w4a16-ct'
BASE = ROOT / 'models' / MODEL
UPDATED = LAB / 'experiments/K6ENGINEERINGUPDATE26A/updated'
ALIAS = 'gemma4-k6-engineering26-p1'
POLICY_VERSION = 'engineering26-p1'
BASE_SHA = '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
RESTORE = LAB / 'experiments/K6ENGINEERINGRESTOREONLY26'
VALIDATION_CASES = ((1, 'rich_3471', 2026100200), (78, 'fastapi_14616', 2026100201))
RUNTIME_CONTRACT = LAB / 'reports/genuine_K6_engineering26_actual_runtime_contract_CPU_v1.json'
RUNTIME_CONTRACT_SHA = '3cd2131e3a7f17c47a79dc93e0aaad2a06a3deace6bf6f17002592ecdd405080'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validation_selection():
    contract = json.loads((LAB / 'configs/evaluation_contract_v2.json').read_text())
    tasks = {task['instance_id']: (cluster['cluster_id'], task)
        for cluster in contract['partitions']['validation'] for task in cluster['tasks']}
    index = json.loads((ROOT / 'benchmarks/task_ids.json').read_text())
    selected = []
    for number, instance, seed in VALIDATION_CASES:
        cluster, task = tasks[instance]
        if index[number - 1] != instance or task['task_number'] != number or not task['strict_calibration']:
            raise ValueError('canonical strict validation selection differs')
        selected.append({**task, 'cluster_id': cluster, 'seed': seed})
    return selected


def require_runtime_contract(contract, runtime):
    if sha(RUNTIME_CONTRACT) != RUNTIME_CONTRACT_SHA:
        raise ValueError('frozen update26 runtime contract source changed')
    expected = json.loads(RUNTIME_CONTRACT.read_text())['runtime_contract']
    if expected.get('mode') != 'engineering_diagnostic_only' or expected.get('canonical_matched_policy_qualified') is not False or contract.get('canonical_matched_policy_qualified') is not False:
        raise ValueError('Only explicit engineering diagnostic scope is accepted')
    if runtime != expected or any(contract.get(key) != expected[key] for key in (
            'kind', 'rank', 'alpha', 'world_size', 'group_size', 'combined_token_ceiling',
            'actor_arithmetic_candidate', 'weighted_norm_arithmetic',
            'weighted_norm_preweight_dtype', 'weighted_norm_count', 'qk_arithmetic',
            'decoder_arithmetic', 'mlp_arithmetic', 'attention_backend', 'score_arithmetic',
            'unweighted_v_norm_arithmetic', 'unweighted_v_norm_count',
            'native_base_projection_forward', 'native_base_projection_input_gradient', 'native_base_projection_count', 'native_QKV_group_count', 'native_gate_up_group_count', 'native_marlin_use_fp32_reduce', 'native_marlin_use_atomic_add', 'native_gpu_cache_scope', 'native_cpu_cache_scope', 'native_cpu_cache_limit_bytes', 'eager_norm_forward', 'eager_norm_count', 'eager_norm_token_chunk', 'eager_norm_input_gradient', 'norm_GPU_cache_release_before_cat_and_VJP', 'mode', 'canonical_matched_policy_qualified')):
        raise ValueError('exact source-backed update26 norm/runtime metadata required')


def export_identity(directory=UPDATED):
    """Check BF16 PEFT bytes and one genuine published update on CPU."""
    import torch
    from safetensors import safe_open
    from check_nonzero_lora import expected_shapes
    import qatservicev93_launcher as actor

    directory = Path(directory).resolve(strict=True)
    if directory != UPDATED.resolve() or directory.is_symlink():
        raise ValueError('exact published update26 directory required')
    actor.verify_sources()  # authoritative full digest plus unchanged device/inode/size/mtime
    config = json.loads((directory / 'adapter_config.json').read_text())
    state = json.loads((directory / 'training_state.json').read_text())
    manifest = json.loads((directory / 'adapter_manifest.json').read_text())
    contract = state.get('contract', {})
    runtime = state.get('runtime_contract', {})
    require_runtime_contract(contract, runtime)
    if (config.get('r'), config.get('lora_alpha'), contract.get('rank'), contract.get('alpha')) != (32, 64, 32, 64):
        raise ValueError('rank32 alpha64 export differs')
    if (Path(config.get('base_model_name_or_path', '')).resolve() != BASE.resolve()
            or config.get('target_modules') != ['q_proj', 'v_proj'] or config.get('bias') != 'none'
            or config.get('lora_dropout') != 0 or config.get('peft_type') != 'LORA'
            or contract.get('base_model') != MODEL or contract.get('kind') != 'genuine_K6_engineering_update_v26'
            or state.get('base_sha256') != BASE_SHA or state.get('policy_version') != POLICY_VERSION
            or state.get('source_policy_version') != 'base' or state.get('updates_completed') != 1
            or len(state.get('applied_prepared_sha256', [])) != 1
            or state.get('applied_prepared_sha256') != [runtime['prepared_sha256']]
            or runtime.get('maximum_segment_tokens') != 32768
            or runtime.get('actor_arithmetic_candidate') != 'eager_V2_IR_vllm_c_RMSNorm_native_Marlin_base'
            or state.get('status') != 'update_export_reload_complete_gpu_resume_evaluation_still_required'
            or manifest.get('adapter_dtype') != 'bfloat16'):
        raise ValueError('genuine engineering update26 provenance differs')
    ranks = state.get('rank_state_sha256', {})
    if set(ranks) != {str(i) for i in range(6)} or any(
            set(row) != {'optimizer', 'rng'} or any(not re.fullmatch('[0-9a-f]{64}', value)
            for value in row.values()) for row in ranks.values()):
        raise ValueError('six-rank optimizer/RNG checkpoint identity missing')
    shapes = expected_shapes(json.loads((BASE / 'config.json').read_text())['text_config'], 32)
    weights = directory / 'adapter_model.safetensors'
    file_sha = sha(weights)
    if file_sha != manifest.get('safetensors_file_sha256'):
        raise ValueError('exported adapter file changed')
    digest = hashlib.sha256()
    nonzero_b = 0
    with safe_open(weights, framework='pt', device='cpu') as reader:
        if set(reader.keys()) != set(shapes):
            raise ValueError('all q/v export keys differ')
        for name in sorted(shapes):
            value = reader.get_tensor(name)
            if value.dtype != torch.bfloat16 or tuple(value.shape) != shapes[name] or not bool(value.isfinite().all()):
                raise ValueError(f'BF16 adapter shape/finite check failed: {name}')
            if name.endswith('lora_B.weight'):
                nonzero_b += int(value.count_nonzero())
            digest.update(name.encode())
            digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
    tensor_sha = digest.hexdigest()
    if nonzero_b == 0 or tensor_sha != manifest.get('tensor_sha256') or tensor_sha != state.get('adapter_sha256'):
        raise ValueError('trained nonzero B/tensor checksum differs')
    return {'path': str(directory), 'policy_version': POLICY_VERSION, 'alias': ALIAS,
        'rank': 32, 'alpha': 64, 'tensor_count': len(shapes), 'nonzero_B_elements': nonzero_b,
        'adapter_tensor_sha256': tensor_sha, 'adapter_file_sha256': file_sha,
        'files_sha256': {name: sha(directory / name) for name in (
            'adapter_config.json', 'adapter_manifest.json', 'training_state.json')},
        'source_policy_version': 'base', 'updates_completed': 1,
        'consumed_prepared_sha256': state['applied_prepared_sha256'][0],
        'base_source_full_hash_verified_by_unchanged_file_identity': True,
        'runtime_loaded_adapter_verified': False,
        'native_projection_runtime': {key: runtime[key] for key in ('native_base_projection_forward', 'native_base_projection_input_gradient', 'native_base_projection_count', 'native_QKV_group_count', 'native_gate_up_group_count', 'native_marlin_use_fp32_reduce', 'native_marlin_use_atomic_add', 'native_gpu_cache_scope', 'native_cpu_cache_scope', 'native_cpu_cache_limit_bytes', 'eager_norm_forward', 'eager_norm_count', 'eager_norm_token_chunk', 'eager_norm_input_gradient', 'norm_GPU_cache_release_before_cat_and_VJP', 'mode', 'canonical_matched_policy_qualified')}}
