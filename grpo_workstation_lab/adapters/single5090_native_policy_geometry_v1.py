"""Explicit PP1 geometry; never reinterpret an existing PP3 binding."""
from pathlib import Path
from urllib.parse import urlsplit

import fresh_grounded_K6_common_v1 as common

GEOMETRY = {
    'kind': 'single5090_native_policy_geometry_v1', 'pipeline_parallel_size': 1,
    'tensor_parallel_size': 1, 'worker_pp_ranks': [0], 'head_pp_rank': 0,
    'text_layer_range': [0, 60], 'selected_base_layers': [0, 20, 40],
    'selected_adapter_layers': [0, 20, 40], 'combined_token_ceiling': 32768,
    'lora_rank': 32, 'lora_dtype': 'bfloat16',
    'full_resident_weight_equivalence_claim': False,
}


def validate_binding(binding):
    common.require(binding.get('schema_version') == 2 and binding.get('root_authorized_once') is True
        and binding.get('native_policy_geometry') == GEOMETRY,
        'Explicit version2 PP1 all60 binding required')
    for name in ('acting', 'summary'):
        actor = binding[name]
        artifact = Path(actor['artifact_root']).resolve()
        endpoint = urlsplit(actor['base_url'])
        common.require(artifact.is_relative_to(common.LAB / 'experiments')
            and Path(actor['owner_path']).resolve() == artifact / 'parent_owned_v1.json'
            and endpoint.scheme == 'http' and endpoint.hostname == '127.0.0.1'
            and endpoint.path == '/v1' and endpoint.port is not None
            and actor['unit'].startswith('grpo-lab-') and actor['unit'].endswith('.service'),
            'Exact root-owned loopback actor binding required')
    workers = binding['acting']['workers']
    common.require(binding['acting'].get('native_capture_required') is True
        and len(workers) == 1 and workers[0]['pp_rank'] == 0 and type(workers[0]['pid']) is int
        and workers[0]['pid'] > 0, 'One actual PP1 worker required')
    policy = binding['policy']
    common.require(all(type(policy[key]) is str and policy[key] for key in ('version', 'alias', 'checkpoint'))
        and (policy['version'] == 'base') == (policy['alias'] == common.MODEL),
        'Exact base or distinct updated policy required')
    if policy['version'] != 'base':
        common.require(len(policy['checkpoint']) == 64
            and all(c in '0123456789abcdef' for c in policy['checkpoint']),
            'Updated policy tensor SHA required')
    return binding


def validate_resident(row, require_cuda=True):
    common.require(row.get('native_policy_geometry') == GEOMETRY and row.get('pp_rank') == 0
        and row.get('pp_layers') == [0, 60] and row.get('max_model_len') == 32768,
        'Actual PP1 resident geometry differs')
    layers = row['full60_layer_identity']
    common.require(len(layers) == 60 and [layer['layer_index'] for layer in layers] == list(range(60))
        and all(layer['class'] == 'vllm.model_executor.models.gemma4.Gemma4DecoderLayer'
            and layer['actual_layer_idx'] == layer['layer_index']
            and layer['norm_dtype'] == 'torch.bfloat16' and layer['norm_shape'] == [5376]
            and (not require_cuda or layer['norm_device'] == 'cuda:0') for layer in layers),
        'All60 actual decoder identities required')
    expected = {f'model.language_model.layers.{layer}.{suffix}' for layer in (0, 20, 40)
        for suffix in ('input_layernorm.weight', 'post_attention_layernorm.weight', 'self_attn.o_proj.weight_shape')}
    common.require(len(row['selected_tensors']) == 9
        and {tensor['source_name'] for tensor in row['selected_tensors']} == expected
        and all(tensor['byte_equal'] is True for tensor in row['selected_tensors'])
        and set(row['quant_samples']) == {'0', '20', '40'},
        'All three original selected-base ranges required on PP1')
    common.require(row.get('full_resident_weight_equivalence_verified') is False,
        'Selected witnesses cannot claim full resident byte equivalence')


def capacity_gate(spec):
    """Actual numeric capacity is a prerequisite, distinct from policy proof."""
    import native_current_density_probe_v1 as source
    row = source.checked(spec)
    source.require(row['status'] == 'actual_single5090_numeric32768_capacity_pass'
        and (row['input_tokens'], row['output_tokens'], row['combined_tokens']) == (32760, 8, 32768)
        and row['min_peak_free_bound_bytes'] >= 2 * 2**30
        and row['policy_density_qualified'] is False and row['optimizer_admission'] is False
        and (row['resident']['text_start_layer'], row['resident']['text_end_layer'], row['resident']['layer_count']) == (0, 60, 60),
        'Actual full32k PP1 numeric capacity prerequisite required')
    return row
