"""Strict original HTTP/head proof with explicitly checked PP1 all60 geometry."""
import ast
import copy
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import native_current_head_policy_verify_v1 as previous
import single5090_native_policy_geometry_v1 as geometry

source = previous.base.source
_base_proxy = SimpleNamespace(**previous.base.__dict__)
_base_proxy.capture = SimpleNamespace(validate_binding=geometry.validate_binding)


def _single_rank(function, namespace, result_key):
    tree = copy.deepcopy(previous.base._tree) if function is previous.base.verify_call else ast.parse(inspect.getsource(function))
    counts = {'head': 0, 'result': 0}
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and ast.unparse(node) == "worker['pp_rank'] == 2":
            node.comparators[0] = ast.Constant(value=0)
            counts['head'] += 1
        if isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and key.value == result_key:
                    key.value = 'allPP1_policy_receipts'
                    counts['result'] += 1
    source.require(counts == {'head': 1, 'result': 1}, 'Exact frozen PP3 verifier geometry boundary required')
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
    return namespace[tree.body[0].name]


def verify_adapter_finish(receipt, export):
    names = {f'base_model.model.model.language_model.layers.{layer}.self_attn.{target}.lora_{letter}.weight'
        for layer in (0, 20, 40) for target in ('q_proj', 'v_proj') for letter in ('A', 'B')}
    observed, tensors = receipt['adapter_identity'], receipt['selected_resident_adapter_tensors']
    modules = receipt['selected_resident_adapter_modules']
    matches = [re.search(r'\.layers\.(\d+)\.self_attn\.qkv_proj$', name) for name in modules]
    source.require(receipt['pp_rank'] == 0 and receipt['selected_adapter_layers'] == [0, 20, 40]
        and len(receipt['selected_resident_adapter_modules']) == 3
        and all(match is not None for match in matches) and [int(match.group(1)) for match in matches] == [0, 20, 40]
        and receipt['selected_resident_adapter_bytes_verified'] is True
        and receipt['actual_token_mapping_adapter_id'] == 1 and receipt['loaded_lora_adapter_ids'] == [1]
        and type(receipt['active_gpu_slot']) is int and receipt['active_gpu_slot'] >= 0
        and all(observed[key] == export[key] for key in ('path', 'policy_version', 'alias', 'rank', 'alpha',
            'adapter_tensor_sha256', 'adapter_file_sha256', 'files_sha256'))
        and len(tensors) == 12 and {row['source_name'] for row in tensors} == names
        and all(row['byte_equal'] is True and row['B_scaling_folded'] == (2 if '.lora_B.' in row['source_name'] else None)
            and re.fullmatch('[0-9a-f]{64}', row['resident_sha256'])
            and type(row['nonzero_elements']) is int and row['nonzero_elements'] >= 0 for row in tensors)
        and all(sum(row['nonzero_elements'] for row in tensors if f'.lora_{letter}.' in row['source_name']) > 0
            for letter in ('A', 'B')), 'PP1 actual three-range nonzero adapter byte/mapping proof differs')


_base_namespace = {**previous.base.__dict__, 'capture': _base_proxy.capture}
_verify_base = _single_rank(previous.base.verify_call, _base_namespace, 'all3PP_base_zero_LoRA_receipts')
_updated_namespace = {**previous.__dict__, 'base': _base_proxy, 'verify_adapter_finish': verify_adapter_finish}
_verify_updated = _single_rank(previous.verify_updated_call, _updated_namespace, 'all3PP_selected_nonzero_adapter_receipts')


def verify_call(binding, case, http_spec):
    geometry.validate_binding(binding)
    artifact = Path(binding['acting']['artifact_root']).resolve()
    manifest = source.load(artifact / 'manifest.json')
    source.require(manifest['native_policy_geometry'] == geometry.GEOMETRY
        and manifest['actor_manifest_kind'] == 'single5090_native_current_head_actor_v1',
        'Explicit PP1 actor manifest required')
    geometry.capacity_gate(manifest['actual_single5090_capacity'])
    for relative, digest in manifest['source_sha256'].items():
        source.require(source.sha(source.ROOT / relative) == digest, 'Pinned PP1 source changed: ' + relative)
    for path in (Path(__file__).resolve(), Path(geometry.__file__).resolve(),
        source.LAB / 'adapters/single5090_native_resident_v1.py'):
        source.require(manifest['source_sha256'].get(str(path.relative_to(source.ROOT))) == source.sha(path),
            'PP1 source pin missing')
    config = source.load(artifact / 'server_config.json')
    argv = config['argv']
    source.require(all(argv[argv.index(key) + 1] == value for key, value in (
        ('--pipeline-parallel-size', '1'), ('--tensor-parallel-size', '1'), ('--max-model-len', '32768'),
        ('--max-lora-rank', '32'), ('--lora-dtype', 'bfloat16'), ('--logprobs-mode', 'raw_logprobs')))
        and '--no-async-scheduling' in argv and '--enable-lora' in argv,
        'PP1 actual serving controls differ')
    worker = binding['acting']['workers'][0]
    geometry.validate_resident(source.load(worker['resident_path']))
    installed = source.load(artifact / 'imports' / f'pp1-policy-scope-{worker["pid"]}.json')
    source.require(installed['pid'] == worker['pid']
        and installed['invocation_id'] == binding['acting']['original_service_owner']['invocation_id']
        and installed['manifest_sha256'] == source.sha(artifact / 'manifest.json')
        and installed['source_sha256'] == manifest['source_sha256']
        and installed['native_policy_geometry'] == geometry.GEOMETRY
        and installed['actual_single5090_capacity_sha256'] == manifest['actual_single5090_capacity']['sha256']
        and installed['policy_version'] == binding['policy']['version'], 'Actual PP1 policy install differs')
    result = (_verify_base if binding['policy']['version'] == 'base' else _verify_updated)(binding, case, http_spec)
    post = source.load(result['allPP1_policy_receipts'][0]['receipts'][-1]['path'])
    source.require(post['all60_layer_identity_unchanged'] is True, 'Actual post-request all60 identity required')
    source.require(result['strict_current_native_vs_behavior']['strict_selected_actions_pass'] is True,
        'Unchanged strict mean0.02/max0.10 failed on PP1')
    return {**result, 'verified_policy': dict(binding['policy']), 'current_policy_identity_verified': True,
        'native_policy_geometry': copy.deepcopy(geometry.GEOMETRY)}


def native_join(binding, body, response):
    """Successor collector API; retain original token/score/terminal bindings."""
    import fresh_grounded_K6_common_v1 as common
    import live_sampler_binding_v2 as sampler
    import postupdate27_sync_probe_v2 as updated_join
    geometry.validate_binding(binding)
    if binding['policy']['version'] == 'base':
        function, namespace = common.base_native_join, dict(common.__dict__)
        arguments = (binding, body, response, sampler.bind_captured_completion)
    else:
        function, namespace = updated_join.join, {**updated_join.__dict__,
            'actor': common.actor_scope(binding, 'acting'), 'bind_captured_completion': sampler.bind_captured_completion}
        arguments = (common.service_manifest(binding, 'acting'), body, response)
    code = inspect.getsource(function)
    source.require(code.count("worker['pp_rank'] == 2") + code.count('worker["pp_rank"] == 2') == 1,
        'Exact frozen collector head rank boundary required')
    code = code.replace("worker['pp_rank'] == 2", "worker['pp_rank'] == 0", 1).replace('worker["pp_rank"] == 2', 'worker["pp_rank"] == 0', 1)
    exec(compile(ast.parse(code), __file__, 'exec'), namespace)
    result = namespace[function.__name__](*arguments)
    worker = binding['acting']['workers'][0]
    geometry.validate_resident(source.load(worker['resident_path']))
    post = source.load(result['all_pp'][0]['after_path'])
    source.require(post['all60_layer_identity_unchanged'] is True, 'PP1 collector lost actual post all60 identity')
    if binding['policy']['version'] != 'base':
        manifest = source.load(Path(binding['acting']['artifact_root']) / 'manifest.json')
        verify_adapter_finish(post, previous.contract.export_identity(manifest))
    return result
