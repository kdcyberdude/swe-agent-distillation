"""One unchanged literal421/FP32-attention replay with selected-row tracing."""
import ast
import inspect
from pathlib import Path
from types import FunctionType

import resume_literal_FP32_counterexample_probe_v1 as previous
import marlin_cache_discriminator_v1 as identity

ROOT, LAB = previous.ROOT, previous.LAB
IDENT = 'RESUMTRACELITERALLEARNER5090V3'
UNIT = 'grpo-lab-resumtraceliterallearner5090v3.service'
OUT = LAB / 'experiments' / IDENT
PORT = 29794
_TRACE = None
_NATIVE_RECORDS = []
_NATIVE_RESTORE = None


def preflight(path, cpu_only=False):
    manifest = previous.read(path)
    expected_path = LAB / 'configs/literal_first_divergence_learner_v3.json' if cpu_only else OUT / 'manifest.json'
    previous.require(Path(path).resolve() == expected_path
        and manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['optimizer_steps'] == 0 and manifest['optimizer_admission'] is False
        and manifest['backbone_forwards'] == 1 and manifest['thresholds_unchanged'] == previous.THRESHOLDS,
        'Exact one-forward diagnostic namespace required')
    for relative, expected in manifest['source_sha256'].items():
        previous.require(previous.digest(ROOT / relative) == expected, 'One-forward source changed: ' + relative)
    identity.model_identity(ROOT / manifest['model_identity_receipt'])
    original = previous.read(ROOT / manifest['selected_case_source'])
    case = original['cases'][0]
    previous.require(case['case_label'] == 'historical_max_error_segment13'
        and len(case['prompt']) == 12109 and len(case['generated']) == 35
        and case['action_positions'] == list(range(12109, 12144))
        and case['server_scores'][7] == -6.363884925842285,
        'Whole genuine original prompt/actions/scores required')
    req = manifest['resource_request']
    previous.require(req['physical_gpu_indices'] == [0, 1, 5] and req['ports'] == [PORT]
        and req['cpu_threads'] == 12 and req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib'] == 128
        and req['docker_slots'] == 0 and req['timeout_seconds'] == 1800,
        'Exact bounded one-forward resource scope required')
    config = {'selected_action_tokens': 35}
    return manifest, config, [case]


def install_trace(policy):
    global _TRACE, _NATIVE_RESTORE
    import literal_learner_first_divergence_capture_v2 as capture
    import qat_actor_native_marlin_linear_v4 as native
    previous.require(_TRACE is None and _NATIVE_RESTORE is None, 'Exactly one trace installation permitted')
    _TRACE = capture.LearnerRows(query_position=12115).install(policy)
    _NATIVE_RESTORE = capture.native_chunk_M_recorder(native, _NATIVE_RECORDS.append)


def publish_trace(rank, metadata):
    previous.require(_TRACE is not None and _NATIVE_RECORDS, 'Actual learner native trace missing')
    _TRACE.publish(OUT, rank, metadata)
    identity.new_json(OUT / f'rank_{rank}_actual_native_projection_M.json', {
        **metadata, 'records': _NATIVE_RECORDS, 'query_position': 12115,
        'scope': 'Every actual native projection call M/shape; no tensors or arithmetic replaced.'})


def restore_trace():
    global _NATIVE_RESTORE
    if _TRACE is not None:
        _TRACE.close()
    if _NATIVE_RESTORE is not None:
        _NATIVE_RESTORE()
        _NATIVE_RESTORE = None


_tree = ast.parse(inspect.getsource(previous.run))
_changes = []
for _node in ast.walk(_tree):
    if isinstance(_node, (ast.Try, ast.With, ast.For, ast.FunctionDef)):
        body = []
        for _statement in _node.body:
            body.append(_statement)
            text = ast.unparse(_statement)
            if text == 'policy = norm_factory.make_policy(original.BASE)':
                body.extend(ast.parse('install_trace(policy)').body)
                _changes.append('install_pass_through_trace')
            if text == 'hidden = policy(ids[None]).squeeze(0)':
                body.extend(ast.parse('publish_trace(rank, metadata)').body)
                _changes.append('publish_selected_actual_rows')
        _node.body = body
    if isinstance(_node, ast.Try) and _node.finalbody and 'dist.destroy_process_group()' in [ast.unparse(n) for n in _node.finalbody]:
        _node.finalbody = ast.parse('restore_trace()').body + _node.finalbody
        _changes.append('restore_pass_through_trace')
    if isinstance(_node, ast.Dict):
        for _index, _key in enumerate(_node.keys):
            if isinstance(_key, ast.Constant) and _key.value == 'backbone_forwards':
                _node.values[_index] = ast.Constant(1)
                _changes.append('one_actual_forward_count')
    if isinstance(_node, ast.Constant) and _node.value == 'complete_two_actual_calls_literal_norm_fixed_FP32_attention8':
        _node.value = 'complete_one_actual_call_literal_first_divergence_v3'
        _changes.append('one_actual_forward_status')
    if isinstance(_node, ast.Constant) and isinstance(_node.value, str) and _node.value.startswith('Concrete historical outlier plus first genuine TRAIN postcompaction call.'):
        _node.value = 'One historical outlier call with all35 actions and full original context; unchanged literal421/FP32attention8. Selected rows and actual native M are observed; no K6 or optimizer qualification.'
        _changes.append('one_actual_scope')
previous.require(sorted(_changes) == sorted(['install_pass_through_trace', 'publish_selected_actual_rows',
    'restore_pass_through_trace', 'one_actual_forward_count', 'one_actual_forward_status', 'one_actual_scope']),
    'Exact six diagnostic glue edits required')
_scope = {**previous.__dict__, **globals()}
for _name, _value in tuple(previous.__dict__.items()):
    if isinstance(_value, FunctionType) and _value.__globals__ is previous.__dict__ and _name not in globals():
        _scope[_name] = FunctionType(_value.__code__, _scope, _name,
            _value.__defaults__, _value.__closure__)
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
run = _scope['run']


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.preflight_only:
        preflight(args.manifest)
    else:
        run(args.manifest)
