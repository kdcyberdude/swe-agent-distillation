"""One bounded nativebase load; Torch, literal and actual eager C RMS endpoints."""
import ast
import inspect
from types import FunctionType, MethodType

import actor93_eager_actual_native19_world3_replay_v2 as frozen
import qat_bf16_recomputed_policy_v22 as factory
import qat_bf16_recomputed_policy_v24 as eager_factory
import qat_actor_eager_native_norm_forward_v1 as eager
import qat_actor_literal_norm_forward_v1 as literal
import qat_actor_native_marlin_linear_v4 as native

ROOT, LAB = frozen.ROOT, frozen.LAB
IDENT = 'ACTOR93EAGERACTUALNORMPAIRWORLD3V4'
UNIT = 'grpo-lab-actor93eageractualnormpairworld3v4.service'
ARMS = (('native22_Torch421', 'Torch'), ('native23_literal421', 'literal'),
    ('native24_C_rms_norm', 'C_native'))
require, digest, read_json = frozen.require, frozen.digest, frozen.read_json
binding, cases, controls = frozen.binding, frozen.cases, frozen.controls


def norm_dispatch(module, inputs):
    if module._eager_replay_norm_mode == 'C_native':
        return eager.chunked_forward(module, inputs)
    if module._eager_replay_norm_mode == 'literal':
        return literal.chunked_forward(module, inputs)
    previous = literal.previous_weighted if module.with_scale else literal.previous_unweighted
    return previous(module, inputs)


def norm_modules(policy):
    return tuple(module for module in policy.text_model.modules()
        if type(module) in (literal.RecomputedRMSNorm, literal.RecomputedQNorm))


def make_policy(base):
    policy = eager_factory.make_policy(base)
    modules = norm_modules(policy)
    require(len(modules) == 421 and sum(m.with_scale for m in modules) == 361,
        'Exact421/361 norm dispatcher topology required')
    for module in modules:
        require(module.forward.__func__ is eager.chunked_forward
            and hasattr(module, '_actor_eager_norm_stem'), 'Frozen eager norm ABI differs')
        module._actor_literal_norm_stem = module._actor_eager_norm_stem
        module._eager_replay_norm_mode = 'Torch'
        module.forward = MethodType(norm_dispatch, module)
    policy._eager_replay_norm_module_ids = tuple(id(m) for m in modules)
    return policy


def set_norm_arm(policy, mode):
    # FSDP parameter views can change during unshard. Check module topology only;
    # selector/state_dict/parameter-ID collection is never called after wrapping.
    modules = norm_modules(policy)
    require(len(modules) == 421 and tuple(id(m) for m in modules) == policy._eager_replay_norm_module_ids
        and sum(m.with_scale for m in modules) == 361
        and all(m.forward.__func__ is norm_dispatch for m in modules), 'Norm dispatcher/module topology changed')
    require(type(mode) is str and mode in {value for _, value in ARMS}, 'Exact frozen norm phase required')
    for module in modules: module._eager_replay_norm_mode = mode


_code = frozen.preflight.__code__.replace(co_consts=tuple(
    'actor93_eager_actual_norm_pair_world3_parent_manifest_v4'
        if value == 'actor93_eager_actual_native19_world3_parent_manifest_v1' else
    'qat_bf16_recomputed_policy_v24' if value == 'qat_bf16_recomputed_policy_v19' else value
    for value in frozen.preflight.__code__.co_consts))
_base_preflight = FunctionType(_code, {**frozen.preflight.__globals__, **globals(), '__file__': __file__})


def preflight(path):
    manifest, evidence, segments = _base_preflight(path)
    require(manifest.get('norm_arms') == [name for name, _ in ARMS]
        and manifest.get('norm_selection') == 'pre_FSDP_dispatcher_post_FSDP_mode_only'
        and manifest['resource_request']['ports'] == [29764]
        and manifest['resource_request']['cpu_threads'] == 12, 'Exact paired fresh norm scope required')
    for source in (frozen.__file__, eager_factory.__file__, eager.__file__, literal.__file__, factory.__file__, native.__file__):
        cases.pinned(source, manifest['source_sha256'])
    return manifest, evidence, segments


# Retain the frozen actual join/owner/load/scorer/head/exception code. Add only
# the arm loop, mode selection, phase-qualified filenames and final payload.
_tree = ast.parse(inspect.getsource(frozen.run))
_function = _tree.body[0]
_final_record = next(node for node in ast.walk(_tree) if isinstance(node, ast.Dict)
    and any(isinstance(k, ast.Constant) and k.value == 'status' and isinstance(v, ast.Constant)
        and v.value == 'actor93_eager_actual_native19_world3_replay_v1_complete'
        for k, v in zip(node.keys, node.values)))
_loop = next(node for node in ast.walk(_tree) if isinstance(node, ast.For)
    and isinstance(node.target, ast.Tuple) and any(isinstance(item, ast.Name) and item.id == 'case' for item in node.target.elts))
_original_body = _loop
for _node in ast.walk(_original_body):
    if isinstance(_node, ast.JoinedStr):
        # rank_N_request_K.json -> rank_N_PHASE_request_K.json
        for _index, _part in enumerate(_node.values):
            if isinstance(_part, ast.Constant) and _part.value == '_request_':
                _node.values[_index:_index+1] = [ast.Constant('_'),
                    ast.FormattedValue(ast.Name('phase', ast.Load()), -1), ast.Constant('_request_')]
                break
_with = next(node for node in _function.body if isinstance(node, ast.Try)).body
_no_grad = next(node for node in _with if isinstance(node, ast.With))
_no_grad.body = [ast.parse("phases = {}\nfor phase, mode in ARMS:\n    set_norm_arm(policy, mode)\n    results, saved, all_actual, all_expected = [], [], [], []").body[0],
    ast.For(target=ast.Tuple([ast.Name('phase',ast.Store()),ast.Name('mode',ast.Store())],ast.Store()),
        iter=ast.Name('ARMS',ast.Load()), body=[
            *ast.parse('set_norm_arm(policy, mode)\nresults, saved, all_actual, all_expected = [], [], [], []').body,
            _original_body,
            *ast.parse("hidden_path = output/f'rank_{rank}_{phase}_selected_hidden_rows.pt'\nwith hidden_path.open('xb') as stream:\n    torch.save({'kind':'fresh_eager_norm_pair_learner_rows_v4','phase':phase,'rows':saved},stream)\nphases[phase] = {'requests':results,'all_action_parity':cases.parity_metrics(all_actual,all_expected),'all_request_gates_passed':all(row['parity']['fixed_gate_passed'] for row in results),'selected_hidden_rows':binding.linked(hidden_path),'native_backend':native.cache_readout(),'literal_norm_readout':literal.norm_readout(),'eager_norm_readout':eager.norm_readout()}").body], orelse=[])]
# Remove the original single-arm tensor publication; retain final result writer.
_start = next(i for i,node in enumerate(_with) if isinstance(node,ast.Assign)
    and any(isinstance(t,ast.Name) and t.id=='hidden_path' for t in node.targets))
del _with[_start:_start+2]
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Call) and isinstance(_node.func, ast.Attribute) and _node.func.attr == 'make_policy':
        if isinstance(_node.func.value, ast.Name) and _node.func.value.id == 'factory': _node.func = ast.Name('make_policy',ast.Load())
    if isinstance(_node, ast.Dict):
        for _index,_key in enumerate(_node.keys):
            if not isinstance(_key,ast.Constant): continue
            if _key.value=='status' and isinstance(_node.values[_index],ast.Constant) and _node.values[_index].value=='actor93_eager_actual_native19_world3_replay_v1_complete':
                _node.values[_index]=ast.Constant('actor93_eager_actual_norm_pair_world3_replay_v4_complete')
            if _node is _final_record and _key.value=='requests':
                _node.keys[_index]=ast.Constant('phases');_node.values[_index]=ast.Name('phases',ast.Load())
            if _node is _final_record and _key.value=='all_request_gates_passed':
                _node.values[_index]=ast.parse("all(p['all_request_gates_passed'] for p in phases.values())",mode='eval').body
            if _key.value=='scope':
                _node.values[_index]=ast.Constant('One native22 bounded CPU/GPU cache load; fresh eager actual191actions scored in Torch421, literal421 and actual eager C RMS421 phases. Head128/False/fixed.02/.1, three actual sampled/watched headrows each. No historicalK6 qualification or optimizer admission.')
_final_items=[(k,v) for k,v in zip(_final_record.keys,_final_record.values)
    if not (isinstance(k,ast.Constant) and k.value in ('all_action_parity','selected_hidden_rows'))]
_final_record.keys=[k for k,_ in _final_items];_final_record.values=[v for _,v in _final_items]
_namespace={**frozen.run.__globals__,**globals()}
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),_namespace)
run=_namespace['run']


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True)
    parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    if args.preflight_only:preflight(args.manifest)
    else:run(args.manifest)
