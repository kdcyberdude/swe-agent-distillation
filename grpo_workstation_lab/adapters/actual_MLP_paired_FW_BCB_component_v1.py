"""Held8767 B/cached-paired-FW/B; all three arms use fresh original dense caches."""
import ast
import inspect
from types import FunctionType

import actual_MLP_dense_cache_BCB_component_v2 as _mlp_v2_source
import qat_native_marlin_paired_MLP_forward_v1 as paired_fw

for _name, _value in vars(_mlp_v2_source).items():
    if not _name.startswith('__'):
        globals()[_name] = _value

IDENT = 'MLPPAIREDFWACTUAL5090V1'
UNIT = 'grpo-lab-mlppairedfwactual5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/actual_MLP_paired_FW_BCB_component_v1.json'
CONTRACT = {**_mlp_v2_source.CONTRACT,
    'MLP_forward': 'original_actor_aligned_GELU_down_except_candidate_paired_gate_up_FW',
    'all_three_arms_original_cached_dense_VJP': True,
    'fresh_dense_cache_per_phase': True,
    'candidate_FW': 'one_original_native_full_fused_group_then_owned_contiguous_slices',
    'backward': 'two_separate_original_cached_full_Torch_BF16_VJP_nodes',
    'actual_M1_layout_check_included': False}


def build_mlp(config, dense, specs, vjp, prepared, *, cache, paired):
    module = _mlp_v2_source.build_mlp(config, dense, specs, vjp, prepared)
    if paired:
        from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward
        gate_up = paired_fw.make_paired_gate_up(cache, prepared)
        tree = ast.parse(inspect.getsource(actor_aligned_gelu_forward))
        assignment = tree.body[0].body[0]
        shared.require(ast.unparse(assignment) == 'gate, up = (self.gate_proj(inputs), self.up_proj(inputs))',
            'Exact original gate then up assignment required')
        assignment.value = ast.parse("_paired(inputs, self.gate_proj.weight, self.up_proj.weight, "
            "self.gate_proj._actor_native_marlin_spec, self.up_proj._actor_native_marlin_spec, enabled=True)", mode='eval').body
        namespace = {**actor_aligned_gelu_forward.__globals__, '_paired': gate_up}
        exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
        module._original_forward = namespace['actor_aligned_gelu_forward']
    return module


def measured(module, input_cpu, cotangent_cpu, device):
    import qat_actor_native_marlin_linear_v4 as native
    before = native.cache_readout()['native_forward_calls']
    values, timing = _mlp_v2_source.measured(module, input_cpu, cotangent_cpu, device)
    return values, {**timing, 'actual_native_FW_calls': native.cache_readout()['native_forward_calls'] - before}


# Reuse original mapped-buffer lifetime/COMMON/owned-memory and measured math.
for _name in ('preflight', 'execution_gate', 'memory_snapshot', 'measured_phase'):
    _old = getattr(_mlp_v2_source, _name)
    _code = _old.__code__.replace(co_consts=tuple(29819 if type(value) is int and value == 29810
        else value.replace('29810', '29819') if isinstance(value, str) else value for value in _old.__code__.co_consts))
    globals()[_name] = FunctionType(_code, {**_old.__globals__, **globals()}, argdefs=_old.__defaults__, closure=_old.__closure__)

_run_tree = ast.parse(inspect.getsource(_mlp_v2_source.run_component))
_imports = [node for node in _run_tree.body[0].body if isinstance(node, ast.Import)
    and any(alias.asname == 'baseline' for alias in node.names)]
shared.require(len(_imports) == 1, 'Exact original now-unused uncached baseline import required')
_run_tree.body[0].body.remove(_imports[0])
_initial_cache = next(node for node in ast.walk(_run_tree) if isinstance(node, ast.Assign)
    and ast.unparse(node) == 'cache = candidate.MLPDenseCache(INPUTS_SHA)')
_changes = {'initial_cache': 0, 'all_cached_loop': 0, 'build': 0, 'readout': 0, 'all_checks': 0, 'failure_clear': 0}
for _node in ast.walk(_run_tree):
    if _node is _initial_cache:
        _node.value = ast.Constant(None); _changes['initial_cache'] += 1
    elif isinstance(_node, ast.For) and ast.unparse(_node.target) == '(name, vjp)':
        shared.require(ast.unparse(_node.iter).startswith('zip(ORDER, (baseline.SharedHostDenseNativeMarlinVJP,'),
            'Original three-arm loop required')
        _node.target = ast.Name('name', ast.Store()); _node.iter = ast.Name('ORDER', ast.Load())
        _node.body[:0] = ast.parse('cache = candidate.MLPDenseCache(INPUTS_SHA)\nvjp = candidate.make_mlp_cached_native_vjp(cache)').body
        _changes['all_cached_loop'] += 1
    elif isinstance(_node, ast.Call) and isinstance(_node.func, ast.Name) and _node.func.id == 'build_mlp':
        _node.keywords.extend([ast.keyword('cache', ast.Name('cache', ast.Load())),
            ast.keyword('paired', ast.parse("name == 'candidate'", mode='eval').body)])
        _changes['build'] += 1
    elif isinstance(_node, ast.If) and ast.unparse(_node.test) == "name != 'candidate'":
        shared.require(ast.unparse(_node.body[0]) == 'readout = None', 'Original baseline readout discard required')
        _node.test = ast.Constant(False); _changes['readout'] += 1
    elif isinstance(_node, ast.If) and ast.unparse(_node.test) == "name == 'candidate'":
        _node.test = ast.Constant(True); _changes['all_checks'] += 1
_outer = next(node for node in _run_tree.body[0].body if isinstance(node, ast.Try))
shared.require(ast.unparse(_outer.finalbody[0]) == 'cache.clear()', 'Original failure cache release required')
_outer.finalbody[0] = ast.If(test=ast.parse('cache is not None', mode='eval').body,
    body=[_outer.finalbody[0]], orelse=[]); _changes['failure_clear'] += 1
shared.require(_changes == dict.fromkeys(_changes, 1), 'Only six exact FW comparison loop boundaries may change')
exec(compile(ast.fix_missing_locations(_run_tree), __file__, 'exec'), globals())

run = FunctionType(_mlp_v2_source.run.__code__, {**_mlp_v2_source.run.__globals__, '_run': run_component})

if __name__ == '__main__':
    parser = ownership.previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); run(parser.parse_args().manifest)
