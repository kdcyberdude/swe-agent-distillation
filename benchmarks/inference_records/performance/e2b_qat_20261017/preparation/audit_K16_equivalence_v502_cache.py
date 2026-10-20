"""Locate existing matched evidence for a queued guard-only form of the rejected full-value tile."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

BASE = Path(__file__).resolve().parent
CLOSED = BASE/'global_attention_full_value_v502_cache'
PENDING = BASE/'global_attention_K16_source_v585'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    paths = [directory/'generated_attention.py' for directory in (CLOSED,PENDING)]
    trees = [ast.parse(path.read_text()) for path in paths]
    candidate = deepcopy(trees[1])
    host = next(node for node in candidate.body if isinstance(node,ast.FunctionDef) and node.name=='unified_attention')
    kernel = next(node for node in candidate.body if isinstance(node,ast.FunctionDef) and node.name=='kernel_unified_attention')
    host_guards,kernel_guards = host.body[:3],kernel.body[:3]
    assert all(isinstance(node,ast.Assert) for node in host_guards)
    assert all(isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and
        ast.unparse(node.value.func)=='tl.static_assert' for node in kernel_guards)
    host.body = host.body[3:]
    kernel.body = kernel.body[3:]
    assert ast.dump(candidate,include_attributes=False)==ast.dump(trees[0],include_attributes=False)
    cases = [('four31k_contexts_q2048',4,2048,31485),('eight31k_contexts_q1024',8,1024,31485),
             ('causal_boundary_context64',1,64,64),('causal_boundary_context257',1,64,257)]
    guard_code = compile(ast.fix_missing_locations(ast.Module(body=host_guards,type_ignores=[])),
                         '<symbolic-original-operation-guards>','exec')
    dtype = object()
    for label,contexts,queries,length in cases:
        shape = (contexts*((length+15)//16),16,1,512)
        namespace = dict(q=SimpleNamespace(dtype=dtype,shape=(contexts*queries,8,512)),
            k=SimpleNamespace(dtype=dtype,shape=shape),v=SimpleNamespace(dtype=dtype,shape=shape),
            torch=SimpleNamespace(bfloat16=dtype),window_size=(-1,-1),max_seqlen_q=queries,use_td=False)
        exec(guard_code,namespace)
    def static_assert(value):
        assert value
    static = dict(tl=SimpleNamespace(static_assert=static_assert),IS_3D=False,USE_TD=False,USE_TD_QO=False,
        HEAD_SIZE=512,HEAD_SIZE_PADDED=512,KV_QUANT_MODE=0,USE_FP8=False,
        BLOCK_M=64,BLOCK_Q=8,TILE_SIZE=16,num_queries_per_kv=8,num_query_heads=8)
    exec(compile(ast.fix_missing_locations(ast.Module(body=kernel_guards,type_ignores=[])),
                 '<symbolic-original-specialization-guards>','exec'),static)
    result = json.loads((CLOSED/'complete_operation_retention.json').read_text())
    assert result['passed'] and len(result['per_architecture'])==2
    assert all(row['numerical_passed'] and not row['predeclared_10percent_gate_passed']
               for row in result['per_architecture'])
    report = dict(passed=True,source_paths=[str(path) for path in paths],source_sha256=[sha(path) for path in paths],
        entire_module_AST_equal_after_removing_only_six_prefix_guards=True,
        removed_host_guards=[ast.unparse(node) for node in host_guards],
        removed_kernel_guards=[ast.unparse(node) for node in kernel_guards],
        original_four_operation_shapes_satisfy_symbolic_host_guards=True,
        original_specialization_satisfies_symbolic_static_guards=True,
        existing_closed_result=str(CLOSED/'complete_operation_retention.json'),
        existing_closed_result_sha256=sha(CLOSED/'complete_operation_retention.json'),
        per_architecture=result['per_architecture'],source_sha256_auditor=sha(Path(__file__)),
        scope='Source equivalence and explicit symbolic guard applicability to the four already '
              'closed operation shapes only. No pending source/job edit, cancellation, reordering '
              'or GPU admission. Guards add restrictions without a new arithmetic optimization. '
              'Compiler instruction/cubin identity has not been checked for the pending job; '
              'existing matched numerical pass and negative performance evidence are available '
              'before proposing another unchanged GPU operation.')
    with (CLOSED/'cross_session_K16_equivalence.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    sidecar = PENDING/'EXISTING_MATCHED_RESULT_v502_cache.md'
    with sidecar.open('x') as stream:
        stream.write('# Existing matched full-value M64/K16 result\n\n'
            'The [source comparison](../global_attention_full_value_v502_cache/cross_session_K16_equivalence.json) '
            'restores the entire queued module AST to the already closed full-value candidate by removing '
            'only three initial host assertions and three initial kernel static assertions. '
            'All four original operation geometries satisfy those guard requirements symbolically.\n\n'
            'The [independently closed operation](../global_attention_full_value_v502_cache/RESULTS.md) '
            'already passes all original FP64 cases, but qualifiedM32/candidate graph ratios are '
            '0.5380–0.5480 on5090 and0.6447–0.6467 on4090: both performance gates fail. '
            'All original outputs, source pins and failed host readback/correction are retained.\n\n'
            'The pending compiler may still establish exact emitted-code identity. Guard additions alone '
            'do not establish a new performance mechanism; the negative matched evidence is available '
            'before considering another unchanged GPU operation. No queued source, pinned README, '
            'manifest, job order or live worker is changed by this sidecar.\n')
    print(json.dumps(dict(passed=True,entire_module_equal_except_six_guards=True,
        sidecar=str(sidecar),existing_both_architecture_performance_gate_passed=False)))
