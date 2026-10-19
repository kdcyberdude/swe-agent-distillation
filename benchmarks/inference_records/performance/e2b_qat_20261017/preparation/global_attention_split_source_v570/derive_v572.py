"""Derive an operation-only M64/K16/V256 global attention candidate."""
import ast
import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE_SHA = '65d0fbcf33d00789df8ca688c0a1c908e710cfaef53471178747ecae11f05829'


def derive(source):
    assert hashlib.sha256(source.encode()).hexdigest() == NATIVE_SHA
    original = ast.parse(source)
    tree = copy.deepcopy(original)
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'kernel_unified_attention')
    host = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'unified_attention')
    replacements = []

    def replace(node, field, value):
        replacements.append((node, field, getattr(node, field)))
        setattr(node, field, value)

    def assignment(owner, name, expression):
        matches = [n for n in ast.walk(owner) if isinstance(n, ast.Assign)
                   and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                   and n.targets[0].id == name]
        assert len(matches) == 1, name
        replace(matches[0], 'value', ast.parse(expression, mode='eval').body)

    tiles = [n for n in host.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'TILE_SIZE_PREFILL' for t in n.targets)
             and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == '_get_tile_size']
    assert len(tiles) == 1
    replace(tiles[0], 'value', ast.Constant(16))
    # The native head256-only tuning branch is unreachable under this guard.
    blocks = [n for n in host.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'BLOCK_M' for t in n.targets)]
    assert len(blocks) == 1
    replace(blocks[0], 'value', ast.Constant(64))
    for name, value in [('launch_num_warps', 8), ('launch_num_stages', 1)]:
        nodes = [n for n in host.body if isinstance(n, ast.AnnAssign)
                 and isinstance(n.target, ast.Name) and n.target.id == name]
        assert len(nodes) == 1 and ast.unparse(nodes[0].value) == 'None'
        replace(nodes[0], 'value', ast.Constant(value))
    grids = [n for n in ast.walk(host) if isinstance(n, ast.Assign)
             and ast.unparse(n.value) == '(total_num_q_blocks, num_kv_heads)']
    assert len(grids) == 1
    replace(grids[0], 'value', ast.parse('(total_num_q_blocks, num_kv_heads, 2)', mode='eval').body)

    assignment(kernel, 'v_offset', 'physical_block_idx[:, None] * stride_v_cache_0 + kv_head_idx * stride_v_cache_2 + offs_v[None, :] * stride_v_cache_3 + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1')
    assignment(kernel, 'output_offset', 'query_offset_0[:, None] * output_stride_0 + query_offset_1[:, None] * output_stride_1 + offs_v[None, :]')
    accumulators = [n for n in ast.walk(kernel) if isinstance(n, ast.Assign)
                    and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'tl.zeros' and n.value.args
                    and ast.unparse(n.value.args[0]) == '[BLOCK_M, HEAD_SIZE_PADDED]']
    assert len(accumulators) == 1
    replace(accumulators[0].value, 'args', [ast.parse('[BLOCK_M, 256]', mode='eval').body])
    loads = [n for n in ast.walk(kernel) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == 'tl.load' and n.args
             and ast.unparse(n.args[0]) == 'value_cache_ptr + v_offset']
    stores = [n for n in ast.walk(kernel) if isinstance(n, ast.Call)
              and ast.unparse(n.func) == 'tl.store' and n.args
              and ast.unparse(n.args[0]) == 'output_ptr + output_offset']
    assert len(loads) == len(stores) == 1
    for call, expression in [(loads[0], 'dim_mask_v[None, :] & tile_mask[:, None]'),
                             (stores[0], 'dim_mask_v[None, :] & query_mask_0[:, None] & query_mask_1[:, None]')]:
        mask = next(k for k in call.keywords if k.arg == 'mask')
        assert 'dim_mask' in ast.unparse(mask.value)
        replace(mask, 'value', ast.parse(expression, mode='eval').body)

    kernel_original_body = list(kernel.body)
    kernel.body[:0] = ast.parse('''
tl.static_assert(not IS_3D and not USE_TD and not USE_TD_QO)
tl.static_assert(HEAD_SIZE == 512 and HEAD_SIZE_PADDED == 512 and KV_QUANT_MODE == 0 and not USE_FP8)
tl.static_assert(BLOCK_M == 64 and BLOCK_Q == 8 and TILE_SIZE == 16 and num_queries_per_kv == 8 and num_query_heads == 8)
offs_v = tl.arange(0, 256) + tl.program_id(2) * 256
dim_mask_v = offs_v < HEAD_SIZE
''').body
    host_original_body = list(host.body)
    host.body[:0] = ast.parse('''
assert q.dtype == k.dtype == v.dtype == torch.bfloat16
assert tuple(q.shape[1:]) == (8, 512) and tuple(k.shape[1:]) == (16, 1, 512) and k.shape == v.shape
assert tuple(window_size) == (-1, -1) and max_seqlen_q >= 64 and not use_td
''').body
    candidate = ast.unparse(ast.fix_missing_locations(tree))
    kernel.body[:] = kernel_original_body
    host.body[:] = host_original_body
    for node, field, value in reversed(replacements):
        setattr(node, field, value)
    assert ast.dump(tree, include_attributes=False) == ast.dump(original, include_attributes=False)
    license_lines = '\n'.join(line for line in source.splitlines()[:4] if line.startswith('# SPDX'))
    return license_lines + '\n' + candidate + '\n', len(replacements)


if __name__ == '__main__':
    source = (HERE / 'native_unified_attention.py').read_text()
    candidate, changes = derive(source)
    compile(candidate, '<operation-only-global-VO-split>', 'exec')
    target = HERE / 'generated_attention.py'
    with target.open('x') as stream:
        stream.write(candidate)
    halves = [set(range(part * 256, (part + 1) * 256)) for part in range(2)]
    assert not halves[0] & halves[1] and halves[0] | halves[1] == set(range(512))
    result = dict(passed=True, exact_source_inverse=True, replaced_AST_fields=changes,
        original_sha256=NATIVE_SHA, candidate_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
        derive_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        value_columns_disjoint_and_complete=True, full_QK_dimension=512,
        value_tile=256, query_head_tile=64, KV_tile=16, warps=8, stages=1,
        GPU_initialized=False, compiled_Triton=False, numerical_qualified=False,
        performance_qualified=False, quality_qualified=False,
        scope='AST derivation and disjoint value-column indexing only. Each of two output '
              'partitions recomputes full QK/softmax and writes its own256columns. The '
              'native BF16 operands, FP32 softmax/accumulation, causal/page masks and '
              'normalization remain. Smaller KV tiles change online reduction grouping. '
              'Shared-memory fit, register pressure, GPU execution, unchanged FP64 '
              'limits and performance remain untested. No serving integration or GPU job.')
    with (HERE / 'source_derivation.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
