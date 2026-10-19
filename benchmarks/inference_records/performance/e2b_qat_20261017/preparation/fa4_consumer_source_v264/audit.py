"""Evaluate the pinned SM120 arithmetic predicate without importing upstream packages."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


if __name__ == '__main__':
    receipt = json.loads((HERE/'receipt.json').read_text())
    paths = {Path(row['path']).name:Path(row['path']) for row in receipt['files']}
    assert all(hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() == row['sha256']
        for row in receipt['files'])
    tree = ast.parse(paths['flash_fwd_sm120.py'].read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
        and node.name == 'FlashAttentionForwardSm120')
    predicate = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
        and node.name == 'can_implement')
    predicate.decorator_list = []
    # Use only the inspected arithmetic function. No upstream module/import/JIT
    # executes; capacity is the source's documented99KiB, not a live GPU query.
    capacity = 99*1024
    def smem(arch):
        assert arch == 'sm_120'
        return capacity
    cutlass = SimpleNamespace(Float16=object(), BFloat16=object())
    namespace = dict(cutlass=cutlass, utils_basic=SimpleNamespace(get_smem_capacity_in_bytes=smem))
    exec(compile(ast.Module(body=[predicate], type_ignores=[]), str(paths['flash_fwd_sm120.py']), 'exec'), namespace)
    cases = []
    for dim, tile_m, tile_n in ((128,128,64), (256,128,64), (512,128,64), (256,64,32), (512,64,16)):
        needed = 2*(tile_m*dim + tile_n*dim + tile_n*dim)
        value = namespace['can_implement'](cutlass.BFloat16, dim, dim, tile_m, tile_n, 1, 128, True, False)
        assert value == (needed <= capacity)
        cases.append(dict(head_dim=dim, head_dim_v=dim, tile_m=tile_m, tile_n=tile_n,
            num_stages=1, num_threads=128, Q_in_regs=False,
            predicate_result=value, required_shared_bytes=needed,
            default_SM120_tile=tile_m==128 and tile_n==64))
    interface = ast.parse(paths['interface.py'].read_text())
    branches = [node for node in ast.walk(interface) if isinstance(node, ast.If)
        and ast.unparse(node.test) == 'arch // 10 == 12']
    branch_bodies = [ast.Module(body=branch.body, type_ignores=[]) for branch in branches]
    paged_guards = [node for body in branch_bodies for node in ast.walk(body)
        if isinstance(node, ast.Assert) and ast.unparse(node.test) == 'page_table is None']
    assert len(paged_guards) == 1
    default_tiles = [node for body in branch_bodies for node in ast.walk(body)
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
        and ast.unparse(node.value) == 'FwdConfig(128, 64, True, True)']
    assert len(default_tiles) == 1
    result = dict(static_audit_completed=True, commit=receipt['commit'],
        source_files=receipt['files'], documented_capacity_bytes=capacity,
        cases=cases, paged_KV_rejected_by_dispatch=True,
        paged_guard_line=paged_guards[0].lineno, default_tile_line=default_tiles[0].lineno,
        original_source_imported=False, installed=False, GPU_executed=False,
        decision='Do not switch the paged Gemma runtime to this default SM120 path. '
            'Its dispatch rejects paged KV; its default tile exceeds the documented99KiB '
            'at both retained Gemma head sizes. Smaller contiguous-only tiles pass the '
            'arithmetic predicate but require separate JIT, numerics, gather-cost and timing evidence.',
        scope='Static source/predicate check only. Predicate success is not runtime support, '
            'compiled resource occupancy, speed, quality or ADK MFU. No model/backend or precision change.')
    with (HERE/'eligibility_CPU.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(commit=receipt['commit'], paged_guard_line=paged_guards[0].lineno,
        cases=cases, decision=result['decision'])))
