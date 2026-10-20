"""Derive an unsplit M64/K16 source and prepare its bounded offline compile only."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/global_attention_K16_source_v585'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream: stream.write(json.dumps(value,indent=2)+'\n')


if __name__ == '__main__':
    prior = BASE/'preparation/global_attention_split_source_v570'
    original = (prior/'native_unified_attention.py').read_text()
    assert sha(prior/'native_unified_attention.py') == '65d0fbcf33d00789df8ca688c0a1c908e710cfaef53471178747ecae11f05829'
    tree = ast.parse(original); native_tree = deepcopy(tree)
    host = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='unified_attention')
    kernel = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='kernel_unified_attention')
    changes=[]
    for name,value in [('TILE_SIZE_PREFILL',16),('BLOCK_M',64),('launch_num_warps',8),('launch_num_stages',1)]:
        matches=[node for node in host.body if
            (isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets)) or
            (isinstance(node,ast.AnnAssign) and isinstance(node.target,ast.Name) and node.target.id==name)]
        assert len(matches)==1,name
        node=matches[0];changes.append((node,node.value));node.value=ast.Constant(value)
    old_host_body,old_kernel_body=list(host.body),list(kernel.body)
    host.body[:0]=ast.parse('''
assert q.dtype == k.dtype == v.dtype == torch.bfloat16
assert tuple(q.shape[1:]) == (8,512) and tuple(k.shape[1:]) == (16,1,512) and k.shape == v.shape
assert tuple(window_size) == (-1,-1) and max_seqlen_q >= 64 and not use_td
''').body
    kernel.body[:0]=ast.parse('''
tl.static_assert(not IS_3D and not USE_TD and not USE_TD_QO)
tl.static_assert(HEAD_SIZE == 512 and HEAD_SIZE_PADDED == 512 and KV_QUANT_MODE == 0 and not USE_FP8)
tl.static_assert(BLOCK_M == 64 and BLOCK_Q == 8 and TILE_SIZE == 16 and num_queries_per_kv == 8 and num_query_heads == 8)
''').body
    candidate='\n'.join(line for line in original.splitlines()[:4] if line.startswith('# SPDX'))+'\n'+ast.unparse(ast.fix_missing_locations(tree))+'\n'
    host.body[:],kernel.body[:]=old_host_body,old_kernel_body
    for node,value in reversed(changes):node.value=value
    assert ast.dump(tree,include_attributes=False)==ast.dump(native_tree,include_attributes=False)
    compile(candidate,'<full-value-K16-source>','exec')
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    import inference_adk_qat_global_k16_compile as compiler
    compiler.functions()
    PREP.mkdir()
    with (PREP/'generated_attention.py').open('x') as stream:stream.write(candidate)
    write(PREP/'source_derivation.json',dict(passed=True,exact_source_inverse=True,replaced_AST_fields=4,
        original_sha256=sha(prior/'native_unified_attention.py'),candidate_sha256=sha(PREP/'generated_attention.py'),
        query_head_tile=64,KV_tile=16,value_columns=512,warps=8,stages=1,
        full_native_QK_PV_offsets_accumulators_masks_stores_unchanged=True,
        scope='Only four host tile/launch fields and explicit operation guards. Entire native kernel math/body/512column indexing remain exact; KV16 changes online reduction grouping. No split or duplicated QK program, GPU execution, numerical, speed, serving or quality claim.'))
    contract=('The output-split M64/K16/V256 kernel passes numerical gates but is about3times slower than M32. '
        'Its two programs duplicate QK/softmax. Existing full-value M64/K32 exceeds101376shared bytes. '
        'Test the distinct full-value M64/K16 specialization with one program, preserving the complete '
        'native kernel body and512columns. Simple Q/K/V shared-storage arithmetic suggests98304bytes '
        'before compiler layout/temporary costs, but actual compiled storage may exceed the limit. '
        'One GPU-hidden CPU1/10GiBqueue/8GiBDocker/240second offline compile on explicitSM89/SM120 '
        'with original M32control, BF16/FP32MMA-only and no cubin load/CUDA sensing. Stop at compiler '
        'or memory-fit failure. Only after fit may a separately admitted original near32K/FP64 probe '
        'be considered, requiring unchanged numerical limits and at least1.10 M32/candidate graph '
        'gain in both large shapes/cache states per architecture. No serving integration or GPU job.')
    (PREP/'README.md').write_text('# Full-value global attention with KV16\n\n'+contract+'\n')
    old_plan=json.loads((prior/'compile_plan_v573.json').read_text())
    old_job=json.loads((prior/'CPU_job_v573.json').read_text())
    sources=[Path(__file__),ROOT/'benchmarks/training_perf/inference_adk_qat_global_k16_compile.py',
        ROOT/'benchmarks/training_perf/inference_adk_qat_global_vo_compile.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_qat_global_vo_compile.py',
        prior/'native_unified_attention.py',prior/'closed_operations_v579.json',
        PREP/'source_derivation.json',PREP/'generated_attention.py',PREP/'README.md']
    plan=deepcopy(old_plan)
    plan.update(candidate=str(PREP),work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_k16_compile_v586',
        source_sha256={str(p):sha(p) for p in sources},decision=contract)
    write(PREP/'CPU_compile_plan_v586.json',plan)
    worker=ROOT/'benchmarks/training_perf/inference_adk_qat_global_k16_compile.py'
    job=deepcopy(old_job)
    job.update(label='adk-e2b-qat-global-M64-K16-V512-compile-CPU-20261020-v586',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--plan',str(PREP/'CPU_compile_plan_v586.json'),'--output','{output}'],
        source_sha256={**plan['source_sha256'],str(PREP/'CPU_compile_plan_v586.json'):sha(PREP/'CPU_compile_plan_v586.json')},decision=contract)
    write(PREP/'CPU_compile_job_v586.json',job)
    print(json.dumps(dict(passed=True,source_fields_changed=4,whole_native_kernel_preserved=True,GPU_enqueued=False,source_pins=len(job['source_sha256']))))
