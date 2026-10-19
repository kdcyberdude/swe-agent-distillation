"""Prepare one GPU-hidden full-value M64/K16 specialization, with exact source inverses."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT/'benchmarks/training_perf'
PRIOR = HERE.parent/'global_attention_split_source_v570'
NATIVE_SHA = '65d0fbcf33d00789df8ca688c0a1c908e710cfaef53471178747ecae11f05829'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2)+'\n')


def derive(source):
    assert hashlib.sha256(source.encode()).hexdigest() == NATIVE_SHA
    tree = ast.parse(source)
    original = copy.deepcopy(tree)
    host = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='unified_attention')
    changes = []
    for name,value,kind in [('BLOCK_M',64,ast.Assign),('TILE_SIZE_PREFILL',16,ast.Assign),
                            ('launch_num_warps',8,ast.AnnAssign),('launch_num_stages',1,ast.AnnAssign)]:
        nodes = [node for node in host.body if isinstance(node,kind) and
            (any(isinstance(t,ast.Name) and t.id==name for t in node.targets) if kind is ast.Assign
             else isinstance(node.target,ast.Name) and node.target.id==name)]
        assert len(nodes)==1, name
        node = nodes[0]
        if kind is ast.AnnAssign:
            assert isinstance(node.value,ast.Constant) and node.value.value is None
        changes.append((node,node.value))
        node.value = ast.Constant(value)
    kernel = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='kernel_unified_attention')
    old_kernel = next(node for node in original.body if isinstance(node,ast.FunctionDef) and node.name=='kernel_unified_attention')
    assert ast.dump(kernel,include_attributes=False)==ast.dump(old_kernel,include_attributes=False)
    license_lines = '\n'.join(line for line in source.splitlines()[:4] if line.startswith('# SPDX'))
    candidate = license_lines+'\n'+ast.unparse(ast.fix_missing_locations(tree))+'\n'
    compile(candidate,'<compile-only-full-value-attention>','exec')
    for node,value in reversed(changes):
        node.value = value
    assert ast.dump(tree,include_attributes=False)==ast.dump(original,include_attributes=False)
    return candidate


def derived_file(source, target, replacements):
    before = source.read_text()
    after = before
    for left,right in replacements:
        assert after.count(left)==1, left
        after = after.replace(left,right,1)
    inverse = after
    for left,right in reversed(replacements):
        assert inverse.count(right)==1, right
        inverse = inverse.replace(right,left,1)
    assert inverse==before
    compile(after,str(target),'exec')
    with target.open('x') as stream:
        stream.write(after)
    return dict(source=str(source),source_sha256=sha(source),target=str(target),
                target_sha256=sha(target),exact_inverse=True,replacements=replacements)


if __name__ == '__main__':
    native = PRIOR/'native_unified_attention.py'
    candidate = derive(native.read_text())
    with (HERE/'generated_attention.py').open('x') as stream:
        stream.write(candidate)
    drift_rejected = False
    try:
        derive(native.read_text()+'\n# drift\n')
    except AssertionError:
        drift_rejected = True
    assert drift_rejected
    proof = dict(passed=True,original_sha256=NATIVE_SHA,candidate_sha256=sha(HERE/'generated_attention.py'),
        exact_source_inverse=True,replaced_AST_fields=4,entire_native_kernel_AST_unchanged=True,
        full_QK_dimension=512,full_value_dimension=512,query_head_tile=64,KV_tile=16,warps=8,stages=1,
        source_drift_rejected=True,GPU_initialized=False,numerical_qualified=False,
        performance_qualified=False,quality_qualified=False,
        scope='Compile-only fixed global512/8Q/1KV BF16 host binding. Only four host initial '
              'tile/warp/stage values change. Native complete kernel, full-output accumulation, '
              'softmax, masks, page logic and normalization AST are identical. The smaller key '
              'tile and launch geometry still require original fresh FP64 gates if compilation fits.')
    write(HERE/'source_derivation.json',proof)
    compiler = CODE/'inference_adk_qat_global_full_compile.py'
    derivations = [derived_file(CODE/'inference_adk_qat_global_vo_compile.py',compiler,[
        ('GPU-hidden compilation gate for the isolated global-attention value split.',
         'GPU-hidden compilation gate for one full-value M64/K16 attention host specialization.'),
        ('qat_global_vo_candidate','qat_global_full_candidate'),
        ("assert grid[-1] == (2 if label == 'M64_K16_V256' else 1)","assert grid[-1] == 1"),
        ("'M64_K16_V256'","'M64_K16_V512'"),
        ("'e2b-qat-vo-cpu-'","'e2b-qat-full-cpu-'")])]
    tests = CODE/'test_inference_adk_qat_global_full_compile.py'
    derivations.append(derived_file(CODE/'test_inference_adk_qat_global_vo_compile.py',tests,[
        ('import inference_adk_qat_global_vo_compile as worker','import inference_adk_qat_global_full_compile as worker'),
        ("'e2b-qat-vo-cpu-'","'e2b-qat-full-cpu-'")]))
    write(HERE/'compiler_derivation.json',dict(passed=True,derivations=derivations,
        scope='Exact inverses to the successful GPU-hidden compiler and four admission/cleanup regressions. '
              'Only candidate identity, one output partition and owned container namespace differ.'))
    process = subprocess.run([sys.executable,'-B','-m','unittest',tests.stem],cwd=CODE,
                             capture_output=True,text=True,timeout=30)
    (HERE/'CPU_tests.log').write_text(process.stdout+process.stderr)
    process.check_returncode()
    assert 'Ran 4 tests' in process.stderr
    write(HERE/'CPU_controls.json',dict(passed=True,tests=4,exit_code=0,
        log_sha256=sha(HERE/'CPU_tests.log'),source_drift_rejected=True,
        host_complete_inverse=True,compiler_complete_inverse=True))
    sources = [Path(__file__),native,HERE/'generated_attention.py',HERE/'source_derivation.json',
        compiler,tests,CODE/'inference_adk_qat_global_vo_compile.py',CODE/'test_inference_adk_qat_global_vo_compile.py',
        CODE/'inference_adk_qat_prefill_reuse.py',CODE/'gpu_queue.py',HERE/'compiler_derivation.json',
        HERE/'CPU_tests.log',HERE/'CPU_controls.json',HERE/'README.md',
        PRIOR/'closed_operations_v579.json',HERE.parent/'current_trace_geometry_v502_cache/launch_geometry.json']
    pins = {str(path):sha(path) for path in sources}
    plan = dict(candidate=str(HERE),work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_full_compile_v502_cache',source_sha256=pins)
    write(HERE/'compile_plan.json',plan)
    pins[str(HERE/'compile_plan.json')] = sha(HERE/'compile_plan.json')
    job = dict(label='adk-e2b-qat-global-full-M64-K16-compile-CPU-20261019-v502-cache',kind='cpu',gpus=[],
        cpu_threads=1,worker_threads=1,max_ram_gib=10,timeout_seconds=240,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(compiler),'--plan',str(HERE/'compile_plan.json'),'--output','{output}'],
        source_sha256=pins,
        decision='One offline full-valueM64/K16/8warp/1stage compile perSM89/SM120 with qualifiedM32control. '
            'Prior VOsplitting passes original FP64 but is2.8-3.1xslower thanM32; no model successor. '
            'Check whether keeping fullV avoids duplicateQK while fitting101376shared bytes. '
            'Previous fullM64 failures usedK32; this is a distinct K16 binding. Entire native kernel AST '
            'unchanged; smallerKVtile changes reduction grouping. CPU1/10GiB/240s, hidden-runcDocker1CPU/8GiB/180s '
            '+15s cleanup. No CUDA sensing/module load/kernel/weights/network, automatic sweep or GPU successor. '
            'Four original admission/cleanup regressions pass. Fit alone cannot qualify numerical/performance/quality/MFU.')
    write(HERE/'CPU_job.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(pins),CPU_regressions=4,label=job['label'])))
