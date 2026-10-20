"""Prepare one device-hidden, lower-resource full-value attention compilation."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'
NATIVE = HERE.parent / 'global_attention_split_source_v570/native_unified_attention.py'
NATIVE_SHA = '65d0fbcf33d00789df8ca688c0a1c908e710cfaef53471178747ecae11f05829'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


def derive(source):
    assert hashlib.sha256(source.encode()).hexdigest() == NATIVE_SHA
    tree = ast.parse(source)
    original = copy.deepcopy(tree)
    host = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name == 'unified_attention')
    changes = []
    for name, value, kind in [('BLOCK_M', 16, ast.Assign),
                              ('TILE_SIZE_PREFILL', 16, ast.Assign),
                              ('launch_num_warps', 4, ast.AnnAssign),
                              ('launch_num_stages', 1, ast.AnnAssign)]:
        nodes = [node for node in host.body if isinstance(node, kind) and
                 (any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
                  if kind is ast.Assign else isinstance(node.target, ast.Name)
                  and node.target.id == name)]
        assert len(nodes) == 1, name
        changes.append((nodes[0], nodes[0].value))
        nodes[0].value = ast.Constant(value)
    license_lines = '\n'.join(line for line in source.splitlines()[:4]
                              if line.startswith('# SPDX'))
    candidate = license_lines + '\n' + ast.unparse(ast.fix_missing_locations(tree)) + '\n'
    kernel = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == 'kernel_unified_attention')
    prior_kernel = next(node for node in original.body if isinstance(node, ast.FunctionDef)
                        and node.name == 'kernel_unified_attention')
    assert ast.dump(kernel, include_attributes=False) == ast.dump(prior_kernel, include_attributes=False)
    for node, value in reversed(changes):
        node.value = value
    assert ast.dump(tree, include_attributes=False) == ast.dump(original, include_attributes=False)
    compile(candidate, '<offline-M16-K16>', 'exec')
    return candidate


def derived_file(source, target, replacements):
    original = source.read_text()
    text = original
    for before, after in replacements:
        assert text.count(before) == 1, before
        text = text.replace(before, after, 1)
    inverse = text
    for before, after in reversed(replacements):
        assert inverse.count(after) == 1, after
        inverse = inverse.replace(after, before, 1)
    assert inverse == original
    compile(text, str(target), 'exec')
    with target.open('x') as stream:
        stream.write(text)
    return dict(source=str(source), source_sha256=sha(source), target=str(target),
                target_sha256=sha(target), exact_inverse=True, replacements=replacements)


if __name__ == '__main__':
    with (HERE / 'generated_attention.py').open('x') as stream:
        stream.write(derive(NATIVE.read_text()))
    try:
        derive(NATIVE.read_text() + '\n# source drift\n')
    except AssertionError:
        pass
    else:
        raise AssertionError('Changed native source accepted')
    write(HERE / 'source_derivation.json', dict(passed=True, original_sha256=NATIVE_SHA,
        candidate_sha256=sha(HERE / 'generated_attention.py'), exact_source_inverse=True,
        replaced_AST_fields=4, entire_native_kernel_AST_unchanged=True,
        full_QK_dimension=512, full_value_dimension=512, query_head_tile=16,
        KV_tile=16, warps=4, stages=1, source_drift_rejected=True, GPU_initialized=False,
        numerical_qualified=False, performance_qualified=False, quality_qualified=False))
    compiler = CODE / 'inference_adk_qat_global_small_compile.py'
    tests = CODE / 'test_inference_adk_qat_global_small_compile.py'
    derivations = [derived_file(CODE / 'inference_adk_qat_global_full_compile.py', compiler, [
        ('GPU-hidden compilation gate for one full-value M64/K16 attention host specialization.',
         'GPU-hidden compilation gate for one full-value M16/K16 attention host specialization.'),
        ('qat_global_full_candidate', 'qat_global_small_candidate'),
        ("'M64_K16_V512'", "'M16_K16_V512'"),
        ('(64, 16, 8, 1)', '(16, 16, 4, 1)'),
        ("'e2b-qat-full-cpu-'", "'e2b-qat-small-cpu-'")])]
    derivations.append(derived_file(CODE / 'test_inference_adk_qat_global_full_compile.py', tests, [
        ('import inference_adk_qat_global_full_compile as worker',
         'import inference_adk_qat_global_small_compile as worker'),
        ("'e2b-qat-full-cpu-'", "'e2b-qat-small-cpu-'")]))
    write(HERE / 'compiler_derivation.json', dict(passed=True, derivations=derivations))
    result = subprocess.run([sys.executable, '-B', '-m', 'unittest', tests.stem],
                            cwd=CODE, capture_output=True, text=True, timeout=30)
    (HERE / 'CPU_tests.log').write_text(result.stdout + result.stderr)
    result.check_returncode()
    assert 'Ran 4 tests' in result.stderr
    write(HERE / 'CPU_controls.json', dict(passed=True, tests=4, exit_code=0,
          log_sha256=sha(HERE / 'CPU_tests.log'), complete_source_inverses=True))
    sources = [Path(__file__), NATIVE, compiler, tests,
        CODE / 'inference_adk_qat_global_full_compile.py',
        CODE / 'test_inference_adk_qat_global_full_compile.py',
        CODE / 'inference_adk_qat_prefill_reuse.py', CODE / 'gpu_queue.py',
        HERE.parent / 'current_node_inventory_v502_cache/node_inventory.json',
        HERE.parent / 'global_attention_full_value_v502_cache/closed_operations_v502_cache.json']
    sources += [path for path in HERE.iterdir() if path.is_file()]
    pins = {str(path): sha(path) for path in sources}
    write(HERE / 'compile_plan.json', dict(candidate=str(HERE),
        work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/global_M16_K16_compile_v502_cache',
        source_sha256=pins))
    pins[str(HERE / 'compile_plan.json')] = sha(HERE / 'compile_plan.json')
    job = dict(label='adk-e2b-qat-global-M16-K16-compile-CPU-20261020-v502-cache',
        kind='cpu', gpus=[], cpu_threads=1, worker_threads=1, max_ram_gib=10,
        timeout_seconds=240, source_sha256=pins,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(compiler), '--plan',
                 str(HERE / 'compile_plan.json'), '--output', '{output}'],
        decision=(HERE / 'README.md').read_text())
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(job)
    write(HERE / 'CPU_job.json', job)
    print(json.dumps(dict(prepared=True, source_pins=len(pins), CPU_regressions=4,
                          label=job['label'], GPU_admitted=False)))
