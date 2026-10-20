"""Original near32K/FP64 attention gate plus one full-value M32/K32/eight-warp host specialization."""
import argparse
import ast
import copy
import importlib.util
import inspect
import json
from pathlib import Path
import sys

import inference_adk_qat_prefill_reuse_probe as parent
from inference_adk_qat_attention_probe import sha
from inference_adk_qat_marlin_operation_run import run


def candidate():
    directory = Path('/adapter')
    gate = json.loads((directory / 'closed_compile.json').read_text())
    proof = json.loads((directory / 'source_derivation.json').read_text())
    assert gate['passed'] and gate['all_shared_fits'] and gate['compile_completed']
    assert not gate['GPU_devices_requested'] and not gate['compiled_module_loaded']
    assert proof['entire_native_kernel_AST_unchanged'] and proof['replaced_AST_fields'] == 4
    assert len(gate['rows']) == 4 and all(r['shared_fits'] for r in gate['rows'])
    path = directory / 'generated_attention.py'
    assert sha(path) == proof['candidate_sha256']
    spec = importlib.util.spec_from_file_location('qat_global_w8_operation', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.unified_attention


def derive():
    source = inspect.getsource(parent.worker)
    original = ast.parse(source)
    tree = copy.deepcopy(original)
    function = tree.body[0]
    check = next(n for n in function.body if isinstance(n, ast.FunctionDef) and n.name == 'check')
    backends = next(n for n in function.body if isinstance(n, ast.Assign)
                    and ast.unparse(n.targets[0]) == 'backends')
    old_backends = backends.value
    assert ast.unparse(old_backends) == 'dict(native=unified_attention, tile32_w4_s3=build(unified_attention))'
    backends.value = ast.parse('dict(native=unified_attention, tile32_w4_s3=build(unified_attention), WARP8=candidate())', mode='eval').body
    old_body = list(check.body)
    loop = next(n for n in check.body if isinstance(n, ast.For) and ast.unparse(n.target) == '(mode, calls)')
    old_loop = list(loop.body)
    samples = next(n for n in loop.body if isinstance(n, ast.Assign)
                   and ast.unparse(n.targets[0]) == 'samples')
    assert isinstance(samples.value, ast.DictComp)
    position = loop.body.index(samples)
    loop.body[position:position + 1] = ast.parse('''
samples = {}
for backend, call in calls.items():
    full = call()
    assert bool(torch.isfinite(full).all()), (label, mode, backend)
    words = full.view(torch.int16).cpu()
    if mode == 'eager':
        full_words[backend] = words.clone()
    else:
        assert torch.equal(full_words[backend], words), (label, backend, 'graph/eager words')
    assert torch.cuda.max_memory_reserved() <= 12 * 2**30, 'Original12GiB operation bound'
    samples[backend] = full[selection.cuda()].reshape(len(selection), -1).cpu()
''').body
    check.body[:0] = ast.parse('full_words = {}').body
    report = next(n for n in ast.walk(check) if isinstance(n, ast.Assign)
                  and ast.unparse(n.targets[0]) == 'report')
    old_keywords = list(report.value.keywords)
    report.value.keywords += [ast.keyword(arg='all_full_outputs_finite', value=ast.Constant(True)),
                              ast.keyword(arg='own_graph_eager_output_words_exact', value=ast.Constant(True))]
    result = next(n for n in function.body if isinstance(n, ast.Assign)
                  and ast.unparse(n.targets[0]) == 'result')
    scope = next(k for k in result.value.keywords if k.arg == 'scope')
    old_scope = scope.value
    scope.value = ast.Constant('Original near32K represented-BF16/FP64 prefill gate, four '
        'cases and unchanged numerical limits. Native and qualifiedM32 controls plus '
        'full-valueM32/K32/eight-warp/V512. Each full output must be finite and each graph '
        'output must match its own eager words; cross-backend word identity stays '
        'diagnostic. Original scale, causal/page/NaN geometry and warm/evicted timing '
        'remain. All512output columns share oneQK/softmax tile; smaller key tiles '
        'change online reduction grouping. No model, task quality, whole-serving '
        'power/bandwidth, useful MFU or sustained qualification.')
    generated = ast.unparse(ast.fix_missing_locations(tree))
    backends.value = old_backends
    report.value.keywords = old_keywords
    scope.value = old_scope
    check.body[:] = old_body
    loop.body[:] = old_loop
    assert ast.dump(tree, include_attributes=False) == ast.dump(original, include_attributes=False)
    compile(generated, '<global-VO-original-FP64-gate>', 'exec')
    return generated


def worker(capture, reference, output):
    source = derive()
    namespace = dict(vars(parent), candidate=candidate)
    exec(compile(source, '<global-VO-original-FP64-gate>', 'exec'), namespace)
    namespace['worker'](capture, reference, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-controls', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--spec', type=Path)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.cpu_controls:
        derive()
        print(json.dumps(dict(passed=True, original_worker_AST_restored=True,
            original_FP64_and_native_limits_unchanged=True, extra_full_finite_and_own_graph_checks=True,
            original_worker_sha256=sha(Path(parent.__file__)), GPU_initialized=False)))
    elif args.worker:
        worker(args.capture, args.reference, args.output)
    else:
        run(json.loads(args.spec.read_text()), args.output, worker_script=Path(__file__).name)
