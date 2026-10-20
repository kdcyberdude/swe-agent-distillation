"""Original near32K operation gate with the full-value M64/K16 candidate."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys

import inference_adk_qat_global_vo_probe as original
from inference_adk_qat_attention_probe import sha
from inference_adk_qat_marlin_operation_run import run


def candidate():
    directory = Path('/adapter')
    gate = json.loads((directory/'CPU_compile_v587.json').read_text())
    proof = json.loads((directory/'source_derivation.json').read_text())
    assert gate['eligible_for_numerical_probe'] and not gate['CUDA_initialized']
    assert len(gate['rows']) == 4 and all(row['shared_fits'] for row in gate['rows'])
    path = directory/'generated_attention.py'
    assert sha(path) == proof['candidate_sha256']
    spec = importlib.util.spec_from_file_location('qat_global_k16_operation',path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.unified_attention


def derive():
    source = original.derive(); tree = ast.parse(source)
    baseline = ast.dump(tree,include_attributes=False)
    function = tree.body[0]
    backends = next(node for node in function.body if isinstance(node,ast.Assign)
        and ast.unparse(node.targets[0]) == 'backends')
    provider = next(item for item in backends.value.keywords if item.arg == 'VO256')
    provider.arg = 'K16'
    result = next(node for node in function.body if isinstance(node,ast.Assign)
        and ast.unparse(node.targets[0]) == 'result')
    scope = next(item for item in result.value.keywords if item.arg == 'scope')
    old_scope = scope.value
    scope.value = ast.Constant('Original four near32K represented-BF16/FP64 cases and '
        'unchanged numerical/timing/finite/own graph-eager gates. Native and qualifiedM32 '
        'controls plus full-value M64/K16/8warps/1stage. Complete native QK/PV formulas, '
        '512columns, scales, causal/page/NaN geometry remain; smaller key tiles change '
        'online reduction grouping. No serving, MFU or task-quality qualification.')
    generated = ast.unparse(ast.fix_missing_locations(tree))
    provider.arg,scope.value = 'VO256',old_scope
    assert ast.dump(tree,include_attributes=False) == baseline
    compile(generated,'<original-FP64-full-value-K16>','exec')
    return generated


def worker(capture,reference,output):
    namespace = dict(vars(original.parent),candidate=candidate)
    exec(compile(derive(),'<original-FP64-full-value-K16>','exec'),namespace)
    namespace['worker'](capture,reference,output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-controls',action='store_true')
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.cpu_controls:
        derive()
        print(json.dumps(dict(passed=True,original_worker_AST_restored=True,
            original_FP64_native_timing_limits_unchanged=True,GPU_initialized=False)))
    elif args.worker:
        worker(args.capture,args.reference,args.output)
    else:
        run(json.loads(args.spec.read_text()),args.output,worker_script=Path(__file__).name)
