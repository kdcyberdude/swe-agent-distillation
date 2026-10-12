"""Source-only preparation/proof; never imports a framework or accesses CUDA."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-astra-native-cycle-resume-20261011-'
ROOT = HERE.parents[2]


def main():
    worker = HERE / (PREFIX + 'worker-v2.py')
    operation = HERE / (PREFIX + 'resident-vjp-v1.py')
    source = worker.read_text()
    tree = ast.parse(source)
    compile(tree, str(worker), 'exec')
    execute = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'execute')
    framework_nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                       and ('torch' in ast.unparse(n) or 'vllm' in ast.unparse(n))]
    assert framework_nodes and all(n in list(ast.walk(execute)) for n in framework_nodes)
    assert not any(isinstance(n, ast.Attribute) and n.attr in ('float64', 'double') for n in ast.walk(tree))
    assert "dtype=torch.bfloat16" in source and "allow_tf32 = False" in source
    assert "allow_bf16_reduced_precision_reduction = False" in source
    assert "gptq_marlin_repack" in source and "apply_gptq_marlin_linear" in source
    assert "split_reference(torch, gf, wf)" in source
    spec = importlib.util.spec_from_file_location('operation_worker_source_only', worker)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = sys.argv
    sys.argv = [str(worker)]
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output): module.main()
    finally:
        sys.argv = original
    assert json.loads(output.getvalue()) == {'status': 'DEFAULT_OFF', 'framework_imports': 0, 'GPU_calls': 0, 'FP64_calls': 0}
    assert 'torch' not in sys.modules and not any(key.startswith('vllm') for key in sys.modules)
    # Signed-int32/arithmetic-shift nibble inverse including high-bit words.
    for offset in range(16):
        values = [(offset + 3*i) % 16 for i in range(8)]
        packed = sum(v << (4*i) for i,v in enumerate(values))
        signed = packed if packed < 2**31 else packed - 2**32
        assert [(signed >> (4*i)) & 15 for i in range(8)] == values
    assert module.OPERATION_SHA == hashlib.sha256(operation.read_bytes()).hexdigest()
    paths = [worker, operation, ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/_custom_ops.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/scalar_type.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/marlin_utils.py']
    pins = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    prep = {'schema': 'grpo31_resident_vjp_operation_preparation_v2', 'default_off': True,
        'dispatch_admitted': False, 'root_review_required': True, 'FP64_calls': 0,
        'source_scope': 'Direct sources only; root must bind actual transitive imports/DSO/interpreter and independent review.',
        'decision': 'Does native synthetic group32 W4 forward plus GPU-resident represented BF16 dX pass controlled FP32-reference operation gates?',
        'queue_manifest_template': {'label': 'grpo31_native_resident_vjp_synthetic_resume_20261011_v2',
            'kind': 'diagnostic', 'gpus': [0], 'cpu_threads': 1, 'worker_threads': 1,
            'max_ram_gib': 4, 'timeout_seconds': 180, 'max_gpu_memory_mib': {'0': 4096},
            'decision': 'Qualify one synthetic native W4 linear forward/resident input VJP; no model/optimizer/cycle claim.',
            'command': [str(ROOT / 'benchmarks/.venv/bin/python'), str(worker), '--execute',
                '--permit', '{root_issued_absolute_permit}', '--permit-sha256', '{root_issued_permit_sha256}',
                '--output', '{output}/result.json'], 'source_sha256': pins},
        'root_materialization': ['Independent source review, exact interpreter/transitive-library closure.',
            'Bind fresh parent PID/start/boot/cgroup and worker inherited cgroup; actual selected CPU.',
            'Fresh leased physical0/1/5 UUID and matching CVD; edit template GPU and cap keys together if changed.',
            'Parent creates output directory before worker, issues concrete120s permit and outer180s process-tree cleanup.',
            'Resolve all placeholders and exact create-only output before queue admission; no template constitutes authority.'],
        'actual_operand_fixture_admitted': False, 'native_policy_gradient_qualified': False,
        'optimizer_admission': False, 'full_cycle_admission': False}
    result = {'passed': True, 'scope': 'default-off execution, AST import/dtype/source route, signed-nibble inverse',
        'framework_imports': 0, 'GPU_calls': 0, 'FP64_calls': 0, 'numerical_GPU_qualified': False,
        'source_sha256': pins}
    for suffix, value in [('preparation-v2.json', prep), ('proof-result-v2.json', result)]:
        with (HERE / (PREFIX + suffix)).open('x') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
    print(json.dumps(result))


if __name__ == '__main__': main()
