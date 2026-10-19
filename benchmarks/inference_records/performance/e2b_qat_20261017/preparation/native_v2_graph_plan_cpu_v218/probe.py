"""Exercise the retained native V2 candidate builder/dispatcher without importing CUDA."""
import ast
from collections import defaultdict
from dataclasses import dataclass, replace
import enum
import hashlib
from itertools import groupby, product
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from inference_adk_qat_mixed_full import promote_mixed_graphs

source = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/native_v2_source_v216/gpu/cudagraph_utils.py')
compilation = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/native_runtime_source_v210/compilation.py')
assert hashlib.sha256(source.read_bytes()).hexdigest() == '6e9c042890603535e300a40df8ee159dbed1058a64a83ae50ff0329e332e05ff'
assert hashlib.sha256(compilation.read_bytes()).hexdigest() == 'c9cec5c7200e8e559810ec8c30113ad61dab6780f9f7fb3c116bd0d9b5a43065'
native = ast.parse(source.read_text())
mode = next(n for n in ast.parse(compilation.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'CUDAGraphMode')
descriptor = next(n for n in native.body if isinstance(n, ast.ClassDef) and n.name == 'BatchExecutionDescriptor')
compatible = next(n for n in native.body if isinstance(n, ast.FunctionDef) and n.name == '_is_compatible')
manager = next(n for n in native.body if isinstance(n, ast.ClassDef) and n.name == 'CudaGraphManager')
methods = {'_resolve_effective_loras', '_maybe_ubatch_twin', '_init_candidates', 'dispatch'}
manager.body = [n for n in manager.body if isinstance(n, ast.FunctionDef) and n.name in methods]
module = ModuleType('retained_native_v2_graph_plan')
sys.modules[module.__name__] = module
module.__dict__.update(enum=enum, dataclass=dataclass, replace=replace, defaultdict=defaultdict,
    groupby=groupby, product=product, round_up=lambda n, d: ((n+d-1)//d)*d)
selected = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
    mode, descriptor, compatible, manager], type_ignores=[])
exec(compile(ast.fix_missing_locations(selected), '<retained-native-V2-metadata-only>', 'exec'), module.__dict__)
Mode, Manager = module.CUDAGraphMode, module.CudaGraphManager
sizes = [1, 2, 4, 8, *range(16, 257, 8)]


def create():
    value = object.__new__(Manager)
    value.cudagraph_mode = Mode.FULL_AND_PIECEWISE
    value.compilation_config = SimpleNamespace(cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=256)
    value.max_num_reqs, value.decode_query_len = 128, 1
    value.lora_capture_cases, value.varlen_decode, value.ubatch_runner = [0], False, None
    value.vllm_config = SimpleNamespace(speculative_config=None,
        cache_config=SimpleNamespace(use_kda_recoverssm=False))
    value._candidates, value._capture_descs = {}, {}
    value._lora_dispatch_map, value._max_lora_case = {}, 0
    value._graphs_captured = True  # Only metadata dispatch; no graph/GPU is created.
    value._init_candidates()
    return value


if __name__ == '__main__':
    control, candidate = create(), create()
    promote_mixed_graphs(candidate, Mode.FULL, Mode.PIECEWISE)
    uniform = mixed = fallback = 0
    for requests in range(1, 129):
        left = control.dispatch(requests, requests, 1, 0, max_query_len=1)
        right = candidate.dispatch(requests, requests, 1, 0, max_query_len=1)
        assert left == right and left.cg_mode == Mode.FULL
        uniform += 1
    for requests in (1, 3, 12, 64, 128):
        for tokens in (2, 17, 41, 64, 128, 200, 256):
            if tokens < requests:
                continue
            left = control.dispatch(requests, tokens, None, 0, max_query_len=tokens)
            right = candidate.dispatch(requests, tokens, None, 0, max_query_len=tokens)
            assert left.cg_mode == Mode.PIECEWISE and right.cg_mode == Mode.FULL
            assert left.num_tokens == right.num_tokens and right.num_reqs == min(right.num_tokens, 128)
            mixed += 1
    for tokens in (257, 8192):
        left = control.dispatch(3, tokens, None, 0, max_query_len=tokens)
        right = candidate.dispatch(3, tokens, None, 0, max_query_len=tokens)
        assert left == right and left.cg_mode == Mode.NONE
        fallback += 1
    result = dict(passed=True, original_uniform_dispatches_preserved=uniform,
        actual_native_mixed_dispatches_promoted=mixed, unchanged_large_eager_fallbacks=fallback,
        policy=candidate._mixed_full_policy, source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scope='Execute only checksum-pinned native enum/descriptor/candidate-builder/compatibility/dispatch Python AST. '
        'Minimal metadata configuration, no framework/CUDA import, graph object or model. This checks actual native '
        'descriptor priority and padding contracts; it does not prove GPU capture/replay or numerical output.')
    with (HERE/'completion.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
