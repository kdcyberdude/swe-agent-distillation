"""Run isolated native descriptor methods on CPU; no graph is captured or replayed."""
import ast
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import enum
import hashlib
from itertools import groupby, product
import json
import os
from pathlib import Path
import resource
import signal
from types import SimpleNamespace as NS

BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/graph_descriptor_v502_cache'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, names, owner=None, renamed=None):
    nodes = ast.parse(path.read_text()).body
    if owner:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == owner).body
    selected = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in selected} == set(names)
    if renamed:
        selected = [ast.ClassDef(name=renamed, bases=[], keywords=[], body=selected, decorator_list=[])]
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(module, str(path), 'exec'), globals())


def manager(sizes):
    instance = CPUNativeManager()
    instance.compilation_config = NS(cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=max(sizes))
    instance.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
    instance.decode_query_len = 5
    instance.max_num_reqs = 128
    instance.varlen_decode = False
    spec = CPUNativeSpec()
    spec.num_speculative_tokens_per_batch_size = None
    instance.vllm_config = NS(speculative_config=spec, cache_config=NS(use_kda_recoverssm=False))
    instance.lora_capture_cases = [0]
    instance.ubatch_runner = None
    instance._capture_descs, instance._candidates = {}, {}
    instance._lora_dispatch_map, instance._max_lora_case = {}, 0
    instance._init_candidates()
    # Simulate descriptor availability; this does not capture a GPU graph.
    instance._graphs_captured = True
    return instance


if __name__ == '__main__':
    signal.alarm(30)
    resource.setrlimit(resource.RLIMIT_AS, (256*2**20, 256*2**20))
    os.sched_setaffinity(0, {2})
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    native = BASE/'preparation/native_sampling_v460/native_cudagraph_utils.py'
    spec_source = BASE/'preparation/mtp_depth_source_v441/speculative_config.py'
    assert sha(native) == '6e9c042890603535e300a40df8ee159dbed1058a64a83ae50ff0329e332e05ff'
    load(PREP/'native_compilation.py', ['CUDAGraphMode'])
    load(PREP/'native_math_utils.py', ['cdiv', 'round_up'])
    load(native, ['BatchExecutionDescriptor', '_is_compatible'])
    load(native, ['_init_candidates', '_maybe_ubatch_twin', '_resolve_effective_loras', 'dispatch'],
         owner='CudaGraphManager', renamed='CPUNativeManager')
    load(spec_source, ['uses_dynamic_speculative_decoding'], owner='SpeculativeConfig', renamed='CPUNativeSpec')
    control = read(BASE/'preparation/graph640_v502_cache/coverage_evidence.json')['captured_sizes']
    proposed = read(BASE/'preparation/graph640_v502_cache/CPU_preparation.json')['compilation_config']['cudagraph_capture_sizes']
    assert proposed == control + [640]
    old, new = manager(control), manager(proposed)
    summary = {}
    for name, instance in [('control', old), ('candidate', new)]:
        summary[name] = {mode.name: [asdict(d) | {'cg_mode': d.cg_mode.name} for d in descs]
                         for mode, descs in instance._capture_descs.items()}
    assert len(summary['control']['FULL']) == 51 and len(summary['control']['PIECEWISE']) == 57
    assert len(summary['candidate']['FULL']) == 53 and len(summary['candidate']['PIECEWISE']) == 58
    added = {mode: [d for d in summary['candidate'][mode] if d not in summary['control'][mode]]
             for mode in summary['control']}
    assert {d['num_tokens'] for d in added['FULL']} == {515, 640}
    assert [d['num_tokens'] for d in added['PIECEWISE']] == [640]
    qualified = read(BASE/'preparation/query5_range_v346/shortlist_v348.json')['qualified_context_counts']
    dispatch = []
    for requests in range(1, 129):
        before = old.dispatch(requests, requests*5, 5, 0, max_query_len=5)
        after = new.dispatch(requests, requests*5, 5, 0, max_query_len=5)
        if requests <= 100:
            assert before == after
        elif requests <= 103:
            assert after.cg_mode == CUDAGraphMode.FULL and after.num_tokens == 515 and after.num_reqs == 103
        else:
            assert before.cg_mode == CUDAGraphMode.NONE
            assert after.cg_mode == CUDAGraphMode.FULL and after.num_tokens == 640 and after.num_reqs == 128
        dispatch.append(dict(requests=requests, admitted_tokens=requests*5,
            before_mode=before.cg_mode.name, after_mode=after.cg_mode.name,
            padded_tokens=after.num_tokens, padded_requests=after.num_reqs,
            qualified_q5_context_count=after.cg_mode == CUDAGraphMode.FULL and after.num_reqs in qualified))
    for args in [(129, 645, 5, 0), (128, 640, 5, 1)]:
        assert new.dispatch(*args, max_query_len=5).cg_mode == CUDAGraphMode.NONE
    assert new.dispatch(128, 640, 5, 0, max_query_len=5, num_ubatches=2).cg_mode == CUDAGraphMode.NONE
    assert new.dispatch(128, 640, None, 0, max_query_len=5).cg_mode == CUDAGraphMode.PIECEWISE
    sources = [native, spec_source, PREP/'native_compilation.py', PREP/'native_math_utils.py', Path(__file__)]
    result = dict(passed=True, native_descriptors=summary, added_descriptors=added, conditional_dispatch=dispatch,
        source_sha256={str(p): sha(p) for p in sources},
        conditions='Native FULL_AND_PIECEWISE, B128/MTP4, uniform query length5, no adaptive/dynamic verification, no LoRA or microbatching. Native constructor is not executed; fields supplied explicitly.',
        scope='Exact isolated native method bodies and enum/rounding/dataclass on CPU. Simulated captured-descriptor availability; no actual capture, replay, memory, attention selection, speed, quality or MFU evidence. A qualified q5 context count is only one kernel eligibility condition. Padded work earns no useful FLOPs.')
    with (PREP/'descriptor_readout.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(passed=True, added=added, simulated_requests=128)))
