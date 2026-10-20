"""Simulate exact native MTP2 descriptors for one denser capture-list proposal."""
from dataclasses import asdict
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import resource
import signal

BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation'
OUTPUT = PREP / 'MTP2_dense_descriptors_v502_cache'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    signal.alarm(30)
    resource.setrlimit(resource.RLIMIT_AS, (256 * 2**20, 256 * 2**20))
    source = PREP / 'audit_graph_descriptors_v502_cache.py'
    spec = importlib.util.spec_from_file_location('native_descriptor_fixture', source)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    captured = PREP / 'graph_descriptor_v502_cache'
    dispatcher = PREP / 'native_sampling_v460/native_cudagraph_utils.py'
    speculative = PREP / 'mtp_depth_source_v441/speculative_config.py'
    assert sha(dispatcher) == '6e9c042890603535e300a40df8ee159dbed1058a64a83ae50ff0329e332e05ff'
    native.load(captured / 'native_compilation.py', ['CUDAGraphMode'])
    native.load(captured / 'native_math_utils.py', ['cdiv', 'round_up'])
    native.load(dispatcher, ['BatchExecutionDescriptor', '_is_compatible'])
    native.load(dispatcher, ['_init_candidates', '_maybe_ubatch_twin', '_resolve_effective_loras', 'dispatch'],
                owner='CudaGraphManager', renamed='CPUNativeManager')
    native.load(speculative, ['uses_dynamic_speculative_decoding'], owner='SpeculativeConfig', renamed='CPUNativeSpec')
    original = inspect.getsource(native.manager)
    assert original.count('instance.decode_query_len = 5') == 1
    derived = original.replace('instance.decode_query_len = 5', 'instance.decode_query_len = 3')
    assert derived.replace('instance.decode_query_len = 3', 'instance.decode_query_len = 5') == original
    exec(compile(derived, '<matching-native-MTP2-manager-fields>', 'exec'), vars(native))
    control = read(PREP / 'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/CPU_preparation.json')['compilation_config']
    sizes = sorted(set(control['cudagraph_capture_sizes']) | {3 * count for count in range(95, 129)})
    assert max(sizes) == control['max_cudagraph_capture_size'] == 640
    before, after = native.manager(control['cudagraph_capture_sizes']), native.manager(sizes)
    rows = []
    for count in range(1, 129):
        a = before.dispatch(count, 3 * count, 3, 0, max_query_len=3)
        b = after.dispatch(count, 3 * count, 3, 0, max_query_len=3)
        if count < 95:
            assert a == b
        else:
            assert b.cg_mode == native.CUDAGraphMode.FULL
            assert b.num_tokens == 3 * count and b.num_reqs == count
        rows.append(dict(requests=count, admitted_tokens=3 * count,
            before=asdict(a) | {'cg_mode': a.cg_mode.name},
            after=asdict(b) | {'cg_mode': b.cg_mode.name},
            before_padding=a.num_tokens - 3 * count, after_padding=b.num_tokens - 3 * count,
            conditional_native_global_BLOCK_Q2_grid=a.num_tokens // 2 + a.num_reqs))
    assert after.dispatch(129, 387, 3, 0, max_query_len=3) == before.dispatch(129, 387, 3, 0, max_query_len=3)
    assert after.dispatch(214, 642, 3, 0, max_query_len=3).cg_mode == native.CUDAGraphMode.NONE
    assert after.dispatch(128, 384, 3, 1, max_query_len=3).cg_mode == native.CUDAGraphMode.NONE
    assert after.dispatch(128, 384, 3, 0, max_query_len=3, num_ubatches=2).cg_mode == native.CUDAGraphMode.NONE
    assert after.dispatch(128, 384, None, 0, max_query_len=3).cg_mode == native.CUDAGraphMode.PIECEWISE
    result = dict(passed=True, native_manager_field_exact_inverse=True, native_decode_query_len=3,
        control_config=control, proposed_config=dict(cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=640),
        added_requested_sizes=sorted(set(sizes) - set(control['cudagraph_capture_sizes'])),
        descriptor_counts={name: {mode.name: len(descs) for mode, descs in manager._capture_descs.items()}
                           for name, manager in [('control', before), ('candidate', after)]},
        conditional_dispatch=rows, original_fallback_guards_passed=True,
        source_sha256={str(p): sha(p) for p in [Path(__file__), source, dispatcher, speculative,
            captured / 'native_compilation.py', captured / 'native_math_utils.py']},
        scope='Exact retained native enum/rounding/descriptor/candidate/compatibility/dispatch methods on CPU. '
              'Constructor fields supplied explicitly and captured availability simulated. Uniform three-query '
              'dispatch only; no observed per-call shape, GPU capture/replay, cache-memory, numerical, speed, '
              'quality or MFU claim. Padding receives no useful work. Retain all old sizes and maximum640.')
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / 'descriptor_readout.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, added_sizes=len(result['added_requested_sizes']),
        descriptor_counts=result['descriptor_counts'],
        common_region_before_padding=sum(r['before_padding'] for r in rows[94:]),
        common_region_after_padding=sum(r['after_padding'] for r in rows[94:]))))
