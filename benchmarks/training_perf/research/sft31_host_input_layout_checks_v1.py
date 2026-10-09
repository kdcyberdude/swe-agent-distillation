"""CPU-only source-pinned host-layout draft checks; no CUDA operation is run."""
import argparse
import ast
from collections import Counter
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import weakref

STARTED = time.monotonic()
import torch
from safetensors import safe_open as real_safe_open

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py"
RESEARCH = Path(__file__).parent
PATCH = RESEARCH / "sft31-host-input-layout-v1.patch"
DRAFT = RESEARCH / "sft31-host-input-layout-v1.draft.py"
BASE_SHA = "3418ef64d07a3d9194c5b0879698d55828faebe91f561f591a45ec7975c03e21"
POST_SHA = "0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8"
CHECKPOINT = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors"
HEADER_SHA = "0392b8c3545a7c76e89e79aff4e82be9c4327a07ec21d40c66e5b5405eb2adcd"
LIMIT = 306561024
RSS_LIMIT = 2 * 1024**3
stop = threading.Event()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tensor_sha(value):
    digest = hashlib.sha256()
    view = memoryview(value.view(torch.uint8).numpy()).cast("B")
    for start in range(0, len(view), 1024**2):
        digest.update(view[start:start + 1024**2])
    return digest.hexdigest()


def rss():
    return next(int(line.split()[1]) * 1024 for line in Path('/proc/self/status').read_text().splitlines()
                if line.startswith('VmRSS:'))


def bound():
    assert time.monotonic() - STARTED < 110, 'Internal 110-second CPU wall budget'
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= RSS_LIMIT, '2GiB CPU RSS bound'


def guardian():
    while not stop.wait(.02):
        if rss() > RSS_LIMIT or time.monotonic() - STARTED >= 110:
            os._exit(86)


def definitions(source):
    return {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(source).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


def require_error(call, text):
    try:
        call()
    except RuntimeError as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError('Invalid state was accepted: ' + text)


@contextlib.contextmanager
def harness(source, checkpoint, mode='mirror', real=False):
    calls, current_device, transfers = Counter(), [4], []

    class Tensor:
        def __init__(self, data):
            self.data, self.dtype, self.shape = data, data.dtype, tuple(data.shape)

        def t(self):
            return Tensor(self.data.t())

        def contiguous(self):
            return Tensor(self.data.contiguous())

        def to(self, device):
            calls['to_device'] += 1
            transfers.append({'shape': list(self.shape), 'stride': list(self.data.stride()),
                              'dtype': str(self.dtype), 'sha256': tensor_sha(self.data), 'device': device.index})
            # The fake device aliases input storage; it does not model CUDA allocation or arithmetic.
            return Tensor(self.data)

        def cpu(self):
            calls['cpu_mirror'] += 1
            assert mode == 'mirror', 'gpu_only copied prepared outputs to CPU'
            return Tensor(self.data.clone())

        def numel(self):
            return self.data.numel()

        def element_size(self):
            return self.data.element_size()

    small_q = torch.arange(2048 * 8, dtype=torch.int32).reshape(2048, 8)
    small_s = (torch.arange(2048 * 2).reshape(2048, 2) / 64).to(torch.bfloat16)

    class Reader:
        def __enter__(self):
            calls['safe_open'] += 1
            if real:
                self.reader = real_safe_open(str(checkpoint), framework='pt', device='cpu')
                self.reader.__enter__()
            return self

        def __exit__(self, *args):
            if real:
                return self.reader.__exit__(*args)

        def get_tensor(self, key):
            calls['get_tensor'] += 1
            value = self.reader.get_tensor(key) if real else small_q if key.endswith('weight_packed') else small_s
            return Tensor(value)

    def repack(value, **kwargs):
        calls['repack'] += 1
        assert kwargs == {'size_k': value.shape[0] * 8, 'size_n': value.shape[1],
                          'num_bits': 4, 'is_a_8bit': False}
        return Tensor(value.data)

    def permute(value, **kwargs):
        calls['permute'] += 1
        assert kwargs == {'size_k': value.shape[0] * 32, 'size_n': value.shape[1],
                          'group_size': 32, 'is_a_8bit': False}
        return Tensor(value.data)

    names = ('safetensors', 'vllm', 'vllm.model_executor', 'vllm.model_executor.layers',
             'vllm.model_executor.layers.quantization', 'vllm.model_executor.layers.quantization.utils')
    fake = {name: ModuleType(name) for name in names}
    fake['safetensors'].safe_open = lambda *args, **kwargs: Reader()
    fake['vllm']._custom_ops = SimpleNamespace(gptq_marlin_repack=repack)
    fake[names[-1]].marlin_utils = SimpleNamespace(marlin_padded_nk=lambda n, k, group: (n, k),
                                                 marlin_permute_scales=permute)
    saved = {name: sys.modules.get(name) for name in names}
    sys.modules.update(fake)
    try:
        module = ModuleType('host_input_layout_draft')
        module.__file__ = str(SOURCE)
        exec(compile(source, str(SOURCE), 'exec'), module.__dict__)
        module.torch = SimpleNamespace(int32=torch.int32, bfloat16=torch.bfloat16,
            cat=lambda values, dim: Tensor(torch.cat([v.data for v in values], dim=dim)),
            cuda=SimpleNamespace(current_device=lambda: current_device[0]))
        if mode != 'mirror':
            module.disable_native_marlin_cpu_mirror()
        if mode == 'host_layout':
            module.enable_native_marlin_cpu_input_layout_cache()
        yield SimpleNamespace(module=module, calls=calls, transfers=transfers,
                              current_device=current_device, device=SimpleNamespace(type='cuda', index=4))
        module.clear_native_marlin_caches()
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def synthetic(source, checkpoint, mode):
    with harness(source, checkpoint, mode) as h:
        m = h.module
        spec = {'path': str(checkpoint), 'checkpoint_stat': m.checkpoint_stat(checkpoint),
                'group_stems': ('q', 'k', 'k'), 'group_shape': (6144, 64), 'layer': 0}
        first = m._native_prepared(spec, h.device)
        expected = [tensor_sha(t.data) for t in first]
        assert m._native_prepared(spec, h.device) is first
        del first
        before_clear = dict(h.calls)
        m.clear_native_marlin_gpu_cache()
        second = m._native_prepared(spec, h.device)
        assert [tensor_sha(t.data) for t in second] == expected
        del second
        assert h.calls['repack'] == h.calls['permute'] == 2
        if mode == 'host_layout':
            assert h.calls['safe_open'] == 1 and h.calls['get_tensor'] == 4  # Duplicate K remains in the cat.
            assert m._METRICS['CPU_input_layout_hits'] == 1
            assert m._METRICS['CPU_input_layout_misses'] == 1
            held = [weakref.ref(value) for layouts in m._CPU_INPUT_LAYOUT_CACHE.values() for value in layouts]
            m.clear_native_marlin_gpu_cache()
            assert all(ref() is not None for ref in held), 'GPU release evicted host layouts'
            m._native_prepared({**spec, 'layer': 1, 'group_stems': ('next',), 'group_shape': (2048, 64)}, h.device)
            assert all(ref() is None for ref in held), 'Actual layer transition retained previous host buffers'
            assert m._METRICS['CPU_input_layer_evictions'] == 1
            opens = h.calls['safe_open']
            m.CPU_LIMIT_BYTES = m._METRICS['CPU_input_layout_bytes']
            require_error(lambda: m._native_prepared({**spec, 'layer': 1, 'group_stems': ('overflow',)}, h.device),
                          'CPU input layout cache bound exceeded')
            assert h.calls['safe_open'] == opens, 'Bound must reject before reading/allocating'
            m.CPU_LIMIT_BYTES = LIMIT
            require_error(m.enable_native_marlin_cpu_input_layout_cache, 'before native use')
            h.current_device[0] = 5
            require_error(lambda: m._native_prepared(spec, SimpleNamespace(type='cuda', index=5)), 'one CUDA device')
            h.current_device[0] = 4
            require_error(lambda: m._native_prepared(spec, SimpleNamespace(type='cuda', index=5)), 'current rank CUDA')
            require_error(lambda: m._native_prepared(spec, SimpleNamespace(type='cpu', index=None)), 'current rank CUDA')
            m._CPU_CACHE[('invalid',)] = ()
            require_error(lambda: m._native_prepared(spec, h.device), 'no prepared CPU cache')
            m._CPU_CACHE.clear()
            # Check stat validation even on a warm GPU or host-cache hit, without changing checkpoint bytes.
            require_error(lambda: m._native_prepared({**spec, 'checkpoint_stat': (0, 0, 0, 0)}, h.device),
                          'Immutable native checkpoint stat changed')
            assert h.calls['cpu_mirror'] == 0 and m._METRICS['CPU_prepared_bytes'] == 0
        elif mode == 'mirror':
            assert h.calls['cpu_mirror'] == 4 and h.calls['safe_open'] == 2
            m._GPU_CACHE[4]['items'].clear()
            m._GPU_CACHE[4]['bytes'] = 0
            fallback = m._native_prepared(spec, h.device)
            assert [tensor_sha(t.data) for t in fallback] == expected and h.calls['repack'] == 2
            del fallback
        else:
            assert h.calls['safe_open'] == 2 and h.calls['cpu_mirror'] == 0
        result = {'calls': dict(h.calls), 'before_GPU_clear': before_clear, 'prepared_SHA256': expected,
                  'transfer_inputs': h.transfers, 'cache_readout': m.cache_readout()}
        m.clear_native_marlin_caches()
        assert not m._CPU_CACHE and not m._GPU_CACHE and all(value == 0 for value in m._METRICS.values())
        if hasattr(m, '_CPU_INPUT_LAYOUT_CACHE'):
            assert not m._CPU_INPUT_LAYOUT_CACHE and m._CPU_INPUT_LAYOUT_LAYER is None
        return result


def real_specs(header, checkpoint_stat):
    specs = []
    for layer in (0, 5):
        p = f'model.language_model.layers.{layer}.'
        q, k, v = [p + 'self_attn.' + name + '_proj' for name in ('q', 'k', 'v')]
        for name, stems in [('qkv', (q, k, v if v + '.weight_packed' in header else k)),
                            ('o', (p + 'self_attn.o_proj',)),
                            ('gate_up', (p + 'mlp.gate_proj', p + 'mlp.up_proj')),
                            ('down', (p + 'mlp.down_proj',))]:
            n = sum(header[s + '.weight_packed']['shape'][0] for s in stems)
            kdim = header[stems[0] + '.weight_packed']['shape'][1] * 8
            for stem in stems:
                assert header[stem + '.weight_packed']['dtype'] == 'I32'
                assert header[stem + '.weight_scale']['dtype'] == 'BF16'
                assert header[stem + '.weight_scale']['shape'] == [header[stem + '.weight_packed']['shape'][0], kdim // 32]
            specs.append((name, {'path': str(CHECKPOINT), 'checkpoint_stat': checkpoint_stat,
                                'group_stems': stems, 'group_shape': (n, kdim), 'layer': layer}))
    totals = {layer: sum(s['group_shape'][0] * s['group_shape'][1] * 9 // 16
                          for _, s in specs if s['layer'] == layer) for layer in (0, 5)}
    assert totals == {0: 269402112, 5: LIMIT}
    return specs, totals


def component_screen(original, modified, stat, header):
    specs, totals = real_specs(header, stat)
    rows = []
    # Fake module imports are nested but resolved immediately before each call, so use one harness at a time.
    with harness(modified, CHECKPOINT, 'host_layout', real=True) as candidate:
        c = candidate.module
        for name, spec in specs:
            bound()
            with harness(original, CHECKPOINT, 'gpu_only', real=True) as reference:
                prepared = reference.module._native_prepared(spec, reference.device)
                fresh = tuple(value.data for value in prepared)
                reference_inputs = reference.transfers.copy()
                del prepared
                reference.module.clear_native_marlin_gpu_cache()
            # Back in the candidate's import context; fresh tensors alone survive the reference harness.
            first = c._native_prepared(spec, candidate.device)
            layouts = c._CPU_INPUT_LAYOUT_CACHE[(spec['path'], spec['group_stems'], spec['group_shape'])]
            assert all(torch.equal(a.view(torch.uint8), b.data.view(torch.uint8)) for a, b in zip(fresh, layouts))
            assert candidate.transfers[-2:] == reference_inputs
            assert c._native_prepared(spec, candidate.device) is first
            pointers = [value.data.data_ptr() for value in layouts]
            del first, fresh, layouts
            c.clear_native_marlin_gpu_cache()
            repeat = c._native_prepared(spec, candidate.device)
            assert candidate.transfers[-2:] == reference_inputs
            assert [value.data.data_ptr() for value in repeat] == pointers
            del repeat
            c.clear_native_marlin_gpu_cache()
            rows.append({'layer': spec['layer'], 'group': name, 'group_stems': list(spec['group_stems']),
                'N': spec['group_shape'][0], 'K': spec['group_shape'][1],
                'layout_bytes': spec['group_shape'][0] * spec['group_shape'][1] * 9 // 16,
                'original_transfer_inputs': reference_inputs, 'byte_exact_fresh_and_reuse': True,
                'host_pointers_stable_across_GPU_release': True, 'cache_readout': c.cache_readout(), 'RSS_bytes': rss()})
            bound()
        final = c.cache_readout()
        assert final['CPU_input_layout_bytes'] == final['CPU_input_peak_layout_bytes'] == LIMIT
        assert final['CPU_input_layout_entries'] == 4 and final['CPU_input_layer_evictions'] == 1
        assert final['CPU_prepared_bytes'] == final['CPU_peak_prepared_bytes'] == 0
        assert candidate.calls['safe_open'] == 8 and candidate.calls['cpu_mirror'] == 0
        assert candidate.calls['repack'] == candidate.calls['permute'] == 16
        assert final['CPU_input_layout_hits'] == final['CPU_input_layout_misses'] == 8
        calls = dict(candidate.calls)
        c.clear_native_marlin_caches()
        assert c._CPU_INPUT_LAYOUT_LAYER is None and not c._CPU_INPUT_LAYOUT_CACHE
        cleared = c.cache_readout()
    gc.collect()
    return {'rows': rows, 'layer_layout_bytes': totals, 'candidate_calls': calls,
            'retained_cache_at_full_global_layer': final, 'after_explicit_full_clear': cleared}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert {24, 25, 26, 27} <= os.sched_getaffinity(0)
    os.sched_setaffinity(0, {24, 25, 26, 27})
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_initialized()
    thread = threading.Thread(target=guardian, daemon=True)
    thread.start()
    original, modified = SOURCE.read_bytes(), DRAFT.read_bytes()
    assert sha(original) == BASE_SHA and sha(modified) == POST_SHA
    with tempfile.TemporaryDirectory() as tmp:
        applied = Path(tmp) / 'applied.py'
        subprocess.run(['patch', '--batch', '--silent', '--output', str(applied), str(SOURCE), str(PATCH)], check=True)
        assert applied.read_bytes() == modified
        old_defs, new_defs = definitions(original), definitions(modified)
        changed = sorted(name for name in old_defs if old_defs[name] != new_defs[name])
        assert changed == ['_native_prepared', 'cache_readout', 'clear_native_marlin_caches']
        for name in ['_native_forward', 'NativeMarlinFixedBase', '_native_linear_forward',
                     'clear_native_marlin_gpu_cache', '_current_layer', '_cache_current_layer', 'select_native_marlin_base']:
            assert old_defs[name] == new_defs[name], name
        # The default cold preparation remains byte-for-byte source text, modulo its one new indentation level.
        cold = original.decode().split('    if key not in _CPU_CACHE:\n', 1)[1].split('        if _CPU_PREPARED_MIRROR_ENABLED:\n', 1)[0]
        assert ''.join('    ' + line for line in cold.splitlines(keepends=True)) in modified.decode()
        checkpoint = Path(tmp) / 'checkpoint'
        checkpoint.write_bytes(b'fixed mock checkpoint identity')
        old_default = synthetic(original, checkpoint, 'mirror')
        new_default = synthetic(modified, checkpoint, 'mirror')
        assert {k: v for k, v in new_default.items() if k != 'cache_readout'} == {k: v for k, v in old_default.items() if k != 'cache_readout'}
        assert {k: new_default['cache_readout'][k] for k in old_default['cache_readout']} == old_default['cache_readout']
        old_gpu_only = synthetic(original, checkpoint, 'gpu_only')
        new_gpu_only = synthetic(modified, checkpoint, 'gpu_only')
        assert {k: v for k, v in new_gpu_only.items() if k != 'cache_readout'} == {k: v for k, v in old_gpu_only.items() if k != 'cache_readout'}
        assert {k: new_gpu_only['cache_readout'][k] for k in old_gpu_only['cache_readout']} == old_gpu_only['cache_readout']
        host = synthetic(modified, checkpoint, 'host_layout')
        with harness(modified, checkpoint) as h:
            require_error(h.module.enable_native_marlin_cpu_input_layout_cache, 'requires gpu_only mode')
        with CHECKPOINT.open('rb') as stream:
            size = struct.unpack('<Q', stream.read(8))[0]
            header_bytes = stream.read(size)
        assert sha(header_bytes) == HEADER_SHA
        stat = SOURCE.stat()  # Live source must remain unchanged throughout this read-only screen.
        checkpoint_stat = tuple(getattr(CHECKPOINT.stat(), key) for key in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns'))
        assert checkpoint_stat[2] == 23265352448
        real = component_screen(original, modified, checkpoint_stat, json.loads(header_bytes))
        assert SOURCE.stat() == stat and SOURCE.read_bytes() == original
        assert tuple(getattr(CHECKPOINT.stat(), key) for key in ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns')) == checkpoint_stat
    bound()
    assert not torch.cuda.is_initialized()
    stop.set()
    thread.join(timeout=1)
    report = {'schema': 'sft31_host_input_layout_cpu_checks_v1', 'status': 'PASS',
        'CUDA_initialized': False, 'CPU_affinity': sorted(os.sched_getaffinity(0)), 'math_threads': 4,
        'wall_seconds': time.monotonic() - STARTED, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'RSS_limit_bytes': RSS_LIMIT, 'base_sha256': BASE_SHA, 'post_sha256': POST_SHA,
        'patch_sha256': sha(PATCH.read_bytes()), 'checks_sha256': sha(Path(__file__).read_bytes()),
        'checkpoint_path': str(CHECKPOINT), 'checkpoint_stat': checkpoint_stat, 'checkpoint_header_sha256': HEADER_SHA,
        'existing_function_AST_changes': changed, 'default_mirror_preserved': new_default,
        'cache_off_gpu_only_preserved': new_gpu_only, 'synthetic_host_layout': host, 'actual_checkpoint_component': real,
        'limitations': ['CPU fake device aliases buffers and mocks repack/permutation; no actual CUDA kernel correctness, lifetime, overlap or speed is measured.',
            'Real checkpoint tests prove pre-HtoD cat/transpose/contiguous bytes, orientation, strides and mocked dispatch kwargs only.',
            'Layout caching does not reduce HtoD payload or GPU repack counts. Mandatory GPU-cache release function is unchanged.',
            'Retained tensor bytes are bounded; process RSS includes checkpoint mmap pages, temporary concat/transpose buffers and Torch/runtime overhead.',
            'No live adapter/SFT edit or GPU launch; whole-SFT numerical/performance/training-quality qualification remains pending.']}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(args.output.resolve())


if __name__ == '__main__':
    main()
