"""Tiny original-class CPU proof for the paired multiply autograd interface.

CUDA flags are synthetic; every real device is CPU. The native CPU multiply
stand-in verifies dispatch/state/VJP/checkpoint wiring, never GPU arithmetic.
"""
import contextlib
from collections import Counter
import copy
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ENTRY = HERE / 'e2b_paired_mlp_mul_sft_resume_20261008.py'
ENTRY_SHA = '92958e2fad86fd50ae963d299380768fa08f339b72942add5b4bf73012b668fd'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU interface proof cap')))
    signal.alarm(110)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    checks, cases, dispatch_records = [], [], []
    def check(value, name):
        if not value:
            raise AssertionError(name)
        checks.append(name)
    check(sorted(os.sched_getaffinity(0)) == [38, 39], 'assigned two proof cores')
    check(digest(ENTRY) == ENTRY_SHA, 'root-owned frozen wrapper exact source pin')
    with tempfile.TemporaryDirectory() as temporary:
        target = Path(temporary) / 'never'
        result = subprocess.run([sys.executable, str(ENTRY), '--plan', '/missing/default-off-plan',
              '--output', str(target), '--mul-arm', 'paired'], capture_output=True, text=True, check=True)
        check(json.loads(result.stdout)['status'] == 'prepared_only' and not target.exists(),
              'clean default-off does not read plan or create output')
    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP
    sys.path.insert(0, str(HERE.parent))
    import selective_checkpointing
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(812)
    check(not torch.cuda.is_initialized(), 'no CUDA initialization before CPU tests')
    spec = importlib.util.spec_from_file_location('_paired_mul_sft_CPU_interface', ENTRY)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    original = Gemma4TextMLP.forward

    class CudaLike(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def raw(value):
        return value.detach().contiguous().view(torch.uint8).numpy().tobytes()

    def fake_weights(module):
        for child in module.modules():
            for name, value in list(child._parameters.items()):
                if value is not None:
                    child._parameters[name] = torch.nn.Parameter(value.detach().as_subclass(CudaLike), requires_grad=False)
        assert all(value.device.type == 'cpu' and value.is_cuda and not value.requires_grad for value in module.parameters())

    def config(activation='gelu_pytorch_tanh', hidden=1536):
        return SimpleNamespace(num_hidden_layers=4, num_kv_shared_layers=2, use_double_wide_mlp=True,
                               hidden_size=hidden, intermediate_size=6144 if hidden == 1536 else 32,
                               hidden_activation=activation)

    def cache(module, mode, capacity, index):
        if mode in ('eager', 'checkpoint'):
            return None, None
        layers = []
        for position in range(index + 1):
            placeholder = SimpleNamespace(intermediate_size=6144 if position < 2 else 12288,
                **{name: SimpleNamespace(weight=torch.empty(1, 1, dtype=torch.bfloat16))
                   for name in ('gate_proj', 'up_proj', 'down_proj')})
            layers.append(SimpleNamespace(mlp=module if position == index else placeholder))
        text = SimpleNamespace(layers=layers, config=module.config, parameters=lambda: module.parameters())
        prior = torch.cuda.get_device_properties
        def CPU_capacity(device):
            assert device.type == 'cpu'
            return SimpleNamespace(total_memory=capacity * 1024**3)
        torch.cuda.get_device_properties = CPU_capacity
        try:
            contexts, metadata = selective_checkpointing.configure(text, mode)
        finally:
            torch.cuda.get_device_properties = prior
        return contexts, metadata

    def invoke(module, value, mode, capacity, forward, index):
        contexts, metadata = cache(module, mode, capacity, index)
        function = lambda item: forward(module, item)
        if mode == 'eager':
            return function(value), metadata
        kwargs = {'use_reentrant': False}
        if contexts is not None:
            kwargs['context_fn'] = contexts
        return checkpoint(function, value, **kwargs), metadata

    for layer_index, width in [(0, 6144), (3, 12288), (2, 12288)]:
        modes = [('mlp_half', 24)] if layer_index == 2 else [('eager', 24), ('checkpoint', 24), ('mlp_half', 24),
                               ('mlp_window_capacity', 24), ('mlp_window_capacity', 32)]
        for mode, capacity in modes:
            baseline = Gemma4TextMLP(config(), layer_index).bfloat16()
            baseline.requires_grad_(False)
            observed = copy.deepcopy(baseline)
            fake_weights(observed)
            tokens = 3 if width == 12288 else 5
            x = torch.randn(1, tokens, 1536, dtype=torch.bfloat16)
            incoming = torch.randn_like(x)
            nx = x.clone().requires_grad_(True)
            native, native_cache = invoke(baseline, nx, mode, capacity, original, layer_index)
            native_gradient, = torch.autograd.grad(native, nx, incoming)
            saved, received = {}, []
            def remember(name):
                def hook(module, args, output):
                    if name not in saved:
                        saved[name] = raw(output)
                return hook
            handles = [observed.act_fn.register_forward_hook(remember('A')),
                       observed.up_proj.register_forward_hook(remember('U'))]
            def CPU_backward(gz, activation, up):
                assert all(value.device.type == 'cpu' for value in (gz, activation, up))
                assert gz.is_contiguous() and activation.is_contiguous() and up.is_contiguous()
                assert raw(activation) == saved['A'] and raw(up) == saved['U']
                received.append({'shape': list(gz.shape), 'stride': list(gz.stride()),
                                 'saved_A_sha256': hashlib.sha256(saved['A']).hexdigest(),
                                 'saved_U_sha256': hashlib.sha256(saved['U']).hexdigest(),
                                 'incoming_contiguous': True, 'actual_devices': ['cpu'] * 3})
                return gz * up, gz * activation
            calls = Counter()
            try:
                check(entry.install(Gemma4TextMLP, torch, SimpleNamespace(backward=CPU_backward), calls) is original,
                      f'{width}/{mode}/{capacity}: install returns exact original method')
                ox = x.clone().requires_grad_(True)
                value = ox.as_subclass(CudaLike)
                actual, actual_cache = invoke(observed, value, mode, capacity, Gemma4TextMLP.forward, layer_index)
                actual_gradient, = torch.autograd.grad(actual, ox, incoming)
                label = f'{width}/{mode}/{capacity}'
                check(raw(actual) == raw(native), label + ': full original forward BF16 bytes exact')
                check(raw(actual_gradient) == raw(native_gradient), label + ': full original input VJP BF16 bytes exact')
                check(calls['backward_' + str(width)] == len(received) == 1,
                      label + ': exactly one backward routes saved A/U and contiguous incoming')
                check(1 <= calls['forward_' + str(width)] <= 2 and calls['native_unsupported'] == 0
                      and calls['native_product_layout'] == 0, label + ': supported initial/replay dispatch counts')
                check(all(parameter.grad is None and not parameter.requires_grad for parameter in observed.parameters()),
                      label + ': frozen weights receive no gradient')
                if actual_cache is not None:
                    projected = bool(actual_cache['projections'].get(layer_index, ()))
                    all_products_cached = set(actual_cache['projections'].get(layer_index, ())) == {'gate_proj', 'up_proj', 'down_proj'}
                    check(actual_cache['mode'] == mode and actual_cache['projections'] == native_cache['projections']
                          and (actual_cache['counts']['saved_calls'] > 0) is projected
                          and (actual_cache['counts']['reused_calls'] > 0 or not all_products_cached),
                          label + ': real source SAC projections and replay cache exercised')
                cases.append({'width': width, 'layer_index': layer_index, 'mode': mode, 'capacity_GiB_metadata_stub': capacity,
                    'tokens': tokens, 'forward_sha256': hashlib.sha256(raw(actual)).hexdigest(),
                    'input_VJP_sha256': hashlib.sha256(raw(actual_gradient)).hexdigest(),
                    'calls': dict(calls), 'received': received,
                    'SAC_metadata': actual_cache, 'native_SAC_metadata': native_cache})
            finally:
                Gemma4TextMLP.forward = original
                for handle in handles:
                    handle.remove()
            check(Gemma4TextMLP.forward is original, f'{width}/{mode}/{capacity}: actual original method restored')
            del baseline, observed, x, incoming, nx, native, native_gradient, ox, value, actual, actual_gradient
            gc.collect()
            check(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 2 * 1024**3,
                  f'{width}/{mode}/{capacity}: bounded CPU memory')

    class Layout(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
        def forward(self, value):
            output = self.inner(value)
            return output.transpose(-1, -2).contiguous().transpose(-1, -2)

    for mode in ('CPU', 'trainable', 'no_grad', 'float32', 'geometry', 'activation', 'layout'):
        module = Gemma4TextMLP(config('silu' if mode == 'activation' else 'gelu_pytorch_tanh',
                                    16 if mode == 'geometry' else 1536), 0).bfloat16()
        module.requires_grad_(False)
        if mode != 'CPU':
            fake_weights(module)
        if mode == 'float32':
            module = module.float()
        if mode == 'trainable':
            module.gate_proj.weight.requires_grad_(True)
        if mode == 'layout':
            module.act_fn = Layout(module.act_fn)
        x = torch.randn(1, 3, module.hidden_size, dtype=module.gate_proj.weight.dtype).requires_grad_()
        value = x if mode == 'CPU' else x.as_subclass(CudaLike)
        calls = Counter()
        def unused(*args):
            raise AssertionError('Fallback executed paired kernel')
        context = torch.no_grad if mode == 'no_grad' else contextlib.nullcontext
        with context():
            native = original(module, value)
        try:
            entry.install(Gemma4TextMLP, torch, SimpleNamespace(backward=unused), calls)
            with context():
                actual = module(value)
            check(raw(actual) == raw(native), mode + ': native fallback full forward bytes exact')
            check(calls['native_product_layout' if mode == 'layout' else 'native_unsupported'] == 1
                  and not any(key.startswith('backward_') for key in calls), mode + ': no paired kernel dispatch')
            if mode != 'no_grad':
                incoming = torch.randn_like(x)
                native_gradient, = torch.autograd.grad(native, x, incoming, retain_graph=True)
                actual_gradient, = torch.autograd.grad(actual, x, incoming)
                check(raw(actual_gradient) == raw(native_gradient), mode + ': native fallback full input VJP bytes exact')
        finally:
            Gemma4TextMLP.forward = original
        dispatch_records.append({'case': mode, 'calls': dict(calls), 'actual_device': str(x.device)})
        del module, x, value, native, actual
        gc.collect()

    # Force a noncontiguous original product incoming, without changing the
    # original-class gate/up arithmetic. Identity-down is a synthetic seam only.
    module = Gemma4TextMLP(config(), 0).bfloat16().requires_grad_(False)
    module.down_proj = torch.nn.Identity()
    fake_weights(module)
    x = torch.randn(1, 3, 1536, dtype=torch.bfloat16).requires_grad_()
    value = x.as_subclass(CudaLike)
    incoming = torch.randn(1, 6144, 3, dtype=torch.bfloat16).transpose(-1, -2)
    check(not incoming.is_contiguous(), 'synthetic original product incoming is noncontiguous')
    native = original(module, value)
    native_gradient, = torch.autograd.grad(native, x, incoming)
    packed_records = []
    def packed_CPU(gz, activation, up):
        assert gz.device.type == activation.device.type == up.device.type == 'cpu' and gz.is_contiguous()
        packed_records.append(list(gz.stride()))
        return gz * up, gz * activation
    try:
        calls = Counter()
        entry.install(Gemma4TextMLP, torch, SimpleNamespace(backward=packed_CPU), calls)
        actual = module(value)
        actual_gradient, = torch.autograd.grad(actual, x, incoming)
        check(raw(actual) == raw(native) and raw(actual_gradient) == raw(native_gradient) and len(packed_records) == 1,
              'noncontiguous incoming packs once and original forward/input VJP bytes remain exact')
    finally:
        Gemma4TextMLP.forward = original
    del module, x, value, incoming, native, native_gradient, actual, actual_gradient
    gc.collect()

    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        kernel_file, norm_file = directory / 'native_CPU_stand_in.py', directory / 'norm_delegation.py'
        kernel_file.write_text('# CPU interface stand-in only; no actual kernel\n')
        norm_file.write_text('# Selected norm delegation witness only; no model\n')
        plan_file = directory / 'plan.json'
        plan = {'dispatch_admitted': False, 'norm_arm': 'fused', 'mul_arm': 'native',
                'source_sha256': {str(path): digest(path) for path in (ENTRY, kernel_file, norm_file)},
                'mul_kernel': str(kernel_file), 'norm_entry': str(norm_file)}
        prior_load = entry.load
        delegates = []
        def delegate():
            delegates.append(list(sys.argv))
            if plan['raise_delegate']:
                raise RuntimeError('intentional delegation failure')
        entry.load = lambda path, name: SimpleNamespace(backward=lambda gz, a, u: (gz * u, gz * a)) \
            if str(path) == str(kernel_file) else SimpleNamespace(main=delegate)
        os.environ['LOCAL_RANK'] = '0'
        plan['raise_delegate'] = False
        def execute(label, arm):
            plan['mul_arm'] = arm
            plan_file.write_text(json.dumps(plan))
            sys.argv = [str(ENTRY), '--plan', str(plan_file), '--output', str(directory / label),
                        '--mul-arm', arm, '--run']
            with contextlib.redirect_stdout(io.StringIO()):
                entry.main()
        try:
            try:
                execute('held', 'paired')
            except ValueError:
                checks.append('unadmitted wrapper refuses before loader/patch')
            else:
                raise AssertionError('unadmitted wrapper accepted')
            check(not delegates, 'unadmitted wrapper performs no selected norm delegation')
            plan['dispatch_admitted'] = True
            correct = plan['source_sha256'][str(kernel_file)]
            plan['source_sha256'][str(kernel_file)] = '0' * 64
            try:
                execute('changed', 'paired')
            except ValueError:
                checks.append('changed source refused before patch/delegation')
            else:
                raise AssertionError('changed kernel source accepted')
            plan['source_sha256'][str(kernel_file)] = correct
            for label, arm, fails in [('native', 'native', False), ('paired', 'paired', False), ('failed', 'paired', True)]:
                plan['raise_delegate'] = fails
                before = len(delegates)
                try:
                    execute(label, arm)
                except RuntimeError:
                    if not fails:
                        raise
                check(Gemma4TextMLP.forward is original and len(delegates) == before + 1,
                      label + ': method restoration and one unchanged norm delegation')
                witness = json.loads((directory / label / 'paired-mul-runtime-rank0.json').read_text())
                check(witness['completed'] is (not fails) and witness['candidate_active'] is (arm == 'paired')
                      and witness['calls'] == {} and witness['original_MLP_method_restored'],
                      label + ': runtime state/arm/failure scope')
                check(delegates[-1][delegates[-1].index('--norm-arm') + 1] == 'fused',
                      label + ': selected fused norm delegated unchanged')
        finally:
            entry.load = prior_load
            Gemma4TextMLP.forward = original
    check(not torch.cuda.is_initialized(), 'final zero CUDA initialization')
    elapsed = time.monotonic() - began
    check(elapsed < 110 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < 2 * 1024**3,
          'bounded proof wall/RSS receipt')
    result = {'schema': 'e2b_paired_mul_SFT_CPU_interface_proof_v1', 'status': 'PASS',
        'entry_sha256': digest(ENTRY), 'proof_source_sha256': digest(__file__), 'checks': checks,
        'check_count': len(checks), 'cases': cases, 'fallbacks': dispatch_records,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'Torch_threads': torch.get_num_threads(),
        'wall_seconds': elapsed, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CUDA_initialized': torch.cuda.is_initialized(), 'GPU_calls': 0,
        'actual_model_checkpoint_or_capture_payload_loaded': False, 'actual_GPU_kernel_loaded': False,
        'kernel_arithmetic_qualified': False,
        'scope': 'Actual installed Gemma4TextMLP with tiny T3/T5 BF16 CPU narrow/wide frozen weights. Synthetic is_cuda flag only, actual CPU devices asserted, native CPU multiply stand-in. Real configure/SAC policy and replay cache tested with only capacity lookup replaced by CPU metadata stub. Identity-down noncontiguous incoming is a separately declared synthetic seam. No GPU arithmetic, timing, full model, optimizer, SFT state or quality qualification.'}
    target = HERE / 'e2b-paired-mul-sft-resume-20261008-CPU-interface-proof-v1.json'
    with target.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    signal.alarm(0)
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'sha256': digest(target),
                      'wall_seconds': elapsed, 'peak_RSS_bytes': result['peak_RSS_bytes']}))


if __name__ == '__main__':
    main()
