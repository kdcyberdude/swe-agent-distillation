"""CPU interface proof; a linear sentinel replaces the unqualified GPU kernel.

This checks the custom autograd state routing, incoming layout and native
evaluation guard. It makes no claim about actual fused RMSNorm arithmetic.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ENTRY = HERE / 'e2b_fused_norm_sft_resume_20261008.py'
KERNEL = '''
import torch
def forward(value, weight, eps):
    assert value.device.type == 'cpu' and eps == 1e-6
    rows = value.numel() // value.shape[-1]
    return value * .5, torch.full((rows,), 7.), torch.full((rows,), 11.)
def backward(value, incoming, weight, mean, rstd):
    assert value.device.type == incoming.device.type == 'cpu'
    assert incoming.is_contiguous() and mean.shape == rstd.shape
    assert bool(torch.all(mean == 7.)) and bool(torch.all(rstd == 11.))
    assert weight is None or (not weight.requires_grad and weight.shape == (value.shape[-1],))
    return incoming * .5
'''
COMPOSITION = '''
import os
import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
class CudaLike(torch.Tensor):
    @property
    def is_cuda(self):
        return True
def main():
    arm = os.environ['NORM_SENTINEL_ARM']
    for width, scaled in [(256, True), (512, True), (1536, True), (256, False)]:
        module = Gemma4RMSNorm(width, with_scale=scaled).bfloat16()
        module.requires_grad_(False)
        base = ((torch.arange(3 * width) % 13 - 6).reshape(3, width).bfloat16()).requires_grad_()
        value = base.as_subclass(CudaLike)
        incoming = (torch.arange(3 * width) % 7 - 3).reshape(width, 3).bfloat16().t()
        assert not incoming.is_contiguous()
        with torch.no_grad():
            # Native scorer must never execute the candidate's linear sentinel.
            expected = module._norm(value.float())
            if scaled:
                expected = expected * module.weight.float()
            assert torch.equal(module(value), expected.bfloat16())
        actual = module(value)
        if arm == 'fused':
            assert torch.equal(actual, value * .5)
            gradient, = torch.autograd.grad(actual, base, incoming)
            assert torch.equal(gradient, incoming * .5)
        else:
            expected = module._norm(value.float())
            if scaled:
                expected = expected * module.weight.float()
            assert torch.equal(actual, expected.bfloat16())
    module = Gemma4RMSNorm(512, with_scale=False)
    value = torch.ones(3, 512, dtype=torch.bfloat16).as_subclass(CudaLike)
    assert torch.equal(module(value), module._norm(value.float()).bfloat16())
'''


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.sched_setaffinity(0, {40, 41})
    began = time.monotonic()
    import torch
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    torch.set_num_threads(2)
    original = Gemma4RMSNorm.forward
    spec = importlib.util.spec_from_file_location('_norm_sft_proof', ENTRY)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    checks = []
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        kernel, composition = directory / 'linear_sentinel.py', directory / 'composition.py'
        kernel.write_text(KERNEL)
        composition.write_text(COMPOSITION)
        plan_path = directory / 'plan.json'
        plan = {'dispatch_admitted': False, 'source_sha256': {str(p): digest(p) for p in (ENTRY, kernel, composition)},
                'norm_kernel': str(kernel), 'composition_entry': str(composition), 'norm_candidate_ranks': [0]}
        os.environ['LOCAL_RANK'] = '0'
        def run(arm, execute=True):
            os.environ['NORM_SENTINEL_ARM'] = arm
            plan_path.write_text(json.dumps(plan))
            sys.argv = [str(ENTRY), '--plan', str(plan_path), '--output', str(directory / arm), '--norm-arm', arm]
            if execute:
                sys.argv.append('--run')
            with contextlib.redirect_stdout(io.StringIO()):
                entry.main()
        run('native', False)
        checks.append('Defaultoff creates no runtime witness or dispatch')
        try:
            run('fused')
        except ValueError:
            checks.append('Unadmitted execution refused')
        else:
            raise AssertionError('Unadmitted execution accepted')
        plan['dispatch_admitted'] = True
        correct = plan['source_sha256'][str(kernel)]
        plan['source_sha256'][str(kernel)] = '0' * 64
        try:
            run('fused')
        except ValueError:
            checks.append('Changed source pin refused before patching')
        else:
            raise AssertionError('Changed source accepted')
        plan['source_sha256'][str(kernel)] = correct
        for arm in ('native', 'fused'):
            run(arm)
            assert Gemma4RMSNorm.forward is original
            witness = json.loads((directory / arm / 'fused-norm-runtime-rank0.json').read_text())
            assert witness['completed'] and witness['original_norm_method_restored']
            assert witness['candidate_active'] == (arm == 'fused')
            if arm == 'fused':
                assert witness['calls']['native_no_grad'] == 4 and witness['calls']['native_unsupported'] == 1
                assert sum(v for k, v in witness['calls'].items() if k.startswith('backward_')) == 4
            else:
                assert witness['calls'] == {}
            checks.append(arm + ': four widths/scales, native no-grad guard, unsupported unscaled512, restoration')
    assert not torch.cuda.is_initialized()
    report = {'schema': 'e2b_fused_norm_SFT_CPU_interface_proof_v1', 'PASS': True,
              'entry_sha256': digest(ENTRY), 'proof_source_sha256': digest(Path(__file__)),
              'checks': checks, 'GPU_calls': 0, 'actual_fused_kernel_loaded': False,
              'actual_model_or_fixture_loaded': False, 'kernel_arithmetic_qualified': False,
              'scope': 'CPU linear sentinel with tensor-subclass CUDA flag; actual CPU tensor devices and kernel state/gradient routing checked. No GPU math or SFT quality claim.',
              'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
              'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    output = HERE / 'e2b-fused-norm-sft-resume-20261008-CPU-interface-proof-v1.json'
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
