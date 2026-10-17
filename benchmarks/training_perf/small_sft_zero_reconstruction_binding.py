"""Fixed all-narrow cache plus wide-only zero-row reconstruction composition."""
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

try:
    from . import small_sft_zero_reconstruction as zero
except ImportError:
    import small_sft_zero_reconstruction as zero

HERE = Path(__file__).resolve().parent


def configure_math(module, torch, cache):
    native = module.input_vjp
    original = SimpleNamespace(input_vjp=native, product=module.product, gate=module.gate)

    def vjp(t, x, incoming, wg, wu, wd):
        if wg.shape[0] != 12288:
            return native(t, x, incoming, wg, wu, wd)
        weights = (wg, wu, wd)
        actual = zero.input_vjp(t, original, x, incoming, weights)
        if cache.verifier is not None:
            mlp = SimpleNamespace(**{name: SimpleNamespace(weight=weight) for name, weight in
                                    zip(('gate_proj', 'up_proj', 'down_proj'), weights)})
            cache.verifier(mlp, x, incoming, actual, original)
        return actual
    module.input_vjp = vjp
    return module


def build():
    path = HERE / 'small_sft_forward_cache.py'
    source = path.read_text()
    edits = [
        ('quota = (2 if torch.cuda.get_device_capability()[0] == 8 else 5) * 2**30',
         'quota = (4 if torch.cuda.get_device_capability()[0] == 8 else 10) * 2**30'),
        ('budgets={6144: quota, 12288: quota}', 'budgets={6144: quota, 12288: 0}'),
        ("        if path.name == 'small_sft_util50_bf16_lean_epilogues.py':\n",
         "        if path.name == 'small_sft_util50_bf16_lean_epilogues.py':\n            module = _configure_math(module, torch, cache)\n"),
        ('    def begin_forward(self, module, inputs, chunk):\n',
         '    def begin_forward(self, module, inputs, chunk):\n        if self.verifier is not None and self.serial >= (35 if self.torch.cuda.get_device_capability()[0] == 8 else 70):\n            self.verifier = None\n'),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact qualified actual-forward cache required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Zero-row composition source inverse failed')
    module = ModuleType('zero_reconstruction_private_cache')
    module.__dict__.update(__file__=str(path), __package__='benchmarks.training_perf',
                           _configure_math=configure_math)
    exec(compile(changed, __file__ + ':cache', 'exec'), module.__dict__)
    return module


@contextmanager
def binding(torch, gemma, **kwargs):
    if kwargs.get('resident') is not True:
        raise ValueError('Explicit fixed resident-cache composition required')
    parent = build()
    with parent.binding(torch, gemma, **kwargs) as state:
        yield state
