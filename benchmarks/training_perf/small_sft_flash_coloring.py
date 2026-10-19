"""Keep native local primals and HF reductions; change only backward scheduling."""
import importlib.util
from pathlib import Path
from types import ModuleType


def create(torch, *, mask, extension, enabled=False):
    assert enabled is True
    spec = importlib.util.spec_from_file_location('small_sft_flash_coloring_ext', extension)
    library = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(library)
    path = Path(__file__).with_name('small_sft_flash_attention.py')
    source = path.read_text()
    before = '''            gradients = torch.ops.aten._flash_attention_backward(
                incoming, query, key, value, output, lse, None, None,
                ctx.length, ctx.length, 0., True, seed, offset,
                scale=1., window_size_left=511, window_size_right=0)'''
    after = '''            gradients = _colored_backward(incoming, query, key, value, output, lse)'''
    assert source.count(before) == 1
    changed = source.replace(before, after, 1)
    assert changed.replace(after, before, 1) == source
    module = ModuleType('small_sft_colored_local_attention')
    module.__dict__.update(__file__=str(path), _colored_backward=library.backward)
    exec(compile(changed, __file__+':native-forward-HF-reductions', 'exec'), module.__dict__)
    return module.create(torch, mask=mask, enabled=True)
