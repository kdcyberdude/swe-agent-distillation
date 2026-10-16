"""Use measured BF16 MLP chunk sizes without changing replay ownership or products."""
from contextlib import contextmanager
import importlib.util
import inspect
import linecache
from pathlib import Path
import textwrap

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@contextmanager
def binding(torch, gemma, *, enabled=False):
    chunk = 2048 if torch.cuda.get_device_capability()[0] == 8 else 4096
    base = load(HERE / 'small_sft_util50_bf16_mlp.py', 'bf16_tiled_parent')
    original = base.load
    def selected(path, name):
        module = original(path, name)
        if path.name == 'small_sft50_half_epilogues_scale_mlp.py':
            parent_load = module.load
            def parent_selected(path, name):
                parent = parent_load(path, name)
                if path.name == 'small_sft_mlp_replay.py':
                    source = textwrap.dedent(inspect.getsource(parent.make_forward))
                    assert source.count('split(1024, dim=1)') == 3
                    source = source.replace('split(1024, dim=1)', f'split({chunk}, dim=1)')
                    key = __file__ + ':factory:' + str(chunk)
                    linecache.cache[key] = (len(source), None, source.splitlines(True), key)
                    scope = dict(vars(parent));exec(compile(source, key, 'exec'), scope)
                    parent.make_forward = scope['make_forward']
                return parent
            module.load = parent_selected
        return module
    base.load = selected
    with base.binding(torch, gemma, enabled=enabled) as state:
        yield state
