"""BF16/F32 score packing with bounded tile candidates and unchanged VJP schedule."""
import importlib.util
import inspect
import linecache
from pathlib import Path
import textwrap

HERE = Path(__file__).resolve().parent
CONFIGS = {0: (64, 64, 64, 4), 1: (32, 64, 32, 4),
           2: (64, 64, 32, 4), 3: (32, 128, 32, 8),
           4: (64, 128, 32, 8), 5: (64, 64, 64, 8)}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def create(torch, *, enabled=False, tile=0):
    bm, bn, bk, warps = CONFIGS[tile]
    base = load(HERE / 'small_sft50_cached_scheduled_attention.py', 'util50_attention')
    original = base.load
    def selected(path, name):
        module = original(path, name)
        if path.name == 'small_sft_score_attention.py':
            source = textwrap.dedent(inspect.getsource(module.create))
            seams = [
                ('((rows+63)//64,(end+63)//64,group_heads)',
                 f'((rows+{bm-1})//{bm},(end+{bn-1})//{bn},group_heads)'),
                ('local_lse.stride(1),64,64,64,num_warps=4,num_stages=2',
                 f'local_lse.stride(1),{bm},{bn},{bk},num_warps={warps},num_stages=2'),
            ]
            for before, after in seams:
                assert source.count(before) == 1
                source = source.replace(before, after, 1)
            key = __file__ + ':factory:' + str(tile)
            linecache.cache[key] = (len(source), None, source.splitlines(True), key)
            scope = dict(vars(module));exec(compile(source, key, 'exec'), scope)
            module.create = scope['create']
        return module
    base.load = selected
    return base.create(torch, enabled=enabled)
