"""Bounded BF16/F32 causal-prefix schedules using one reusable score workspace.

3072 rows tests the compute/padding versus FP32 K/V traffic tradeoff between
the previous 2048/4096 schedules. Larger head batches use verified PLE capacity;
extra causal-prefix padding never receives useful-FLOP credit.
"""
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
RESEARCH = HERE / 'research'
CONFIGS = {0: (2048, 4, 1), 1: (3072, 4, 1),
           2: (3072, 8, 2), 3: (4096, 8, 4)}


def from_source(path, name, source):
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(source, str(path) + ':bounded_schedule', 'exec'), module.__dict__)
    return module


def create(torch, *, enabled=False, tile=0):
    if enabled is not True or tile not in CONFIGS:
        raise ValueError('Explicit bounded attention-schedule screen required')
    chunk, sm89_heads, sm120_heads = CONFIGS[tile]
    arch = torch.cuda.get_device_capability()[0]
    heads = sm89_heads if arch == 8 else sm120_heads
    path = RESEARCH / 'small_sft_util50_score_workspace.py'
    source = path.read_text()
    before = 'group_heads,2048,length'
    if source.count(before) != 1:
        raise ValueError('Exact bounded score workspace required')
    workspace = from_source(path, 'scheduled_workspace', source.replace(before, f'group_heads,{chunk},length', 1))
    original_load = workspace.load

    def load_tiles(path, name):
        module = original_load(path, name)
        if path.name != 'small_sft_util50_score_tiles.py':
            return module
        old_load = module.load

        def load_schedule(path, name):
            if path.name != 'small_sft50_cached_scheduled_attention.py':
                return old_load(path, name)
            source = path.read_text()
            edits = [('groups=2 if torch.cuda.get_device_capability()[0]==8 else 1', f'groups={heads}'),
                     ('range(0,length,2048)', f'range(0,length,{chunk})'),
                     ('min(start+2048,length)', f'min(start+{chunk},length)')]
            changed = source
            for before, after in edits:
                if changed.count(before) != 1:
                    raise ValueError('Exact original query-prefix schedule required')
                changed = changed.replace(before, after, 1)
            inverse = changed
            for before, after in reversed(edits):
                inverse = inverse.replace(after, before, 1)
            if inverse != source:
                raise ValueError('Query-prefix source inverse failed')
            return from_source(path, name, changed)
        module.load = load_schedule
        return module

    workspace.load = load_tiles
    return workspace.create(torch, enabled=True, tile=2 if arch == 8 else 4)
