"""Change only the selected streamed primal; retain current head4/head1 VJP."""
import importlib.util

try:
    from . import small_sft_attention_schedule as schedule
    from . import small_sft_forward_resources as resources
except ImportError:
    import small_sft_attention_schedule as schedule
    import small_sft_forward_resources as resources

NATIVE = {'control': (64, 8), 'native_w16': (64, 16),
          'native_m32w8': (32, 8), 'native_m32w16': (32, 16)}
CASES = (*NATIVE, *resources.CONFIGS)


def create(torch, *, enabled=False, case):
    if enabled is not True or case not in CASES:
        raise ValueError('Explicit measured forward candidate required')
    # A private schedule module keeps this binding isolated from other factories.
    spec = importlib.util.spec_from_file_location('forward_schedule', schedule.HERE / 'small_sft_attention_schedule.py')
    selected = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(selected)
    original = selected.from_source

    def forward(torch, query, key, value):
        if case in NATIVE:
            rows, warps = NATIVE[case]
            return resources.native().forward(torch, query, key, value,
                                               tile=rows, columns=64, warps=warps)
        return resources.forward(torch, query, key, value, case=case)[:2]

    def from_source(path, name, source):
        if path.name != 'small_sft50_cached_scheduled_attention.py':
            return original(path, name, source)
        before = 'return stream.forward(torch,query,key,value,tile=64,columns=64,warps=8)'
        after = 'return _forward_candidate(torch,query,key,value)'
        if source.count(before) != 1:
            raise ValueError('Exact selected streamed primal required')
        changed = source.replace(before, after, 1)
        if changed.replace(after, before, 1) != source:
            raise ValueError('Forward binding source inverse failed')
        module = original(path, name, changed)
        module._forward_candidate = forward
        return module

    selected.from_source = from_source
    return selected.create(torch, enabled=True, tile=0)
