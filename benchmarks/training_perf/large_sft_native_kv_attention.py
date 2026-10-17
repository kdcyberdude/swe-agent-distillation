"""Native packing/delta fusions plus exact-shape KV product epilogue screen."""
from types import FunctionType

try:
    from . import large_sft_native_delta_attention as parent
    from . import large_sft_native_kv_product as product
except ImportError:
    import large_sft_native_delta_attention as parent
    import large_sft_native_kv_product as product

LENGTHS = parent.LENGTHS
BEFORE = '        return mm(high, value) + mm(low, value)'
AFTER = '''        if window is None and phase == "backward" and _select_kv(high,value):
            count(phase + "_mm",2)
            count("FP32_output_mm",2)
            count("BF16_input_mm",2)
            return _kv_product(torch,high,low,value)
        return mm(high, value) + mm(low, value)'''


def source():
    original = parent.source()
    assert original.count(BEFORE) == 1
    changed = original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1) == original
    return changed


def compute(torch,core):
    original,stats,empty_fill = parent.compute(torch,core)
    stats['KV_epilogue_products'] = 0
    def operation(torch,high,low,value):
        stats['KV_epilogue_products'] += 1
        return product.product(torch,high,low,value)
    namespace = {**original.__globals__,'_select_kv':product.selected,'_kv_product':operation}
    exec(compile(source(),__file__+':compute','exec'),namespace)
    return namespace['_compute'],stats,empty_fill


def create(torch,*,enabled=False):
    factory = FunctionType(parent.create.__code__,{**vars(parent),'compute':compute},'create')
    factory.__kwdefaults__ = parent.create.__kwdefaults__
    core = factory(torch,enabled=enabled)
    core.candidate_arithmetic += '; nativebeta1onlylarge-transposedKVgradientK2048 products; PV/DQ/partial/small products unchanged'
    return core
