"""Screen only the native KV epilogue; retain native PV, DQ and tail products."""
from types import FunctionType

try:
    from . import large_sft_native_dual_product_probe as parent
    from . import large_sft_native_kv_product as fused
except ImportError:
    import large_sft_native_dual_product_probe as parent
    import large_sft_native_kv_product as fused


if __name__ == '__main__':
    main = FunctionType(parent.main.__code__,{**vars(parent),'fused':fused},'main')
    main()
