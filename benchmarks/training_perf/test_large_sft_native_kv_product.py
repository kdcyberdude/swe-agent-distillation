import ast
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_native_kv_product as product
from benchmarks.training_perf import large_sft_native_kv_attention as candidate


def matrix(shape,stride):return SimpleNamespace(ndim=len(shape),shape=shape,stride=lambda dim:stride[dim])


def test_failed_forward_query_and_unscreened_partial_products_keep_original_path():
    kv = matrix((1,16384,2048),(16384*2048,1,16384))
    value = matrix((1,2048,512),(2048*512,512,1))
    assert product.selected(kv,value)
    assert not product.selected(matrix((1,2048,16384),(2048*16384,16384,1)),matrix((1,16384,512),(16384*512,512,1)))
    assert not product.selected(matrix((1,32212,1696),(32212*1696,1,32212)),matrix((1,1696,512),(1696*512,512,1)))
    assert not product.selected(matrix((1,2048,2048),(2048*2048,1,2048)),value)


def test_single_product_seam_inverse_keeps_all_other_delta_compute_source():
    source = candidate.source();ast.parse(source)
    assert source.replace(candidate.AFTER,candidate.BEFORE,1) == candidate.parent.source()
