import ast

from benchmarks.training_perf import large_sft_triton_mm_attention as candidate


def test_grouped_output_tiles_cover_every_tile_once_with_partial_groups():
    for rows,columns in ((1,1),(13,129),(2048,512),(4096,32212),(32212,512)):
        nm,nn=(rows+31)//32,(columns+63)//64
        tiles=[]
        for pid in range(nm*nn):
            group=pid//(4*nn);first=group*4;count=min(4,nm-first)
            local=pid-group*4*nn
            tiles.append((first+local%count,local//count))
        assert len(set(tiles))==nm*nn
        assert set(tiles)=={(m,n) for m in range(nm) for n in range(nn)}


def test_kernel_is_lazy_fp32_accumulation_without_atomic_or_reduced_precision():
    ast.parse(candidate.SOURCE)
    assert candidate.kernel.cache_info().currsize==0
    assert 'atomic' not in candidate.SOURCE and 'tf32' not in candidate.SOURCE
    assert 'tl.zeros((BM,NN),tl.float32)' in candidate.SOURCE
