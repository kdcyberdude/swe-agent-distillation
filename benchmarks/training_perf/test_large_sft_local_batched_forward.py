import ast

from benchmarks.training_perf import large_sft_local_batched_forward as candidate


def test_compute_source_keeps_original_geometry_and_gemm_expressions():
    source = candidate.source()
    compile(source,'<local-batched-forward>','exec')
    original = candidate.packed.source()
    for before,after in reversed(candidate.SEAMS):source = source.replace(after,before,1)
    node = next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name == '_compute')
    assert source == ast.get_source_segment(original,node)
    assert 'batch_size = 1 if window is None else 4' in source
