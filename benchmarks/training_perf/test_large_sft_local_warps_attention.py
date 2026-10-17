import ast
import inspect

from benchmarks.training_perf import large_sft_local_warps_attention as candidate


def test_only_launch_warp_count_changes_and_original_source_is_recoverable():
    source = candidate.source();ast.parse(source)
    assert source.replace('num_warps=16','num_warps=8',1) == inspect.getsource(candidate.parent.create)
