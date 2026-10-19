from benchmarks.training_perf import large_sft_native_warp_pack as warp
from benchmarks.training_perf import large_sft_native_warp_probe as probe
import ast
import inspect


def test_native_warp_tree_exp_and_division_retained_with_inverse_checked_mask_stores():
    source = warp.WARP_PATH.read_text()
    rendered = warp.warp_source(source)
    start = 'template <typename acc_t, int WARP_BATCH, int WARP_SIZE, template<typename> class ReduceOp>'
    end = '// The softmax_warp_* methods perform softmax forward and backward propagation'
    assert warp.parent.section(source,start,end) in rendered
    assert 'elements[i][it] = std::exp(elements[i][it] - max_value[i]);' in rendered
    assert 'elements[i][it] / sum[i]' in rendered
    assert 'classes>=1024 && classes<=2048' in rendered
    assert 'query_start + (first_batch+i)%query_length' in rendered
    assert 'key > query-window' in rendered


def test_probe_keeps_original_full_probability_and_pack_gate_on_real_local_planes():
    source = probe.render(inspect.getsource(probe.parent.main))
    ast.parse(source)
    assert 'FP32_probability_bytes_equal' in source and 'BF16_low_bytes_equal' in source
    assert 'classes=end-kstart' in source and 'q[0,:2,start:end]' in source
    assert 'key_start' not in source  # The exact local native key offset is kstart.
