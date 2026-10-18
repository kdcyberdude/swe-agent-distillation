import json
import pytest
from benchmarks.training_perf.large_sft_root_anchor_stage_readout import readout,matched_environment


def test_failed_or_timed_out_stage_cannot_be_admitted(tmp_path):
    for receipt in (dict(exit_code=1,timed_out=False),dict(exit_code=0,timed_out=True)):
        (tmp_path/'receipt.json').write_text(json.dumps(receipt))
        with pytest.raises(AssertionError,match='Closed successful'):readout(tmp_path)


def test_missing_control_allocator_configuration_cannot_pass_memory_comparison():
    control=dict(environment=dict(PYTORCH_ALLOC_CONF='pinned_max_round_threshold_mb:256,expandable_segments:True',CUBLAS_WORKSPACE_CONFIG=':4096:8'))
    launch=dict(environment=dict(control['environment']))
    assert matched_environment(control,launch,control)==control['environment']
    wrong=dict(environment=dict(CUBLAS_WORKSPACE_CONFIG=':4096:8'))
    with pytest.raises(AssertionError,match='differs from control'):matched_environment(wrong,launch,control)
    with pytest.raises(AssertionError,match='Launched'):matched_environment(control,wrong,control)
