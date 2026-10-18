import json
import pytest
from benchmarks.training_perf.large_sft_root_anchor_stage_readout import readout


def test_failed_or_timed_out_stage_cannot_be_admitted(tmp_path):
    for receipt in (dict(exit_code=1,timed_out=False),dict(exit_code=0,timed_out=True)):
        (tmp_path/'receipt.json').write_text(json.dumps(receipt))
        with pytest.raises(AssertionError,match='Closed successful'):readout(tmp_path)
