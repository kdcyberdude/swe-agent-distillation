import json,struct
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU0_failed_profile_analysis as worker


def tensor(path,words,metadata=None):
    table={'incoming':dict(dtype='BF16',shape=[1,len(words)],data_offsets=[0,2*len(words)])}
    if metadata:table['__metadata__']=metadata
    text=json.dumps(table).encode();path.write_bytes(len(text).to_bytes(8,'little')+text+struct.pack('<'+'H'*len(words),*words))
    return path


def test_actual_BF16_payload_checks_reject_nonfinite_zero_and_truncation(tmp_path):
    path=tmp_path/'input.safetensors';tensor(path,[0x3f80,0x8000])
    assert worker.BF16_input(path,[1,2])['payload_bytes']==4
    for words in ([0x7f80,0x3f80],[0x7fc0,0],[0x8000,0]):
        tensor(path,words)
        with pytest.raises(AssertionError):worker.BF16_input(path,[1,2])
    tensor(path,[0x3f80,0]);path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(AssertionError):worker.BF16_input(path,[1,2])


def test_payload_comparison_ignores_metadata_but_preserves_signed_zero(tmp_path):
    a=tensor(tmp_path/'a',[0x3f80,0],{'order':'a'});b=tensor(tmp_path/'b',[0x3f80,0],{'order':'b'})
    assert worker.payloads_equal(a,b)
    tensor(b,[0x3f80,0x8000]);assert not worker.payloads_equal(a,b)


def test_failed_run_gate_never_turns_missing_endpoint_into_success(tmp_path):
    directory=tmp_path;output=directory/'worker';output.mkdir()
    def write(path,value):path.write_text(json.dumps(value))
    write(directory/'receipt.json',dict(exit_code=1,reason='completed',timed_out=False))
    write(output/'summary.json',dict(passed=False))
    rank=dict(complete=False,cleanup_complete=False,failure_traceback='large_sft_current_packet_completion.py: self.execution.timed is self.hook')
    write(output/'rank0.result.json',rank);assert worker.failed_run(directory)[0]['exit_code']==1
    (output/'rank0.training-state.safetensors').touch()
    with pytest.raises(AssertionError,match='Unexpected endpoint'):worker.failed_run(directory)
    (output/'rank0.training-state.safetensors').unlink();rank['complete']=True;write(output/'rank0.result.json',rank)
    with pytest.raises(AssertionError):worker.failed_run(directory)
