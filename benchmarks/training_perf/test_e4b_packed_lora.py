"""Packed warm starts keep learned weights without importing the old schedule."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sft_data'))
from e4b_packed_lora import batch_inputs, original_views, select_gate_segments
from e4b_packed_launch import choose_checkpoint, launch_command
from packed_compaction import PackedDataset, build_dataset
from test_packed_compaction import fixture_source


def test_highest_complete_checkpoint_wins_without_deleting_partial_attempts(tmp_path):
    for step, complete in [(500, True), (1000, True), (1500, False)]:
        directory = tmp_path/('step-%06d'%step)
        (directory/'adapter').mkdir(parents=True)
        content = b'learned adapter'+str(step).encode()
        (directory/'adapter/adapter_model.safetensors').write_bytes(content)
        (directory/'sha256.json').write_text(json.dumps(
            {'adapter/adapter_model.safetensors':hashlib.sha256(content).hexdigest()}))
        if not complete:
            (directory/'adapter/adapter_model.safetensors').write_bytes(b'partial')
    assert choose_checkpoint(tmp_path).name == 'step-001000'
    assert (tmp_path/'step-001500/adapter/adapter_model.safetensors').read_bytes() == b'partial'


def test_warm_start_launch_uses_packed_data_and_a_new_optimizer(tmp_path):
    plan = dict(run_id='packed-fixture', source=str(tmp_path/'source'), output=str(tmp_path/'output'),
        data=str(tmp_path/'packed'), checkpoint=str(tmp_path/'step-001000'),
        tensorboard=str(tmp_path/'tensorboard'), python='/python', uv='/uv', lab=str(tmp_path/'lab'),
        timeout_seconds=400, max_seconds=300)
    command = launch_command(plan)
    assert command[command.index('--warm-start')+1] == plan['checkpoint']
    assert command[command.index('--data')+1] == plan['data']
    assert command[command.index('--epochs')+1] == '2'
    assert '--resume' not in command
    assert '--unit=e4b-'+plan['run_id'] in command


def test_packed_inputs_preserve_original_views_and_mask_task_boundaries(tmp_path):
    import torch
    source = fixture_source(tmp_path/'source')
    output = tmp_path/'packed'
    build_dataset(source, output)
    with PackedDataset(output, 'train') as data:
        views = original_views(data)
        assert len(views) == 4
        assert [v['target_tokens'] for v in views] == [1,1,2,1]
        tensors, counts = batch_inputs([data.segment(i) for i in data.packs[0]['segments']], 'cpu')
        assert tensors['labels'].tolist() == [[-100,-100,3,-100,-100,6,-100,-100,9,10,-100,-100,12]]
        assert tensors['cu_seq_lens_q'].tolist() == [0,6,10,13]
        assert tensors['position_ids'].tolist() == [[0,1,2,3,4,5,0,1,2,3,0,1,2]]
        assert counts == dict(input_tokens=13,target_tokens=5,original_windows=4,segments=3)
        for key,value in data.torch_inputs(0).items():
            if isinstance(value,torch.Tensor):
                torch.testing.assert_close(tensors[key],value,atol=0,rtol=0)
            else:
                assert tensors[key] == value


def test_gate_selection_requires_real_multiple_decisions_and_isolated_contexts(tmp_path):
    source = fixture_source(tmp_path/'source')
    output = tmp_path/'packed'
    build_dataset(source, output)
    with PackedDataset(output, 'train') as data:
        selected = select_gate_segments(data)
        assert len(selected) == 2
        assert len(selected[0]['targets']) > 1
        assert selected[1]['targets'][0]['kind'] == 'summary'
