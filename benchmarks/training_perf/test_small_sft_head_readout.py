"""The second seed must use the sustained producer's exact attention selector."""
from pathlib import Path
import pytest
from benchmarks.training_perf import small_sft_bf16_balanced_readout as readout


def fixture():
    candidate=Path('/tmp/head17/rank2.training-state.safetensors')
    names=('small_sft_util50_peer_bank.py','small_sft_util50_peer_bank_binding.py','small_sft_util50_bank12_binding.py',
           'small_sft_util50_bf16_lean_epilogues.py','small_sft_util50_compact_mask.py','small_sft_util50_ple_replay.py',
           'small_sft_util50_score_workspace.py','small_sft_util50_head_workspace.py','small_sft_util50_head_selected.py')
    pins={str(readout.H/n):'digest'for n in names}
    training=dict(command=['python',str(readout.H/'small_sft_util50_head_controller.py')],source_sha256=dict(pins))
    producer=dict(command=['torchrun',str(readout.H/'small_sft_util50_head_seed11.py'),'--output',str(candidate.parent)],source_sha256=dict(pins))
    report=dict(per_rank=[dict(initial_adapter_sha256='seed11')for _ in range(6)],world_size=6,
      inputs_sha256=readout.parent.base.INPUT_SHA,useful_model_training_flops_estimate=readout.parent.WORK,
      measured_loop=dict(updates=17),precision='BF16',diagnostic_timing=False)
    class Evidence:
        def job(self,path):return producer,None,None
        def read(self,path):return report
    return Evidence(),candidate,producer,training


def test_same_head_selector_and_distinct_second_seed_are_accepted():
    evidence,candidate,producer,training=fixture()
    readout.validate_second_seed(evidence,Path('/unused'),candidate,'producer',training,'seed7')


def test_old_seed11_recipe_cannot_qualify_new_head_batching():
    evidence,candidate,producer,training=fixture()
    producer['command'][1]=str(readout.H/'small_sft_util50_bank12_seed11.py')
    with pytest.raises(ValueError):readout.validate_second_seed(evidence,Path('/unused'),candidate,'producer',training,'seed7')


def test_different_architecture_selector_bytes_are_rejected():
    evidence,candidate,producer,training=fixture()
    producer['source_sha256'][str(readout.H/'small_sft_util50_head_selected.py')]='different'
    with pytest.raises(ValueError):readout.validate_second_seed(evidence,Path('/unused'),candidate,'producer',training,'seed7')
