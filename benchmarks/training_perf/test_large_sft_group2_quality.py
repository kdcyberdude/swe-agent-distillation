import inspect
import torch
from transformers.models.gemma4 import modeling_gemma4 as gemma
from benchmarks.training_perf import large_sft_group2_quality as candidate
from benchmarks.training_perf import large_sft_group2_run as worker
from benchmarks.training_perf import large_sft_group2_fp16_run as fp16


def test_heldout_namespace_restores_original_four_layer_cursor_and_forward():
    namespace={'grouped_forward':gemma.Gemma4TextModel.forward,'plan':{'quality_fixture':{'test':True}}}
    native=candidate.native_namespace(namespace)
    assert len(native['cursor'].Cursor(enabled=True).windows)==30
    source=inspect.getsource(native['grouped_forward'])
    assert 'range(0, self.config.num_hidden_layers, 4)' in source and 'range(start, start + 4)' in source
    assert namespace['grouped_forward'] is gemma.Gemma4TextModel.forward
    assert not torch.cuda.is_initialized()


def test_no_quality_fixture_skips_scorer():
    assert candidate.evaluate({'plan':{'quality_fixture':None}}) is None


def test_fp16_runner_requires_explicit_selected_forward_and_keeps_group2_contract():
    import json
    # Minimal valid plan for the retained validators; no external fixture reads.
    p=dict(attention='native_pack',mode='pilot',updates=2,minimum_seconds=0,
        operation=dict(actual_tokens=[32140,32101,32212,32142,32078,32157],global_target_tokens=2027,
            learning_rate=1e-5,gradient_clip=1.),
        cost=dict(worker_seconds=540,controller_seconds=580,allocator_bytes={str(i):22*2**30 for i in range(6)}),
        optimization='mlp_reuse_norm_vjp',local_qv_reuse=True,saved_group_tail=True,full_k_reuse=True,
        saved_layer_selection='all60',group_size=2,root_boundary_cpu=True,head_offload_4090=False,
        saved_decoders_per_group={str(i):2 for i in range(6)},norm_native_reductions=False,
        forward_provider='global_fp16_forward',decode_cache=True)
    assert fp16.validate_plan(p) is p
