from benchmarks.training_perf import large_sft_global_token_layer as candidate
from benchmarks.training_perf import large_sft_global_token_layer_probe as probe


def test_global_constructor_exact_inverse_keeps_shared_layer_replay_and_cache_setup():
    source=candidate.constructor_source();compile(source,'global constructor','exec')
    assert 'layer.frame.forward_operation(torch,q,layer.frame.k,layer.frame.v,None,' in source
    assert 'self.values=values.Cache(torch,device,self.stream)' in source
    assert 'ctx.start=layer.start' in source
    assert "ctx.save_for_backward(q)" in source
    assert "ctx.save_for_backward(q,k,v)" in source


def test_global_probe_inverse_uses_global_RoPE_two_q_adapters_and_owned_layer59():
    source=probe.source();compile(source,'global layer probe','exec')
    assert 'policy.text_model.layers[59].named_parameters()' in source
    assert "'full_attention')" in source
    assert 'assert len(selected)==2' in source
    assert 'weights.binding(owner,[59],4*2**30,enabled=True)' in source
