import pytest

from benchmarks.training_perf import large_sft_frozen_embedding_rows as candidate


def test_scaled_embedding_all_selected_and_repeated_word_patterns_are_preserved():
    import torch
    class Scaled(torch.nn.Embedding):
        def forward(self,ids):return super().forward(ids)*3.25
    layer=Scaled(19,128,dtype=torch.bfloat16)
    # Represented negative, zero, large and small finite BF16 values.
    layer.weight=torch.nn.Parameter((torch.arange(19*128).reshape(19,128)%31-15).bfloat16()/8,requires_grad=False)
    head=torch.nn.Linear(128,19,bias=False,dtype=torch.bfloat16);head.weight=layer.weight
    ids=torch.tensor([[18,1,7,1,0,7]],dtype=torch.int64);expected=layer(ids).detach().clone()
    proof=candidate.install(torch,layer,head,[0,1,7,18])
    assert layer.weight is head.weight and tuple(layer.weight.shape)==(4,128)
    assert torch.equal(layer(ids).view(torch.int16),expected.view(torch.int16))
    assert proof['selected_scaled_embedding_words_exact']==4*128 and proof['original_parameter_object_released']
    assert proof['freed_logical_bytes']==19*128*2-(4*128*2+19*8)
    assert '_training_embedding_rows' not in layer.state_dict()
    assert not proof['training_objective_or_arithmetic_changed'] and not proof['actual_model_memory_qualified']
    for unknown in (2,-1,19):
        with pytest.raises(IndexError):layer(torch.tensor([[unknown]],dtype=torch.int64))


def test_other_owners_and_trainable_embedding_fail_closed():
    import torch
    layer=torch.nn.Embedding(4,2,dtype=torch.bfloat16);head=torch.nn.Linear(2,4,bias=False,dtype=torch.bfloat16)
    head.weight=layer.weight
    with pytest.raises(AssertionError):candidate.install(torch,layer,head,[0,1])
    layer.weight.requires_grad_(False);retained=layer.weight
    with pytest.raises(AssertionError,match='another owner'):candidate.install(torch,layer,head,[0,1])
    assert retained is not layer.weight


def test_token_union_preserves_ids_and_rejects_wrong_fixture_or_range():
    examples=[dict(input_ids=[index,0,11,index]) for index in range(6)]
    assert candidate.tokens(examples)==[0,1,2,3,4,5,11]
    for invalid in (examples[:5],[*examples[:5],dict(input_ids=[262144])],[*examples[:5],dict(input_ids=[-1])]):
        with pytest.raises(AssertionError):candidate.tokens(invalid)
