from inference_adk_qat_assistant_audit import token_ids


def test_redundant_special_annotation_preserves_effective_token_ids():
    original = dict(model=dict(vocab={'text': 0, '<|video|>': 1}), added_tokens=[])
    annotated = dict(original, added_tokens=[dict(id=1, content='<|video|>', special=True)])
    assert token_ids(original) == token_ids(annotated)


def test_changed_id_and_new_alias_are_detected():
    original = dict(model=dict(vocab={'text': 0, '<|video|>': 1}), added_tokens=[])
    remapped = dict(original, added_tokens=[dict(id=2, content='<|video|>')])
    alias = dict(original, added_tokens=[dict(id=1, content='different')])
    assert token_ids(original) != token_ids(remapped)
    assert token_ids(original) != token_ids(alias)
