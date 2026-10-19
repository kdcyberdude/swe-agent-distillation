from copy import deepcopy
import json

import pytest

from benchmarks.training_perf import inference_adk_qat_quality as quality


def test_functional_payload_excludes_grader_fields_and_clamps_long_context():
    row = dict(dataset='humaneval', index=1, prompt_token_ids=[1] * 32500,
               answer='private expected answer', test='private verifier code')
    value = quality.payload(quality.MODEL, row)
    assert value['max_tokens'] == 268
    assert value['temperature'] == 0 and value['seed'] == 42
    assert value['prompt'] is row['prompt_token_ids']
    assert 'answer' not in value and 'test' not in value


def test_rank_interleaving_preserves_every_original_input_and_each_replica_order():
    rows = [dict(dataset='gsm8k', index=rank + offset * 6) for rank in range(6) for offset in range(3)]
    result = quality.balanced_order(rows)
    assert [r['index'] % 6 for r in result[:6]] == list(range(6))
    assert {id(r) for r in result} == {id(r) for r in rows}
    for rank in range(6):
        assert [r for r in result if r['index'] % 6 == rank] == [r for r in rows if r['index'] % 6 == rank]


def test_quality_swaps_are_diagnostics_and_missing_examples_cannot_pass():
    expected = {(kind, i) for kind, n in quality.COUNTS.items() for i in range(n)}
    rows = [dict(dataset=kind, index=i, passed=True, reference_passed=True) for kind, i in expected]
    same = quality.summary(rows, expected, 'candidate')
    assert same['paired_quality']['verdict'] == 'inconclusive'
    assert not same['paired_quality_passed']  # Finite identical scores do not prove population equality.
    assert not quality.summary(rows[:-1], expected, 'candidate')['paired_quality_passed']
    assert not quality.summary(rows, expected, 'reference')['paired_quality_passed']
    changed = deepcopy(rows)
    changed[0]['passed'] = False
    result = quality.summary(changed, expected, 'candidate')
    assert not result['paired_quality_passed'] and len(result['newly_incorrect_cases']) == 1
    assert result['paired_quality']['verdict'] == 'inconclusive'


def test_input_contract_requires_the_entire_pinned_corpus_without_duplicates(tmp_path, monkeypatch):
    data = {kind: [{}] * count for kind, count in quality.COUNTS.items()}
    monkeypatch.setattr(quality, 'datasets', lambda _: data)
    rows = [dict(dataset=kind, index=i, prompt_token_ids=[1])
            for kind, count in quality.COUNTS.items() for i in range(count)]
    path = tmp_path / 'prompts.jsonl'
    def spec():
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        return dict(requests=str(path), requests_sha256=quality.sha(path))
    assert len(quality.inputs(spec())[1]) == 1501
    rows[-1] = rows[0]
    with pytest.raises(ValueError, match='duplicate'):
        quality.inputs(spec())


@pytest.mark.parametrize('changed', ['prompt', 'rank'])
def test_paired_reference_rejects_changed_inputs_or_routing_before_inference(tmp_path, monkeypatch, changed):
    rows = [dict(dataset=kind, index=i, prompt_token_ids=[1])
            for kind, count in quality.COUNTS.items() for i in range(count)]
    reference = [dict(row, model=quality.MODEL, rank=row['index'] % 6,
        checkpoint_sha256='checkpoint', request=quality.payload(quality.MODEL, row)) for row in rows]
    if changed == 'prompt':
        reference[0]['prompt_token_ids'] = [2]
        reference[0]['request'] = quality.payload(quality.MODEL, reference[0])
    else:
        reference[0]['rank'] = 5
    path = tmp_path / 'reference.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in reference))
    monkeypatch.setattr(quality, 'inputs', lambda _: ({}, rows))
    spec = dict(quality=dict(mode='candidate', reference=str(path), reference_sha256=quality.sha(path)),
        checkpoint_files={'model.safetensors': dict(sha256='checkpoint')})
    with pytest.raises(ValueError, match='Reference checkpoint, inputs, routing'):
        quality.campaign(spec, {}, tmp_path / 'unstarted')
    assert not (tmp_path / 'unstarted').exists()
