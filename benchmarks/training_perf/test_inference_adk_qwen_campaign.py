import hashlib
import json

import pytest

from benchmarks.training_perf.inference_adk_qwen_campaign import mtp_audit, verify_model


def test_only_observed_four_position_drafting_qualifies(tmp_path):
    path = tmp_path/'metrics.jsonl'
    def write(drafted, positions):
        counters = {'vllm:spec_decode_num_draft_tokens_total{engine="0"}':drafted,
                    'vllm:spec_decode_num_accepted_tokens_total{engine="0"}':0}
        counters.update({f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",position="{i}"}}':0
                         for i in positions})
        path.write_text(json.dumps(dict(metrics=counters))+'\n')
    write(0,range(4))
    assert not mtp_audit(path)['passed']
    write(100,range(3))
    assert not mtp_audit(path)['passed']
    write(100,range(4))
    assert mtp_audit(path)['passed']


def test_checkpoint_mutation_stops_before_serving(tmp_path):
    weights = tmp_path/'weights.safetensors'
    weights.write_bytes(b'original')
    prepared = tmp_path/'prepared.json'
    prepared.write_text(json.dumps(dict(verified=True,revision='pinned',destination=str(tmp_path),
        files=[dict(name=weights.name,bytes=8,sha256=hashlib.sha256(weights.read_bytes()).hexdigest())])))
    contract = tmp_path/'contract.json'
    contract.write_text(json.dumps(dict(fixed=dict(chat_template=dict(enable_thinking=True,
        reasoning_effort='xhigh',preserve_thinking=True)))))
    spec = dict(qwen=dict(prepare_completion=str(prepared),qualification_contract=str(contract),revision='pinned',
        prepare_completion_sha256=hashlib.sha256(prepared.read_bytes()).hexdigest(),
        qualification_contract_sha256=hashlib.sha256(contract.read_bytes()).hexdigest()),
        overrides=dict(model_dir=str(tmp_path)))
    weights.write_bytes(b'modified')
    with pytest.raises(ValueError,match='Original checkpoint bytes changed'):
        verify_model(spec)
