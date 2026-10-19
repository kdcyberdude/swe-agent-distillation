"""Exercise the real all-rank replay reader with complete tiny tensor files."""
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from large_gspo_replay_compare import compare, execution_receipts


def fixture(tmp_path):
    names = [f'adapter{i}' for i in range(220)]
    weights = {name: torch.tensor([.5], dtype=torch.bfloat16) for name in names}
    gradients = {name: torch.tensor([.25], dtype=torch.bfloat16) for name in names}
    optimizer = dict(param_groups=[dict(params=list(range(220)), lr=1e-5)], state={
        i: dict(step=torch.tensor(1.), exp_avg=torch.tensor([.1]), exp_avg_sq=torch.tensor([.2]))
        for i in range(220)})
    for label in ('control', 'candidate'):
        job = tmp_path/label
        (job/'sources').mkdir(parents=True)
        plan = {key: 'same' for key in ('model_path', 'model_config_sha256', 'checkpoint_stat',
            'dataset_sha256', 'context_cap', 'lora_rank', 'group_size', 'epsilon_low', 'epsilon_high',
            'learning_rate', 'beta', 'reward', 'learner_attention', 'reuse_mlp')}
        plan.update(resident_learner=True, replay_groups=['same'], pilot_updates=1)
        path = str(job/'plan.json')
        content = {path: json.dumps(plan), str(job/'large_gspo_run.py'): 'same'}
        if label == 'candidate':
            content.update({str(job/name): name for name in
                            ('large_gspo_saved_tail.py', 'large_sft_tail_checkpoint.py')})
        hashes = {p: hashlib.sha256(v.encode()).hexdigest() for p, v in content.items()}
        for p, value in content.items():
            (job/'sources'/hashes[p]).write_text(value)
        (job/'job.json').write_text(json.dumps(dict(command=['worker', '--plan', path], source_sha256=hashes)))
        for rank in range(6):
            folder = job/f'worker/consumer/run/rank{rank}'
            folder.mkdir(parents=True)
            result = dict(closed=True, passed=True, objective='GSPO', sequence_objective_inputs=['same'],
                steps=[dict(useful_update=True, gradient_norm=1., parameter_delta_l2=.1, rewards=[0., 1.],
                            zero_variance_group=False, learning_rate=1e-5)],
                gspo_saved_tail=[dict(restored=True, saved_tail_entries=15)]*2,
                events=[dict(phase='learner', start=1., end=2.)])
            (folder/'result.json').write_text(json.dumps(result))
            (folder/'retained-group-0.json').write_text(json.dumps(dict(prompt=['same'], responses=[0, 1])))
            torch.save(weights, folder/'final_adapter_shard.pt')
            torch.save(gradients, folder/'step1-before-clip-gradients.pt')
            torch.save(optimizer, folder/'optimizer.pt')
    return tmp_path/'control', tmp_path/'candidate'


def test_complete_reader_checks_raw_gradients_on_nonzero_rank(tmp_path):
    control, candidate = fixture(tmp_path)
    result = compare(control, candidate)
    assert result['passed'] and result['compared_tensors'] == 6600
    path = candidate/'worker/consumer/run/rank4/step1-before-clip-gradients.pt'
    values = torch.load(path, weights_only=True)
    values['adapter17'] *= 2
    torch.save(values, path)
    result = compare(control, candidate)
    assert not result['passed']
    failures = [r for r in result['parameters'] if not r['passed']]
    assert [(r['rank'], r['name']) for r in failures] == [(4, 'adapter17')]
    assert failures[0]['metrics']['gradient']['numerical_diagnostic']['relative_l2'] == 1.
    assert failures[0]['metrics']['adapter']['exact']


def test_complete_reader_rejects_different_behavior_group(tmp_path):
    control, candidate = fixture(tmp_path)
    (candidate/'worker/consumer/run/rank5/retained-group-0.json').write_text('{}')
    with pytest.raises(ValueError, match='Complete sampled groups changed'):
        compare(control, candidate)


def test_single_layer_receipts_require_both_complete_passes():
    result = dict(gspo_group1=[dict(restored=True, group_size=1, saved_decoder_entries=60,
                                  arithmetic_changed=False) for _ in range(2)],
                  resident_passes=[dict(full60=True, groups=60, windows=120) for _ in range(2)])
    execution_receipts(result, 'group1')
    result['gspo_group1'][1]['saved_decoder_entries'] = 59
    with pytest.raises(ValueError, match='60-decoder'):
        execution_receipts(result, 'group1')
