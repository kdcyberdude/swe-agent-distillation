import copy
import json

import pytest

from inference_adk_qat_attention_probe import sha
from inference_adk_qat_mtp_adk import validate_inputs


@pytest.fixture
def run_spec(tmp_path):
    assistant = tmp_path/'assistant'
    assistant.mkdir()
    files = []
    for index in range(6):
        path = assistant/f'file{index}'
        path.write_bytes(bytes([index]))
        files.append(dict(name=path.name, bytes=1, sha256=sha(path)))
    witness = tmp_path/'witness.json'
    witness.write_text(json.dumps(dict(committed_positions_qualified=True,
        per_architecture=[dict(committed_positions_qualified=True,native_runtime=dict(drafts=2))]*2)))
    flags = ['--scheduler-cls', 'inference_adk_qat_mtp_scheduler.MtpObservedScheduler',
        '--speculative-config', json.dumps(dict(method='mtp', model='/assistant', num_speculative_tokens=2,
            quantization=None, rejection_sample_method='standard'))]
    (tmp_path/'run-config.json').write_text(json.dumps(dict(vllm_extra_args=flags)))
    return dict(assistant=dict(directory=str(assistant), files=files,
        revision='2d874ef7d29f9a30599a1e4b3c1cbc9595f005df'),
        mtp_committed_witness=str(witness), mtp_committed_witness_sha256=sha(witness),
        prepared=str(tmp_path), step_observer_source='inference_adk_qat_mtp_scheduler.py')


def test_qualified_native_inputs_can_enter_existing_adk_runner(run_spec):
    validate_inputs(run_spec)


@pytest.mark.parametrize('change', ['assistant', 'witness_bytes', 'failed_architecture', 'synthetic', 'wrong_ledger'])
def test_unqualified_or_modified_inputs_are_rejected(run_spec, change):
    from pathlib import Path
    spec = copy.deepcopy(run_spec)
    witness = Path(spec['mtp_committed_witness'])
    if change == 'assistant':
        (Path(spec['assistant']['directory'])/'file0').write_bytes(b'x')
    elif change == 'witness_bytes':
        witness.write_text(witness.read_text()+'\n')
    elif change == 'failed_architecture':
        value = json.loads(witness.read_text())
        value['per_architecture'][0]['committed_positions_qualified'] = False
        witness.write_text(json.dumps(value))
        spec['mtp_committed_witness_sha256'] = sha(witness)
    elif change == 'wrong_ledger':
        spec['step_observer_source'] = 'inference_adk_qat_scheduler.py'
    else:
        path = Path(spec['prepared'])/'run-config.json'
        value = json.loads(path.read_text())
        configured = json.loads(value['vllm_extra_args'][-1])
        configured['rejection_sample_method'] = 'synthetic'
        value['vllm_extra_args'][-1] = json.dumps(configured)
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        validate_inputs(spec)


def configure_four_drafts(spec):
    from pathlib import Path
    witness = Path(spec['mtp_committed_witness'])
    proof = json.loads(witness.read_text())
    for row in proof['per_architecture']:
        row['native_runtime']['drafts'] = 4
    witness.write_text(json.dumps(proof))
    spec['mtp_committed_witness_sha256'] = sha(witness)
    path = Path(spec['prepared'])/'run-config.json'
    config = json.loads(path.read_text())
    flags = config['vllm_extra_args']
    flags[flags.index('--scheduler-cls')+1] = 'inference_adk_qat_mtp_scheduler.Mtp4ObservedScheduler'
    value = json.loads(flags[-1])
    value['num_speculative_tokens'] = 4
    flags[-1] = json.dumps(value)
    path.write_text(json.dumps(config))


def test_explicit_four_draft_witness_and_configuration_can_enter_adk(run_spec):
    configure_four_drafts(run_spec)
    validate_inputs(run_spec,draft_tokens=4)


@pytest.mark.parametrize('change', ['two_draft_witness','two_draft_ledger','two_draft_flag','synthetic'])
def test_four_draft_admission_rejects_mismatched_proof_ledger_or_verifier(run_spec, change):
    from pathlib import Path
    configure_four_drafts(run_spec)
    if change == 'two_draft_witness':
        path = Path(run_spec['mtp_committed_witness'])
        value = json.loads(path.read_text())
        value['per_architecture'][0]['native_runtime']['drafts'] = 2
        path.write_text(json.dumps(value))
        run_spec['mtp_committed_witness_sha256'] = sha(path)
    else:
        path = Path(run_spec['prepared'])/'run-config.json'
        value = json.loads(path.read_text())
        flags = value['vllm_extra_args']
        if change == 'two_draft_ledger':
            flags[flags.index('--scheduler-cls')+1] = 'inference_adk_qat_mtp_scheduler.MtpObservedScheduler'
        else:
            configured = json.loads(flags[-1])
            if change == 'two_draft_flag': configured['num_speculative_tokens'] = 2
            else: configured['rejection_sample_method'] = 'synthetic'
            flags[-1] = json.dumps(configured)
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        validate_inputs(run_spec,draft_tokens=4)


def test_unplanned_adk_depth_fails_before_input_reads():
    with pytest.raises(ValueError,match='two or four'):
        validate_inputs({},draft_tokens=3)


@pytest.mark.parametrize('draft_tokens',[2,4])
def test_launcher_validates_the_explicit_depth_before_unchanged_runner(tmp_path,monkeypatch,draft_tokens):
    import sys
    from types import SimpleNamespace
    import inference_adk_qat_mtp_adk as launcher
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(dict(marker='original_spec')))
    calls = []
    monkeypatch.setattr(sys,'argv',['launcher','--spec',str(path),'--output',str(tmp_path/'out')])
    monkeypatch.setattr(launcher,'validate_inputs',lambda spec,**kwargs:calls.append(('validate',spec,kwargs)))
    monkeypatch.setattr(launcher.runpy,'run_module',lambda name,**kwargs:calls.append(('run',name,kwargs)))
    retention = SimpleNamespace(FILES=())
    monkeypatch.setitem(sys.modules,'retain_inference',retention)
    if draft_tokens == 2: launcher.main()
    else: launcher.main(draft_tokens=4)
    assert calls == [('validate',dict(marker='original_spec'),dict(draft_tokens=draft_tokens)),
        ('run','inference_adk_qat_fork_run',dict(run_name='__main__'))]
    assert retention.FILES == ('actor_stderr.log',)
