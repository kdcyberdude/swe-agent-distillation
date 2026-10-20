"""Exercise the exact frozen quality worker without serving or reading GPU sensors."""
from copy import deepcopy
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import inference_adk_qat_mtp1_head_quality_energy as entry
import inference_adk_qat_quality as original
import inference_adk_qat_quality_apc as apc

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation'


def spec(mode):
    name = ('native_MTP1_P32768_CG640_mem97_wm3_fd_v502_cache'
            if mode == 'candidate' else 'quality_native_AA_v710')
    value = json.loads((BASE/name/'run_spec.json').read_text())
    if mode == 'candidate':
        old = json.loads((BASE/'quality_MTP2_native_control_v692/run_spec.json').read_text())
        value['quality'] = deepcopy(old['quality'])
    if mode == 'candidate':
        precision=BASE/'MTP1_head_canonical_route_v502_cache'
        joint=precision/'closed_audit_v502_cache.json';closure=BASE/'close_MTP1_head_canonical_route_v502_cache.py'
        retained=precision/'complete_retention.json'
        value.update(joint_MTP1_M32_witness=str(joint),joint_MTP1_M32_witness_sha256=hashlib.sha256(joint.read_bytes()).hexdigest(),
            joint_MTP1_M32_closure_source=str(closure),joint_MTP1_M32_closure_sha256=hashlib.sha256(closure.read_bytes()).hexdigest(),
            head_precision_evidence=dict(retention=str(retained),retention_sha256=hashlib.sha256(retained.read_bytes()).hexdigest()))
    return value


def args(tmp_path, value):
    if value['quality']['mode']=='candidate':
        config=json.loads((Path(value['prepared'])/'run-config.json').read_text())
        config['gpu_memory_utilization']=.96
        config['vllm_extra_args'] += ['--hf-overrides',json.dumps(dict(head_dtype='float32',text_config=dict(head_dtype='float32')))]
        prepared=tmp_path/'prepared';prepared.mkdir();(prepared/'run-config.json').write_text(json.dumps(config))
        value['prepared']=str(prepared)
    path = tmp_path/'spec.json';path.write_text(json.dumps(value))
    return SimpleNamespace(spec=path, output=tmp_path/'worker')


@pytest.mark.parametrize('mode', ['reference','candidate'])
def test_real_frozen_inputs_and_worker_delegate_once_without_serving(tmp_path, mode):
    value = spec(mode);options = args(tmp_path, value);calls = []
    def run(received, *, functional_campaign):
        assert received is options
        calls.append('run')
        return functional_campaign({'port':1}, tmp_path/'never-created')
    def observe(selected, config, directory):
        assert selected == value and config == {'port':1}
        assert directory == tmp_path/'never-created'
        return 'observed-without-generation'
    with patch.object(original, 'run', side_effect=run), patch.object(apc, 'observe', side_effect=observe):
        entry.worker(options)
    assert calls == ['run'] and not options.output.exists()


@pytest.mark.parametrize('bad', ['protocol','native_witness','replace_reference'])
def test_original_quality_or_native_source_contract_rejected_before_generation(tmp_path, bad):
    value = spec('reference' if bad == 'replace_reference' else 'candidate')
    if bad == 'protocol':value['quality']['protocol'] = 'lowered-score-floor'
    elif bad == 'native_witness':value['joint_MTP1_M32_witness_sha256'] = '0'*64
    else:value['prospective_quality_diagnostic_reference']['replace_reference'] = True
    with patch.object(original, 'run') as called, pytest.raises((ValueError, AssertionError)):
        entry.worker(args(tmp_path, value))
    called.assert_not_called()


@pytest.mark.parametrize('bad', ['head_flag','head_evidence'])
def test_head_contract_rejected_before_any_generation(tmp_path,bad):
    value=spec('candidate');options=args(tmp_path,value)
    if bad=='head_flag':
        path=Path(value['prepared'])/'run-config.json';config=json.loads(path.read_text())
        config['vllm_extra_args'][config['vllm_extra_args'].index('--hf-overrides')+1]='{}';path.write_text(json.dumps(config))
    else:
        report=json.loads(Path(value['head_precision_evidence']['retention']).read_text())
        report['head_bytes_independently_verified']=False;path=tmp_path/'invalid-head.json';path.write_text(json.dumps(report))
        value['head_precision_evidence']=dict(retention=str(path),retention_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        options.spec.write_text(json.dumps(value))
    with patch.object(original,'run') as called,pytest.raises((ValueError,AssertionError)):
        entry.worker(options)
    called.assert_not_called()
