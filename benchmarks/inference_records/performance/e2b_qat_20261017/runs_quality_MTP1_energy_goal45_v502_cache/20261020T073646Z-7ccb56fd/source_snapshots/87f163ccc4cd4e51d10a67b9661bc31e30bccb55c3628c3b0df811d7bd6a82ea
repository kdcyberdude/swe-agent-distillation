"""Exercise the exact frozen quality worker without serving or reading GPU sensors."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import inference_adk_qat_mtp1_quality_energy as entry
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
    return value


def args(tmp_path, value):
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
