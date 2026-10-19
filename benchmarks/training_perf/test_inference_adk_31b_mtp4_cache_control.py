import hashlib
import json

import pytest

import inference_adk_31b_mtp4_cache_control as controller


def test_three_cold_ports_do_not_mutate_the_original_spec():
    spec = dict(cache_control_ports=dict(A1=20758, B=20759, A2=20760), overrides=dict(port=20757))
    assert [controller.phase_spec(spec, p)['overrides']['port'] for p in controller.PHASES] == [20758, 20759, 20760]
    assert spec['overrides']['port'] == 20757 and 'cache_control_phase' not in spec
    with pytest.raises(ValueError): controller.phase_spec(spec, 'retry')


def test_private_seed_preserves_selected_configuration_and_refuses_overwrites(tmp_path):
    relative = 'cache/vllm/torch_compile_cache/kernel/config.best_config'
    value = dict(XBLOCK=2, R0_BLOCK=256, num_warps=4, num_stages=1, configs_hash='original')
    row = dict(relative=relative, value=value, sha256='original_bytes')
    controller.seed(tmp_path, [row])
    assert json.loads((tmp_path/relative).read_text()) == value
    with pytest.raises(ValueError): controller.seed(tmp_path, [row])


def test_A1_and_A2_use_the_same_predeclared_cache_input(tmp_path):
    rows = {k:[dict(relative=str(i), value=dict(XBLOCK=v)) for i in range(130)]
        for k,v in [('MTP4_native',2),('MTP4_canary_failure',64)]}
    path = tmp_path/'closed.json'
    path.write_text(json.dumps(dict(raw_rows=rows)))
    spec = dict(cache_control_receipt=str(path), cache_control_receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert controller.seed_rows(spec | dict(cache_control_phase='A1')) == controller.seed_rows(spec | dict(cache_control_phase='A2'))
    assert controller.seed_rows(spec | dict(cache_control_phase='B')) != controller.seed_rows(spec | dict(cache_control_phase='A1'))
