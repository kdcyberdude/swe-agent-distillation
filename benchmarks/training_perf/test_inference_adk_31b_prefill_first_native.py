from types import SimpleNamespace as S

import pytest

import inference_adk_31b_prefill_first_native as driver


def test_launch_changes_only_scheduler(monkeypatch):
    def configure(benchmark,*args):
        benchmark.normalize=lambda config,prepared=None:dict(config,vllm_extra_args=['--worker-extension-cls',driver.parent.EXTENSION,
            '--scheduler-cls',driver.parent.parent.pairs.SCHEDULER,'--max-num-scheduled-tokens','1024'])
    monkeypatch.setattr(driver,'CONFIGURE',configure)
    benchmark=S();driver.configure(benchmark,{},None)
    assert benchmark.normalize(dict(port=1))==dict(port=1,vllm_extra_args=['--worker-extension-cls',driver.parent.EXTENSION,
        '--scheduler-cls',driver.SCHEDULER,'--max-num-scheduled-tokens','1024'])


def test_failed_native_gate_restores_private_configure(monkeypatch):
    original=driver.parent.configure
    def failure(*args):
        assert driver.parent.configure is driver.configure
        raise ValueError('Original gate')
    monkeypatch.setattr(driver.parent,'run',failure)
    with pytest.raises(ValueError,match='Original gate'):driver.run(None,{})
    assert driver.parent.configure is original
