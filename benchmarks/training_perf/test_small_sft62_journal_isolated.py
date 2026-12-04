import json

import pytest

from small_sft62_journal_isolated import pause_backend


class FakeAPI:
    def __init__(self):
        self.calls=[]
        self.current=dict(id=10,type='comfyui_selfstart',GPU_ID='6',enabled=True,status='running')

    def backend(self):
        self.calls.append('read')
        return dict(self.current)

    def toggle(self,enabled):
        self.calls.append(('toggle',enabled))
        self.current.update(enabled=enabled,status='running' if enabled else 'disabled')

    def wait_running(self):
        assert self.current['enabled'] and self.current['status']=='running'
        return dict(self.current)


def test_missing_permission_performs_no_service_operation(tmp_path):
    api=FakeAPI()
    with pytest.raises(PermissionError):
        with pause_backend(api,tmp_path,approved=False):pytest.fail('Unauthorized entry')
    assert not api.calls and not list(tmp_path.iterdir())


def test_only_enabled_backend10_on_GPU6_is_authorized(tmp_path):
    api=FakeAPI();api.current['GPU_ID']='0'
    with pytest.raises(ValueError):
        with pause_backend(api,tmp_path,approved=True):pytest.fail('Wrong backend entry')
    assert api.calls==['read']


def test_normal_measurement_restores_only_the_original_backend(tmp_path):
    api=FakeAPI()
    with pause_backend(api,tmp_path,approved=True):
        assert api.current['enabled'] is False
    assert api.calls==['read',('toggle',False),'read',('toggle',True)]
    proof=json.loads((tmp_path/'backend-isolation.json').read_text())
    assert proof['restored'] and proof['phase']=='restored' and proof['after']==proof['before']


def test_training_failure_restores_backend_and_keeps_original_error(tmp_path):
    api=FakeAPI();error=RuntimeError('actual training failure')
    with pytest.raises(RuntimeError) as caught:
        with pause_backend(api,tmp_path,approved=True):raise error
    assert caught.value is error and api.current['enabled']
    assert json.loads((tmp_path/'backend-isolation.json').read_text())['restored']


def test_disable_response_failure_still_restores_original_enabled_state(tmp_path):
    class LostResponse(FakeAPI):
        def toggle(self,enabled):
            super().toggle(enabled)
            if not enabled:raise TimeoutError('Disable applied but response lost')
    api=LostResponse()
    with pytest.raises(TimeoutError):
        with pause_backend(api,tmp_path,approved=True):pytest.fail('Failed disable entry')
    assert api.current['enabled'] and api.calls[-1]==('toggle',True)
