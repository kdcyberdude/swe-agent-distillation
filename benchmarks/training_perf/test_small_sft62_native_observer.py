"""CPU state-machine proof for native witnesses joining the original ledger."""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from small_sft62_native_observer import completion_class, install_controller


class Backend:
    def __init__(self, interval, maximum):
        self.values = []
        self.closed = False
    def add(self, handle, before, after):
        self.values.append([before,0,0,0,0,0,0,0,0])
        return len(self.values)-1
    def snapshot(self, indices):
        return [self.values[i] for i in indices]
    def completed(self, indices):
        return [(i,self.values[i]) for i in indices if self.values[i][1] or self.values[i][8]]
    def close(self, drain):
        self.closed = True


def create():
    return completion_class(SimpleNamespace(Watch=Backend))(enabled=True)


def submit(observer, handle=123):
    event = SimpleNamespace(cuda_event=handle)
    now = time.monotonic_ns()-100000
    observer.submit(event, before_record_ns=now, after_record_ns=now+1,
        metadata=dict(record_id='actual', marker='first', gpu=2, stream=99, generation=1))
    return event, now


def test_not_ready_and_success_preserve_all_query_witnesses():
    observer = create()
    event, now = submit(observer)
    observer.backend.values[0] = [now+10,0,now+10,now+10,now+11,0,1,1,0]
    observer.refresh_active(include_pending=True)
    assert observer.rows[0]['completion_lower_ns'] == now+10
    assert observer.rows[0]['completion_upper_ns'] is None
    assert event.count == event.not_ready_count == 1
    assert observer._live_indices == [0]
    observer.backend.values[0] = [now+10,now+31,now+10,now+30,now+31,20,2,1,0]
    observer.refresh_active()
    row = observer.rows[0]
    assert row['completion_lower_ns'] == now+10 and row['completion_upper_ns'] == now+31
    assert row['last_not_ready_before_ns'] == now+10
    assert event.first_before_ns == now+10 and event.last_after_ns == now+31
    assert event.count == 2 and event.not_ready_count == 1 and event.maximum_gap_ns == 20
    assert observer._live_indices == []
    assert observer._submitted_rows[id(event)] is row
    receipt = observer.close()
    assert receipt['observer_stopped'] and receipt['unknown_records'] == 0
    assert receipt['added_CUDA_fences'] == 0 and not receipt['device_timestamp_conversion']
    assert observer.stopped.is_set() and observer.backend.closed
    assert observer.events == [event] and len(observer.rows) == 1


def test_query_error_is_retained_and_not_falsely_completed():
    observer = create()
    event, now = submit(observer)
    observer.backend.values[0] = [now,0,now+10,now+10,now+11,0,1,0,400]
    observer.refresh_active()
    assert observer.rows[0]['error'] and event.error
    assert observer.rows[0]['completion_upper_ns'] is None
    assert observer.close()['unknown_records'] == 1


def test_no_query_yet_remains_unknown_after_close():
    observer = create()
    event, _ = submit(observer)
    result = observer.close()
    assert result['unknown_records'] == 1 and event.count == 0


def test_duplicate_proxy_and_stopped_submission_are_rejected():
    observer = create()
    event, before = submit(observer)
    with pytest.raises(ValueError):
        observer.submit(event, before_record_ns=before, after_record_ns=before+1, metadata={})
    observer.close()
    with pytest.raises(ValueError):
        observer.submit(SimpleNamespace(cuda_event=999), before_record_ns=before,
            after_record_ns=before+1, metadata={})


@pytest.mark.parametrize('arguments', ({},dict(enabled=True,interval_seconds=0),
    dict(enabled=True,maximum_events=65537)))
def test_explicit_enable_and_original_capacity_bounds(arguments):
    with pytest.raises(ValueError):
        completion_class(SimpleNamespace(Watch=Backend))(**arguments)


def test_actual_transformed_ingress_installs_native_backend(tmp_path):
    import importlib.util
    path = Path(__file__).parent/'research/small_sft_util50_projection_2ms_controller.py'
    spec = importlib.util.spec_from_file_location('native_ingress_cpu_proof', path)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    scope = controller.base.Bridge.ingress.__globals__
    module_loader = controller.base.load
    extension_path = tmp_path/'fake-extension.so'
    extension_path.write_bytes(b'CPU fixture, no driver calls')
    install_controller(controller, SimpleNamespace(Watch=Backend), extension_path)
    assert controller.base.load is module_loader
    fine = scope['load'](path.with_name('small_sft20_fine_observer_v2.py'), 'native_actual_fine')
    query = fine.query
    assert query.POLICY['event_query_backend'].startswith('Native thread')
    assert query.Observer.__init__.__globals__['POLICY']['event_query_backend'].startswith('Native thread')
    assert query.POLICY['interval_seconds'] == .002
    assert query.POLICY['maximum_events'] == 65536
    poller = query.core.CompletionObserver(enabled=True)
    assert isinstance(poller.backend, Backend)
    assert poller.close()['observer_stopped']
