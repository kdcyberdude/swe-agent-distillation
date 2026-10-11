"""CPU-only event-status semantics; does not qualify CUDA or observer overhead."""
import hashlib
import importlib.util
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'baseline32k-event-completion-observer-v1.py'
spec = importlib.util.spec_from_file_location('completion_observer', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Status:
    cuda_event = 1

    def __init__(self, *, ready=False, error=False):
        self.ready, self.error, self.queries, self.completed_ns = ready, error, 0, None

    def query(self):
        self.queries += 1
        if self.error:
            raise ValueError('Retained status error')
        if self.ready or self.queries == 2:
            self.completed_ns = time.monotonic_ns()
            return True
        return False


if __name__ == '__main__':
    try:
        module.CompletionObserver()
        raise AssertionError('Default must remain off')
    except ValueError:
        pass
    observer = module.CompletionObserver(enabled=True)
    events = [Status(), Status(ready=True), Status(error=True)]
    for index, event in enumerate(events):
        before = time.monotonic_ns()
        after = time.monotonic_ns()
        observer.submit(event, before_record_ns=before, after_record_ns=after, metadata={'ordinal': index})
    try:
        observer.submit(events[0], before_record_ns=before, after_record_ns=after, metadata={})
        raise AssertionError('Event reuse must be rejected')
    except ValueError:
        pass
    result = observer.close()
    assert result['observer_stopped'] and result['unknown_records'] == 1
    for event, row in zip(events[:2], result['records'][:2]):
        assert row['completion_lower_ns'] <= event.completed_ns <= row['completion_upper_ns']
    assert result['records'][0]['last_not_ready_before_ns'] is not None
    assert result['records'][1]['last_not_ready_before_ns'] is None
    assert result['records'][2]['completion_upper_ns'] is None and result['records'][2]['error']
    proof = dict(passed=True, CPU_semantics_only=True, GPU_calls=0, framework_imports=0,
        actual_GPU_semantics_qualified=False, loaded_overhead_qualified=False,
        checks=['default_off', 'event_reuse_rejected', 'not_ready_success_envelope',
                'first_success_uses_record_lower_bound', 'query_error_unknown', 'bounded_host_cleanup'],
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (SOURCE, Path(__file__).resolve())})
    (HERE/'baseline32k-event-completion-CPUproof-v1.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof))
