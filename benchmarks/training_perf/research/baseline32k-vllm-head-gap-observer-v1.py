"""Default-off passive original-M2 decode phase observer; stdlib only.

CUDA is supplied by the admitted actor. No added synchronization, tensor copies,
sampling changes or acknowledgement changes. Wall scopes include existing waits.
"""
import hashlib
import json
from pathlib import Path
import statistics
from types import ModuleType

PRIOR = Path(__file__).with_name('grpo31-vllm-megakernel-resume-20261011-scheduler-profile-v1.py')
PRIOR_SHA = '3b64c25aa7a2a94a36af4489fadf3e4ff9ebe474a04fe801c8f03eb61e2d3821'
raw = PRIOR.read_bytes()
if hashlib.sha256(raw).hexdigest() != PRIOR_SHA:
    raise ValueError('Exact original registration and event lifecycle')
prior = ModuleType('_original_decode_event_contract')
exec(compile(raw, str(PRIOR), 'exec'), prior.__dict__)


def distribution(values):
    return dict(count=len(values), sum=sum(values), minimum=min(values),
        median=statistics.median(values), maximum=max(values)) if values else None


class HeadGapProfile(prior.DecodeProfile):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.active = None
        self.stage_events = []
        self.actual_rows = 0
        self.event_objects = 0

    def begin(self, runner, scheduler, batch, descriptor, dummy_run):
        if self.active is not None:
            self.error = 'Previous execute_model interval not closed'
            return None
        if len(self.rows) >= 32 or self.actual_rows + len(batch.req_ids) > 64:
            self.closed = True
            return None
        ticket = super().begin(runner, scheduler, batch, descriptor, dummy_run)
        if ticket is not None:
            self.active = ticket
            self.actual_rows += ticket[2]['rows']
            self.event_objects += 2
            ticket[2]['cpu_intervals'] = []
            ticket[2]['cuda_stages'] = {}
        return ticket

    def complete(self):
        self.active = None

    def cpu_call(self, label, function, *args, byte_count=None, **kwargs):
        ticket = self.active
        if ticket is None:
            return function(*args, **kwargs)
        row = ticket[2]
        before = self.clock()
        succeeded = False
        result_bytes = None
        try:
            result = function(*args, **kwargs)
            succeeded = True
            if isinstance(result, bytes):
                result_bytes = len(result)
            return result
        finally:
            row['cpu_intervals'].append(dict(label=label,
                begin_ms=(before-self.started)*1000,
                end_ms=(self.clock()-self.started)*1000,
                succeeded=succeeded, input_bytes=byte_count, result_bytes=result_bytes))

    def stage_call(self, label, function, *args, **kwargs):
        ticket = self.active
        if ticket is None:
            return function(*args, **kwargs)
        if label not in ('vocabulary_head', 'actual_native_sampler') or label in ticket[2]['cuda_stages']:
            raise ValueError('One original head and sampler stage per decoded batch')
        if self.event_objects + 2 > 192:
            raise ValueError('Hard192 event-object cap')
        start, end = self.cuda.Event(enable_timing=True), self.cuda.Event(enable_timing=True)
        self.event_objects += 2
        stream = ticket[3]
        start.record(stream)
        self.stage_events.append((start, end, ticket[2], label))
        ticket[2]['cuda_stages'][label] = None
        try:
            return self.cpu_call(label, function, *args, **kwargs)
        finally:
            end.record(stream)

    def retire(self):
        pending = list(self.pending)
        result = super().retire()
        for start, end, row, label in self.stage_events:
            if not end.query():
                raise RuntimeError('Existing native completion must join every phase event')
            row['cuda_stages'][label] = float(start.elapsed_time(end))
        gaps = [float(a[1].elapsed_time(b[0])) for a,b in zip(pending,pending[1:])]
        result.update(schema='baseline32k_native_M2_head_gap_events_v1',
            metric='bounded actual decode model/head/sampler stream intervals and nested existing observer wall intervals',
            max_steps=32, max_actual_sampled_rows=64, actual_decode_rows=self.actual_rows,
            max_collection_seconds=30, max_event_objects=192, event_objects=self.event_objects,
            cuda_stream_gaps_ms=gaps, cuda_stream_gap_distribution_ms=distribution(gaps),
            phase_cuda_ms={label:distribution([r['cuda_stages'][label] for r in self.rows
                if label in r['cuda_stages']]) for label in ('vocabulary_head','actual_native_sampler')},
            CPU_interval_scope='nested wall intervals include existing GPU waits/copies; overlapping intervals must not be summed',
            cuda_scope='current native stream and dependencies already joined; no other-stream kernel attribution',
            excludes='prefill, HTTP/export whole-job acknowledgements, tool/reward/learner; durable per-token writes are wall-timed',
            event_overhead_qualified=False, CPU_observer_overhead_qualified=False,
            timing_comparisons_held=True, board_energy=None, useful_MFU=None,
            DRAM_bandwidth=None, PCIe_bandwidth=None, GPU_idle_time=None,
            fullcycle_or_quality_qualified=False)
        if len(json.dumps(result).encode()) > 256*1024:
            raise RuntimeError('Bounded256KiB phase evidence')
        return result


if __name__ == '__main__':
    print('DEFAULT_OFF_NATIVE_M2_HEAD_GAP_OBSERVER')
