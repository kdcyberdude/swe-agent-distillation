"""Bounded original-M2 model-dispatch events, CPU rows and stream gaps.

Imports only stdlib. Root's existing native actor supplies its CUDA module.
Sampling, arithmetic, KV tensors, source files and request stops are unchanged.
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
    raise ValueError('Frozen original request registration/event lifecycle')
prior = ModuleType('_native_M2_decode_profile_control')
exec(compile(raw, str(PRIOR), 'exec'), prior.__dict__)


def distribution(values):
    values = sorted(values)
    return dict(count=len(values), minimum=min(values), median=statistics.median(values),
                p90=values[int(.9*(len(values)-1))], maximum=max(values)) if values else None


class DecodeProfile(prior.DecodeProfile):
    def begin(self, runner, scheduler, batch, descriptor, dummy_run):
        if self.closed or self.error or dummy_run or len(self.rows) >= 64:
            return None
        try:
            now = self.clock()
            if self.started is not None and now-self.started >= 30:
                self.closed = True
                return None
            ids = list(batch.req_ids)
            scheduled = scheduler.num_scheduled_tokens
            if not 1 <= len(ids) <= 2 or any(r not in self.requests for r in ids):
                return None
            counts = [scheduled[r] for r in ids]
            if any(type(n) is not int or n <= 0 for n in counts) or sum(counts) > 1024:
                raise ValueError('Original nonzero <=1024 scheduled tokens')
            positions = [int(runner.req_states.num_computed_tokens_np[
                runner.req_states.req_id_to_index[r]]) for r in ids]
            if any(p < 0 or p+n > 32768 for p,n in zip(positions,counts)):
                raise ValueError('Actual scheduled queries respect combined32K cap')
            prefill = [min(n,max(0,self.requests[r]['prompt_tokens']-p)) for r,p,n in zip(ids,positions,counts)]
            decode = [n-p for n,p in zip(counts,prefill)]
            phase = 'mixed' if sum(prefill) and sum(decode) else ('prefill' if sum(prefill) else 'decode')
            if self.started is None:
                self.started = now
            start, end = self.cuda.Event(enable_timing=True), self.cuda.Event(enable_timing=True)
            row = dict(index=len(self.rows), native_request_ids=ids, positions=positions,
                graph_mode=str(descriptor.cg_mode), rows=len(ids), scheduled_tokens=counts,
                actual_prefill_queries=prefill, actual_decode_queries=decode, phase=phase,
                policy_epoch=self.epoch, host_begin=now, host_end=None, cuda_ms=None)
            self.rows.append(row)
            self.pending.append((start,end,row))
            stream = self.cuda.current_stream()
            start.record(stream)
            return start,end,row,stream
        except Exception as exc:
            self.error = type(exc).__name__ + ': ' + str(exc)[:512]
            return None

    def retire(self):
        pending = list(self.pending)
        result = super().retire()
        gaps = [float(a[1].elapsed_time(b[0])) for a,b in zip(pending,pending[1:])]
        host_gaps = [(b['host_begin']-a['host_end'])*1000 for a,b in zip(self.rows,self.rows[1:])]
        decode_rows = [r for r in self.rows if r['phase']=='decode']
        result.update(schema='baseline32k_native_M2_batch_stream_events_v1',
            excludes='logits/sampler, HTTP/durable ack, tool, reward and learner',
            model_interval_scope='native eager/piecewise/full model forward through KV connector finish, on current joined stream; excludes head/sampler/HTTP/tools/rewards/learner',
            stream_gap_scope='previous forward end to next forward start; may include native head/sampler, copies, waits and CPU dispatch; not measured GPU idleness',
            cuda_stream_gaps_ms=gaps, cuda_stream_gap_distribution_ms=distribution(gaps),
            host_dispatch_gap_distribution_ms=distribution(host_gaps),
            phase_cuda_ms={phase:distribution([r['cuda_ms'] for r in self.rows if r['phase']==phase])
                for phase in ('prefill','decode','mixed')},
            steady_decode_cuda_ms=distribution([r['cuda_ms'] for r in decode_rows[4:]]),
            measured_warmup_decode_steps_excluded=4,
            event_sample_batch_histogram={str(n):sum(r['rows']==n for r in self.rows) for n in (1,2)},
            whole_pair_batch_occupancy_requires_original_committed_sampler_join=True,
            cached_query_savings=None, head_hash_CPU_duration_ms=None, board_energy=None,
            useful_MFU=None, DRAM_bandwidth=None, PCIe_bandwidth=None,
            event_overhead_qualified=False, timing_comparisons_held=True)
        if len(json.dumps(result).encode()) > 256*1024:
            raise RuntimeError('Bounded256KiB profile metadata')
        return result


if __name__ == '__main__':
    print('DEFAULT_OFF_ORIGINAL_NATIVE_M2_BATCH_PROFILE')
