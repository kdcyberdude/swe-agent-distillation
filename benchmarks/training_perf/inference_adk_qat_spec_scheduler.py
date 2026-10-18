"""Opt-in GPU-ngram ledger using post-stop tokens and committed target positions.

Native async positions include two steps' optimistic drafts. A separate cursor
advances only when their outputs arrive, excluding rejected/unused queries.
The original non-speculative observer and its guards remain unchanged.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from inference_adk_flops import coefficients, key_pairs


WORK = Path(os.environ.get('VLLM_QAT_SPEC_WORK', '/kaggle/working/step_work'))
CONFIG_SHA = 'd1b2018bd9bd9459ce40b2998c0e32ab7df693053520cfbcdcf47a93cd4410d7'
NATIVE_HASHES = {
    'core/sched/async_scheduler.py': 'e586a0ef3c6778be56a93e7f9bb712d4de9de6e7d7fe7e3e1d51dae83ecfc508',
    'core/sched/scheduler.py': 'c1db45f3bbad3a875dd8638331b8870c4380ac1ab4734265ba5c863833a82884',
    'outputs.py': '65ab7698bbdea1d53502ef8df3689bec860521ab6e2fab3c7bff63151be039b1',
}


def validate_native():
    root = Path(inspect.getfile(AsyncScheduler)).parents[2]
    if any(hashlib.sha256((root / name).read_bytes()).hexdigest() != digest
           for name, digest in NATIVE_HASHES.items()):
        raise ValueError('Native speculative position/stop contract changed')


def committed_queries(cursor, prompt, scheduled_begin, scheduled, emitted):
    """Return useful prefill/query counts, conditional on a valid native output."""
    if not (0 <= cursor < 32768 and cursor <= scheduled_begin < 32768
            and scheduled > 0 and 0 <= emitted <= scheduled):
        raise ValueError('Invalid scheduled or committed target positions')
    prefill = min(scheduled, max(0, prompt - scheduled_begin))
    if prefill:
        if cursor != scheduled_begin:
            raise ValueError('Unreconciled prefill cursor')
        complete = cursor + prefill == prompt
        if (complete and not emitted) or (not complete and emitted):
            raise ValueError('Prefill/sample boundary differs from native contract')
        queries = prefill + (emitted - 1 if complete else 0)
    else:
        if cursor < prompt or not emitted:
            raise ValueError('Decode has no committed target output')
        queries = emitted
    if queries > scheduled or cursor + queries > 32768:
        raise ValueError('Useful target queries exceed scheduled work or context')
    return prefill, queries


class SpecObservedScheduler(AsyncScheduler):
    def __init__(self, vllm_config, *args, **kwargs):
        validate_native()
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        if (spec is None or spec.method != 'ngram_gpu' or spec.num_speculative_tokens not in (1, 4)
                or not vllm_config.scheduler_config.async_scheduling
                or vllm_config.use_v2_model_runner
                or vllm_config.cache_config.kv_sharing_fast_prefill
                or vllm_config.kv_transfer_config is not None
                or vllm_config.ec_transfer_config is not None
                or (parallel.tensor_parallel_size, parallel.pipeline_parallel_size) != (1, 1)
                or vllm_config.model_config.max_model_len != 32768):
            raise ValueError('Spec ledger requires native32K/TP1/PP1/async/V1/GPU-ngram1/4')
        raw = (Path(vllm_config.model_config.model) / 'config.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != CONFIG_SHA:
            raise ValueError('Original Gemma4 QAT config changed')
        super().__init__(vllm_config, *args, **kwargs)
        self._spec_ledger = coefficients(json.loads(raw))
        attention = {}
        for row in self._spec_ledger['attention']:
            attention[row['window']] = attention.get(row['window'], 0) + row['flops_per_pair']
        self._spec_attention = list(attention.items())
        self._spec_pending = {}
        self._spec_cursors = {}
        WORK.mkdir(parents=True, exist_ok=True)
        self._spec_log = (WORK / f'rank{parallel.data_parallel_index}-{os.getpid()}.jsonl').open('w', buffering=1)
        self._spec_log.write(json.dumps(dict(type='metadata', rank=parallel.data_parallel_index,
            ledger=self._spec_ledger, async_scheduling=True, speculation=f'ngram_gpu{spec.num_speculative_tokens}',
            checkpoint_config_sha256=CONFIG_SHA, native_sources=NATIVE_HASHES,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())) + '\n')

    def _update_after_schedule(self, scheduler_output):
        started = time.monotonic_ns()
        rows = {}
        for rid, count in scheduler_output.num_scheduled_tokens.items():
            request = self.requests[rid]
            begin, prompt = request.num_computed_tokens, request.num_prompt_tokens
            state = self._spec_cursors.get(rid)
            if state is None or state['request'] is not request:
                state = dict(request=request, cursor=begin, cached=begin, prompt=prompt,
                             prefill=0, queries=0, samples=0, flops=0, invalid=begin >= prompt)
                self._spec_cursors[rid] = state
            rows[rid] = (request, state, begin, count, request.num_preemptions)
        result = super()._update_after_schedule(scheduler_output)
        if rows:
            self._spec_pending[id(scheduler_output)] = started, rows
        return result

    def update_from_output(self, scheduler_output, model_runner_output):
        finished = time.monotonic_ns()
        ordered = next(iter(self._spec_pending), None) == id(scheduler_output)
        pending = self._spec_pending.pop(id(scheduler_output), None)
        # Snapshot cancellation/staleness before native processing removes finished
        # requests or drains stale counters. The native method is called once.
        valid, cancelled = {}, {}
        if pending:
            for rid, (request, state, begin, count, preemptions) in pending[1].items():
                cancelled[rid] = self.requests.get(rid) is not request or request.is_finished()
                valid[rid] = (ordered and not cancelled[rid]
                    and not preemptions and not request.num_preemptions
                    and not request.num_stale_output_tokens
                    and not request.use_structured_output and not request.resumable
                    and request.pooling_params is None
                    and rid in model_runner_output.req_id_to_index)
        result = super().update_from_output(scheduler_output, model_runner_output)
        if not pending:
            return result
        emitted = {out.request_id: out for batch in result.values() for out in batch.outputs}
        started, rows = pending
        queries = prefill = samples = flops = nonuseful = adjustments = 0
        invalid, completed = [], []
        ledger = self._spec_ledger
        for rid, (request, state, begin, count, _) in rows.items():
            out = emitted.get(rid)
            n = len(out.new_token_ids) if out is not None else 0
            if not valid[rid] or state['invalid'] or request.status.name == 'FINISHED_ERROR':
                nonuseful += count
                state['invalid'] = True
                if not cancelled[rid]:
                    invalid.append(rid)
                if (self._spec_cursors.get(rid) is state
                        and (self.requests.get(rid) is not request or request.is_finished())):
                    del self._spec_cursors[rid]
                continue
            try:
                p, q = committed_queries(state['cursor'], state['prompt'], begin, count, n)
            except ValueError:
                nonuseful += count
                state['invalid'] = True
                invalid.append(rid)
                continue
            cursor = state['cursor']
            adjustments += int(begin != cursor)
            work = q * ledger['projections_per_query'] + n * ledger['head_per_sample']
            work += sum(coefficient * key_pairs(cursor, cursor + q, window)
                        for window, coefficient in self._spec_attention)
            state['cursor'] += q
            state['prefill'] += p
            state['queries'] += q
            state['samples'] += n
            state['flops'] += work
            queries += q
            prefill += p
            samples += n
            flops += work
            nonuseful += count - q
            if out is not None and out.finish_reason is not None:
                completed.append(dict(request_id=rid, cached_tokens=state['cached'],
                    prompt_tokens=state['prompt'], computed_prompt_tokens=state['prefill'],
                    generated_tokens=state['samples'], queries=state['queries'],
                    final_cursor=state['cursor'], useful_matrix_flops=state['flops']))
                if self._spec_cursors.get(rid) is state:
                    del self._spec_cursors[rid]
        # These uncredited scheduled slots include padding/invalid/unused work;
        # they are not a measurement of physically executed rejected GPU work.
        self._spec_log.write(json.dumps(dict(type='step', start_ns=started, end_ns=finished,
            queries=queries, uncached_prefill_tokens=prefill, sampled_tokens=samples,
            useful_matrix_flops=flops, non_useful_scheduled_queries=nonuseful,
            optimistic_position_adjustments=adjustments, invalid_requests=invalid,
            requests=len(rows), completed_requests=completed)) + '\n')
        return result
