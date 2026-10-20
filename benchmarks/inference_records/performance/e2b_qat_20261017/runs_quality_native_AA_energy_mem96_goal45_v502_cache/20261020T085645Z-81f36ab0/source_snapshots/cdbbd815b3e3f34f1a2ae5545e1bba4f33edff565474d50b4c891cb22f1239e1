"""Read-only useful-query ledger around the native asynchronous scheduler."""
import hashlib
import json
import os
from pathlib import Path
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from inference_adk_flops import coefficients, key_pairs


WORK = Path('/kaggle/working/step_work')


class ObservedScheduler(AsyncScheduler):
    def __init__(self, vllm_config, *args, **kwargs):
        super().__init__(vllm_config, *args, **kwargs)
        parallel = vllm_config.parallel_config
        if (vllm_config.speculative_config is not None
                or not vllm_config.scheduler_config.async_scheduling
                or vllm_config.cache_config.kv_sharing_fast_prefill
                or (parallel.tensor_parallel_size, parallel.pipeline_parallel_size) != (1, 1)
                or vllm_config.model_config.max_model_len != 32768):
            raise ValueError('Step ledger requires native32K,TP1/PP1,no speculation or fast-prefill skipping')
        checkpoint = Path(vllm_config.model_config.model) / 'config.json'
        checkpoint_bytes = checkpoint.read_bytes()
        self._work_ledger = coefficients(json.loads(checkpoint_bytes))
        attention = {}
        for row in self._work_ledger['attention']:
            attention[row['window']] = attention.get(row['window'], 0) + row['flops_per_pair']
        self._work_attention = list(attention.items())
        if self._work_ledger['model_type'] != 'gemma4_text':
            raise ValueError('Step ledger requires the pinned Gemma4 architecture')
        WORK.mkdir(parents=True, exist_ok=True)
        self._work_log = (WORK / f'rank{parallel.data_parallel_index}-{os.getpid()}.jsonl').open('w', buffering=1)
        self._work_pending = {}
        self._work_log.write(json.dumps(dict(type='metadata', rank=parallel.data_parallel_index,
            ledger=self._work_ledger, async_scheduling=True,
            checkpoint_config_sha256=hashlib.sha256(checkpoint_bytes).hexdigest(),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())) + '\n')

    def _update_after_schedule(self, scheduler_output):
        output = scheduler_output
        # Native scheduling has already resolved prefix hits. Capture logical
        # positions before the original method advances them; never count pads.
        started = time.monotonic_ns()
        requests = {rid: (self.requests[rid].num_computed_tokens,
                          self.requests[rid].num_computed_tokens + count,
                          self.requests[rid].num_prompt_tokens,
                          self.requests[rid].num_preemptions)
                    for rid, count in output.num_scheduled_tokens.items()}
        result = super()._update_after_schedule(output)
        if requests:
            self._work_pending[id(output)] = started, requests
        return result

    def update_from_output(self, scheduler_output, model_runner_output):
        output, model_output = scheduler_output, model_runner_output
        # The native contract says GPU writes have completed at this entry.
        finished = time.monotonic_ns()
        pending = self._work_pending.pop(id(output), None)
        if pending:
            started, requests = pending
            queries = prefill = samples = flops = discarded = 0
            invalid = []
            ledger = self._work_ledger
            for rid, (begin, end, prompt, preemptions) in requests.items():
                if rid not in self.requests:
                    discarded += end - begin  # Cancelled/finished before this update.
                    continue
                if not 0 <= begin < end <= 32768 or preemptions:
                    invalid.append(rid)
                    continue
                index = model_output.req_id_to_index.get(rid)
                if index is None:
                    invalid.append(rid)
                    continue
                sampled = len(model_output.sampled_token_ids[index]) if model_output.sampled_token_ids else 0
                if sampled > 1:
                    invalid.append(rid)
                    continue
                count = end - begin
                queries += count
                prefill += max(0, min(end, prompt) - begin)
                samples += sampled
                flops += count * ledger['projections_per_query'] + sampled * ledger['head_per_sample']
                flops += sum(coefficient * key_pairs(begin, end, window)
                             for window, coefficient in self._work_attention)
            self._work_log.write(json.dumps(dict(type='step', start_ns=started, end_ns=finished,
                queries=queries, uncached_prefill_tokens=prefill, sampled_tokens=samples,
                useful_matrix_flops=flops, discarded_queries=discarded,
                invalid_requests=invalid, requests=len(requests))) + '\n')
        return super().update_from_output(output, model_output)
