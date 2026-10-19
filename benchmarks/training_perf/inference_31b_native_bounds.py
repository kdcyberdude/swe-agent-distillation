"""Completed-call bounds for native actor windows, without prorating requests."""
import math

from inference_adk_flops import request_flops


def bounds(starts, finishes, ledger, begin, end):
    if not begin < end:
        raise ValueError('Require a positive observation window')
    lower = upper = prefill = generated = completed = 0
    lengths = []; records = []; partial = []; intervals = []
    for key, call in starts.items():
        left = call['model_started_ns']/1e9
        finish = finishes.get(key)
        right = finish['finished_ns']/1e9 if finish else math.inf
        if right <= left:
            raise ValueError('Provider completion precedes its request')
        if left >= end or right <= begin:
            continue
        prompt = call['prompt_tokens']; lengths.append(prompt)
        intervals.append((max(begin, left), min(end, right)))
        maximum = min(call['parameters'].get('max_completion_tokens') or
                      call['parameters'].get('max_tokens') or 16384, 32768-prompt)
        if maximum < 1:
            raise ValueError('Request exceeds the original combined context')
        if finish:
            usage = finish['usage']; n = usage['completion_tokens']
            if usage['prompt_tokens'] != prompt or not 1 <= n <= maximum:
                raise ValueError('Actual usage differs from admitted prompt/output work')
            cached = usage['prompt_tokens_details']['cached_tokens']
            if cached != 0:
                raise ValueError('This cohort requires uncached native work')
            work = request_flops(ledger, prompt, 0, n)['total']
        else:
            n = None; work = request_flops(ledger, prompt, 0, maximum)['total']
        upper += work
        row = dict(key=key, start=left, stop=right if finish else None,
                   prompt_tokens=prompt, generated_tokens=n, useful_FLOPs=work)
        if finish and left >= begin and right <= end:
            lower += work; prefill += prompt; generated += n; completed += 1; records.append(row)
        else:
            partial.append(row)
    union = 0.; previous = begin
    for left, right in sorted(intervals):
        union += max(0., right-max(left, previous)); previous = max(previous, right)
    return dict(useful_FLOPs_lower=lower, useful_FLOPs_upper=upper,
        completed_calls=completed, completed_uncached_prompt_tokens=prefill,
        completed_generated_tokens=generated, completed_generated_lengths=[r['generated_tokens'] for r in records],
        observed_prompt_lengths=lengths, completed_work=records, boundary_or_incomplete_calls=partial,
        provider_interval_union_seconds=union,
        scope='Only wholly contained completed native calls enter lower work and wall token rates. '
              'Crossing calls contribute whole actual finished work or their original context-bounded cap to upper work. '
              'No uniform prorating, fabricated progress, cache/padding or cancelled work credit.')
