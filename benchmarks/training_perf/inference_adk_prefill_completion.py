"""Conservative useful-prefill credit from native model-step completion bounds.

Credit only original prompt positions, once, after the native model future is
ready. Decode/head/async extra queries receive no credit. No GPU clock mapping
or assumption of uniform work inside a boundary-crossing step is required.
"""
from inference_adk_flops import key_pairs


class PrefillCompletion:
    def __init__(self):
        self.prompts = {}
        self.positions = {}
        self.pending = {}
        self.sequence = 0

    def scheduled(self, output, before_ns, phase):
        if output.preempted_req_ids or output.scheduled_spec_decode_tokens or output.scheduled_encoder_inputs:
            raise ValueError('Require unpreempted non-speculative text-only work')
        counts = output.num_scheduled_tokens
        if output.total_num_scheduled_tokens != sum(counts.values()):
            raise ValueError('Native scheduled token totals disagree')
        if not counts:
            return
        if len(counts) != 1 or not 0 < output.total_num_scheduled_tokens <= 1024:
            raise ValueError('Require the qualified singleton native1K cap')
        starts = {}
        for request in output.scheduled_new_reqs:
            key = request.req_id
            if key in self.prompts or not request.prompt_token_ids or request.num_computed_tokens != 0:
                raise ValueError('Require unique uncached original token prompts')
            self.prompts[key] = len(request.prompt_token_ids)
            self.positions[key] = 0
            starts[key] = request.num_computed_tokens
        cached = output.scheduled_cached_reqs
        if cached.resumed_req_ids or len(cached.req_ids) != len(cached.num_computed_tokens):
            raise ValueError('Require unchanged non-resumed native cached-request metadata')
        for key, start in zip(cached.req_ids, cached.num_computed_tokens, strict=True):
            if key in starts:
                raise ValueError('Duplicate request metadata')
            starts[key] = start
        queries = []
        for key, count in counts.items():
            if key not in self.prompts or key not in starts or starts[key] < 0:
                raise ValueError('Missing original prompt or query-position witness')
            begin = min(starts[key], self.prompts[key])
            end = min(starts[key]+count, self.prompts[key])
            if begin != self.positions[key]:
                raise ValueError('Repeated, missing or cached useful-prefill positions')
            self.positions[key] = end
            queries.append(dict(request_id=key, prompt_tokens=self.prompts[key], begin=begin, end=end))
        key = id(output)
        if key in self.pending:
            raise ValueError('Model step already pending')
        self.sequence += 1
        self.pending[key] = dict(sequence=self.sequence, phase=phase, before_ns=before_ns,
                                 scheduled_tokens=output.total_num_scheduled_tokens, queries=queries)

    def completed(self, output, ready_ns):
        if not output.num_scheduled_tokens:
            return None
        row = self.pending.pop(id(output))
        if ready_ns < row['before_ns']:
            raise ValueError('Completion precedes scheduling')
        return row | dict(ready_ns=ready_ns)


def prefill_flops(ledger, queries):
    if ledger['model_type'] != 'gemma4_text':
        raise ValueError('This conservative prefill ledger is qualified only for Gemma4')
    return sum((r['end']-r['begin'])*ledger['projections_per_query'] + sum(
        a['flops_per_pair']*key_pairs(r['begin'], r['end'], a['window']) for a in ledger['attention'])
        for r in queries)


def window_bounds(rows, ledger, start_ns, end_ns):
    if end_ns <= start_ns:
        raise ValueError('Require a positive fixed wall interval')
    seen = set(); lower = upper = 0; contained = crossing = 0
    for row in rows:
        if row['sequence'] in seen or row['ready_ns'] < row['before_ns']:
            raise ValueError('Duplicate step or invalid completion bounds')
        seen.add(row['sequence'])
        work = prefill_flops(ledger, row['queries'])
        if row['ready_ns'] <= start_ns or row['before_ns'] >= end_ns:
            continue
        upper += work
        if row['before_ns'] >= start_ns and row['ready_ns'] <= end_ns:
            lower += work; contained += 1
        else:
            crossing += 1
    return dict(prefill_FLOPs_lower=lower, prefill_FLOPs_upper=upper,
                contained_model_steps=contained, boundary_model_steps=crossing,
                wall_seconds=(end_ns-start_ns)/1e9,
                scope='Original uncached prompt matrix work only; decode/head excluded. '
                      'Whole contained steps earn lower credit; all overlapping steps bound prefill above.')
