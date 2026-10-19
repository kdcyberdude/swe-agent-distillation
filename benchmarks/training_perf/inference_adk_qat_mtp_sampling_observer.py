"""Capture early native sampling inputs without changing returned objects."""
from functools import wraps

MAX_FRAMES = 6


class SamplingObserver:
    def __init__(self, runner, phase, copy_tensor):
        self.runner, self.phase, self.copy_tensor = runner, phase, copy_tensor
        self.records, self.current = [], None

    def tensor(self, name, value):
        self.current['tensors'][name] = self.copy_tensor(value)

    def install(self):
        def sample(native):
            @wraps(native)
            def call(hidden_states, inputs, *args, **kwargs):
                if self.phase.active is None or len(self.records) >= MAX_FRAMES:
                    return native(hidden_states, inputs, *args, **kwargs)
                frame = self.phase.active
                record = dict(index=len(self.records), frame_index=frame['index'],
                    req_ids=list(inputs.req_ids), num_reqs=int(inputs.num_reqs),
                    has_prefill=bool(inputs.has_prefill), num_draft_tokens=int(inputs.num_draft_tokens),
                    computed_tokens=inputs.num_computed_tokens_np.tolist(),
                    scheduled_per_request=inputs.num_scheduled_tokens.tolist(),
                    idx_mapping_cpu=inputs.idx_mapping_np.tolist(),
                    cu_num_logits_cpu=inputs.cu_num_logits_np.tolist(),
                    complete=False, tensors={})
                self.records.append(record)
                self.current = record
                frame['sampling_probe_excluded'] = True
                try:
                    states = self.runner.sampler.sampling_states
                    record['sampling_CPU'] = {name: getattr(states, name).np.tolist()
                        for name in ('seeds', 'temperature', 'top_p', 'top_k', 'min_p')}
                    for name in ('seeds', 'temperature', 'top_p', 'top_k', 'min_p'):
                        self.tensor('sampling.' + name, getattr(states, name).gpu)
                    for name in ('idx_mapping', 'expanded_idx_mapping', 'expanded_local_pos',
                                 'positions', 'input_ids', 'logits_indices', 'cu_num_logits', 'query_start_loc'):
                        self.tensor('input.' + name, getattr(inputs, name))
                    self.tensor('request.computed_tokens', self.runner.req_states.num_computed_tokens.gpu)
                    if inputs.num_draft_tokens and self.runner.speculator.draft_logits is not None:
                        self.tensor('draft_logits', self.runner.speculator.draft_logits)
                    result = native(hidden_states, inputs, *args, **kwargs)
                    output, sampled, rejected = result
                    self.tensor('sampled_token_ids', output.sampled_token_ids)
                    self.tensor('num_sampled', sampled)
                    self.tensor('num_rejected', rejected)
                    record['complete'] = True
                    return result
                finally:
                    self.current = None
            return call

        def logits(native):
            @wraps(native)
            def call(*args, **kwargs):
                result = native(*args, **kwargs)
                if self.current is not None:
                    self.tensor('target_logits', result)
                return result
            return call

        try:
            self.phase.patch(self.runner, 'sample', sample)
            self.phase.patch(self.runner.model, 'compute_logits', logits)
        except BaseException:
            self.phase.restore()
            raise
        return self
