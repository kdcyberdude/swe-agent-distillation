"""Observe the native V2 target/head/proposer stream without per-step waits."""
from functools import wraps


class PhaseObserver:
    def __init__(self, runner, event_factory, on_batch=None):
        self.runner, self.event_factory, self.on_batch = runner, event_factory, on_batch
        self.frames, self.patches, self.active = [], [], None

    def mark(self, name):
        if self.active is not None:
            event = self.event_factory()
            event.record()
            self.active['events'][name] = event

    def patch(self, owner, name, wrapper):
        native = getattr(owner, name)
        previous = owner.__dict__.get(name)
        present = name in owner.__dict__
        self.patches.append((owner, name, present, previous))
        setattr(owner, name, wrapper(native))

    def install(self):
        def execute(native):
            @wraps(native)
            def call(scheduled, *args, **kwargs):
                if scheduled.total_num_scheduled_tokens == 0:
                    return native(scheduled, *args, **kwargs)
                self.active = dict(index=len(self.frames), events={}, failed=False)
                self.frames.append(self.active)
                self.mark('execute_begin')
                try:
                    return native(scheduled, *args, **kwargs)
                except BaseException:
                    self.active['failed'] = True
                    raise
                finally:
                    self.mark('execute_end')
            return call

        def batch(native):
            @wraps(native)
            def call(inputs, full_graph):
                if self.active is not None:
                    self.active.update(num_reqs=int(inputs.num_reqs),
                        scheduled_tokens=int(inputs.num_tokens), has_prefill=bool(inputs.has_prefill),
                        num_draft_tokens=int(inputs.num_draft_tokens), target_full_graph=bool(full_graph),
                        scheduled_per_request=inputs.num_scheduled_tokens.tolist(),
                        computed_tokens=inputs.num_computed_tokens_np.tolist())
                    if self.on_batch is not None:
                        self.on_batch(inputs, self.active)
                return native(inputs, full_graph)
            return call

        def forward(native):
            @wraps(native)
            def call(*args, **kwargs):
                self.mark('target_begin')
                return native(*args, **kwargs)
            return call

        def interval(name):
            def wrap(native):
                @wraps(native)
                def call(*args, **kwargs):
                    self.mark(name + '_begin')
                    try:
                        return native(*args, **kwargs)
                    except BaseException:
                        if self.active is not None:
                            self.active['failed'] = True
                        raise
                    finally:
                        self.mark(name + '_end')
                        if name == 'sample':
                            self.active = None
                return call
            return wrap

        def graph(kind):
            def wrap(native):
                @wraps(native)
                def call(num_reqs, skip_attn, descriptor, *args, **kwargs):
                    if self.active is not None:
                        self.active.update(draft_path=kind, draft_graph_mode=str(descriptor.cg_mode),
                            draft_padded_tokens=int(descriptor.num_tokens))
                    return native(num_reqs, skip_attn, descriptor, *args, **kwargs)
                return call
            return wrap

        try:
            self.patch(self.runner, 'execute_model', execute)
            self.patch(self.runner.step_timing, 'record_batch', batch)
            self.patch(self.runner.step_timing, 'forward_start', forward)
            self.patch(self.runner, 'sample_tokens', interval('sample'))
            self.patch(self.runner, 'sample', interval('head'))
            self.patch(self.runner.speculator, 'propose', interval('propose'))
            self.patch(self.runner.speculator, '_fused_multi_step_decode', graph('fused'))
            self.patch(self.runner.speculator, '_multi_step_decode', graph('separate'))
        except BaseException:
            self.restore()
            raise
        return self

    def restore(self):
        for owner, name, present, previous in reversed(self.patches):
            if present:
                setattr(owner, name, previous)
            else:
                delattr(owner, name)
        self.patches.clear()

    def resolve(self):
        rows = []
        for frame in self.frames:
            row = {key: value for key, value in frame.items() if key != 'events'}
            events = frame['events']
            origin = events['execute_begin']
            row['event_ms'] = {name: origin.elapsed_time(event) for name, event in events.items()}
            rows.append(row)
        return rows
