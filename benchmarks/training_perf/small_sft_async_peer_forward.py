"""Serve frozen peer MLP forwards on one stream, flushing before backward."""
import inspect

try:
    from . import small_sft_selective_schedule as current
except ImportError:
    import small_sft_selective_schedule as current


def transport(original, layers, shared):
    class PeerMLP(original):
        def __init__(self, *args):
            super().__init__(*args)
            self.service = self.owner = None
            self.next_layer = self.flushes = self.owner_fences = 0

        def forward(self, module, x, run):
            if self.source:
                return super().forward(module, x, run)
            cuda = self.torch.cuda
            owner = cuda.current_stream()
            if self.service is None:
                self.service, self.owner = cuda.Stream(), owner
            assert owner == self.owner and layers[module] == self.next_layer
            if self.next_layer == 0:
                # Includes the previous backward's reuse of outbound storage.
                self.service.wait_stream(owner)
                self.owner_fences += 1
            shared['owner'] = owner
            own_calls = 0

            def at_owner(token, inputs):
                nonlocal own_calls
                if inputs is x:
                    own_calls += 1
                    with cuda.stream(owner):
                        return run(token, inputs)
                return run(token, inputs)

            # Keep all original bank, receive, own/peer order and send methods.
            # Only the own call switches back to the caller's stream.
            with cuda.stream(self.service):
                result = super().forward(module, x, at_owner)
            assert own_calls == 1
            self.inputs[module].record_stream(owner)
            self.next_layer += 1
            if self.next_layer == len(module.config.layer_types):
                # Every peer send and reconstruction producer precedes backward
                # and DDP collectives. Intermediate own layers need no peer wait.
                owner.wait_stream(self.service)
                self.next_layer = 0
                self.flushes += 1
            return result

        def backward(self, *args):
            assert self.next_layer == 0
            return super().backward(*args)

        def receipt(self):
            result = super().receipt()
            assert self.next_layer == 0
            result['async_peer_forward'] = dict(
                enabled=not self.source, completed_forwards=self.flushes,
                prior_owner_fences=self.owner_fences, pending_layers=self.next_layer,
                scope='One serial receiver service stream; source and all backward methods unchanged. Final forward flush precedes backward/DDP; persistent input/outbound banks retained.')
            return result
    return PeerMLP


def build():
    parent = current.build()
    shared = parent.async_peer_state = dict(owner=None, encoded_stream_records=0)
    native_save = parent.ForwardCache.save_active

    def save(cache, gate, up):
        native_save(cache, gate, up)
        entry = cache.entries.get(cache.active)
        if shared['owner'] is not None and entry is not None:
            # Encoded tensors can be produced on service and consumed/freed on
            # owner during the unchanged VJP. Preserve both stream lifetimes.
            for packed in entry[1]:
                for tensor in packed[:2]:
                    tensor.record_stream(shared['owner'])
                    shared['encoded_stream_records'] += 1
    parent.ForwardCache.save_active = save
    original_load = parent.load

    def selected(path, name):
        bank = original_load(path, name)
        if path.name == 'small_sft_util50_bank12_binding.py':
            original_bank_load = bank.original_load

            def bank_load(path, name):
                core = original_bank_load(path, name)
                if path.name == 'small_sft_util50_peer_bank.py':
                    core.PeerMLP = transport(core.PeerMLP, parent.schedule_layers, shared)
                return core
            bank.original_load = bank_load
        return bank
    parent.load = selected
    return parent


# Reuse the exact weak layer-index registration and constructor restoration.
scope = {**vars(current), 'build': build}
exec(compile(inspect.getsource(current.binding.__wrapped__), __file__+':binding', 'exec'), scope)
binding = scope['binding']
