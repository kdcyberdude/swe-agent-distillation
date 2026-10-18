"""Independent receiver backward overlaps peer frozen work; flush before averaging."""
import inspect
from types import FunctionType, SimpleNamespace

try:
    from . import small_sft_async_peer_forward as parent
except ImportError:
    import small_sft_async_peer_forward as parent


def transport(original, layers, shared):
    class PeerMLP(original):
        def __init__(self, *args):
            super().__init__(*args)
            self.service = self.owner = None
            self.next_layer = self.backward_left = 0
            self.forward_submissions = self.flushes = self.owner_fences = self.prefetches = 0

        def forward(self, module, x, run):
            if self.source:
                return super().forward(module, x, run)
            cuda = self.torch.cuda
            owner = cuda.current_stream()
            if self.service is None:
                self.service, self.owner = cuda.Stream(), owner
                shared['service'] = self.service
            assert owner == self.owner and layers[module] == self.next_layer
            if self.next_layer == 0:
                assert self.backward_left == 0
                self.service.wait_stream(owner)
                self.owner_fences += 1
                self.backward_left = len(module.config.layer_types)
            shared['owner'] = owner
            own_calls = 0

            def at_owner(token, inputs):
                nonlocal own_calls
                if inputs is x:
                    own_calls += 1
                    with cuda.stream(owner):
                        return run(token, inputs)
                return run(token, inputs)
            with cuda.stream(self.service):
                result = super().forward(module, x, at_owner)
            assert own_calls == 1
            self.inputs[module].record_stream(owner)
            self.next_layer += 1
            if self.next_layer == len(module.config.layer_types):
                self.next_layer = 0
                self.forward_submissions += 1
            return result

        def backward(self, module, x, incoming, run):
            if self.source:
                return super().backward(module, x, incoming, run)
            cuda, owner = self.torch.cuda, self.owner
            assert cuda.current_stream() == owner and self.next_layer == 0
            assert self.forward_submissions == self.flushes+1
            assert layers[module] == self.backward_left-1
            owned = []

            def own():
                if not owned:
                    with cuda.stream(owner):
                        owned.append(run(module, x, incoming))
                return owned[0]

            def at_owner(token, inputs, gradient):
                if inputs is x:
                    return own()
                if not owned:
                    # Enqueue own work before any peer path could wait on data.
                    own()
                    self.prefetches += 1
                return run(token, inputs, gradient)
            with cuda.stream(self.service):
                result = super().backward(module, x, incoming, at_owner)
            assert len(owned) == 1 and result is owned[0]
            self.backward_left -= 1
            if self.backward_left == 0:
                owner.wait_stream(self.service)
                self.flushes += 1
            return result

        def receipt(self):
            result = super().receipt()
            assert self.next_layer == self.backward_left == 0
            assert self.forward_submissions == self.flushes == self.owner_fences
            result['peer_pipeline'] = dict(
                enabled=not self.source, completed_forwards=self.forward_submissions,
                completed_backwards=self.flushes, prior_owner_fences=self.owner_fences,
                forward_owner_fences=0, backward_owner_fences=self.flushes,
                backward_owner_prefetches=self.prefetches,
                dense_peer_wide_calls=shared['dense_peer_wide_calls'], pending_layers=0,
                scope='Original source/packets and frozen VJPs. One receiver service stream; own backward first, final backward flush before explicit original-world averaging.')
            return result
    return PeerMLP


def build():
    build_private = FunctionType(parent.build.__code__, {**parent.build.__globals__, 'transport': transport})
    private = build_private()
    shared = private.async_peer_state
    shared.update(service=None, dense_peer_wide_calls=0)
    configure_native = private._configure_math

    def configure(fast, torch, cache):
        original = SimpleNamespace(input_vjp=fast.input_vjp, product=fast.product, gate=fast.gate)
        fast = configure_native(fast, torch, cache)
        qualified = fast.input_vjp

        def vjp(t, x, incoming, wg, wu, wd):
            if (wg.shape[0] != 12288 or shared['service'] is None
                    or t.cuda.current_stream() != shared['service']):
                return qualified(t, x, incoming, wg, wu, wd)
            # nonzero() in sparse replay would block Python on remote data.
            # Only excluded gate/up replay changes; all three VJP GEMMs remain.
            actual = original.input_vjp(t, x, incoming, wg, wu, wd)
            shared['dense_peer_wide_calls'] += 1
            if cache.verifier is not None:
                mlp = SimpleNamespace(**{name: SimpleNamespace(weight=w) for name,w in
                    zip(('gate_proj','up_proj','down_proj'), (wg,wu,wd))})
                cache.verifier(mlp, x, incoming, actual, original)
            return actual
        fast.input_vjp = vjp
        return fast
    private._configure_math = configure
    return private


scope = {**vars(parent.current), 'build': build}
exec(compile(inspect.getsource(parent.current.binding.__wrapped__), __file__+':binding', 'exec'), scope)
binding = scope['binding']
