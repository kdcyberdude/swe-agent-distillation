"""Hide receiver MLP work in the measured waits around global attention."""
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from weakref import WeakKeyDictionary

try:
    from . import small_sft_zero_reconstruction_binding as current
except ImportError:
    import small_sft_zero_reconstruction_binding as current

HERE = Path(__file__).resolve().parent


def rewrite_transport(source):
    edits = [
        ('''        own = run(module, x)
        receive.wait()
        peer = peer.detach().requires_grad_(True)
        tail = run(module, peer)
        send, payload = self.send(tail);send.wait()
''', '''        own_first = _own_first(module, 'forward')
        own = run(module, x) if own_first else None
        receive.wait()
        peer = peer.detach().requires_grad_(True)
        tail = run(module, peer)
        send, payload = self.send(tail)
        if not own_first:own = run(module, x)
        send.wait()
'''),
        ('''        own = run(module, x, incoming)
        receive.wait()
        dx = run(module, peer, gradient)
        send, payload = self.send(dx);send.wait()
''', '''        own_first = _own_first(module, 'backward')
        own = run(module, x, incoming) if own_first else None
        receive.wait()
        dx = run(module, peer, gradient)
        send, payload = self.send(dx)
        if not own_first:own = run(module, x, incoming)
        send.wait()
'''),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact qualified peer transport required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Selective transport source inverse failed')
    return changed


def build():
    parent = current.build()
    layers = WeakKeyDictionary()
    stats = dict(cache_matches=0, cache_reorders=0, initialized_layers=[],
                 own_first_forward_layers=[], own_first_backward_layers=[], constructor_restored=False)
    parent.schedule_layers, parent.schedule_state = layers, stats
    native_vjp = parent.ForwardCache.vjp_parts

    def vjp(cache, torch, fast, module, inputs, incoming, chunk):
        if module in cache.modules:
            frames = cache.pending[module]
            matches = [frame for frame in frames if frame[1] == tuple(inputs.shape) and frame[2] == chunk]
            # Receiver own length is strictly greater than its peer slice;
            # source has one invocation. Checkpoint replay may change storage.
            if len(matches) != 1:
                raise RuntimeError('Missing or ambiguous full MLP invocation')
            frame = matches[0]
            stats['cache_matches'] += 1
            stats['cache_reorders'] += frames[0] is not frame
            frames.remove(frame)
            frames.appendleft(frame)
        return native_vjp(cache, torch, fast, module, inputs, incoming, chunk)
    parent.ForwardCache.vjp_parts = vjp

    def own_first(module, direction):
        layer = layers[module]
        kinds = module.config.layer_types
        index = layer if direction == 'forward' else layer + 1
        selected = index < len(kinds) and kinds[index] == 'full_attention'
        if selected:
            stats['own_first_'+direction+'_layers'].append(layer)
        return selected

    transport_path = HERE/'research/small_sft_util50_peer_mlp.py'
    modified = ModuleType('selective_transport_methods')
    modified.__dict__.update(__file__=str(transport_path), _own_first=own_first)
    exec(compile(rewrite_transport(transport_path.read_text()), __file__+':transport', 'exec'), modified.__dict__)
    original_load = parent.load

    def selected(path, name):
        bank = original_load(path, name)
        if path.name == 'small_sft_util50_bank12_binding.py':
            original_bank_load = bank.original_load

            def bank_load(path, name):
                core = original_bank_load(path, name)
                if path.name == 'small_sft_util50_peer_bank.py':
                    core.parent.PeerMLP.forward = modified.PeerMLP.forward
                    core.parent.PeerMLP.backward = modified.PeerMLP.backward
                return core
            bank.original_load = bank_load
        return bank
    parent.load = selected
    return parent


@contextmanager
def binding(torch, gemma, **kwargs):
    if kwargs.get('resident') is not True:
        raise ValueError('Explicit fixed resident-cache composition required')
    parent = build()
    original = gemma.Gemma4TextMLP.__init__

    def initialize(module, config, layer_idx):
        original(module, config, layer_idx)
        parent.schedule_layers[module] = layer_idx
        parent.schedule_state['initialized_layers'].append(layer_idx)
    gemma.Gemma4TextMLP.__init__ = initialize
    try:
        with parent.binding(torch, gemma, **kwargs) as state:
            yield state
            state['selective_schedule'] = parent.schedule_state
    finally:
        if gemma.Gemma4TextMLP.__init__ is not initialize:
            raise RuntimeError('Owned MLP constructor binding changed')
        gemma.Gemma4TextMLP.__init__ = original
        parent.schedule_state['constructor_restored'] = True
