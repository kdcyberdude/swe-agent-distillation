"""Held V2 source composition on the complete Ready V4 route; no worker/admission."""
import hashlib
import importlib.util
import inspect
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-gate-up-base-cache-resume-20261010-'
CURRENT = HERE / 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-worker-v4.py'
CURRENT_SHA = 'bc585bb093fcb2146c28e7a6a8a7832a9a14c560a0cd23555e7736a9bc60b645'
OWNER = HERE / 'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py'
OWNER_SHA = '4bea4ce793859ec4dc2722a0f60acbd6d40b52ca2f64fbf5e72d5a68050d4d98'


def load(path, name, digest=None):
    if digest is not None and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Frozen source pin: ' + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


candidate = load(HERE / (PREFIX + 'candidate-v1.py'), 'private_gate_up_actual_input_cache',
                 '32c2176d19168e5c1499fd9925a0fb16704265a436af7141653eadf7b7d77409')
require = candidate.require


def mlp_forward_source(body, change):
    return change(body, (
        ('        for part in inputs.split(TOKEN_CHUNK, dim=-2):',
         '        for ordinal, part in enumerate(inputs.split(TOKEN_CHUNK, dim=-2)):'),
        ('            value = self._original_forward(self, part)',
         '            with self._gate_up_base_cache.chunk(self._gate_up_base_cache.owner.current_layer, ordinal, part.shape[-2]):\n                value = self._original_forward(self, part)'),))


def training_source(source, change):
    return change(source, (
        ('                _layer_shard_phase("forward", repetition, batch_index)',
         '                _gate_up_cache_marker(repetition, batch_index, schedule.hashes[batch_index], int(ids.numel()))\n                _layer_shard_phase("forward", repetition, batch_index)'),
        ('                    loss.backward()\n                torch.cuda.synchronize()',
         '                    loss.backward()\n                torch.cuda.synchronize()\n                _gate_up_cache_terminal(repetition, batch_index)'),))


def build_route(plan, output):
    """Construct source callables only. Root must supply a distinct future worker/AP/MF."""
    current = load(CURRENT, 'new_private_corrected_continuous_cache_route', CURRENT_SHA)
    route = current.build_route(plan, output)
    change = current.seams.change
    owner_source = OWNER.read_text()
    require(hashlib.sha256(owner_source.encode()).hexdigest() == OWNER_SHA, 'Whole original fixed-base owner')
    cache_owner = current.compile_module(candidate.owner_source(owner_source), OWNER,
                                         'private_gate_up_owner_forward_inverse')
    factory_globals = route.binding.make_scope_module.__globals__
    inherited_protocol = factory_globals['LayerProtocol']
    protocols, pending_marker = [], []

    class LayerProtocol(inherited_protocol):
        def install(self):
            config = plan['gate_up_base_cache']
            require(config['root_admitted'] is True and config['source_review_passed'] is True,
                    'Default-off new binding requires independent review and root admission')
            require(not protocols and config['roles'] == list(candidate.ROLES)
                    and config['layers'] == list(range(60)), 'Exact one full gate/up cache scope')
            cache = candidate.GateUpBaseCache(self.owner, self.entries, cache_owner.tensor_identity,
                enabled=True, replay_input_equivalence_admitted=True, layers=config['layers'],
                roles=tuple(config['roles']), cap_bytes=config['cap_bytes_per_rank'])
            self.cache = self.owner._mlp_base_output_cache = cache
            protocols.append(self)
            super().install()
            functions = {inspect.getclosurevars(m.forward.__func__).nonlocals.get('function')
                         for m, _, _, _ in self.entries}
            require(len(functions) == 1, 'One actual private OwnerFixedBase class')
            function = functions.pop()
            prior = function.__dict__['forward']
            require(isinstance(prior, staticmethod) and function.__name__ == 'OwnerFixedBase'
                    and Path(prior.__func__.__code__.co_filename).resolve() == OWNER,
                    'Pinned original forward descriptor with fresh ctx/spec/generation')
            replacement = cache_owner.owner_function(self.owner).__dict__['forward']
            self.restores.append((function, 'forward', True, prior, replacement))
            function.forward = replacement
            for layer in self.policy.text_model.layers:
                module = layer.mlp
                require('_gate_up_base_cache' not in module.__dict__, 'Own new cache attachment')
                self.restores.append((module, '_gate_up_base_cache', False, None, cache))
                module._gate_up_base_cache = cache

        def close(self, completed):
            if hasattr(self, 'cache') and (self.cache.items or self.cache.inputs or self.cache.blocked_on_failed_join):
                self.cache.poison('unfinished_cycle', RuntimeError('Retain unfinished or failed cycle inputs/outputs'))
            result = super().close(completed)
            if hasattr(self, 'cache'):
                result['gate_up_base_cache'] = self.cache.report()
            return result

        def phase(self, phase, repetition, batch):
            require(len(pending_marker) == 1, 'Actual original input marker before phase')
            marker = pending_marker[0]
            expected = plan['original_corpus']['batches'][batch]
            require(marker == (repetition, batch, expected['sha256'],
                    expected['per_rank'][route.runtime.rank]['input_tokens']),
                    'Actual schedule SHA/local input count joins protected original corpus')
            super().phase(phase, repetition, batch)
            if phase == 'forward':
                self.cache.begin_cycle(repetition, repetition, marker[2], marker[3])
            else:
                self.cache.begin_backward()

        def enter(self, layer):
            previous = self.owner.current_layer
            retiring = self.current_phase == 'backward' and previous is not None and previous != layer
            device_before, used_before = self.device_sync_returned, self.owner.eviction_sync_calls
            streams = len(self.owner.used_streams)
            try:
                super().enter(layer)
                if retiring:
                    require(not self.owner.retention_required
                            and self.device_sync_returned >= device_before + 2
                            and self.device_sync_started == self.device_sync_returned
                            and self.Work_waits_started == self.Work_waits_returned
                            and self.owner.eviction_sync_calls == used_before + streams,
                            'Returned inherited FSDP/device/all used-stream joins before layer expiry')
                    self.cache.retire_after_existing_joins(previous, FSDP_join_returned=True,
                        device_join_returned=True, used_stream_joins_returned=True)
            except BaseException as error:
                self.cache.poison('layer_join', error)
                raise

        def terminal(self, repetition, batch):
            try:
                require(self.current_phase == 'backward' and self.phases[-1] == (repetition, 'backward')
                        and pending_marker[0][:2] == (repetition, batch)
                        and self.owner.current_layer == 0 and self.owner.visit_index == 60
                        and self.cache.active_chunk is None, 'Actual last backward layer0 terminal seam')
                self.drain_FSDP()  # All pending FSDP Work plus device-wide join must return.
                for stream in tuple(self.owner.used_streams):
                    stream.synchronize()
                require(not self.owner.retention_required
                        and self.device_sync_started == self.device_sync_returned
                        and self.Work_waits_started == self.Work_waits_returned,
                        'Successful terminal FSDP/device/used-stream joins')
                self.cache.retire_after_existing_joins(None, FSDP_join_returned=True,
                    device_join_returned=True, used_stream_joins_returned=True)
                require(not self.cache.items and not self.cache.inputs and self.cache.bytes == 0,
                        'All terminal inputs/outputs expired before warmup reset or next Adam update')
            except BaseException as error:
                self.cache.poison('terminal_join', error)
                raise

    factory_globals['LayerProtocol'] = LayerProtocol
    mlp_globals = route.mlp.installation.__wrapped__.__globals__
    old_mlp_source = inspect.getsource(route.mlp.installation)
    new_mlp_source = change(old_mlp_source, (('    body = candidate.forward_source(source)',
        '    body = _gate_up_forward_source(candidate.forward_source(source), _gate_up_change)'),))
    mlp_globals.update(_gate_up_forward_source=mlp_forward_source, _gate_up_change=change)
    current.tp.compile_functions(new_mlp_source, ('installation',), mlp_globals)
    route.mlp.installation = mlp_globals['installation']

    def marker(repetition, batch, digest, tokens):
        require(len(protocols) == 1 and protocols[0].cache.active_chunk is None, 'One installed cache scope')
        pending_marker[:] = [(repetition, batch, digest, tokens)]

    def terminal(repetition, batch):
        require(len(protocols) == 1, 'One installed terminal cache scope')
        protocols[0].terminal(repetition, batch)

    old_training = route.route.training_source
    route.route.training_source = lambda source, mode: training_source(old_training(source, mode), change)
    callbacks = dict(_gate_up_cache_marker=marker, _gate_up_cache_terminal=terminal)
    for attribute, target in (('raw_outer_source', 'globals_'), ('route_main_source', 'namespace')):
        original = getattr(route.route, attribute)
        anchor = target + '.update(_sustained_runtime=_sustained_runtime,_sustained_begin=_sustained_begin,_sustained_complete=_sustained_complete)'
        def render(source, original=original, anchor=anchor, target=target):
            return change(original(source), ((anchor, anchor + '\n    ' + target +
                '.update(_gate_up_cache_marker=_gate_up_cache_marker,_gate_up_cache_terminal=_gate_up_cache_terminal)'),))
        setattr(route.route, attribute, render)
    route.namespace.update(callbacks)
    route.namespace['training_source'] = route.route.training_source
    route.namespace['raw_outer_source'] = route.route.raw_outer_source
    route.namespace['route_main_source'] = route.route.route_main_source
    def held_run(*args, **kwargs):
        raise ValueError('Held preparation only: distinct reviewed root worker/AP/MF required')
    route.run = held_run
    route.cache_protocol, route.cache_owner, route.cache_callbacks = LayerProtocol, cache_owner, callbacks
    return route


if __name__ == '__main__':
    print('{"default_off":true,"framework_GPU_calls":0,"payload_bytes":0,"dispatch_allowed":false}')
