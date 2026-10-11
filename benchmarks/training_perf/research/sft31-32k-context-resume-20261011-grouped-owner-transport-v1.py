"""Concrete caller-supplied Torch transport; imports no framework or GPU module."""
from contextlib import contextmanager
import inspect
import threading
from types import MethodType

LOCAL_BYTES = 2745630720
FAILED_TRANSPORTS = []


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity(x):
    return (tuple(x.shape), tuple(x.stride()), x.storage_offset(), x.dtype,
            str(x.device), x.data_ptr(), x._version)


class GPUTransport:
    """Fresh original RawOwner + already resident canonical shards, no host load.

    Current two-buffer owners are deliberately rejected: their live slot and
    private-protocol lifetimes cannot be converted by widening an order guard.
    """
    def __init__(self, torch, dist, owner, layout, canonical, group, drain_fsdp,
                 *, allocator_cap_bytes, enabled=False):
        require(enabled is True and type(owner).__name__ == 'RawOwner' and owner.active
                and len(owner.descriptors) == 410 and not owner.raw_items and owner.raw_bytes == 0,
                'Explicit fresh original RawOwner after meta binding, before any model call')
        require(callable(drain_fsdp) and 0 < allocator_cap_bytes <= 22 * 2**30,
                'Actual existing FSDP drain and at most22GiB allocator bound')
        self.torch, self.dist, self.owner, self.group, self.drain_fsdp = torch, dist, owner, group, drain_fsdp
        self.layout, self.canonical = layout, dict(canonical)
        self.rank = dist.get_rank(group)
        require(dist.get_world_size(group) == 6 and self.rank in range(6)
                and owner.device.type == 'cuda' and owner.device.index == torch.cuda.current_device(),
                'Actual six-rank GPU-resident group')
        require(set(layout) == set(canonical) == set(range(60)), 'All canonical rank shards remain resident')
        require(sum(v.numel() for v, _ in canonical.values()) == LOCAL_BYTES,
                'Exact unchanged canonical resident byte inventory')
        self.cap = allocator_cap_bytes
        self.capacities = tuple(max(layout[start + slot]['bytes'] for start in range(0, 60, 4)) for slot in range(4))
        require(sum(self.capacities) == 1139539968, 'Two local and two global-capacity raw slots')
        self.buffers = []; self.rows = {}; self.selected = None; self.failed = False
        self.collectives = []; self.local = threading.local(); self.original_raw = owner.raw
        self.replacement = None; self.function_restore = None
        for layer, (value, stamp) in self.canonical.items():
            require(value.dtype == torch.uint8 and value.device == owner.device
                    and value.is_contiguous() and value.numel() == layout[layer]['shard_bytes']
                    and identity(value) == stamp, 'Actual immutable canonical CUDA byte shard')
        require(not owner.native._CPU_CACHE and not owner.native._GPU_CACHE
                and owner.native._CPU_PREPARED_MIRROR_ENABLED is False, 'No inherited prepared cache/mirror')

    def drain(self):
        self.drain_fsdp()  # Existing Work waits, with their actual exceptions.
        self.torch.cuda.synchronize(self.owner.device)
        if not self.buffers:
            total = self.torch.cuda.get_device_properties(self.owner.device).total_memory
            require(self.torch.cuda.get_per_process_memory_fraction(self.owner.device) * total <= self.cap,
                    'Root allocator cap must already be installed')
            require(self.torch.cuda.memory_reserved(self.owner.device) + sum(self.capacities) <= self.cap,
                    'Reserved-byte budget before four fixed allocations')
            for capacity in self.capacities:
                value = self.torch.empty(capacity, dtype=self.torch.uint8, device=self.owner.device)
                self.buffers.append(dict(value=value, stamp=identity(value), state='RETIRED'))
            require(len({x['value'].data_ptr() for x in self.buffers}) == 4, 'Four disjoint fixed raw allocations')
        self.check_peak()

    def check_input(self, row):
        value, stamp = self.canonical[row['layer']]
        require(identity(value) == stamp and self.buffers[row['slot']]['state'] == 'RETIRED',
                'Input immutable and prior storage retired before overwrite')

    def gather(self, row):
        self.check_input(row)
        slot = self.buffers[row['slot']]; slot['state'] = 'INFLIGHT'
        item = self.layout[row['layer']]
        output = slot['value'].narrow(0, 0, item['bytes'])
        row['output'] = output
        # No prepared tensors/old graphs may reference this retired slot.
        self.dist.all_gather_into_tensor(output, self.canonical[row['layer']][0], group=self.group, async_op=False)
        slot['stamp'] = identity(slot['value'])
        self.collectives.append(dict(epoch=row['epoch'], layer=row['layer'], bytes=item['bytes'], async_op=False))

    def make_ready(self, row):
        self.torch.cuda.synchronize(self.owner.device)
        layer = row['layer']; item = self.layout[layer]; slot = self.buffers[row['slot']]
        require(slot['state'] == 'INFLIGHT' and identity(slot['value']) == slot['stamp'], 'Completed declared slot write')
        require(self.torch.equal(row['output'].narrow(0, self.rank * item['shard_bytes'], item['shard_bytes']),
                                 self.canonical[layer][0]), 'Gathered own shard equals canonical represented bytes')
        views = {}
        for entry in item['entries']:
            n, k = entry['shape']
            q = row['output'].narrow(0, entry['qoffset'], entry['qbytes']).view(self.torch.int32).reshape(n, k // 8)
            scale = row['output'].narrow(0, entry['soffset'], entry['sbytes']).view(self.torch.bfloat16).reshape(n, k // 32)
            views[entry['key']] = ((q, scale), (identity(q), identity(scale)))
        row['views'] = views; self.rows[layer] = row; slot['state'] = 'READY'

    def validate(self, row):
        slot = self.buffers[row['slot']]
        require(slot['state'] == 'READY' and identity(slot['value']) == slot['stamp']
                and identity(self.canonical[row['layer']][0]) == self.canonical[row['layer']][1],
                'Raw allocation and canonical input lifetime unchanged')
        for values, stamps in row['views'].values():
            require(tuple(identity(x) for x in values) == stamps, 'Raw typed view identity unchanged')

    def select(self, layer, row):
        self.validate(row)
        if self.selected != layer:
            # Native prepared cache stays one-layer and never outlives queued
            # consumers. Raw group slots stay retained independently.
            self.torch.cuda.synchronize(self.owner.device)
            self.owner.native.clear_native_marlin_gpu_cache()
        self.selected = layer

    def lease(self, layer, row):
        self.validate(row)
        stack = getattr(self.local, 'layers', [])
        self.local.layers = [*stack, layer]
        self.buffers[row['slot']]['value'].record_stream(self.torch.cuda.current_stream(self.owner.device))

    def end_lease(self, layer, row):
        require(self.local.layers[-1] == layer, 'Native VJP lease stack')
        self.local.layers.pop()

    def raw(self, spec, stem):
        self.owner.validate(spec)
        layer = spec['layer']; stack = getattr(self.local, 'layers', [])
        require(layer in self.rows and (layer == self.selected or (stack and stack[-1] == layer)),
                'Forward-selected layer or exact retained native-VJP layer')
        row = self.rows[layer]; self.validate(row)
        values, _ = row['views'][(spec['path'], stem)]
        for value in values: value.record_stream(self.torch.cuda.current_stream(self.owner.device))
        return values

    def check_peak(self):
        require(self.torch.cuda.max_memory_allocated(self.owner.device) <= self.cap
                and self.torch.cuda.max_memory_reserved(self.owner.device) <= self.cap,
                'Historical allocator live AND reserved peak cap; never reset peaks')

    def clear_prepared(self):
        self.owner.native.clear_native_marlin_gpu_cache(); self.selected = None

    def retire(self, row):
        # Caller validated all four records and completed cohort joins first.
        self.rows.pop(row['layer'])
        row.pop('views'); row.pop('output')
        self.buffers[row['slot']]['state'] = 'RETIRED'

    def retain_after_failure(self, error):
        self.failed = True
        if self not in FAILED_TRANSPORTS: FAILED_TRANSPORTS.append(self)
        # Preserve canonical inputs, slots, typed views and native cache. Runtime
        # process-group/CUDA hangs still need the controller's external timeout.

    @contextmanager
    def binding(self, function, weights):
        """Bind only the fresh original OwnerFixedBase class; no tensor math edit."""
        require(not self.failed and self.replacement is None and function.__name__ == 'OwnerFixedBase',
                'One fresh owned autograd class binding')
        forward = function.__dict__['forward']; backward = function.__dict__['backward']
        require(isinstance(forward, staticmethod) and isinstance(backward, staticmethod)
                and inspect.getclosurevars(forward.__func__).nonlocals.get('owner') is self.owner
                and inspect.getclosurevars(backward.__func__).nonlocals.get('owner') is self.owner,
                'Actual fresh original RawOwner Function closure')
        def raw(_owner, spec, stem): return self.raw(spec, stem)
        replacement = MethodType(raw, self.owner)
        def guarded_backward(ctx, gradient):
            with weights.vjp(ctx.spec['layer']):
                return backward.__func__(ctx, gradient)
        descriptor = staticmethod(guarded_backward)
        self.owner.raw = self.replacement = replacement; function.backward = descriptor
        try:
            yield
        except BaseException as error:
            self.retain_after_failure(error)
            weights.failed = weights.cursor.failed = True
            raise
        finally:
            if not self.failed:
                require(not self.rows and weights.cursor.window is None
                        and self.owner.raw is replacement and function.__dict__['backward'] is descriptor,
                        'Quiescent exact owned binding cleanup')
                self.owner.raw = self.original_raw; function.backward = backward; self.replacement = None
            # Failed graph/transport resources and bindings are retained until
            # bounded process teardown; never advertise a successful restoration.


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"host_weight_reload":false}')
