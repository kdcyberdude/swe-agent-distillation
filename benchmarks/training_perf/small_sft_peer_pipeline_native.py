"""Owned native-loop seam: delayed BF16 averaging and complete end-step fences."""
import hashlib
import inspect
import linecache

EDITS = [
    ('        with profile as prof, observation if repetition == 0 else nullcontext():',
     '        assert args.model == "e2b" and world == 6 and len(tensors) == 1\n'
     '        with profile as prof, observation if repetition == 0 else nullcontext(), policy.no_sync():'),
    ('                torch.cuda.synchronize()\n                phases["forward_seconds"]',
     '                phases["forward_seconds"]'),
    ('                    loss.backward()\n',
     '                    loss.backward()\n                    _peer_pipeline.average(torch, dist, parameters)\n'),
]


def rewrite(source):
    for before, after in EDITS:
        if source.count(before) != 1:
            raise ValueError('Exact original native SFT loop required')
        source = source.replace(before, after, 1)
    return source


def average_gradients(torch, dist, parameters, group=None):
    gradients = [p.grad for p in parameters]
    assert gradients and all(g is not None for g in gradients)
    assert all(g.dtype == torch.bfloat16 and g.device == gradients[0].device for g in gradients)
    with torch.no_grad():
        packed = torch.cat([g.reshape(-1) for g in gradients])
        world = dist.get_world_size(group)
        # Same order as Torch's default_hooks._allreduce_fut: divide, then SUM.
        packed.div_(world)
        dist.all_reduce(packed, group=group)
        offset = 0
        for gradient in gradients:
            count = gradient.numel()
            gradient.copy_(packed[offset:offset+count].view_as(gradient))
            offset += count
    return dict(world_size=world, tensors=len(gradients), elements=offset,
                dtype=str(packed.dtype), temporary_bytes=packed.numel()*packed.element_size())


class NativeLoop:
    def __init__(self):
        self.hooks, self.records, self.averages = [], [], []

    def average(self, torch, dist, parameters):
        self.averages.append(average_gradients(torch, dist, parameters))

    def install(self, module):
        original = module.main
        source = inspect.getsource(original)
        changed = rewrite(source)
        key = __file__+':owned_main'
        linecache.cache[key] = (len(changed), None, changed.splitlines(True), key)
        namespace = {**vars(module), '_peer_pipeline': self}
        exec(compile(changed, key, 'exec'), namespace)
        replacement = namespace['main']
        module.main = replacement
        self.hooks.append((module, original, replacement))
        self.records.append(dict(original_sha256=hashlib.sha256(source.encode()).hexdigest(),
            changed_sha256=hashlib.sha256(changed.encode()).hexdigest(), restored=False,
            scope='Only NoSync, forward phase fence and pre-clip averaging change. Complete backward/optimizer/final fences retained. Forward phase is enqueue time; total loop includes all work.'))
        return module

    def restore(self):
        for (module, original, replacement), record in zip(reversed(self.hooks), reversed(self.records)):
            if module.main is not replacement:
                raise RuntimeError('Owned native main binding changed')
            module.main = original
            record['restored'] = True
        self.hooks.clear()
