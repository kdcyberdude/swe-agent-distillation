"""Bounded storage-only INT8 context captured from genuine frozen MLP forwards."""
from collections import defaultdict, deque
from contextlib import contextmanager
import importlib.util
import inspect
import json
from pathlib import Path
import textwrap
import time

try:
    from . import small_sft_int8_cache as codec
    from .small_sft_cached_mlp import input_vjp
except ImportError:
    import small_sft_int8_cache as codec
    from small_sft_cached_mlp import input_vjp

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ForwardCache:
    def __init__(self, torch, *, codec_module=codec, budgets=None, verifier=None, first_module_only=True):
        self.torch, self.codec = torch, codec_module
        self.budgets = {6144: 512 * 2**20, 12288: 512 * 2**20} if budgets is None else budgets
        if any(type(size) is not int or size < 0 for size in self.budgets.values()):
            raise ValueError('Explicit nonnegative per-width storage budgets required')
        self.verifier = verifier
        self.first_module_only = first_module_only
        self.selected = {}
        self.modules = set()
        self.pending = defaultdict(deque)
        self.entries = {}
        self.bytes = defaultdict(int)
        self.peak = defaultdict(int)
        self.serial = self.saved = self.consumed = self.skipped = self.fallback = 0
        self.active = None
        self.final_receipt = None

    def begin_forward(self, module, inputs, chunk):
        width = module.gate_proj.weight.shape[0]
        if width not in self.budgets:
            raise ValueError('Undeclared frozen MLP width')
        self.selected.setdefault(width, module)
        if self.first_module_only and self.selected[width] is not module:
            return None
        self.modules.add(module)
        key = (module, self.serial)
        self.serial += 1
        self.pending[module].append((key, tuple(inputs.shape), chunk))
        return key

    def produce(self, call, index, original, module, part):
        if call is None:
            return original(module, part)
        if self.active is not None:
            raise RuntimeError('Nested reconstruction producer')
        self.active = (call, index)
        try:
            return original(module, part)
        finally:
            self.active = None

    def save_active(self, gate, up):
        if self.active is None:
            return
        key = self.active
        if key in self.entries:
            raise RuntimeError('Reconstruction produced twice')
        if gate.shape != up.shape or gate.dtype != self.torch.bfloat16 or up.dtype != gate.dtype:
            raise ValueError('Matching BF16 gate/up required')
        width = gate.shape[-1]
        expected = 2 * ((gate.numel() + 255) // 256) * 260
        if self.bytes[width] + expected > self.budgets[width]:
            self.skipped += 1
            return
        pair = tuple(self.codec.pack(self.torch, tensor) for tensor in (gate, up))
        stores = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                  for packed in pair for t in packed[:2]}
        size = sum(stores.values())
        if size != expected:
            raise RuntimeError('Encoded backing storage differs from admission budget')
        versions = tuple(t._version for packed in pair for t in packed[:2])
        self.entries[key] = (width, pair, size, versions)
        self.bytes[width] += size
        self.peak[width] = max(self.peak[width], self.bytes[width])
        self.saved += 1

    def vjp_parts(self, torch, fast, module, inputs, incoming, chunk):
        call = None
        if module in self.modules:
            call, shape, recorded_chunk = self.pending[module].popleft()
            if shape != tuple(inputs.shape) or chunk != recorded_chunk:
                raise RuntimeError('Forward/backward peer invocation order changed')
            if not self.pending[module]:
                del self.pending[module]
        weights = (module.gate_proj.weight, module.up_proj.weight, module.down_proj.weight)
        pieces = []
        for index, (part, gradient) in enumerate(zip(inputs.split(chunk, 1), incoming.split(chunk, 1))):
            key = (call, index)
            entry = self.entries.get(key)
            if entry is None:
                pieces.append(fast.input_vjp(torch, part, gradient, *weights))
                self.fallback += 1
                continue
            encoded_width, pair, size, versions = entry
            if tuple(t._version for packed in pair for t in packed[:2]) != versions:
                raise RuntimeError('Encoded reconstruction mutated before consumption')
            del self.entries[key]
            self.bytes[encoded_width] -= size
            self.consumed += 1
            owned = tuple(self.codec.unpack(torch, packed) for packed in pair)
            actual = input_vjp(torch, fast, owned, gradient, weights)
            if self.verifier is not None:
                self.verifier(module, part, gradient, actual, fast)
            pieces.append(actual)
        return torch.cat(pieces, 1)

    def assert_drained(self):
        if self.entries or self.pending or self.active is not None or any(self.bytes.values()) or self.saved != self.consumed:
            raise RuntimeError('Forward reconstruction cache not consumed exactly once')

    def receipt(self):
        return dict(budgets=self.budgets, bytes=dict(self.bytes), peak_bytes=dict(self.peak),
                    saved=self.saved, consumed=self.consumed, skipped=self.skipped,
                    fallback=self.fallback, entries=len(self.entries),
                    pending_invocations=sum(map(len, self.pending.values())),
                    selected_widths=sorted(self.selected), selected_modules=len(self.modules),
                    first_module_only=self.first_module_only, invocations=self.serial)

    def release(self):
        self.final_receipt = self.receipt()
        self.entries.clear()
        self.pending.clear()
        self.selected.clear()
        self.modules.clear()
        self.active = None
        self.bytes.clear()
        self.verifier = None
        if self.torch.cuda.is_initialized():
            keys = ('num_alloc_retries', 'num_ooms', 'allocated_bytes.all.current', 'reserved_bytes.all.current')
            self.final_receipt['allocator_before_pool_release'] = {key: self.torch.cuda.memory_stats().get(key) for key in keys}
            started = time.monotonic()
            self.torch.cuda.synchronize()
            self.torch.cuda.empty_cache()
            self.final_receipt['pool_release_seconds'] = time.monotonic() - started
            self.final_receipt['allocator_after_pool_release'] = {key: self.torch.cuda.memory_stats().get(key) for key in keys}


@contextmanager
def binding(torch, gemma, *, enabled=False, cache=None, output=None, verify=False, resident=False):
    if enabled is not True:
        raise ValueError('Explicit actual-forward reconstruction admission required')
    checks = []
    if cache is None:
        if resident:
            quota = (2 if torch.cuda.get_device_capability()[0] == 8 else 5) * 2**30
            cache = ForwardCache(torch, budgets={6144: quota, 12288: quota}, first_module_only=False)
        else:
            cache = ForwardCache(torch)
    if verify:
        metrics = load(HERE / 'research/sft_mfu_20261013/attention_probe.py', 'actual_cache_metrics')
        metrics.POLICY.update(gradient_relative_L2_max=.02, gradient_max_error_over_reference_peak=.20)

        def verify_chunk(module, x, incoming, actual, fast):
            weights = (module.gate_proj.weight, module.up_proj.weight, module.down_proj.weight)
            with torch.no_grad():
                native = fast.input_vjp(torch, x, incoming, *weights)
            reference = []
            with torch.enable_grad():
                wg, wu, wd = [weight.detach().float() for weight in weights]
                for part, dy in zip(x.split(2048, 1), incoming.split(2048, 1)):
                    leaf = part.detach().float().requires_grad_(True)
                    y = torch.nn.functional.linear(torch.nn.functional.gelu(
                        torch.nn.functional.linear(leaf, wg), approximate='tanh') * torch.nn.functional.linear(leaf, wu), wd)
                    reference.append(torch.autograd.grad(y, leaf, dy.float())[0].cpu())
            oracle = torch.cat(reference, 1).unsqueeze(1)
            rows = {name: metrics.metrics(torch, value.detach().cpu().unsqueeze(1), oracle, 'dX')
                    for name, value in [('native', native), ('candidate', actual)]}
            check = dict(width=weights[0].shape[0], shape=list(x.shape), comparisons=rows,
                         passed=all(row['passed'] for row in rows.values()))
            checks.append(check)
            persist(check)
            if not check['passed']:
                raise RuntimeError('Actual-forward cache FP32 VJP gate failed')
        cache.verifier = verify_chunk

    def persist(check=None):
        if output is not None:
            path = Path(output)
            path.mkdir(parents=True, exist_ok=True)
            import os
            if check is not None:
                with (path / f"rank{os.environ.get('LOCAL_RANK', '0')}.int8-forward-cache.checks.jsonl").open('a') as stream:
                    stream.write(json.dumps(check, allow_nan=False) + '\n')
                return
            (path / f"rank{os.environ.get('LOCAL_RANK', '0')}.int8-forward-cache.json").write_text(json.dumps(dict(
                cache=cache.final_receipt or cache.receipt(), checks=checks, diagnostic=verify,
                released_before_PLE_restore=cache.final_receipt is not None,
                scope='Bounded encoded GPU context; actual quotas and module coverage are in the cache receipt. Useful forward, original peer/checkpoint schedule, BF16/F32 GEMMs and global objective retained. No host offload or MFU/quality qualification.'), indent=2, allow_nan=False) + '\n')

    bank = load(HERE / 'research/small_sft_util50_bank12_binding.py', 'actual_cache_bank12')
    base = bank.base
    original_load = base.load
    patched = []

    def selected(path, name):
        module = original_load(path, name)
        if path.name == 'small_sft_util50_bf16_lean_epilogues.py':
            original = module.gate.apply

            def capture(torch, gate, up):
                cache.save_active(gate, up)
                return original(torch, gate, up)
            module.gate.apply = capture
            patched.append((module.gate, original, capture))
        return module

    source = textwrap.dedent(inspect.getsource(base.binding.__wrapped__))
    edits = [
        ('        def forward_parts(module, inputs):\n            parts=[]',
         '        def forward_parts(module, inputs):\n            call=_cache.begin_forward(module,inputs,chunk(module))\n            parts=[]'),
        ('            for part in inputs.split(chunk(module),dim=1):',
         '            for index,part in enumerate(inputs.split(chunk(module),dim=1)):'),
        ('                    result=original(module,part)',
         '                    result=_cache.produce(call,index,original,module,part)'),
        ('            return torch.cat([fast.input_vjp(torch,x,g,module.gate_proj.weight,module.up_proj.weight,module.down_proj.weight)\n                              for x,g in zip(inputs.split(chunk(module),dim=1),incoming.split(chunk(module),dim=1))],dim=1)',
         '            return _cache.vjp_parts(torch,fast,module,inputs,incoming,chunk(module))'),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact selected frozen MLP/checkpoint source required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Actual-forward cache source inverse failed')
    scope = {**vars(base), 'load': selected, '_cache': cache}
    exec(compile(changed, __file__ + ':binding', 'exec'), scope)
    try:
        with scope['binding'](torch, gemma, enabled=True) as state:
            yield state
            cache.assert_drained()
            state['reconstruction_cache'] = cache.receipt()
    finally:
        for gate, original, replacement in reversed(patched):
            if gate.apply is replacement:
                gate.apply = original
        cache.release()
        persist()
