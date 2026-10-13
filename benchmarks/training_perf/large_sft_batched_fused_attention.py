"""Optional batched sibling reusing the exact legacy separate-rounding dS kernel.

Only the dS decomposition seam changes. CUDA numerics/performance remain
unqualified; no framework imports or kernel binding occurs at module import.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
LENGTHS = (32078, 32101, 32140, 32142, 32157, 32212, 32768)
BASE = HERE / "large_sft_batched_attention.py"
BASE_SHA = "c95e96a725721a4060027bbcff35c1d9f1437ec89435e5440e3b581eba01778d"
PROVIDER = HERE / "research/sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py"
PROVIDER_SHA = "2812a8e5cba38798340a271f59c6a35d1850974815fb970515067ac6c1a5060c"
BEFORE = '''            ds = p * (dp - delta)
            if start == 0:
                ds[:, :, 0].zero_()
                count("analytic_one_key_rows", batch * groups)
            dh, dl = pack(ds)
            del dp, delta, ds
'''
AFTER = '''            dh, dl = _fused_pack(torch, p, dp, delta, start == 0, packing_ledger)
            if start == 0:
                count("analytic_one_key_rows", batch * groups)
            del dp, delta
'''


def source():
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError("Frozen batched source changed")
    original = raw.decode()
    if original.count(BEFORE) != 1 or AFTER in original:
        raise ValueError("One exact dS packing seam required")
    changed = original.replace(BEFORE, AFTER, 1)
    if changed.replace(AFTER, BEFORE, 1) != original:
        raise ValueError("Whole source inverse failed")
    ast.parse(changed)
    return changed


def _pack(torch, kernel, p, dp, delta, zero_first, packing_ledger, counter):
    batch, groups, length, nkeys = p.shape
    pp, gg, dd = (t.view(batch * groups, length, width)
                  for t, width in ((p, nkeys), (dp, nkeys), (delta, 1)))
    high = torch.empty_like(pp, dtype=torch.bfloat16)
    low = torch.empty_like(high)
    n = p.numel()
    kernel[((n + 255) // 256,)](pp, gg, dd, high, low, n, length, nkeys,
        *pp.stride(), *gg.stride(), *dd.stride()[:2], zero_first,
        BLOCK=256, num_warps=4, enable_fp_fusion=False, enable_reflect_ftz=False)
    if packing_ledger is not None:
        packing_ledger["backward_pack_calls"] += 1
        packing_ledger["backward_packed_elements"] += n
    counter["launches"] += 1
    counter["elements"] += n
    return high.view_as(p), low.view_as(p)


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit batched fused attention admission required")
    rendered = source()
    if hashlib.sha256(PROVIDER.read_bytes()).hexdigest() != PROVIDER_SHA:
        raise ValueError("Pinned legacy provider changed")
    spec = importlib.util.spec_from_file_location("batched_legacy_binding", PROVIDER)
    provider = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provider)
    kernel = provider._bind_kernel()
    counter = dict(launches=0, elements=0)
    module = ModuleType("benchmarks.training_perf._batched_fused_core")
    module.__package__ = __package__
    module.__dict__["_fused_pack"] = lambda *args: _pack(*args[:1], kernel, *args[1:], counter)
    exec(compile(rendered, str(__file__) + ":batched_core", "exec"), module.__dict__)
    core = module.create(torch, enabled=True)
    core.fused_ledger = counter
    core.numerical_qualified = False
    return core
