"""Default-off generic centered attention: reused packs, fused dS, scoped empty fill.

Only stdlib is imported on load. Runtime kernel binding requires the pinned
training-interpreter Triton; create() never changes the incoming strict flags.
"""
import hashlib
import linecache
from pathlib import Path
from types import ModuleType

H = Path(__file__).resolve().parent
SOURCES = {
    "base": ("sft31-current-attention-centered-BF16-training-resume-20261010-candidate-v1.py", "e4d17b7ad1c99ada847261a1f9090305df59e3ff4e3eae123571d0f998039431"),
    "pack": ("sft31-current-attention-centered-BF16-reusable-pack-resume-20261010-candidate-v1.py", "77ac20a076dc9aa89526c0e2544806a62f71181fbe8c2ce00d75b50fcb9638a9"),
    "fused": ("sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-candidate-v2.py", "92994a25aa8ac27d265cce679c9f0e3ae92cf708c23c0e0503b84b72140bd4be"),
    "fill": ("sft31-current-attention-deterministic-empty-fill-resume-20261010-candidate-v1.py", "b875728e9f68fad6f89ad2a0947273e554cd5e48071b338fccacffd42ef45aa1"),
}


def _source(key):
    name, sha = SOURCES[key]
    raw = (H / name).read_bytes()
    if len(raw) > 32768 or hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Frozen generic/packing/fusion/fill source pin")
    return raw.decode()


def _load(key):
    source = _source(key)
    name = str(H / SOURCES[key][0])
    module = ModuleType("private_fused_pack_training_" + key)
    module.__file__ = name
    exec(compile(source, name, "exec"), module.__dict__)
    return module


def seams():
    # Seven earned PK seams, with only its fixed group and namespace generalized.
    pack = _load("pack").seams(2)
    pack[1] = tuple(x.replace("2*length", "groups*length") for x in pack[1])
    pack[-1] = tuple(x.replace("vjp=vjp,ledger=ledger", "vjp=vjp,validate=validate,ledger=ledger") for x in pack[-1])
    fusion = [
        ("    pack_ledger = dict(forward_pack_calls=0,backward_pack_calls=0,forward_packed_elements=0,backward_packed_elements=0)",
         "    pack_ledger = dict(forward_pack_calls=0,backward_pack_calls=0,forward_packed_elements=0,backward_packed_elements=0)\n    fused_ledger = dict(launches=0,elements=0)"),
        ("                ds = p*(dp-delta)\n                # Absolute query0, one allowed key under this exact contract.",
         "                # Absolute query0, one allowed key under this exact contract."),
        ("                    ds[:,0,:] = 0\n                    ledger[\"analytic_one_key_rows\"] += groups",
         "                    ledger[\"analytic_one_key_rows\"] += groups"),
        ("                ds_high,ds_low = pack(ds,\"backward\")",
         "                ds_high,ds_low = _fused_pack(p,dp,delta,start,total,window,groups)\n                pack_ledger[\"backward_pack_calls\"] += 1\n                pack_ledger[\"backward_packed_elements\"] += p.numel()\n                fused_ledger[\"launches\"] += 1\n                fused_ledger[\"elements\"] += p.numel()"),
        ("del p,gq,gk,gv,incoming,dp,delta,ds,qpart", "del p,gq,gk,gv,incoming,dp,delta,qpart"),
        ("pack_ledger=pack_ledger,", "packing_ledger=pack_ledger,fused_ledger=fused_ledger,"),
    ]
    return pack + fusion


def inverse(source):
    for before, after in reversed(seams()):
        if source.count(after) != 1:
            raise ValueError("One exact generic fused-pack inverse")
        source = source.replace(after, before, 1)
    return source


def render():
    old = _source("base")
    source = old
    for before, after in seams():
        if source.count(before) != 1:
            raise ValueError("One exact generic fused-pack seam")
        source = source.replace(before, after, 1)
    if inverse(source) != old:
        raise ValueError("Whole generic centered-core inverse")
    return source


def _pointwise(torch, kernel):
    def pack(p, dp, delta, query_start, total, window, groups):
        if (type(total) is not int or not 1225 <= total <= 1952 or
                query_start not in (0, 1024) or
                (groups, window) not in ((2, 1024), (8, None))):
            raise ValueError("Original variable-T local/global query geometry")
        end = min(query_start + 1024, total)
        kstart = 0 if window is None else max(0, query_start - window + 1)
        length, nkeys = end - query_start, end - kstart
        shape = (groups, length, nkeys)
        if (tuple(p.shape) != shape or tuple(dp.shape) != shape or
                tuple(delta.shape) != (groups, length, 1)):
            raise ValueError("Original FP32 P/dP/delta group geometry")
        if any(x.dtype != torch.float32 or x.device.type != "cuda" or
               x.device != p.device for x in (p, dp, delta)):
            raise ValueError("Same-device original FP32 operands")
        ps, gs, ds = p.stride(), dp.stride(), delta.stride()
        if any(v <= 0 for v in (*ps, *gs, *ds)):
            raise ValueError("Positive original operand strides; no staging")
        # Exactly two dS planes. The flat kernel writes every logical element;
        # dQ reshapes and dK head transposes are views of these same planes.
        high = torch.empty(shape, dtype=torch.bfloat16, device=p.device)
        low = torch.empty(shape, dtype=torch.bfloat16, device=p.device)
        n = groups * length * nkeys
        kernel[((n + 255) // 256,)](
            p, dp, delta, high, low, n, length, nkeys,
            *ps, *gs, *ds[:2], query_start == 0, BLOCK=256, num_warps=4,
            enable_fp_fusion=False, enable_reflect_ftz=False)
        return high, low
    return pack


def _bind_kernel():
    # The exact frozen separate-rounding kernel and actual 3.7.1 guard are reused.
    return _load("fused").bind_kernel()


def create(torch, *, enabled=False):
    if not enabled:
        raise RuntimeError("Generic fused packing requires explicit runtime admission")
    source = render()
    name = str(Path(__file__).resolve()) + ":generic_core"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    module = ModuleType("private_generic_centered_fused_pack_training")
    module.__file__ = name
    module.__dict__["_fused_pack"] = _pointwise(torch, _bind_kernel())
    exec(compile(source, name, "exec"), module.__dict__)
    core = module.create(torch, enabled=True)
    # Reuse the owned finally/primary-error-preserving scope. Explicit zero
    # accumulators remain byte-for-byte in the transformed core. All work stays
    # on the caller's current stream; no pack buffer is overwritten for reuse.
    return _load("fill").create(torch, core, enabled=True)
