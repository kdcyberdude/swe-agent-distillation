"""Default-off private SM120 explicit-coordinate mask; frozen FA4 sources stay intact."""
from __future__ import annotations

import ast
import hashlib
import inspect
from pathlib import Path
import sys
from types import ModuleType

original = __import__("baseline32k-fa4-sm120-config-v1")
UPSTREAM_REVISION = original.UPSTREAM_REVISION
INTERFACE_SHA256 = original.INTERFACE_SHA256
HERE = Path(__file__).parent.resolve()
ROOT = HERE.parents[2]
OVERLAY = ROOT / "benchmarks/results/training_perf/baseline32k-flashattention-source-review-v1/package-overlay-v1/flash_attn/cute"
PINS = {"mask.py": "a59a0ac2d10c6c0e799a08c216f706a3ccca09eba65778ddc6ed0151a0489684",
        "flash_bwd.py": "80cb6bfb436160d73b7214529f94d28b7333c98dff75a53d20552eb33645fea2",
        "flash_bwd_sm120.py": "ad2d802c97dbf654fd03724bcfa91702b18acec8518e5dd4a33f137ba238bf7d"}
DESTINATIONS = {"mask.py": HERE / "baseline32k-fa4-sm120-mask-private-mask-v1.py",
                "flash_bwd.py": HERE / "baseline32k-fa4-sm120-mask-private-sm80-v1.py",
                "flash_bwd_sm120.py": HERE / "baseline32k-fa4-sm120-mask-private-sm120-v1.py"}
FIELD_OLD = "    swap_AB: cutlass.Constexpr[bool] = False\n"
FIELD_NEW = FIELD_OLD + "    use_r2p: cutlass.Constexpr[bool] = False\n"
R2P_OLD = "r2p = const_expr(not self.swap_AB)"
R2P_NEW = "r2p = const_expr(not self.swap_AB and self.use_r2p)"
LOCAL_OLD = "r2p_local = const_expr(not self.swap_AB)"
LOCAL_NEW = "r2p_local = const_expr(not self.swap_AB and self.use_r2p)"


def private_sources():
    values = {}
    for name, expected in PINS.items():
        raw = (OVERLAY / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Changed pinned FA4 source: " + name)
        if name == "mask.py":
            text = raw.decode()
            tree = ast.parse(text)
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AttentionMask")
            function = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "apply_mask")
            body = ast.get_source_segment(text, function)
            if body.count(R2P_OLD) != 2 or body.count(LOCAL_OLD) != 1:
                raise ValueError("Expected exactly seqlen, causal and local R2P branches")
            if text.count(FIELD_OLD) != 1:
                raise ValueError("Expected the original AttentionMask field declaration")
            changed = body.replace(R2P_OLD, R2P_NEW).replace(LOCAL_OLD, LOCAL_NEW)
            candidate = text.replace(body, changed, 1).replace(FIELD_OLD, FIELD_NEW, 1)
            inverse = candidate.replace(FIELD_NEW, FIELD_OLD, 1).replace(R2P_NEW, R2P_OLD).replace(LOCAL_NEW, LOCAL_OLD)
            if inverse != text:
                raise ValueError("Mask field/branch edit does not invert exactly")
            raw = candidate.encode()
        values[name] = raw
    return values


def prepare_sources(*, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit CPU source preparation required")
    sources = private_sources()
    for name, raw in sources.items():
        dest = DESTINATIONS[name]
        if dest.exists():
            if dest.read_bytes() != raw:
                raise ValueError("Refuse to replace private generated source")
        else:
            with dest.open("xb") as stream:
                stream.write(raw)
    return {str(DESTINATIONS[name]): hashlib.sha256(raw).hexdigest() for name, raw in sources.items()}


def clone_class(module, source_name, class_name, **overrides):
    source = DESTINATIONS[source_name]
    expected = private_sources()[source_name]
    if Path(module.__file__).resolve() != (OVERLAY / source_name).resolve() or source.read_bytes() != expected:
        raise ValueError("Exact imported upstream and generated private source required")
    tree = ast.parse(expected, filename=str(source))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name]
    if len(nodes) != 1:
        raise ValueError("Expected one original class definition")
    private = ModuleType(module.__name__ + "._explicit_mask_private")
    private.__dict__.update(module.__dict__)
    # Keep the existing module name for dataclass annotation resolution; this
    # globals dictionary and the compiled filename are private and distinct.
    private.__dict__.update(overrides)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec", dont_inherit=True), private.__dict__)
    return private, getattr(private, class_name)


def install(interface, *, enabled=False):
    if enabled is not True:
        raise ValueError("Explicit root mask diagnostic opt-in required")
    names = ("flash_attn.cute.mask", "flash_attn.cute.flash_bwd", "flash_attn.cute.flash_bwd_sm120")
    modules = [sys.modules.get(name) for name in names]
    if any(module is None for module in modules):
        raise ValueError("Caller must first import the exact pinned FA4 namespace")
    mask_module, sm80_module, sm120_module = modules
    originals = (mask_module.AttentionMask, sm80_module.FlashAttentionBackwardSm80,
                 sm120_module.FlashAttentionBackwardSm120, interface.FlashAttentionBackwardSm120,
                 interface._flash_attn_bwd)
    mask_namespace, mask = clone_class(mask_module, "mask.py", "AttentionMask")
    if mask.__dataclass_fields__["use_r2p"].default is not False:
        raise ValueError("Private constexpr explicit-coordinate branch required")
    sm80_namespace, sm80 = clone_class(sm80_module, "flash_bwd.py", "FlashAttentionBackwardSm80", AttentionMask=mask)
    sm120_namespace, sm120 = clone_class(sm120_module, "flash_bwd_sm120.py", "FlashAttentionBackwardSm120", FlashAttentionBackwardSm80=sm80)
    raw_kernel = inspect.unwrap(sm80.kernel)
    if raw_kernel.__globals__ is not sm80_namespace.__dict__ or raw_kernel.__globals__["AttentionMask"] is not mask:
        raise ValueError("Actual private kernel must resolve the private mask class")
    binding = original.install(interface, enabled=True)
    evidence = dict(binding.configuration_evidence, mask_fix="Existing explicit t0-coordinate branches",
                    mask_use_r2p=False, seqlen_causal_local_branches="all explicit coordinates",
                    private_sources=prepare_sources(enabled=True), original_kernel_math_except_mask_unchanged=True,
                    original_module_pointers_preserved=True, actual_backward_instances=[])

    class ObservedSm120(sm120):
        def __init__(self, *args, **kwargs):
            arguments = inspect.signature(sm80.__init__).bind(self, *args, **kwargs)
            arguments.apply_defaults()
            super().__init__(*args, **kwargs)
            row = {name: getattr(self, name) for name in ("head_dim_padded", "head_dim_v_padded", "m_block_size", "n_block_size",
                                                         "num_threads", "AtomLayoutMSdP", "AtomLayoutNdKV", "AtomLayoutMdQ",
                                                         "is_causal", "is_local", "SdP_swapAB")}
            row.update(head_dim=arguments.arguments["head_dim"], head_dim_v=arguments.arguments["head_dim_v"])
            if len(evidence["actual_backward_instances"]) >= 4:
                raise ValueError("At most four bounded backward constructor witnesses")
            row.update(mask_use_r2p=False, kernel_resolves_private_mask=True,
                       private_kernel_source=str(DESTINATIONS["flash_bwd.py"]))
            evidence["actual_backward_instances"].append(row)
    binding.FlashAttentionBackwardSm120 = ObservedSm120
    binding.configuration_evidence = evidence
    binding.mask_private_namespaces = (mask_namespace, sm80_namespace, sm120_namespace)
    current = (mask_module.AttentionMask, sm80_module.FlashAttentionBackwardSm80,
               sm120_module.FlashAttentionBackwardSm120, interface.FlashAttentionBackwardSm120,
               interface._flash_attn_bwd)
    if any(a is not b for a, b in zip(originals, current)):
        raise ValueError("An original module pointer changed")
    if binding._flash_attn_bwd.__globals__ is not binding.__dict__:
        raise ValueError("Private interface must own its backward dispatch namespace")
    return binding


if __name__ == "__main__":
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
