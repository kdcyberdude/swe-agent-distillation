"""Pure CPU source/configuration proof; no FA4/framework imports or qualification."""
import ast
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time
from types import ModuleType, SimpleNamespace
from typing import Optional, Tuple, Callable

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "benchmarks/results/training_perf/baseline32k-flashattention-source-review-v1/flash_attn/cute"
PATCH = Path(__file__).with_name("baseline32k-fa4-sm120-config-v1.py")
OUTPUT = Path(__file__).with_suffix(".json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def definition(text, name):
    return next(n for n in ast.parse(text).body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)


def block_function(text):
    original = definition(text, "_flash_attn_bwd")
    block = next(n for n in original.body if isinstance(n, ast.If) and ast.unparse(n.test) == "arch // 10 == 12")
    block = copy.deepcopy(block)
    block.orelse = []
    names = ("m_block_size", "n_block_size", "num_stages_Q", "num_stages_dO", "num_threads", "AtomLayoutMSdP", "AtomLayoutNdKV", "AtomLayoutMdQ", "V_in_regs", "SdP_swapAB", "dKV_swapAB", "dQ_swapAB", "dQ_single_wg", "cluster_size", "use_2cta_instrs")
    wrapper = ast.parse("def configuration(arch, head_dim, head_dim_v, block_sparse_tensors=None, score_mod=None, score_mod_bwd=None, mask_mod=None, deterministic=False):\n    pass\n").body[0]
    wrapper.body = [block, ast.Return(ast.Dict(keys=[ast.Constant(n) for n in names], values=[ast.Name(n, ast.Load()) for n in names]))]
    tree = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    namespace = {}
    exec(compile(tree, str(SOURCE / "interface.py"), "exec"), namespace)
    return namespace["configuration"]


def source_gate(filename, classname, capacity):
    text = (SOURCE / filename).read_text()
    cls = definition(text, classname)
    fn = copy.deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "can_implement"))
    fn.decorator_list = []
    namespace = {"cutlass": SimpleNamespace(Float16="F16", BFloat16="BF16"), "utils_basic": SimpleNamespace(get_smem_capacity_in_bytes=lambda arch: capacity[arch])}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE / filename), "exec"), namespace)
    return namespace["can_implement"]


def main():
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
    start = time.monotonic()
    spec = importlib.util.spec_from_file_location("fa4_configuration_patch", PATCH)
    patch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patch)
    raw = (SOURCE / "interface.py").read_bytes()
    original = raw.decode()
    candidate = patch.configured_source(raw).decode()
    assert candidate.replace(patch.FW_NEW, patch.FW_OLD).replace(patch.BW_NEW, patch.BW_OLD) == original
    original_tree, candidate_tree = ast.parse(original), ast.parse(candidate)
    altered = [a.name for a, b in zip(original_tree.body, candidate_tree.body) if ast.dump(a, include_attributes=False) != ast.dump(b, include_attributes=False)]
    assert altered == ["_get_fwd_config", "_flash_attn_bwd"]
    for bad in (b"", raw + b"\n"):
        try:
            patch.configured_source(bad)
            raise AssertionError("Unpinned source accepted")
        except ValueError:
            pass
    try:
        patch.install(None)
        raise AssertionError("Default-off failed")
    except ValueError:
        pass

    # Exercise the actual private dispatch with pure metadata stand-ins. This
    # proves dispatch identity/control only; it does not emulate FA4 arithmetic.
    class Function:
        @classmethod
        def apply(cls, *args):
            ctx = SimpleNamespace()
            ctx.save_for_backward = lambda *values: setattr(ctx, "saved_tensors", values)
            ctx.set_materialize_grads = lambda flag: setattr(ctx, "materialize", flag)
            cls.last_context = ctx
            return cls.forward(ctx, *args)
    module = ModuleType("fa4_interface_CPU_contract")
    module.__file__ = str(SOURCE / "interface.py")
    sys.modules[module.__name__] = module
    module.__dict__.update({"Optional": Optional, "Tuple": Tuple, "Callable": Callable, "torch": SimpleNamespace(Tensor=object, autograd=SimpleNamespace(Function=Function)), "BlockSparseTensorsTorch": object, "SchedulerMetadataTensorsTorch": object, "DescaleTensors": object})
    exec("from dataclasses import dataclass", module.__dict__)
    names = ("FwdConfig", "_tile_size_fwd_sm90") + patch.NAMES
    nodes = [node for node in original_tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE / "interface.py"), "exec"), module.__dict__)
    module.get_sparse_q_block_size = lambda sparse, length: None
    original_pointers = {name: getattr(module, name) for name in patch.NAMES}
    module._flash_attn_fwd.compile_cache = {"sentinel": object()}
    module._flash_attn_bwd.compile_cache = {"sentinel": object()}
    private = patch.install(module, enabled=True)
    assert all(getattr(module, name) is value for name, value in original_pointers.items())
    assert private._flash_attn_fwd.compile_cache == private._flash_attn_bwd.compile_cache == {}
    assert private._flash_attn_fwd.compile_cache is not module._flash_attn_fwd.compile_cache
    assert private._flash_attn_bwd.compile_cache is not module._flash_attn_bwd.compile_cache
    assert private.FlashAttnFunc.forward.__globals__ is private.__dict__
    assert private.FlashAttnFunc.backward.__globals__ is private.__dict__
    assert private.flash_attn_func.__globals__ is private.__dict__
    assert private._flash_attn_fwd.__globals__["_get_fwd_config"] is private._get_fwd_config
    cases = []
    for arch in (89, 90, 100, 110, 120):
        for d, dv in ((64, 64), (128, 128), (256, 256), (256, 128), (512, 512)):
            args = dict(arch=arch, head_dim=d, head_dim_v=dv, max_seqlen_q=8166, max_seqlen_k=8166, num_head_kv=1, qhead_per_kvhead=8, pack_gqa=True, batch_size=1, causal=True, local=True, window_size_left=511, window_size_right=0, num_splits=1, device=SimpleNamespace(index=0))
            before = asdict(module._get_fwd_config(**args))
            after = asdict(private._get_fwd_config(**args))
            assert (before != after) is (arch == 120 and d == dv == 256)
            cases.append(dict(arch=arch, d=d, dv=dv, original=before, configured=after))
            args["tile_mn"] = (128, 64)
            assert asdict(module._get_fwd_config(**args)) == asdict(private._get_fwd_config(**args))
    try:
        private._get_fwd_config(**(args | {"arch": 120, "num_splits": 2}))
        raise AssertionError("SM120 split guard changed")
    except AssertionError as error:
        assert "only supports" in str(error)
    prior_bwd, configured_bwd = block_function(original), block_function(candidate)
    bwd = configured_bwd(120, 256, 256)
    assert bwd == dict(m_block_size=32, n_block_size=32, num_stages_Q=1, num_stages_dO=1, num_threads=128, AtomLayoutMSdP=2, AtomLayoutNdKV=2, AtomLayoutMdQ=2, V_in_regs=False, SdP_swapAB=False, dKV_swapAB=False, dQ_swapAB=False, dQ_single_wg=False, cluster_size=1, use_2cta_instrs=False)
    for d, dv in ((64, 64), (128, 128), (256, 128), (512, 512)):
        assert prior_bwd(120, d, dv) == configured_bwd(120, d, dv)
    for field in ("block_sparse_tensors", "score_mod", "score_mod_bwd", "mask_mod", "deterministic"):
        try:
            configured_bwd(120, 256, 256, **{field: True})
            raise AssertionError("Protected backward guard changed")
        except AssertionError as error:
            assert "not supported" in str(error)

    calls = []
    private._validate_gather_bwd_kwargs = lambda *args: None
    private._flash_attn_fwd = lambda *values, **kw: (calls.append(("fw", values, kw)) or ("out", "lse", None, None, None))
    private._flash_attn_bwd = lambda *values, **kw: (calls.append(("bw", values, kw)) or ("dq", "dk", "dv"))
    q, k, v = (SimpleNamespace(shape=(1, 8166, heads, 256)) for heads in (8, 1, 1))
    assert private.flash_attn_func(q, k, v, softmax_scale=1.0, causal=True, window_size=(511, 0), num_splits=1, deterministic=False) == ("out", "lse")
    grads = private.FlashAttnFunc.backward(private.FlashAttnFunc.last_context, "incoming", None)
    assert grads[:3] == ("dq", "dk", "dv")
    assert calls[0][1][:3] == calls[1][1][:3] == (q, k, v)
    assert calls[0][2]["softmax_scale"] == calls[1][1][6] == 1.0
    assert calls[0][2]["causal"] is calls[1][1][7] is True
    assert calls[0][2]["window_size_left"] == calls[1][2]["window_size_left"] == 511
    assert calls[0][2]["window_size_right"] == calls[1][2]["window_size_right"] == 0
    assert calls[1][2]["deterministic"] is False
    assert all(getattr(module, name) is value for name, value in original_pointers.items())
    del sys.modules[module.__name__]

    # Evaluate real upstream can_implement bodies against the installed DSL's
    # literal capacity map. No CUDA/device-capability query or DSL import occurs.
    capacity_source = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/nvidia_cutlass_dsl/dsl_packages/cutlass/cutlass_dsl/cutlass.py"
    capacity_node = next(n for n in ast.parse(capacity_source.read_text()).body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SMEM_CAPACITY_MAP" for t in n.targets))
    capacity = eval(compile(ast.Expression(capacity_node.value), str(capacity_source), "eval"), {"__builtins__": {}})
    fw_gate = source_gate("flash_fwd_sm120.py", "FlashAttentionForwardSm120", capacity)
    bw_gate = source_gate("flash_bwd_sm120.py", "FlashAttentionBackwardSm120", capacity)
    assert not fw_gate("BF16", 256, 256, 128, 64, 1, 128, True, False)
    assert fw_gate("BF16", 256, 256, 64, 64, 1, 128, True, False)
    assert not bw_gate("BF16", 256, 256, 64, 64, 1, 1, 128, True, False)
    assert bw_gate("BF16", 256, 256, 32, 32, 1, 1, 128, True, False)
    assert not fw_gate("BF16", 512, 512, 128, 64, 1, 128, True, False)
    assert not bw_gate("BF16", 512, 512, 64, 64, 1, 1, 128, True, False)
    assert not fw_gate("FP8", 256, 256, 64, 64, 1, 128, True, False)
    assert not bw_gate("FP8", 256, 256, 32, 32, 1, 1, 128, True, False)
    assert (2 * 16, (4 // 2) * 16) == (32, 32)
    assert (4 * 16) > 32
    pins = [PATCH, Path(__file__), SOURCE / "interface.py", SOURCE / "flash_fwd_sm120.py", SOURCE / "flash_bwd_sm120.py", SOURCE / "flash_fwd.py", SOURCE / "flash_bwd.py", capacity_source]
    result = dict(kind="fa4_SM120_D256_private_configuration_CPU_source_proof_v1", status="passed", utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic()-start, process_image_memory_kB={line.split(":")[0]:int(line.split()[1]) for line in Path("/proc/self/status").read_text().splitlines() if line.startswith(("VmPeak:", "VmSize:", "VmHWM:", "VmRSS:"))}, inherited_exec_rusage_maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, cpu_affinity=sorted(__import__("os").sched_getaffinity(0)), source_pins=[dict(path=str(p), sha256=sha(p)) for p in pins], configuration_evidence=private.configuration_evidence, exact_source_inverse=True, altered_AST_definitions=altered, default_off=True, unchanged_module_pointers=True, private_entry_compile_caches=True, actual_scalar_fwd_configuration_cases=cases, actual_SM120_backward_config=bwd, original_protected_guards_retained=True, pure_metadata_autograd_dispatch_preserves_scale_causal_window_and_GQA=True, scalar_can_implement=dict(capacity_bytes=capacity["sm_120"], original_D256_FW=False, configured_D256_FW=True, original_D256_BW=False, configured_D256_BW=True, D512_unchanged_default_reject=True, FP8_rejected=True), shared_memory_bytes=dict(configured_forward_QKV=98304, configured_backward_Q_K_V_dO=65536, source_derived_backward_with_P_dS_LSE_dPsum_estimate=69888), qualifications=dict(runtime_import_and_compile=None, forward_backward_accuracy=None, performance=None, training_quality=None), scope="Pure upstream source/configuration and metadata dispatch only. The framework is represented by stand-ins solely for private dispatch; no arithmetic is emulated. Shared-storage compiler/register/resource limits remain unknown until actual launch.", GPU_or_framework_imports=False)
    assert not any(name in sys.modules for name in ("torch", "cutlass", "flash_attn"))
    OUTPUT.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"status":result["status"], "output":str(OUTPUT), "sha256":sha(OUTPUT), "seconds":result["seconds"], "process_image_memory_kB":result["process_image_memory_kB"]}))


if __name__ == "__main__":
    main()
