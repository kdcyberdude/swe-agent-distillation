"""CPU44 scalar/descriptor proof of the new generic assembly; no frameworks."""
import ast
import hashlib
import inspect
import json
import math
import os
import resource
import struct
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

START = time.monotonic()
H = Path(__file__).resolve().parent
P = "sft31-current-attention-fused-pack-training-resume-20261010-"
resource.setrlimit(resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30))
checks, pins, source_reads = {}, {}, []
read_bytes = Path.read_bytes


def check(name, value):
    if not value:
        raise AssertionError(name)
    checks[name] = True


def counted_read(path):
    check("named_source_only", path.parent == H and path.suffix == ".py")
    raw = read_bytes(path)
    source_reads.append(len(raw))
    check("logical_source_reads_under32MiB", sum(source_reads) <= 32 * 2**20)
    pins[str(path)] = dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    return raw


Path.read_bytes = counted_read
candidate_path = H / (P + "candidate-v1.py")
candidate = ModuleType("independent_generic_fused_pack")
candidate.__file__ = str(candidate_path)
exec(compile(candidate_path.read_bytes(), str(candidate_path), "exec"), candidate.__dict__)
try:
    candidate.create(None)
except RuntimeError:
    check("default_off_before_sources_and_runtime_kernel", len(source_reads) == 1)
else:
    raise AssertionError("Default off")
old, new = candidate._source("base"), candidate.render()
check("thirteen_unique_seams_whole_generic_inverse", len(candidate.seams()) == 13 and candidate.inverse(new) == old)
base_tree, new_tree = ast.parse(old), ast.parse(new)


def nested(tree, name):
    create = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "create")
    return ast.dump(next(n for n in create.body if isinstance(n, ast.FunctionDef) and n.name == name), include_attributes=False)


check("unchanged_validate_flags_probability_mm", all(nested(base_tree, n) == nested(new_tree, n) for n in ("validate", "flags", "probability", "mm")))
check("unchanged_FP32_delta_and_explicit_zero_accumulators", new.count("delta = (p*dp).sum(dim=-1,keepdim=True)") == 1 and all(new.count(x) == old.count(x) == 1 for x in ("dq = torch.zeros_like", "dk = torch.zeros_like", "dv = torch.zeros_like")))
check("analytic_query0_only_and_original_orders", "if valid_count(0,total,window) != 1:" in new and "reversed(range(0,32,groups))" in new and "for h in range(groups):" in new and "blocks(total,window,reverse=True)" in new)
fused = candidate._load("fused")
check("exact_frozen_separate_RN_kernel_and_3_7_1_lazy_binding", 'sub.rn.f32' in fused.KERNEL_SOURCE and 'mul.rn.f32' in fused.KERNEL_SOURCE and 'triton.__version__!="3.7.1"' in candidate._source("fused"))

# Interpret the REAL frozen kernel on tiny irregular strides; no Triton import.
def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def bits(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def from_bits(x): return struct.unpack("<f", struct.pack("<I", x))[0]
def bf16(x):
    b = bits(x)
    return from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)


class Scalar:
    def __init__(self, value, dtype="f32"): self.value, self.dtype = value, dtype
    def to(self, dtype, fp_downcast_rounding=None):
        if dtype == "bf16":
            check("BF16_explicit_RTNE", fp_downcast_rounding == "rtne")
            return Scalar(bf16(self.value), "bf16")
        check("BF16_FP32_widen_no_new_rounding", dtype == "f32" and fp_downcast_rounding is None)
        return Scalar(self.value)


class Ptr:
    def __init__(self, data, offset=0): self.data, self.offset = data, offset
    def __add__(self, n): return Ptr(self.data, self.offset + n)


class Language:
    constexpr = object(); float32 = "f32"; bfloat16 = "bf16"; lane = 0
    def program_id(self, _): return 0
    def arange(self, a, b): return self.lane
    def load(self, p, mask, other): return Scalar(p.data[p.offset] if mask else other)
    def store(self, p, value, mask):
        if mask: p.data[p.offset] = value.value
    def where(self, condition, a, b): return Scalar(a) if condition else b
    def inline_asm_elementwise(self, asm, constraints, args, *, dtype, is_pure, pack):
        check("scalar_explicit_separate_RN_operations", constraints == "=f,f,f" and dtype == "f32" and is_pure and pack == 1 and all(x.dtype == "f32" for x in args))
        if asm == "sub.rn.f32 $0, $1, $2;": return Scalar(f32(args[0].value - args[1].value))
        if asm == "mul.rn.f32 $0, $1, $2;": return Scalar(f32(args[0].value * args[1].value))
        raise AssertionError(asm)


tl = Language()
kn = dict(triton=SimpleNamespace(jit=lambda f: f), tl=tl)
exec(compile(fused.KERNEL_SOURCE, str(candidate_path) + ":scalar_kernel", "exec"), kn)
scalar_cases = []
for g, l, k in ((2, 3, 5), (8, 2, 3)):
    for zero in (False, True):
        ps, gs, ds = (l*k*3+11, k*3+2, 2), (l*k*4+19, k*4+3, 3), (l*5+7, 5)
        pp, ddp, delta, high, low, expected = {}, {}, {}, {}, {}, {}
        samples = (0.5, from_bits(0x3f808000), from_bits(0x3f818000), f32(1e-39), -0.0, 0.25)
        n = g*l*k
        for i in range(n):
            h, row, key = i//(l*k), (i//k)%l, i%k
            pp[h*ps[0]+row*ps[1]+key*ps[2]] = samples[i % len(samples)]
            ddp[h*gs[0]+row*gs[1]+key*gs[2]] = samples[(i+1) % len(samples)]
            delta[h*ds[0]+row*ds[1]] = f32((h+row)*0.03125)
        for i in range(n):
            h, row, key = i//(l*k), (i//k)%l, i%k
            d = f32(pp[h*ps[0]+row*ps[1]+key*ps[2]] * f32(ddp[h*gs[0]+row*gs[1]+key*gs[2]]-delta[h*ds[0]+row*ds[1]]))
            d = 0.0 if zero and row == 0 else d
            hi = bf16(d)
            expected[i] = bits(hi), bits(bf16(f32(d-hi)))
        for i in range(n+3):
            tl.lane = i
            kn["_kernel"](Ptr(pp), Ptr(ddp), Ptr(delta), Ptr(high), Ptr(low), n, l, k, *ps, *gs, *ds, zero, BLOCK=256)
        check("strided_group_"+str(g)+"_complete_bit_planes_zero_"+str(zero), len(high) == len(low) == n and all((bits(high[i]), bits(low[i])) == expected[i] for i in range(n)))
        scalar_cases.append(dict(group=g, length=l, keys=k, zero_first=zero, complete_writes=n, masked_tail=3, separate_rounding_bits=True))

# Reuse exactly three descriptor definitions, not any inherited proof suite.
descriptor_path = H / "sft31-current-attention-centered-BF16-resume-20261010-proof-v1.py"
raw = descriptor_path.read_bytes()
check("descriptor_source_pin", hashlib.sha256(raw).hexdigest() == "646ed871962a2b1947fc21edd8220714572207133f5e49a394fbe58dee10200a")
defs = [n for n in ast.parse(raw).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ("broadcast", "Descriptor", "Torch")]
check("only_three_descriptor_definitions_no_suite_replay", len(defs) == 3)
calls = dict(mm=0, copy=0, outer_add=0, analytic_zero=0)
device = SimpleNamespace(type="cuda")
dn = dict(check=check, calls=calls, device=device, SimpleNamespace=SimpleNamespace, math=math)
exec(compile(ast.Module(body=defs, type_ignores=[]), str(descriptor_path)+":definitions_only", "exec"), dn)
Descriptor, Torch = dn["Descriptor"], dn["Torch"]
storage_number, storage, reads, launches = 0, {}, {}, []
p_planes = []
old_init = Descriptor.__init__


def tracked_init(self, *a, **kw):
    global storage_number
    old_init(self, *a, **kw)
    storage_number += 1
    self.storage_id = storage_number
    storage[self.storage_id] = True


Descriptor.__init__ = tracked_init
old_to = Descriptor.to
def tracked_to(self, dtype):
    result = old_to(self, dtype)
    if self.dtype == "f32" and dtype == "bf16" and len(self.shape) == 3 and self.shape[0] in (2,8):
        p_planes.append(result.storage_id)
    return result
Descriptor.to = tracked_to
for method in ("reshape", "transpose", "__getitem__", "unsqueeze"):
    original = getattr(Descriptor, method)
    def view(self, *a, _original=original, **kw):
        result = _original(self, *a, **kw)
        result.storage_id = self.storage_id
        return result
    setattr(Descriptor, method, view)
Descriptor.numel = lambda self: math.prod(self.shape)
def stride(self):
    if hasattr(self, "_strides"): return self._strides
    out, step = [], 1
    for v in reversed(self.shape): out.append(step); step *= v
    return tuple(reversed(out))
Descriptor.stride = stride
original_mm = Torch.mm
def mm(a, b, *, out_dtype):
    check("pack_complete_written_before_mm_consumer", storage[a.storage_id] and storage[b.storage_id])
    reads[a.storage_id] = reads.get(a.storage_id, 0)+1
    return original_mm(a, b, out_dtype=out_dtype)
Torch.mm = staticmethod(mm)
def empty(shape, *, dtype, device):
    check("private_empty_only_inside_fill_suppressed_scope", not Torch.utils.deterministic.fill_uninitialized_memory)
    out = Descriptor(shape, dtype)
    storage[out.storage_id] = False
    return out
Torch.empty = staticmethod(empty)
Torch.are_deterministic_algorithms_enabled = staticmethod(lambda: True)
Torch.utils = SimpleNamespace(deterministic=SimpleNamespace(fill_uninitialized_memory=True))


class KernelStandin:
    fail = None
    def __getitem__(self, grid):
        def launch(*a, **kw):
            if self.fail is not None: raise self.fail
            p, dp, delta, high, low, n, l, k, *rest = a
            check("actual_launch_3_7_1_RN_options_and_strides", grid == ((n+255)//256,) and kw == dict(BLOCK=256, num_warps=4, enable_fp_fusion=False, enable_reflect_ftz=False) and rest == [*p.stride(), *dp.stride(), *delta.stride()[:2], l == 1024])
            check("actual_complete_distinct_dS_planes", high.shape == low.shape == p.shape == dp.shape and high.dtype == low.dtype == "bf16" and n == math.prod(p.shape) and high.storage_id != low.storage_id and high.storage_id not in (p.storage_id, dp.storage_id, delta.storage_id) and low.storage_id not in (p.storage_id, dp.storage_id, delta.storage_id))
            storage[high.storage_id] = storage[low.storage_id] = True
            launches.append(dict(shape=p.shape, elements=n, start=0 if rest[-1] else 1024, planes=(high.storage_id, low.storage_id)))
        return launch


kernel_standin = KernelStandin()
candidate._bind_kernel = lambda: kernel_standin  # CPU-only stand-in; no CUDA claim.
core = candidate.create(Torch, enabled=True)
original_forward = inspect.getclosurevars(core.forward).nonlocals["function"]
original_vjp = inspect.getclosurevars(core.vjp).nonlocals["function"]
check("actual_bound_generic_FW_VJP_global_identity", original_forward.__globals__ is original_vjp.__globals__ and original_vjp.__globals__["_fused_pack"].__closure__ is not None)
check("bound_pointwise_torch_kernel_identity", inspect.getclosurevars(original_vjp.__globals__["_fused_pack"]).nonlocals == dict(torch=Torch, kernel=kernel_standin))
check("actual_generic_validate_signature_preserved", str(inspect.signature(core.validate)) == "(q, k, v, go=None, window=None)")
lengths = [[1434,1524,1530,1784,1482,1614], [1924,1812,1696,1952,1851,1600], [1847,1665,1789,1506,1617,1506], [1225,1423,1877,1933,1581,1935], [1627,1494,1308,1303,1786,1253], [1524,1294,1581,1934,1950,1749]]
results = []
for rank, row in enumerate(lengths):
    for batch, total in enumerate(row):
        for scope, g, kv, dim, window in (("local",2,16,256,1024), ("global",8,4,512,None)):
            before = dict(core.ledger); bp = dict(core.packing_ledger); bf = dict(core.fused_ledger); first = len(launches); first_p = len(p_planes)
            q = Descriptor((1,32,total,dim)); k = Descriptor((1,kv,total,dim)); v = Descriptor(k.shape); go = Descriptor((1,total,32,dim))
            q._strides = (32*total*dim, total*dim, dim, 1)
            Torch.utils.deterministic.fill_uninitialized_memory = bool((rank+batch) % 2)
            incoming = Torch.utils.deterministic.fill_uninitialized_memory
            y = core.forward(q,k,v,window); gradients = core.vjp(q,k,v,go,window)
            mm_count, fw, bw, fused_count = (480,96,384,32) if scope == "local" else (312,24,288,8)
            s = 1024**2 + (total-1024)*(total-1 if window else total)
            check("all36_variableT_both_geometries_outputs_and_restoration", y.shape == go.shape and [x.shape for x in gradients] == [q.shape,k.shape,v.shape] and all(x.dtype == "bf16" for x in (y,*gradients)) and Torch.utils.deterministic.fill_uninitialized_memory == incoming)
            check("dynamic_expected_mm_counts", core.ledger["forward_mm"]-before["forward_mm"] == fw and core.ledger["backward_mm"]-before["backward_mm"] == bw and core.ledger["FP32_output_mm"]-before["FP32_output_mm"] == mm_count)
            check("dynamic_pack_and_fused_counts", core.packing_ledger["forward_pack_calls"]-bp["forward_pack_calls"] == fused_count and core.packing_ledger["backward_pack_calls"]-bp["backward_pack_calls"] == 2*fused_count and core.packing_ledger["forward_packed_elements"]-bp["forward_packed_elements"] == 32*s and core.packing_ledger["backward_packed_elements"]-bp["backward_packed_elements"] == 64*s and core.fused_ledger["launches"]-bf["launches"] == fused_count and core.fused_ledger["elements"]-bf["elements"] == 32*s)
            current = launches[first:]
            check("reverse_chunks_and_shared_dQ_dK_plane_views", len(current) == fused_count and all(x["start"] == 1024 for x in current[:fused_count//2]) and all(x["start"] == 0 for x in current[fused_count//2:]) and all(reads[sid] == g+1 for x in current for sid in x["planes"]))
            current_p = p_planes[first_p:]
            check("all_four_group_planes_written_independent_and_consumed", len(current_p) == 2*fused_count and len(set(current_p)) == len(current_p) and all(storage[sid] and reads[sid] == g for sid in current_p) and not set(current_p).intersection(sid for x in current for sid in x["planes"]))
            check("analytic32_and_ordered_GQA_outer_counts", core.ledger["analytic_one_key_rows"]-before["analytic_one_key_rows"] == 32 and core.ledger["KV_group_adds"]-before["KV_group_adds"] == 4*kv*(g-1) and core.ledger["outer_KV_adds"]-before["outer_KV_adds"] == 4*kv)
            results.append(dict(rank=rank,batch=batch,T=total,scope=scope,mm=mm_count,fused=fused_count,packed_elements=32*s))
check("four_physical_planes_source_not_extra_dS_allocations", new.count('p_high,p_low = pack(p,"backward")') == 1 and new.count("ds_high,ds_low = _fused_pack") == 1 and "pack(ds" not in new)
check("actual_fill_ledger_144_completed_restored", core.fill_ledger["entries"] == core.fill_ledger["completed"] == core.fill_ledger["restored"] == 144 and set(core.fill_ledger["incoming"]) == {False,True} and not core.fill_ledger["secondary_errors"])
check("original_core_ledger_keys_and_all_strict_flags_unchanged", set(core.ledger) == {"forward_mm","backward_mm","FP32_output_mm","BF16_input_mm","analytic_one_key_rows","KV_group_adds","outer_KV_adds"} and core.flags() == [True,False,False,False,False])
Torch.utils.deterministic.fill_uninitialized_memory = True
primary = ValueError("actual compiled VJP kernel stand-in failure")
kernel_standin.fail = primary
try:
    core.vjp(q,k,v,go,window)
except ValueError as error:
    check("actual_VJP_primary_identity_and_fill_finally_restoration", error is primary and Torch.utils.deterministic.fill_uninitialized_memory and core.fill_ledger["entries"] == 145 and core.fill_ledger["completed"] == 144 and core.fill_ledger["restored"] == 145)
else: raise AssertionError("Injected primary")
kernel_standin.fail = None

pointwise = candidate._pointwise(Torch, kernel_standin)
Torch.utils.deterministic.fill_uninitialized_memory = False
for g, window in ((2,1024),(8,None)):
    p = Descriptor((g,201,1224 if window else 1225),"f32")
    dp = Descriptor(p.shape,"f32"); delta = Descriptor((g,201,1),"f32")
    p._strides=(201*p.shape[-1]*3+7,p.shape[-1]*3+1,2)
    dp._strides=(201*p.shape[-1]*4+9,p.shape[-1]*4+1,3)
    delta._strides=(201*5+1,5,1)
    pointwise(p,dp,delta,1024,1225,window,g)
    check("noncontiguous_positive_operand_strides_passed_unchanged", launches[-1]["shape"] == p.shape)
    p._strides=(0,3,1)
    try: pointwise(p,dp,delta,1024,1225,window,g)
    except ValueError: check("reject_zero_or_negative_kernel_operand_strides",True)
    else: raise AssertionError("Invalid stride")
    try: pointwise(p,dp,delta,1024,1224,window,g)
    except ValueError: check("reject_outside_original_variableT",True)
    else: raise AssertionError("Invalid T")
Torch.utils.deterministic.fill_uninitialized_memory = True
check("no_framework_GPU_compile_tensor_trace_imports", not any(n == "torch" or n.startswith(("torch.","triton","numpy","safetensors")) for n in sys.modules))
check("CPU44_emptyCVD_math1_4GiB_under120s", os.sched_getaffinity(0) == {44} and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and all(os.environ[x] == "1" for x in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")) and resource.getrlimit(resource.RLIMIT_AS)[0] == 4*2**30 and time.monotonic()-START < 120)
out = H / (P+"proof-v1.json")
check("append_only_new_receipt", not out.exists())
receipt = dict(schema="generic_centered_fused_pack_training_source_proof_v1", passed=True, checks_count=len(checks), checks=checks, source_pins=pins, logical_source_bytes=sum(source_reads), whole_inverse=True, rendered_source_sha256=hashlib.sha256(new.encode()).hexdigest(), scalar_cases=scalar_cases, variable_T_descriptor_cases=results, physical_pack_planes="P high/low + dS high/low", inherited_suite_replays=0, ordinary_mm_descriptor_calls=36*(480+312), framework_imports=0, GPU_calls=0, CUDA_compile_calls=0, tensor_reference_trace_reads=0, wall_seconds=time.monotonic()-START, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, qualification={k:False for k in ("numerical","pilot","training_quality","controlled_speed","sustained","hardware_limit")}, limits="Scalar proof verifies the frozen kernel's indexing and separate-rounding operations, not generated CUDA. Descriptor complete-write/view checks prove the new source contract; current-stream device ordering, fit, variable-T CUDA parity and learner quality remain unmeasured.")
out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print(json.dumps(dict(passed=True,checks_count=len(checks),cases=len(results),wall_seconds=receipt["wall_seconds"],logical_source_bytes=receipt["logical_source_bytes"],peak_RSS_KiB=receipt["peak_RSS_KiB"])))
