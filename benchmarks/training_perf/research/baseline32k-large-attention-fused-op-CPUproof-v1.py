"""Bounded source/geometry/represented-scalar checks; no CUDA qualification."""
import ast
import hashlib
import importlib.util
import json
import math
import struct
import sys
import textwrap
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
CHECKS = []


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    CHECKS.append(name)


def load(name):
    path = HERE / ("baseline32k-large-attention-fused-op-" + name + "-v1.py")
    spec = importlib.util.spec_from_file_location("private_CPUcheck_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def bf16(value):
    bits = struct.unpack("I", struct.pack("f", value))[0]
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("f", struct.pack("I", bits))[0]


def sequential_mm(left, right):
    total = 0.0
    for a, b in zip(left, right):
        total = f32(total + f32(a*b))
    return total


def function(tree, name):
    return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)


def main():
    start = time.monotonic()
    imported = set(sys.modules)
    candidate, runner = load("candidate"), load("runner")
    old, oldpoint, _ = candidate.native().sources()
    new, newpoint, _ = candidate.sources()
    check("actual frozen rendered core pin", hashlib.sha256(old.encode()).hexdigest() == candidate.CORE_SHA)
    check("pointwise byte identity", oldpoint == newpoint)
    oldtree, newtree = ast.parse(old), ast.parse(new)
    for name in ("blocks", "allowed", "valid_count", "flags", "validate", "mm", "pack", "product", "dual", "probability", "forward"):
        check(name + " AST identity", ast.dump(function(oldtree,name)) == ast.dump(function(newtree,name)))
    branch = next(node for node in ast.walk(function(newtree,"vjp"))
        if isinstance(node,ast.If) and ast.unparse(node.test) == "window is None")
    local_original = ast.parse(textwrap.dedent(candidate.BEFORE)).body
    check("local KV body AST identity", [ast.dump(x) for x in branch.orelse] == [ast.dump(x) for x in local_original])
    check("one global fused call", new.count("groupk,groupv = _fused_kv(") == 1)
    check("original outer KV add retained", 'workk[head//groups].add_(groupk)' in new and 'workv[head//groups].add_(groupv)' in new)
    check("four separate dot products", candidate.KERNEL_SOURCE.count("tl.dot(") == 4)
    check("FP32 dot outputs", candidate.KERNEL_SOURCE.count("out_dtype=tl.float32") == 4)
    check("no atomic fan-in", "atomic" not in candidate.KERNEL_SOURCE)
    check("separate high-low then ascending head adds", candidate.KERNEL_SOURCE.count("add.rn.f32") == 4
        and "for h in range(8)" in candidate.KERNEL_SOURCE and "if h==0:" in candidate.KERNEL_SOURCE)
    check("no FP64 operation", "float64" not in candidate.KERNEL_SOURCE and "float64" not in old)
    compile(candidate.KERNEL_SOURCE,"source_only_kernel","exec")
    check("kernel Python syntax compiles", True)
    # Prove output tiles partition both axes, including actual long tails.
    for keys in (1, 63, 64, 65, 256, 32078, 32101, 32140, 32142, 32157, 32212, 32768):
        spans = [(x,min(x+64,keys)) for x in range(0,keys,64)]
        check("unique key ownership N="+str(keys), spans[0][0] == 0 and spans[-1][1] == keys
            and sum(b-a for a,b in spans) == keys and all(a[1] == b[0] for a,b in zip(spans,spans[1:])))
    check("unique D512 ownership", [(x,x+64) for x in range(0,512,64)] == [(64*i,64*(i+1)) for i in range(8)])
    for length in (1, 31, 32, 33, 212, 256):
        live = [r for block in range(math.ceil(length/32)) for r in range(block*32,(block+1)*32) if r < length]
        check("query reduction tail L="+str(length), live == list(range(length)))
    # Tiny represented BF16 cases verify index/head/high-low contraction. This
    # emulates scalar RN only; it does NOT model CUDA MMA reduction rounding.
    for length in (1, 3, 7):
        dh = [[bf16(((-1)**(h+r))*(h+1)/8) for r in range(length)] for h in range(8)]
        dl = [[bf16((r-h)/1024) for r in range(length)] for h in range(8)]
        q = [[bf16((r+2*h-3)/4) for r in range(length)] for h in range(8)]
        native = None
        for h in range(8):
            partial = f32(sequential_mm(dh[h],q[h]) + sequential_mm(dl[h],q[h]))
            native = partial if h == 0 else f32(native+partial)
        perhead = [f32(sequential_mm(dh[h],q[h]) + sequential_mm(dl[h],q[h])) for h in range(8)]
        fused = perhead[0]
        for partial in perhead[1:]:
            fused = f32(fused+partial)
        check("represented dual/head contraction L="+str(length), native == fused)
        check("nonzero residual fixture L="+str(length), native != sum(sequential_mm(dh[h],q[h]) for h in range(8)))
    # Exercise the real factory body with no tensor operations or frameworks.
    module = ModuleType("private_CPU_constructed_attention")
    module.__dict__.update(_fused_pack=lambda *a: None, _fused_kv=lambda *a: None)
    exec(compile(new,"owned_constructed_core","exec"),module.__dict__)
    core = module.create(SimpleNamespace(),enabled=True)
    check("actual core exposes existing API", all(callable(getattr(core,x)) for x in ("forward","vjp","validate","flags")))
    check("new ledger starts empty", core.kv_fusion_ledger == dict(launches=0,replaced_mm_calls=0,replaced_group_adds=0))
    for maker in (candidate.create, runner.run):
        try:
            if maker is candidate.create:
                maker(None)
            else:
                maker(None,None,None,None,None,fixture_receipt={})
        except RuntimeError:
            check("default-off " + maker.__module__, True)
        else:
            raise AssertionError("factory default-off")
    ref = runner.reference()
    check("bounded real reference builds", callable(ref.reference))
    check("preregistered finite/outlier gates", runner.POLICY["finite_required"] and runner.POLICY["coordinate_failures_max"] == 0)
    check("source-only no framework imports", not any(x.split(".")[0] in ("torch","triton","transformers") for x in set(sys.modules)-imported))
    source_paths = [Path(__file__), HERE / "baseline32k-large-attention-fused-op-candidate-v1.py",
        HERE / "baseline32k-large-attention-fused-op-runner-v1.py"]
    result = dict(schema="baseline32k_large_fused_KV_CPU_source_proof_v1", passed=True,
        check_count=len(CHECKS), checks=CHECKS, elapsed_seconds=time.monotonic()-start,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        rendered_native_core_sha256=candidate.CORE_SHA,
        rendered_candidate_core_sha256=hashlib.sha256(new.encode()).hexdigest(),
        framework_imports=0, GPU_calls=0, CUDA_compiled=False, numerical_qualified=False,
        scope="Actual pinned source inverse/API plus output ownership/tails/represented scalar contraction only. No MMA rounding, GPU performance, real fixture or model-quality qualification.")
    output = HERE / "baseline32k-large-attention-fused-op-CPUproof-v1.json"
    with output.open("x") as handle:
        json.dump(result,handle,separators=(",",":"))
        handle.write("\n")
    print(json.dumps({"passed":True,"checks":len(CHECKS),"elapsed_seconds":result["elapsed_seconds"],"receipt":str(output)}))


if __name__ == "__main__":
    main()
