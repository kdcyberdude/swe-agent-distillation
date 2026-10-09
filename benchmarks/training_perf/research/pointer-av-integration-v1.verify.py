"""CPU-only integration wiring and custom covered-work checks."""
import ast
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def load(name, path):
    spec = spec_from_file_location(name, str(path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(2)
    directory = Path(__file__).resolve().parent
    root = directory.parents[2]
    wrapper = load("pointer_integration_wrapper_test", directory / "pointer-av-integration-v1.window_pointer_av.py")
    counter = load("pointer_integration_counter_test", directory / "pointer-av-integration-v1.flops.py")
    wrapper.extension = lambda: SimpleNamespace(forward=lambda p, v, tokens: torch.empty((1, 8, p.shape[2], 64, 256), dtype=torch.bfloat16))
    checks = []
    for tokens in [7402, 8166]:
        blocks, width = (tokens+63)//64, 640+tokens%64
        probability = torch.empty((1,8,blocks,64,577))
        value = torch.empty((1,1,tokens,256),dtype=torch.bfloat16)
        arithmetic = counter.MatrixArithmetic("cpu")
        for phase in ["forward","backward"]:
            arithmetic.phase = phase
            with arithmetic:
                output = wrapper.pointer_av(probability,value,tokens)
            assert output.shape == (1,8,blocks,64,256)
            assert arithmetic.executed[phase] == 2*8*blocks*64*width*256
            assert arithmetic.pointer_av_calls[phase] == 1
            assert arithmetic.aten_calls[phase] == 0
        checks.append(f"T{tokens}: customAV counted exactly once eachphase, paddedMNK work correct, no double ATen count")
        del probability,value,output
    arithmetic = counter.MatrixArithmetic("cpu")
    with arithmetic:
        torch.mm(torch.ones(3,4),torch.ones(4,5))
    assert arithmetic.executed["forward"] == 120 and arithmetic.aten_calls["forward"] == 1
    assert arithmetic.pointer_av_calls == {"forward":0,"backward":0}
    checks.append("Existing MM observer work unchanged and custom counter zero")

    original = ast.parse((root / "benchmarks/training_perf/window_attention.py").read_text())
    draft = ast.parse((directory / "pointer-av-integration-v1.window_attention.py").read_text())
    before = next(n for n in original.body if isinstance(n,ast.ClassDef) and n.name=="WindowForward")
    after = next(n for n in draft.body if isinstance(n,ast.ClassDef) and n.name=="WindowForward")
    backward_before = next(n for n in before.body if isinstance(n,ast.FunctionDef) and n.name=="backward")
    backward_after = next(n for n in after.body if isinstance(n,ast.FunctionDef) and n.name=="backward")
    assert ast.dump(backward_before)==ast.dump(backward_after)
    checks.append("Native dQ/dK/dV/GQA and softmaxVJP/compactdP backward AST untouched")
    cls = next(n for n in draft.body if isinstance(n,ast.ClassDef) and n.name=="WindowPackedPointerAV")
    assert isinstance(cls.bases[0],ast.Name) and cls.bases[0].id=="WindowPackedAV"
    assert "WindowPackedAV.forward(ctx, query, key, value, mask)" in ast.unparse(cls)
    checks.append("Pointer candidate inherits all original AV save/backward flags and changes only forward primitive")
    assert not torch.cuda.is_initialized()
    checks.append("No CUDA context created by CPU checks")
    sources = [directory / ("pointer-av-integration-v1."+name) for name in ["window_pointer_av.py","window_attention.py","flops.py","fused_softmax.py","sft.py","patch"]]
    report={"scope":"CPU wiring/observer/backward preservation checks; CUDA arithmetic covered by retained actualcase numerical proofs, fullmodel integration not yet run", "checks":checks,
            "source_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    with (directory / "pointer-av-integration-v1.verification.json").open("x") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
