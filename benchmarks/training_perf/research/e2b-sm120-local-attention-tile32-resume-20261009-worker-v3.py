"""Default-off retained local operation with original lease/resource guards."""
import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import e2b_query_tiled_attention_operation_resume_20261008 as original

PREFIX = "e2b-sm120-local-attention-tile32-resume-20261009-"
WORKER = Path(__file__).resolve()
KERNEL = HERE / (PREFIX + "candidate-v3.py")
CASES = [["local513", 513, 256, 512], ["local1025", 1025, 256, 512]]
POLICY = {**original.POLICY, "query_tile": 32, "host_RAM_GiB": 8}


def load_candidate():
    spec = importlib.util.spec_from_file_location("_e2b_private_tile32_candidate", KERNEL)
    candidate = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = candidate
    spec.loader.exec_module(candidate)
    return candidate


def prior(plan):
    path = Path(plan["original_runtime"]["path"])
    original.require(original.sha(path) == plan["original_runtime"]["sha256"], "Retained original runtime changed")
    runtime = json.loads(path.read_text())
    original.require(runtime["completed"] is True and runtime["Torch_git"] == "cf30153c4c131c8164ee7798e5022d810682e2cb", "Original represented case provenance differs")
    selected = runtime["cases"][:2]
    original.require(len(selected) == len(CASES), "Both retained local cases required")
    for row, case in zip(selected, CASES):
        original.require([row["case"], row["tokens"], row["head_dim"], row["window"]] == case
                         and original.sha(row["proof"]["path"]) == row["proof"]["sha256"], "Retained local proof differs")
    return selected


def replace(code, before, after):
    original.require(code.count(before) == 1, "Unique retained operation seam differs: " + before[:60])
    return code.replace(before, after, 1)


def source():
    raw = Path(original.__file__).read_text()
    node = next(node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef) and node.name == "run")
    code = ast.get_source_segment(raw, node)
    code = replace(code, "plan=json.loads(plan_path.read_text());admit(plan,os.environ,os.sched_getaffinity(0))",
                   "plan=json.loads(plan_path.read_text());admit(plan,os.environ,os.sched_getaffinity(0));prior_cases=prior(plan)")
    code = replace(code, "<=16*2**30", "<=8*2**30")
    code = replace(code, "    from transformers.models.gemma4.modeling_gemma4 import repeat_kv\n    import e2b_attention_candidate_v2_integration as native\n    import e2b_query_tiled_attention_resume_20261008 as tiled\n",
                   "    native=load_candidate();tiled=native\n")
    begin = code.index("        for case_index,(name,tokens,dim,window) in enumerate(CASES):")
    end = code.index("            tensors={key:value.detach().contiguous().cpu()", begin)
    code = replace(code, code[begin:end], '''        for case_index,(name,tokens,dim,window) in enumerate(CASES):
            from safetensors.torch import load_file
            retained=prior_cases[case_index];stored=load_file(retained['proof']['path'],device='cpu')
            q,k,v,incoming,mask=[stored['input.'+key].to(device='cuda') for key in ('Q','K','V','gY','mask')]
            require(bool(torch.isfinite(incoming).all()),'Represented incoming gradient must be finite')
''')
    code = replace(code, "[('native',native.attention_forward),('candidate',tiled.attention_forward),('candidate_repeat',tiled.attention_forward)]",
                   "[('candidate',tiled.attention_forward),('candidate_repeat',tiled.attention_forward)]")
    begin = code.index("            leaves=[x.double().detach().requires_grad_()")
    end = code.index("            proof=output/(name", begin)
    code = replace(code, code[begin:end], '''            for key in ('Y','gQ','gK','gV'):
                tensors['reference64.'+key]=stored['reference64.'+key]
''')
    code = replace(code, "            del leaves,scores,probabilities,y,gradients,q,k,v,incoming,mask,tensors,rows,cols,allowed",
                   "            del q,k,v,incoming,mask,tensors,stored")
    code = replace(code, "'reference_arithmetic':'F64_full_row_QK_softmax_AV_autograd_shared_GQA8'",
                   "'original_represented_proof':retained['proof'],'reference_arithmetic':'Reused pinned original full-row F64 reference; zero new reference GEMMs'")
    code = replace(code, "        final=gate()", "        final=gate()\n        for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Post-operation source changed:'+path)")
    code = replace(code, "'schema':'e2b_query_tiled_attention_operation_v1'", "'schema':'e2b_sm120_local_tile32_operation_v1'")
    code = replace(code, "write(output/'tiled-attention-operation.json',result)", "write(output/'tile32-local-operation.json',result)")
    return code


def run(plan_path, output):
    plan = json.loads(plan_path.read_text())
    original.require(plan.get("root_compile_operation_admission") is True, "Root must admit this first compile/operation decision")
    original.require(os.environ.get("FLASH_ATTENTION_ARCH") in (None, "120", "sm_120")
                     and os.environ.get("CUTE_DSL_ARCH") in (None, "sm_120"), "Ambient architecture override differs")
    os.environ["FLASH_ATTENTION_ARCH"] = "sm_120"
    os.environ["CUTE_DSL_ARCH"] = "sm_120"
    # The overlay must not reuse artifacts fingerprinted from its unpatched base.
    os.environ["FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED"] = "0"
    scope = {**vars(original), "__file__": str(WORKER), "KERNEL": KERNEL, "CASES": CASES, "POLICY": POLICY,
             "prior": prior, "load_candidate": load_candidate}
    scope["admit"] = types.FunctionType(original.admit.__code__, scope, original.admit.__name__, original.admit.__defaults__)
    exec(compile(source(), __file__ + ":retained-local-original-guarded-worker", "exec"), scope)
    return scope["run"](plan_path, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"dispatch_allowed":false,"framework_GPU_calls":0,"compilations":0}')
        return
    original.require(args.plan and args.output, "Exact root plan and fresh output required")
    run(args.plan, args.output)


if __name__ == "__main__":
    main()
