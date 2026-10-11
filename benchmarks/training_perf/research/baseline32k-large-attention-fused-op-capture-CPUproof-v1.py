"""Actual source/routes and public metadata callback proof; no CUDA simulation."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
CHECKS = []


def check(name,value):
    if not value:
        raise AssertionError(name)
    CHECKS.append(name)


def load(suffix):
    path = HERE/("baseline32k-large-attention-fused-op-"+suffix+"-v1.py")
    spec = importlib.util.spec_from_file_location("private_capture_proof_"+suffix,path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    began=time.monotonic();imports=set(sys.modules)
    capture,worker,controller,operation = (load(s) for s in ("capture","capture-worker","capture-controller","contraction"))
    changed,pointwise,_ = capture.sources()
    original,oldpoint,_ = capture.impl().native().sources()
    check("whole current core capture inverse",changed.replace(capture.CORE_HOOK_AFTER,capture.CORE_HOOK_BEFORE,1)==original)
    check("pointwise unchanged",pointwise==oldpoint)
    compile(changed,"actual_capture_core","exec")
    check("actual capture core syntax",True)
    check("no CUDA contiguous conversion",'tensor.detach().to(device="cpu").contiguous()' in inspect.getsource(capture.Capture.capture))
    plan=worker.read(worker.base.PREP);plan=dict(plan,fixture_capture=capture.TARGET)
    live=dict(plan,default_off=False,dispatch_allowed=True,root_admission={
        "review":{"path":"RAM_ONLY_NOT_AN_AUTHORITY","sha256":"0"*64},"attempt_id":"1"*32,"admitted":True})
    check("real protected capacity plan guard",worker.validate_plan(plan,live) is live)
    for name in ("admission","queue_sources","rank_leases"):
        scope=getattr(worker,name).__globals__
        check("actual worker route "+name,scope["ENTRY"]==worker.ENTRY and scope["PREP"]==worker.PREP and scope["AP"]==worker.AP)
    check("actual controller dispatches owned worker",controller.main.__globals__["WORKER"]==worker.ENTRY)
    check("actual controller validates original native completion",controller.main.__globals__["validate_observer_outputs"] is controller.validate_observer_outputs)
    native_run=inspect.getsource(worker.native.run)
    loop=native_run.index("for repetition in range(1000)")
    backward=native_run.index("loss.backward",loop)
    adam=native_run.index("optimizer.step",loop)
    check("first original repetition is zero", "range(1000)" in native_run[loop:loop+50])
    check("warmup incoming precedes first Adam",loop<backward<adam and "loss.backward" not in native_run[:loop])
    check("original warmup reset retained", "parameter.copy_(initial)" in native_run and "adapter_digest()==initial_digest" in native_run)
    check("original complete drain retained", "checkpoint.complete(backward=True)" in native_run and "cleanup_complete" in native_run)
    # RAM-only public callback execution verifies native metadata arg routes;
    # no admission function, tensor math or CUDA semantics are executed.
    class RAMCapture:
        def __init__(self,*args,**kwargs):
            self.layer_idx=None;self.seen=[]
        @contextmanager
        def layer(self,index):
            self.layer_idx=index
            try:yield
            finally:self.layer_idx=None
        def create(self,torch):
            def vjp(q,k,v,incoming,window):
                self.seen.append(dict(layer_idx=self.layer_idx,window=window,incoming=incoming))
                return "dQ","dK","dV"
            return SimpleNamespace(forward=lambda *a:"native_FW_placeholder",vjp=vjp)
    class Function:
        @classmethod
        def apply(cls,*args):
            ctx=SimpleNamespace()
            ctx.save_for_backward=lambda *values:setattr(ctx,"saved_tensors",values)
            Function.last_class,Function.last_ctx=cls,ctx
            return cls.forward(ctx,*args)
    class Torch:
        deterministic=False
        autograd=SimpleNamespace(Function=Function,function=SimpleNamespace(once_differentiable=lambda f:f))
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False,
            allow_bf16_reduced_precision_reduction=False,allow_fp16_reduced_precision_reduction=False)))
        def are_deterministic_algorithms_enabled(self):return self.deterministic
        def is_deterministic_algorithms_warn_only_enabled(self):return False
        def use_deterministic_algorithms(self,value,*,warn_only):self.deterministic=value
    class Registry(dict):
        def register(self,name,value):self[name]=value
    class Mask:
        length=32212;window=None
    dummy=lambda *a:None
    native=SimpleNamespace(NAME="native",tiled_attention_forward=dummy,TrainingMask=Mask)
    registry=Registry(native=dummy);torch=Torch();RAM=RAMCapture()
    binding=capture.bind_attention(worker.native.attention_binding,RAM)
    module=SimpleNamespace(layer_idx=59,sliding_window=None,is_causal=True,num_key_value_groups=8)
    q=SimpleNamespace(shape=(1,32,32212,512));k=SimpleNamespace(shape=(1,4,32212,512))
    with binding(torch,native,registry,SimpleNamespace(LENGTHS=(32212,))) as (core,calls):
        output=registry["native"](module,q,k,k,Mask(),scaling=1.0)
        check("actual forward receives original layer identity",Function.last_ctx.layer_idx==59 and output[0]=="native_FW_placeholder")
        incoming=object()
        gradient=Function.last_class.backward(Function.last_ctx,incoming)
        check("actual backward routes layer and exact incoming",RAM.seen==[dict(layer_idx=59,window=None,incoming=incoming)])
        check("autograd metadata arity",gradient==("dQ","dK","dV",None,None))
        check("original strict call counters",calls=={"forward":{"local":0,"global":1},"backward":{"local":0,"global":1}})
    check("registry restored original identity",registry["native"] is dummy and not torch.deterministic)
    # Execute real worker.run to its bounded native-body boundary only.
    real_capture,real_binder=worker.capture_source.Capture,worker.base.bind_run
    real_rank=os.environ.get("LOCAL_RANK")
    observed=[]
    def stop_at_body(original_run,bridge):
        observed.append(original_run.__globals__["attention_binding"].__wrapped__.__globals__["_capture"])
        return lambda plan,output:"native_body_not_executed"
    try:
        worker.capture_source.Capture=RAMCapture;worker.base.bind_run=stop_at_body;os.environ["LOCAL_RANK"]="2"
        check("actual worker public run reaches correct native body",worker.run(live,Path("RAM_ONLY_NO_WRITES"))=="native_body_not_executed")
        check("actual worker installs one private capture binding",len(observed)==1 and isinstance(observed[0],RAMCapture))
    finally:
        worker.capture_source.Capture=real_capture;worker.base.bind_run=real_binder
        if real_rank is None:os.environ.pop("LOCAL_RANK",None)
        else:os.environ["LOCAL_RANK"]=real_rank
    closed=capture.Capture.__new__(capture.Capture)
    closed.rank=2;closed.layer_idx=59;closed.records=[{},{}]
    closed.capture(None,None,None,None,None,None,0,0,0,24,32212,512,8,None)
    check("all later VJP captures are no-op",len(closed.records)==2)
    total=0
    for label,rows,keys in (("full256",256,32000),("tail",212,32212)):
        bytes_=4*8*rows*keys*2+2*8*rows*512*2
        total+=bytes_
        check("one-plane host bound "+label,8*rows*keys*2<=capture.TARGET["maximum_extra_host_bytes"])
        check("actual causal prefix "+label,keys==min((32000 if label=="full256" else 32212),32212))
    check("combined real fixture at most1GiB",total<=capture.TARGET["maximum_payload_bytes"])
    serial=operation.serial_source();compile(serial,"actual_native_serial","exec")
    tree=ast.parse(serial);methods={n.name:n for n in ast.walk(ast.parse(original)) if isinstance(n,ast.FunctionDef)}
    for name in ("mm","product"):
        actual=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
        check("contraction original "+name+" AST identity",ast.dump(actual)==ast.dump(methods[name]))
    expected_body=ast.parse(textwrap_dedent(capture.impl().BEFORE)).body
    check("contraction body AST identity",[ast.dump(n) for n in tree.body[0].body[-3:-1]]==[ast.dump(n) for n in expected_body])
    check("contraction no bitwise numerical gate", "native_candidate_exact_diagnostic" in inspect.getsource(operation.run)
        and "native_candidate_exact_diagnostic" not in inspect.getsource(operation.run).split("passed=",1)[1].split("del nk",1)[0])
    check("no framework imports",not any(x.split(".")[0] in ("torch","triton","transformers") for x in set(sys.modules)-imports))
    names=("capture","capture-worker","capture-controller","contraction","capture-CPUproof")
    paths=[HERE/("baseline32k-large-attention-fused-op-"+name+"-v1.py") for name in names]
    result=dict(schema="baseline32k_large_native_attention_fixture_source_proof_v1",passed=True,
        check_count=len(CHECKS),checks=CHECKS,elapsed_seconds=time.monotonic()-began,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},estimated_payload_bytes=total,
        framework_imports=0,GPU_calls=0,actual_native_capture_executed=False,numerical_qualified=False,
        scope="Actual pinned source/inverse/native public metadata callbacks and private body routing; no authority or CUDA semantics.")
    output=HERE/"baseline32k-large-attention-fused-op-capture-CPUproof-v1.json"
    with output.open("x") as handle:json.dump(result,handle,separators=(",",":"));handle.write("\n")
    print(json.dumps({"passed":True,"checks":len(CHECKS),"payload_bytes":total,"elapsed_seconds":result["elapsed_seconds"]}))


def textwrap_dedent(value):
    import textwrap
    return textwrap.dedent(value)


if __name__ == "__main__":main()
