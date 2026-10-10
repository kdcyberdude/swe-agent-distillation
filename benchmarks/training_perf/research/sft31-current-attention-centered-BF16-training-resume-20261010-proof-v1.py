"""Bounded descriptor/autograd-boundary proof; no framework or tensor imports."""
import ast
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

START = time.monotonic()
HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-attention-centered-BF16-training-resume-20261010-"
checks, pins = {}, {}
def check(name, ok):
    if not ok:
        raise AssertionError(name)
    checks[name] = True
def pin(path):
    path = Path(path)
    raw = path.read_bytes()
    check("source_metadata_under32MiB",sum(p["bytes"] for p in pins.values())+len(raw)<32*2**20)
    pins[str(path)] = dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    return pins[str(path)]
def load(path,name):
    pin(path)
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

installer = load(HERE/(PREFIX+"installer-v1.py"),"actual_private_training_installer")
candidate = installer.candidate
pin(HERE/(PREFIX+"candidate-v1.py"))
descriptor_path = HERE/"sft31-current-attention-centered-BF16-resume-20261010-proof-v1.py"
raw = descriptor_path.read_text()
pin(descriptor_path)
nodes = [n for n in ast.parse(raw).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))
         and n.name in ("broadcast","Descriptor","Torch")]
check("storage_free_descriptor_definitions_only",len(nodes)==3)
calls = dict(mm=0,copy=0,outer_add=0,analytic_zero=0)
device = SimpleNamespace(type="cuda")
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(descriptor_path)+":definitions_only","exec"),globals())
Descriptor.numel = lambda self: math.prod(self.shape)
Descriptor.element_size = lambda self: 2 if self.dtype=="bf16" else 4
Descriptor.stride = lambda self: getattr(self,"recorded_stride",tuple(math.prod(self.shape[i+1:]) for i in range(len(self.shape))))
det = dict(enabled=False,warn=False,fail_restore=False)
def set_det(enabled,*,warn_only=False):
    if not enabled and det["fail_restore"]:
        raise RuntimeError("injected deterministic restoration")
    det.update(enabled=enabled,warn=warn_only)
Torch.use_deterministic_algorithms = staticmethod(set_det)
Torch.are_deterministic_algorithms_enabled = staticmethod(lambda:det["enabled"])
Torch.is_deterministic_algorithms_warn_only_enabled = staticmethod(lambda:det["warn"])
contexts, decorators = [], []
class Context:
    def save_for_backward(self,*tensors):
        self.saved_tensors = tensors
class Function:
    @classmethod
    def apply(cls,*args):
        ctx = Context()
        output = cls.forward(ctx,*args)
        contexts.append((cls,ctx))
        return output
def once(function):
    decorators.append(function)
    return function
Torch.autograd = SimpleNamespace(Function=Function,function=SimpleNamespace(once_differentiable=once))
original_mm = Torch.mm
def scoped_mm(a,b,*,out_dtype):
    check("actual_mm_flags_and_output_contract",installer.flags(Torch)==[True,False,False,False,False])
    return original_mm(a,b,out_dtype=out_dtype)
Torch.mm = staticmethod(scoped_mm)

def tensors(length,window):
    dim,kv = (256,16) if window==1024 else (512,4)
    q,k,v,go = Descriptor((1,32,length,dim)),Descriptor((1,kv,length,dim)),Descriptor((1,kv,length,dim)),Descriptor((1,length,32,dim))
    q.recorded_stride=(length*32*dim,dim,32*dim,1)
    k.recorded_stride=v.recorded_stride=(length*kv*dim,dim,kv*dim,1)
    return q,k,v,go

# New generic arithmetic/shape guards at representative and boundary original T.
for length in (1225,1784,1924,1952):
    for window in (1024,None):
        q,k,v,go = tensors(length,window)
        owned = candidate.create(Torch,enabled=True)
        Torch.use_deterministic_algorithms(True)
        y = owned.forward(q,k,v,window)
        grads = owned.vjp(q,k,v,go,window)
        Torch.use_deterministic_algorithms(False)
        expected = dict(forward_mm=96 if window else 24,backward_mm=384 if window else 288,
            FP32_output_mm=480 if window else 312,BF16_input_mm=480 if window else 312,
            analytic_one_key_rows=32,KV_group_adds=64 if window else 112,outer_KV_adds=64 if window else 16)
        check(f"generic_T{length}_{window}_ledger_geometry",owned.ledger==expected and y.shape==go.shape
              and tuple(x.shape for x in grads)==(q.shape,k.shape,v.shape) and all(x.dtype=="bf16" for x in grads))
        check(f"causal_window_T{length}_{window}",candidate.blocks(length,window)==[(0,1024,0),(1024,length,1 if window else 0)]
              and candidate.valid_count(0,length,window)==1 and candidate.valid_count(1,length,window)==2
              and candidate.allowed(1024,0,length,window)==(window is None))
for length,window in ((1224,1024),(1953,None),(1924,512)):
    q,k,v,go=tensors(length,1024 if window==512 else window)
    try:candidate.create(Torch,enabled=True).forward(q,k,v,window)
    except ValueError:check(f"reject_outside_geometry_{length}_{window}",True)
    else:raise AssertionError("Invalid original geometry")

class Mask:
    def __init__(self,length,window):self.length,self.window=length,window
native = SimpleNamespace(NAME="native8",TrainingMask=Mask,tiled_attention_forward=lambda *a:None,
    _ReleasedInputsBackward=SimpleNamespace(backward=lambda *a:None))
class Registry(dict):
    def __init__(self,fail=False):super().__init__({native.NAME:native.tiled_attention_forward});self.fail=fail
    def register(self,key,value):
        self[key]=value
        if self.fail and value is not native.tiled_attention_forward:
            raise ArithmeticError("injected post-binding register failure")

try:installer.build(native,Torch,Registry(),0,"candidate")
except ValueError:check("default_off_new_installer",True)
else:raise AssertionError("Held helper enabled")
for rank in range(6):
    registry=Registry();owner=installer.build(native,Torch,registry,rank,"candidate",root_admitted=True)
    check(f"rank{rank}_actual_registry_binding",registry[native.NAME] is owner.private.tiled_attention_forward
          and inspect.getclosurevars(owner.private.backward_class.forward).nonlocals["owner"] is owner)
    check(f"rank{rank}_restored",owner.finish(False)["registry_restored"])
registry=Registry();owner=installer.build(native,Torch,registry,0,"candidate",root_admitted=True)
for step in (0,1):
    if step:owner.set_step(1,0,"b"*64,"i"*64,417)
    for layer in range(60):
        window = None if layer%6==5 else 1024
        q,k,v,go=tensors(1952,window)
        module=SimpleNamespace(is_causal=True,sliding_window=window,num_key_value_groups=8 if window is None else 2)
        y,_=owner.private.tiled_attention_forward(module,q,k,v,Mask(1952,window),scaling=1.0)
        y,_=owner.private.tiled_attention_forward(module,q,k,v,Mask(1952,window),scaling=1.0)
        cls,ctx=contexts[-1]
        check("actual_saved_GPU_QKV_identity_no_P",ctx.saved_tensors==(q,k,v)
              and set(vars(ctx))=={"saved_tensors","window","strides"})
        result=cls.backward(ctx,go)
        check("actual_custom_backward_signature_and_dtype",len(result)==4 and result[-1] is None
              and tuple(x.shape for x in result[:3])==(q.shape,k.shape,v.shape)
              and all(x.dtype=="bf16" and x.device is device for x in result[:3]))
record=owner.finish(True)
check("actual_full_manual_warm_reset_Adam1_counts",record["regions_restored"]==360 and record["manual_mm_ledger"]["FP32_output_mm"]==64320)
check("first_order_autograd_decorator_bound",len(decorators)==7)
check("no_native_class_mutation_registry_restored",registry[native.NAME] is native.tiled_attention_forward and record["native_class_unchanged"])
registry=Registry(fail=True)
try:installer.build(native,Torch,registry,5,"candidate",root_admitted=True)
except ArithmeticError:check("actual_constructor_partial_register_rollback",registry[native.NAME] is native.tiled_attention_forward)
else:raise AssertionError("Partial register failure")
registry=Registry();owner=installer.build(native,Torch,registry,1,"candidate",root_admitted=True)
def fail_forward(*args):
    det["fail_restore"]=True
    raise ArithmeticError("injected productive primary")
owner.core.forward=fail_forward
q,k,v,go=tensors(1952,None);module=SimpleNamespace(is_causal=True,sliding_window=None,num_key_value_groups=8)
try:owner.private.tiled_attention_forward(module,q,k,v,Mask(1952,None),scaling=1.0)
except ArithmeticError:check("actual_primary_retained_when_flags_cleanup_fails",bool(owner.secondary_errors))
else:raise AssertionError("Primary preservation")
det["fail_restore"]=False
installer.restore_flags(Torch,[False]*5)
try:owner.finish(False)
except ValueError:check("failed_scope_rejected_but_registry_restored",registry[native.NAME] is native.tiled_attention_forward)
else:raise AssertionError("Cleanup-only evidence rejected")
check("no_framework_tensors_GPU",not any(n=="torch" or n.startswith(("torch.","numpy","triton","safetensors")) for n in sys.modules))
check("CPU46_emptyCVD_AS4GiB",os.sched_getaffinity(0)=={46} and os.environ["CUDA_VISIBLE_DEVICES"]=="" and resource.getrlimit(resource.RLIMIT_AS)[0]==4*2**30)
receipt=dict(schema="centered_BF16_training_new_autograd_descriptor_source_proof_v1",passed=True,
    checks=checks,checks_count=len(checks),source_pins=pins,manual_one_update_contract=record,
    generic_T_cases=[1225,1784,1924,1952],current_local_global_arithmetic_source_inverse=True,
    prior57_59_operation_proofs_replayed=False,actual_framework_imports=0,GPU_calls=0,tensor_reference_trace_reads=0,
    FP64_contractions=0,CPU_seconds=time.monotonic()-START,process_VmHWM_KiB=int(next(l.split()[1]
        for l in Path("/proc/self/status").read_text().splitlines() if l.startswith("VmHWM:"))),
    scope="Actual new generic core and custom Function/registry/count/rollback boundary executed with storage-free descriptors. Autograd engine/version hooks, actual CUDA, saved-storage lifetimes, FSDP/P2P/MLP execution and quality remain held.")
(HERE/(PREFIX+"proof-v1.json")).write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print(json.dumps({k:receipt[k] for k in ("passed","checks_count","CPU_seconds","process_VmHWM_KiB")}))
