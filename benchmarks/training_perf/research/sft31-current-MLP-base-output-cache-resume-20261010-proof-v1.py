"""CPU45 scalar source/alias/lifetime proof; no framework or tensor payload."""
import ast,hashlib,importlib.util,json,math,os,resource,time
from pathlib import Path
from types import SimpleNamespace
START=time.monotonic();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
P="sft31-current-MLP-base-output-cache-resume-20261010-"
checks={};pins={};read_bytes=0
def check(name,good):
    if not good:raise AssertionError(name)
    checks[name]=True
def pin(path):
    global read_bytes
    path=Path(path);b=path.read_bytes();read_bytes+=len(b)
    check("read_under20MiB",read_bytes<=20*2**20)
    item=dict(path=str(path.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest());pins[item["path"]]=item
    return b.decode()
source=pin(HERE/(P+"candidate-v1.py"))
spec=importlib.util.spec_from_file_location("MLP_output_cache_proof_candidate",HERE/(P+"candidate-v1.py"))
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
owner_path=HERE/"sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py"
owner_source=pin(owner_path);changed=candidate.owner_source(owner_source)
check("owner_exact_current_source_pin",pins[str(owner_path)]["sha256"]=="4bea4ce793859ec4dc2722a0f60acbd6d40b52ca2f64fbf5e72d5a68050d4d98")
node=next(n for n in ast.parse(changed).body if isinstance(n,ast.FunctionDef) and n.name=="owner_function")
namespace={"require":candidate.require}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(owner_path)+":private_cached_base","exec"),namespace)
old_node=next(n for n in ast.parse(owner_source).body if isinstance(n,ast.FunctionDef) and n.name=="owner_function")
old_backward=next(n for n in ast.walk(old_node) if isinstance(n,ast.FunctionDef) and n.name=="backward")
new_backward=next(n for n in ast.walk(node) if isinstance(n,ast.FunctionDef) and n.name=="backward")
check("original_input_VJP_entire_AST_unchanged",ast.dump(old_backward)==ast.dump(new_backward))
check("fresh_ctx_before_cache_lookup",changed.index("ctx.spec, ctx.owner_generation")<changed.index("owner._mlp_base_output_cache.get"))
device=SimpleNamespace(type="cuda",index=0)
clone_failure=False
class Scalar:
    def __init__(self,value,shape,*,requires_grad=False):
        self.value=value;self.shape=tuple(shape);self.dtype="bf16";self.device=device
        self.grad_fn=None;self.requires_grad=requires_grad;self.version=0
    def is_contiguous(self):return True
    def detach(self):return Scalar(self.value,self.shape)
    def clone(self):
        if clone_failure:raise ArithmeticError("injected clone failure")
        return Scalar(self.value,self.shape)
    def reshape(self,*shape):
        shape=list(shape)
        if -1 in shape:shape[shape.index(-1)]=math.prod(self.shape)//math.prod(x for x in shape if x!=-1)
        return Scalar(self.value,shape)
    def matmul(self,weight):
        return Scalar(self.value*weight.value,(self.shape[0],weight.shape[0]))
def identity(x):return (id(x),x.value,x.shape,x.dtype,id(x.device),x.version,x.grad_fn,x.requires_grad)
class Owner:
    def __init__(self):
        self.torch=SimpleNamespace(bfloat16="bf16",autograd=SimpleNamespace(Function=object),
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_bf16_reduced_precision_reduction=False))))
        self.device=device;self.generation=4;self.current_layer=0
        self.validates=self.native_calls=self.raw_calls=self.decodes=0
        self.native=SimpleNamespace(_native_forward=self.forward)
    def validate(self,spec):self.validates+=1;check("current_owner_descriptor_validation_called",spec["layer"]==self.current_layer)
    def forward(self,inputs,spec):
        self.native_calls+=1
        return Scalar(inputs.value*2,(*inputs.shape[:-1],spec["shape"][0]))
    def raw(self,spec,stem):
        self.raw_calls+=1;return Scalar(1,(1,1)),Scalar(1,(1,1))
    def decode_weight(self,q,scales):
        self.decodes+=1;return Scalar(2,(1,1))
roles=candidate.ROLES
def make_owner(cap=6, selected_roles=roles):
    owner=Owner()
    specs={role:dict(path="immutable-checkpoint",stem="model.language_model.layers.0.mlp."+role,
        layer=0,shape=(1,1),group_shape=(2 if role!="down_proj" else 1,1),
        group_stems=("model.language_model.layers.0.mlp.gate_proj","model.language_model.layers.0.mlp.up_proj") if role!="down_proj" else ("model.language_model.layers.0.mlp.down_proj",),
        output_slice=(0,1),checkpoint_stat=(1,2,3)) for role in roles}
    modules={role:SimpleNamespace(_actor_native_marlin_spec=specs[role]) for role in roles}
    cache=candidate.BaseOutputCache(owner,[(m,) for m in modules.values()],identity,
        enabled=True,replay_input_equivalence_admitted=True,layers=(0,),roles=selected_roles,cap_bytes=cap)
    owner._mlp_base_output_cache=cache
    function=namespace["owner_function"](owner)
    return owner,cache,function,specs
try:candidate.BaseOutputCache(None,(),identity)
except ValueError:check("default_off",True)
else:raise AssertionError("default_off")
owner,cache,function,specs=make_owner()
cache.begin_cycle(1,0,"b"*64,1)
contexts=[]
with cache.chunk(0,0,1):
    for role in roles:
        ctx=SimpleNamespace(needs_input_grad=(True,False))
        output=function.forward(ctx,Scalar(7,(1,1,1),requires_grad=True),specs[role])
        output.grad_fn="simulated_Function_wrap"
        contexts.append(ctx)
check("original_forward_three_native_calls",owner.native_calls==cache.misses==3 and cache.bytes==6)
check("private_cache_no_graph_output_alias",all(v.grad_fn is None and not v.requires_grad for v,_,_ in cache.items.values()))
cache.begin_backward()
with cache.chunk(0,0,1):
    for index,role in enumerate(roles):
        ctx=SimpleNamespace(needs_input_grad=(True,False))
        output=function.forward(ctx,Scalar(7,(1,1,1),requires_grad=True),specs[role])
        check("replay_returns_original_value",output.value==14)
        check("fresh_context_and_spec",ctx is not contexts[index] and ctx.spec is not contexts[index].spec
            and ctx.spec==contexts[index].spec and ctx.owner_generation==owner.generation)
        output.value=999 # Consumer mutation cannot touch private cached storage.
        grad=function.backward(ctx,Scalar(3,(1,1,1)))
        check("original_input_VJP_actual_execute",grad[0].value==6 and grad[1] is None)
check("replay_no_native_forward_and_three_original_VJPs",owner.native_calls==3 and cache.hits==3 and owner.decodes==3)
check("group_raw_validation_before_cache_hits",owner.raw_calls==8) # 5 hit group reads +3 original VJP reads.
check("private_storage_unmodified_by_return_alias",all(v.value==14 for v,_,_ in cache.items.values()))
try:
    with cache.chunk(0,0,1):function.forward(SimpleNamespace(),Scalar(7,(1,1,1)),specs["gate_proj"])
except ValueError:check("duplicate_replay_rejected",True)
else:raise AssertionError("duplicate")
cache.retire_after_existing_joins(0,FSDP_join_returned=True,device_join_returned=True,used_stream_joins_returned=True)
check("successful_join_expiry",not cache.items and cache.bytes==0)
cache.begin_cycle(2,0,"b"*64,1)
check("nonce_separates_same_step_warm_reset",cache.cycle[1]==2)
for name,kwargs in (("failed_FSDP",dict(FSDP_join_returned=False,device_join_returned=True,used_stream_joins_returned=True)),
    ("failed_device",dict(FSDP_join_returned=True,device_join_returned=False,used_stream_joins_returned=True)),
    ("failed_stream",dict(FSDP_join_returned=True,device_join_returned=True,used_stream_joins_returned=False))):
    owner,c,function,specs=make_owner(selected_roles=("gate_proj",))
    c.begin_cycle(1,1,"c"*64,1)
    with c.chunk(0,0,1):function.forward(SimpleNamespace(),Scalar(7,(1,1,1)),specs["gate_proj"])
    original_item=next(iter(c.items.values()))[0]
    c.begin_backward()
    try:c.retire_after_existing_joins(0,**kwargs)
    except RuntimeError:check(name+"_retains_outputs",c.bytes==2 and next(iter(c.items.values()))[0] is original_item and c.blocked_on_failed_join)
    else:raise AssertionError(name)
owner,c,function,specs=make_owner()
c.begin_cycle(1,1,"d"*64,1)
clone_failure=True
try:
    with c.chunk(0,0,1):function.forward(SimpleNamespace(),Scalar(7,(1,1,1)),specs["gate_proj"])
except ArithmeticError:check("partial_clone_failure_no_commit",not c.items and c.bytes==0 and c.active_chunk is None)
else:raise AssertionError("clone failure")
clone_failure=False
owner,c,function,specs=make_owner(cap=2)
c.begin_cycle(1,1,"e"*64,1)
with c.chunk(0,0,1):function.forward(SimpleNamespace(),Scalar(7,(1,1,1)),specs["gate_proj"])
try:
    with c.chunk(0,0,1):function.forward(SimpleNamespace(),Scalar(7,(1,1,1)),specs["up_proj"])
except ValueError:check("cap_before_second_native_compute_or_allocation",owner.native_calls==1 and c.bytes==2)
else:raise AssertionError("cap")
c.retire_after_existing_joins(None,FSDP_join_returned=True,device_join_returned=True,used_stream_joins_returned=True)
check("partial_forward_terminal_cleanup",c.bytes==0)
owner,c,function,specs=make_owner(selected_roles=("gate_proj",))
c.begin_cycle(1,1,"f"*64,1)
with c.chunk(0,0,1):function.forward(SimpleNamespace(),Scalar(7,(1,1,1)),specs["gate_proj"])
c.begin_backward()
# Concrete counterexample: metadata keys cannot prove same-shaped input values.
with c.chunk(0,0,1):
    output=function.forward(SimpleNamespace(),Scalar(9,(1,1,1)),specs["gate_proj"])
check("semantic_input_equivalence_is_a_real_admission_hold",output.value==14 and output.value!=18)
c.retire_after_existing_joins(0,FSDP_join_returned=True,device_join_returned=True,used_stream_joins_returned=True)
check("cycle_end_expiry",c.bytes==0)
owner,c,function,specs=make_owner()
c.begin_cycle(1,1,"g"*64,1)
original_contexts={}
with c.chunk(0,0,1):
    for role in roles:
        ctx=SimpleNamespace(needs_input_grad=(True,False));original_contexts[role]=ctx
        function.forward(ctx,Scalar(7,(1,1,1)),specs[role])
c.begin_backward()
with c.chunk(0,0,1):
    for role in ("gate_proj","up_proj"):
        function.forward(SimpleNamespace(),Scalar(7,(1,1,1)),specs[role])
# Simulated outer-checkpoint stop before down's forward; old down ctx's input VJP remains original.
check("early_stop_keeps_original_down_input_VJP",function.backward(original_contexts["down_proj"],Scalar(3,(1,1,1)))[0].value==6)
c.retire_after_existing_joins(0,FSDP_join_returned=True,device_join_returned=True,used_stream_joins_returned=True)
check("early_stop_unconsumed_entry_retirement_allowed",c.bytes==0 and c.hits==2 and c.unconsumed_retired==1)
T,H,I,L=1952,5376,21504,60
check("exact_full_output_cache_bound",2*T*L*(2*I+H)==candidate.MAX_BYTES)
check("smallest_down_only_all60_bound",2*T*L*H==1259274240)
check("original_1024_chunk_count_bound",2*L*3==360)
for path in [HERE/"sft31-current-sharded-MLP-replay-resume-20261010-entry-v1.py",
    ROOT/"grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py",
    ROOT/"grpo_workstation_lab/adapters/qat_recomputed_mlp_policy_v1.py",
    ROOT/"grpo_workstation_lab/adapters/qat_chunked_activations_policy_v1.py",
    ROOT/"benchmarks/resum_training.py",
    HERE/"sft31-current-outer-replay-memory-feasibility-resume-20261010-v1.json"]:
    pin(path)
check("CPU45_emptyCVD_math1",os.sched_getaffinity(0)=={45}
    and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("OMP_NUM_THREADS")=="1")
receipt=dict(schema="MLP_base_output_cache_source_scalar_proof_v1",passed=True,checks=checks,checks_count=len(checks),
    source_pins=pins,source_metadata_bytes_read=read_bytes,wall_seconds=time.monotonic()-START,
    peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    actual_framework_GPU_tensor_reference_archive_trace_reads=0,
    scope="Actual transformed OwnerFixedBase.forward and original backward execute against scalar stand-ins. No real autograd alias, replay-value equality, integration joins, CUDA fit or timing qualification.",
    remaining_source_contract_holds=["Actual generated replay inputs need equivalence evidence beyond metadata keys",
        "Current live class/private MLP chunk/cycle/layer join installation not built",
        "Final layer0 expiry before next same-layer forward must use existing successful joins",
        "Native MLP-specific removable cost and extra GPU clone traffic/fit unknown"])
(HERE/(P+"proof-v1.json")).write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print(json.dumps(dict(passed=True,checks_count=len(checks),source_metadata_bytes_read=read_bytes,wall_seconds=receipt["wall_seconds"],peak_RSS_KiB=receipt["peak_RSS_KiB"])))
