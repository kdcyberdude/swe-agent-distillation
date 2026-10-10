"""CPU45 storage-free actual batched-KV call/shape/order/lifetime proof."""
import ast,gc,hashlib,importlib.util,json,math,os,resource,sys,time,weakref
from pathlib import Path
from types import SimpleNamespace
START=time.monotonic();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
P="sft31-current-attention-centered-BF16-batched-KV-resume-20261010-"
checks={};cache={}
def check(name,ok):
    if not ok:raise AssertionError(name)
    checks[name]=True
def read(path):
    path=str(path)
    if path not in cache:
        cache[path]=Path(path).read_bytes()
        check("source_metadata_bounded16MiB",sum(map(len,cache.values()))<=16*2**20)
    return cache[path]
def pin(path):
    b=read(path);return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
api=ROOT/"benchmarks/.venv/lib/python3.12/site-packages/torch/_C/_VariableFunctions.pyi"
api_pin=pin(api);api_tree=ast.parse(read(api).decode())
overloads=[n for n in api_tree.body if isinstance(n,ast.FunctionDef) and n.name=="bmm" and any(a.arg=="out_dtype" for a in n.args.args)]
check("installed_exported_bmm_out_dtype_overload",len(overloads)==1 and isinstance(next(a.annotation for a in overloads[0].args.args if a.arg=="out_dtype"),ast.Name) and next(a.annotation.id for a in overloads[0].args.args if a.arg=="out_dtype")=="_dtype")
api_lines=read(api).decode().splitlines();n=overloads[0]
api_excerpt="\n".join(api_lines[n.lineno-1:n.lineno+23])
check("installed_bmm_three_dim_nonbroadcast_contract","3-D tensors" in ast.get_docstring(n) and "does not" in ast.get_docstring(n) and "broadcast" in ast.get_docstring(n))
base=HERE/"sft31-current-attention-centered-BF16-resume-20261010-proof-v1.py"
base_pin=pin(base);check("frozen_descriptor_definitions_pin",base_pin["sha256"]=="646ed871962a2b1947fc21edd8220714572207133f5e49a394fbe58dee10200a")
tree=ast.parse(read(base).decode())
defs=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in {"broadcast","Descriptor","Torch"}]
check("only_descriptor_definitions_no_inherited_suite",len(defs)==3)
calls={};device=SimpleNamespace(type="cuda")
namespace=dict(check=check,calls=calls,device=device,SimpleNamespace=SimpleNamespace,math=math)
exec(compile(ast.Module(body=defs,type_ignores=[]),str(base)+":descriptor_definitions_only","exec"),namespace)
Descriptor,Torch=namespace["Descriptor"],namespace["Torch"]
original_get,original_add,original_outer=Descriptor.__getitem__,Descriptor.__add__,Descriptor.add_
batch_weakrefs=[];order_completions=[];batch_specs=[];active_group=0
def get(self,key):
    out=original_get(self,key)
    tag=getattr(self,"batch_tag",None)
    if tag is not None:
        check("actual_per_head_batch_index",type(key) is int and 0<=key<active_group)
        out.partial_tag=(tag,[key])
    return out
def add(self,other):
    out=original_add(self,other)
    left,right=getattr(self,"product_tag",None),getattr(other,"product_tag",None)
    if left is not None or right is not None:
        check("dual_high_low_same_batch_product",left is not None and right is not None and left==right and self.dtype==other.dtype=="f32")
        out.batch_tag=left;batch_weakrefs.append(weakref.ref(out))
    left,right=getattr(self,"partial_tag",None),getattr(other,"partial_tag",None)
    if left is not None or right is not None:
        check("actual_ascending_FP32_head_additions",left is not None and right is not None and left[0]==right[0] and left[1]==list(range(len(left[1]))) and right[1]==[len(left[1])] and self.dtype==other.dtype=="f32")
        out.partial_tag=(left[0],left[1]+right[1])
        if len(out.partial_tag[1])==active_group:order_completions.append(out.partial_tag)
    return out
def outer(self,other):
    tag=getattr(other,"partial_tag",None)
    check("outer_add_after_full_ordered_group",tag is not None and tag[1]==list(range(active_group)))
    return original_outer(self,other)
Descriptor.__getitem__,Descriptor.__add__,Descriptor.add_=get,add,outer
def bmm(a,b,*,out_dtype):
    check("actual_new_bmm_BF16_FP32_batch_geometry",a.dtype==b.dtype=="bf16" and out_dtype=="f32" and len(a.shape)==len(b.shape)==3 and a.shape[0]==b.shape[0]==active_group and a.shape[2]==b.shape[1])
    ordinal=calls["bmm"];calls["bmm"]+=1
    batch_specs.append((a.shape,b.shape,(a.shape[0],a.shape[1],b.shape[2])))
    out=Descriptor((a.shape[0],a.shape[1],b.shape[2]),"f32")
    out.product_tag=(ordinal//4,"K" if ordinal%4<2 else "V")
    batch_weakrefs.append(weakref.ref(out));return out
Torch.bmm=staticmethod(bmm)
inverse=json.loads(read(HERE/(P+"source-inverse-v1.json")));results={}
cp=HERE/(P+"candidate-v1.py");candidate_pin=pin(cp);factory=load(cp,"owned_batched_KV_factory")
def definition(source,name):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="create")
    return ast.dump(next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
for scope,groups,kv,dim in [("local",2,16,256),("global",8,4,512)]:
    active_group=groups
    for k in ("mm","copy","outer_add","analytic_zero","bmm"):calls[k]=0
    batch_weakrefs.clear();order_completions.clear();batch_specs.clear()
    module=factory.bind(scope)
    old=read(inverse[scope]["ancestor"]["path"]).decode();new=factory.render(scope)
    for name in ("allowed","valid_count","blocks"):
        oldnode=next(n for n in ast.parse(old).body if isinstance(n,ast.FunctionDef) and n.name==name)
        newnode=next(n for n in ast.parse(new).body if isinstance(n,ast.FunctionDef) and n.name==name)
        check(scope+"_absolute_mask_blocks_unchanged",ast.dump(oldnode,include_attributes=False)==ast.dump(newnode,include_attributes=False))
    check(scope+"_common_forward_probability_unchanged",all(definition(old,n)==definition(new,n) for n in ("forward","probability","dual","mm","validate","flags")))
    check(scope+"_exact_source_successor",len(new.encode())==inverse[scope]["transformed_source_bytes"] and hashlib.sha256(new.encode()).hexdigest()==inverse[scope]["transformed_source_sha256"] and inverse[scope]["whole_source_inverse"])
    check(scope+"_four_exact_seams_only",inverse[scope]["seams_count"]==4)
    torch=Torch()
    try:factory.create(torch,scope=scope)
    except RuntimeError:check(scope+"_default_off",True)
    else:raise AssertionError("default off")
    core=factory.create(torch,scope=scope,enabled=True)
    q,k,v,go=Descriptor((1,32,1924,dim)),Descriptor((1,kv,1924,dim)),Descriptor((1,kv,1924,dim)),Descriptor((1,1924,32,dim))
    for repetition in range(2):
        y=core.forward(q,k,v);grads=core.vjp(q,k,v,go)
        check(scope+"_actual_forward_backward_return_geometry",y.shape==go.shape and [t.shape for t in grads]==[q.shape,k.shape,v.shape] and all(t.dtype=="bf16" and t.device is device for t in (y,*grads)))
        gc.collect()
        check(scope+"_no_retained_batched_products_after_VJP",all(r() is None for r in batch_weakrefs))
    blocks=2*(32//groups);fw=3*blocks;bwmm=4*blocks;bwbmm=4*blocks
    expected=dict(forward_mm=2*fw,backward_mm=2*bwmm,FP32_output_mm=2*(fw+bwmm),BF16_input_mm=2*(fw+bwmm),analytic_one_key_rows=64,KV_group_adds=2*blocks*2*(groups-1),outer_KV_adds=4*blocks,forward_bmm=0,backward_bmm=2*bwbmm,FP32_output_bmm=2*bwbmm,BF16_input_bmm=2*bwbmm)
    check(scope+"_exact_two_operation_mm_bmm_ledger",core.ledger==expected and calls["mm"]==expected["BF16_input_mm"] and calls["bmm"]==expected["BF16_input_bmm"])
    check(scope+"_all_KV_products_separate_then_ordered",len(order_completions)==4*blocks and len(batch_specs)==2*bwbmm)
    check(scope+"_analytic_only_absolute_query0",module.valid_count(0)==1 and calls["analytic_zero"]==2*(32//groups) and "ds[:,0,:] = 0" in new and "if start == 0:" in new)
    saved=Torch.bmm
    Torch.bmm=staticmethod(lambda a,b,*,out_dtype:Descriptor((a.shape[0],a.shape[1],b.shape[2]),"bf16"))
    try:factory.create(torch,scope=scope,enabled=True).vjp(q,k,v,go)
    except RuntimeError:check(scope+"_reject_nonFP32_actual_bmm_output",True)
    else:raise AssertionError("actual bmm dtype guard")
    Torch.bmm=staticmethod(lambda a,b,*,out_dtype:Descriptor((a.shape[0],a.shape[1],b.shape[2]+1),"f32"))
    try:factory.create(torch,scope=scope,enabled=True).vjp(q,k,v,go)
    except RuntimeError:check(scope+"_reject_changed_actual_bmm_shape",True)
    else:raise AssertionError("actual bmm shape guard")
    Torch.bmm=staticmethod(saved)
    results[scope]=dict(candidate=candidate_pin,two_operation_ledger=expected,launches_per_operation=fw+bwmm+bwbmm,unchanged_dense_FLOP_proxy_per_operation=22*32*dim*(1024*1024+900*(1923 if scope=="local" else 1924)),largest_batch_product_bytes=groups*1924*dim*4,two_final_batched_KV_products_bytes=2*groups*1924*dim*4,batch_specs_first4=batch_specs[:4],complete_ordered_group_products=4*blocks,no_retained_batch_product_descriptors=True)
check("no_framework_payload_API_GPU_work",not any(n=="torch" or n.startswith(("torch.","triton","numpy","safetensors")) for n in sys.modules))
check("CPU45_empty_CVD_math1_AS512",os.sched_getaffinity(0)=={45} and os.environ["CUDA_VISIBLE_DEVICES"]=="" and resource.getrlimit(resource.RLIMIT_AS)[0]==512*2**20 and all(os.environ[n]=="1" for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")))
check("wall90s_bound",time.monotonic()-START<90)
out=HERE/(P+"proof-v1.json")
check("new_receipt_only",not out.exists())
receipt=dict(schema="centered_BF16_batched_KV_source_descriptor_proof_v1",passed=True,checks_count=len(checks),checks=checks,actual_candidate_results=results,installed_bmm_API_source=api_pin,installed_bmm_API_excerpt=api_excerpt,descriptor_definitions_only_source=base_pin,inherited_suite_replays=0,proof_source=pin(Path(__file__)),source_metadata_bytes=sum(map(len,cache.values())),CPU=45,CUDA_VISIBLE_DEVICES="",math_threads=1,address_space_max_bytes=512*2**20,process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_seconds=time.monotonic()-START,framework_imports=0,GPU_calls=0,tensor_reference_trace_reads=0,API_calls=0,FP64_contractions=0,scope="Actual frozen new candidate forward/VJP executes on storage-free descriptors: batch shapes, FP32 outputs, per-head add order, launch ledgers, no retained batch products. No runner/Scope/CUDA/numerical/fit/timing qualification.",qualification={k:False for k in ("runtime","numerical","pilot","speedup","broader_quality","sustained_MFU")})
out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print(json.dumps({k:receipt[k] for k in ("passed","checks_count","wall_seconds","process_peak_RSS_KiB","source_metadata_bytes","actual_candidate_results")},sort_keys=True))
