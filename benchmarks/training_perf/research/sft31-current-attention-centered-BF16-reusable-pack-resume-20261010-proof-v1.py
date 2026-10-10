"""Actual new factory FW/VJP on storage-free descriptors; no old suite replay."""
import ast,gc,hashlib,json,math,os,resource,runpy,sys,time,weakref
from pathlib import Path
from types import SimpleNamespace
H=Path(__file__).resolve().parent
P='sft31-current-attention-centered-BF16-reusable-pack-resume-20261010-'
def run():
    began=time.monotonic();checks={};read_bytes=0
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks[name]=True
    def read(p):
        nonlocal read_bytes
        raw=Path(p).read_bytes();read_bytes+=len(raw)
        check('bounded_source16MiB',read_bytes<=16*2**20)
        return raw
    base=H/'sft31-current-attention-centered-BF16-resume-20261010-proof-v1.py'
    raw=read(base)
    check('exact_frozen_descriptor_only_source',hashlib.sha256(raw).hexdigest()=='646ed871962a2b1947fc21edd8220714572207133f5e49a394fbe58dee10200a')
    defs=[n for n in ast.parse(raw.decode()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ('broadcast','Descriptor','Torch')]
    check('only_three_descriptor_defs_no_suite',len(defs)==3)
    calls=dict(mm=0,copy=0,outer_add=0,analytic_zero=0)
    device=SimpleNamespace(type='cuda')
    ns=dict(check=check,calls=calls,device=device,SimpleNamespace=SimpleNamespace,math=math)
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(base)+':defs_only','exec'),ns)
    Descriptor,Torch=ns['Descriptor'],ns['Torch']
    Descriptor.numel=lambda self:math.prod(self.shape)
    serial=0;phase='forward';group=0;bw_per_group=0
    mm_records=[];pack_refs={};ordered_groups=[];inject=False
    oldto=Descriptor.to
    def to(self,dtype):
        nonlocal serial
        out=oldto(self,dtype)
        if self.dtype=='f32' and dtype=='bf16':
            serial+=1;out.pack_serial=serial
        return out
    Descriptor.to=to
    for name in ('reshape','transpose','__getitem__'):
        old=getattr(Descriptor,name)
        def view(self,*args,_old=old):
            out=_old(self,*args)
            owner=getattr(self,'pack_base',self)
            if hasattr(owner,'pack_serial'):out.pack_base=owner
            return out
        setattr(Descriptor,name,view)
    original_mm=Torch.mm;original_add=Descriptor.__add__;original_outer=Descriptor.add_
    def mm(a,b,*,out_dtype):
        position=len(mm_records);within=position%bw_per_group if phase=='backward' else None
        root=getattr(a,'pack_base',a);tag=getattr(root,'pack_serial',None)
        if tag is not None:pack_refs[tag]=weakref.ref(root)
        mm_records.append(dict(a=a.shape,b=b.shape,left_pack_serial=tag))
        if inject and phase=='backward' and within==4:raise RuntimeError('Injected current grouped KV product failure')
        out=original_mm(a,b,out_dtype=out_dtype)
        if phase=='backward' and within>=4:
            out.product_tag=(position//bw_per_group,'K' if (within-4)%4<2 else 'V',(within-4)//4)
        return out
    Torch.mm=staticmethod(mm)
    def add(self,other):
        out=original_add(self,other)
        left,right=getattr(self,'product_tag',None),getattr(other,'product_tag',None)
        if left is not None or right is not None:
            check('dual_high_then_low_same_product',left is not None and left==right and self.dtype==other.dtype=='f32')
            out.partial_tag=(left[0],left[1],[left[2]])
        left,right=getattr(self,'partial_tag',None),getattr(other,'partial_tag',None)
        if left is not None or right is not None:
            check('actual_ascending_FP32_GQA_additions',left is not None and right is not None and left[:2]==right[:2] and left[2]==list(range(len(left[2]))) and right[2]==[len(left[2])] and self.dtype==other.dtype=='f32')
            out.partial_tag=(left[0],left[1],left[2]+right[2])
        return out
    def outer(self,other):
        tag=getattr(other,'partial_tag',None)
        check('outer_KV_after_complete_ordered_group',tag is not None and tag[2]==list(range(group)))
        ordered_groups.append(tag)
        return original_outer(self,other)
    Descriptor.__add__,Descriptor.add_=add,outer
    factory=runpy.run_path(str(H/(P+'candidate-v1.py')))
    def definition(source,name):
        tree=ast.parse(source);create=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='create')
        return ast.dump(next(n for n in create.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
    results={}
    for scope,G,kv,D in [('local',2,16,256),('global',8,4,512)]:
        group=G;bw_per_group=4+4*G;serial=0;ordered_groups.clear()
        old=read(H/factory['CORES'][scope][0]).decode();new=factory['render'](scope)
        check(scope+'_exact_old_core_inverse',factory['inverse'](new,scope)==old and len(factory['seams'](G))==7)
        check(scope+'_unchanged_probability_FW_mm_flags_validate',
              all(definition(old,n)==definition(new,n) for n in ('probability','forward','mm','flags','validate')))
        check(scope+'_unchanged_delta_DS_zero_order',
              all(s in new for s in ('delta = (p*dp).sum(dim=-1,keepdim=True)','ds = p*(dp-delta)','if start == 0:','ds[:,0,:] = 0','for h in range('+str(G)+'):', 'for start,end,kstart in blocks(reverse=True):')))
        try:factory['create'](Torch(),scope=scope)
        except RuntimeError:check(scope+'_default_off',True)
        else:raise AssertionError('default off')
        core=factory['create'](Torch(),scope=scope,enabled=True)
        q,k,v,go=Descriptor((1,32,1924,D)),Descriptor((1,kv,1924,D)),Descriptor((1,kv,1924,D)),Descriptor((1,1924,32,D))
        for repetition in range(2):
            for key in calls:calls[key]=0
            phase='forward';mm_records.clear();pack_refs.clear()
            y=core.forward(q,k,v)
            check(scope+'_forward_private_packs_released',all(ref() is None for ref in pack_refs.values()))
            phase='backward';mm_records.clear();pack_refs.clear()
            grads=core.vjp(q,k,v,go)
            records=list(mm_records)
            for start in range(0,len(records),bw_per_group):
                chunk=records[start:start+bw_per_group]
                pair=[chunk[2]['left_pack_serial'],chunk[3]['left_pack_serial']]
                p_pair=None
                for h in range(G):
                    check(scope+'_same_DS_pack_for_dQ_and_each_dK',
                          [chunk[4+4*h]['left_pack_serial'],chunk[5+4*h]['left_pack_serial']]==pair)
                    current=[chunk[6+4*h]['left_pack_serial'],chunk[7+4*h]['left_pack_serial']]
                    if p_pair is None:p_pair=current
                    check(scope+'_one_group_P_pack_for_every_dV',current==p_pair and current!=pair)
            check(scope+'_actual_BF16_return_geometry',y.shape==go.shape and [x.shape for x in grads]==[q.shape,k.shape,v.shape] and all(x.dtype=='bf16' and x.device is device for x in (y,*grads)))
            del grads,y;gc.collect()
            check(scope+'_backward_private_packs_released',all(ref() is None for ref in pack_refs.values()))
        groups=2*(32//G);FW=groups*3;BW=groups*(4+4*G)
        expected=dict(forward_mm=2*FW,backward_mm=2*BW,FP32_output_mm=2*(FW+BW),BF16_input_mm=2*(FW+BW),analytic_one_key_rows=64,KV_group_adds=4*groups*(G-1),outer_KV_adds=4*groups)
        elements=32*(1024*1024+900*(1923 if scope=='local' else 1924))
        packs=dict(forward_pack_calls=2*groups,backward_pack_calls=4*groups,forward_packed_elements=2*elements,backward_packed_elements=4*elements)
        check(scope+'_two_full_operation_original_mm_ledger',core.ledger==expected)
        check(scope+'_two_full_operation_pack_scalar_ledger',core.pack_ledger==packs and all(type(x) is int for x in core.pack_ledger.values()))
        check(scope+'_ordered_group_count',len(ordered_groups)==4*groups)
        inject=True;phase='backward';mm_records.clear();pack_refs.clear()
        try:factory['create'](Torch(),scope=scope,enabled=True).vjp(q,k,v,go)
        except RuntimeError as error:check(scope+'_primary_exception_unchanged',str(error)=='Injected current grouped KV product failure')
        else:raise AssertionError('Injected failure missing')
        inject=False;gc.collect()
        check(scope+'_failure_unwinding_no_retained_pack_buffers',all(ref() is None for ref in pack_refs.values()))
        results[scope]=dict(two_operation_mm_ledger=expected,two_operation_pack_ledger=packs,exact_source_inverse=True,source_seams=7,successful_and_failed_private_pack_release=True,largest_four_BF16_planes_bytes=8*G*900*(1923 if scope=='local' else 1924))
    check('CPU45_math1_emptyCVD',os.sched_getaffinity(0)=={45} and os.environ['CUDA_VISIBLE_DEVICES']=='' and all(os.environ[n]=='1' for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')))
    check('no_framework_payload_reference_trace_GPU',not any(n=='torch' or n.startswith(('torch.','triton','numpy','safetensors')) for n in sys.modules))
    return dict(schema='centered_reusable_group_pack_descriptor_proof_v1',passed=True,checks_count=len(checks),checks=checks,results=results,source_bytes=read_bytes,
                wall_seconds=time.monotonic()-began,host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,CPU=45,framework_imports=0,GPU_calls=0,tensor_reference_trace_reads=0,inherited_suite_replays=0,
                scope='Actual transformed core executes FW/VJP on storage-free descriptors; scalar call counts, pack identity, FP32 ordered reductions and unwind lifetime only. No real tensor strides/Scope/accuracy/CUDA fit/timing qualification.')
if __name__=='__main__':
    print(json.dumps(run(),indent=2,sort_keys=True))
