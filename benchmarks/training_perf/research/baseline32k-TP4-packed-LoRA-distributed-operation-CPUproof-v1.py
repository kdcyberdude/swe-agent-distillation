"""Execute actual distributed-VJP helper with exact CPU rank/collective facades."""
import ast,copy,hashlib,importlib.util,json,pathlib,resource,subprocess,sys,time,types
H=pathlib.Path(__file__).resolve().parent
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    began=time.monotonic();p=H/'baseline32k-TP4-packed-LoRA-distributed-operation-worker-v1.py';worker=load(p,'new_distributed_primitive')
    source=load(H/'baseline32k-TP4-packed-LoRA-operation-worker-v1.py','original_primitive')
    algebra=load(H/'baseline32k-TP4-packed-LoRA-operation-CPUproof-v1.py','qualified_CPU_algebra')
    mat,trans,add,mul,oracle=algebra.mat,algebra.trans,algebra.add,algebra.mul,algebra.oracle
    X=[[((m*128+k)*3)%5-2 for k in range(128)] for m in range(2)]
    W=[[((o*128+k)*7)%9/16-.25 for k in range(128)] for o in range(8)]
    A=[[((r*128+k)*11)%3-1 for k in range(128)] for r in range(32)]
    B=[[((o*32+r)*5)%3-1 for r in range(32)] for o in range(8)]
    G=[[(((m*8+o)*5)%7-3)/8 for o in range(8)] for m in range(2)]
    class Tensor:
        def __init__(self,data,dtype='BF16'):self.data=copy.deepcopy(data);self.dtype=dtype;self.shape=(len(data),len(data[0])) if isinstance(data,list) else ()
        def __getitem__(self,key):
            if isinstance(key,tuple):
                rows,cols=key;return Tensor([line[cols] for line in self.data[rows]],self.dtype)
            return Tensor(self.data[key],self.dtype)
        def clone(self):return Tensor(self.data,self.dtype)
        def detach(self):return self
        def contiguous(self):return self
        def requires_grad_(self):return self
        def float(self):return Tensor(self.data,'FP32')
        def square(self):return Tensor([[x*x for x in row] for row in self.data],self.dtype)
        def sum(self):return Tensor(sum(x for row in self.data for x in row),self.dtype)
        def sqrt(self):return Tensor(self.data**.5,self.dtype)
        def __add__(self,other):return Tensor(self.data+(other.data if isinstance(other,Tensor) else other),self.dtype)
    state={}
    def ordinary(module,x,a,b):
        state['local_inputs']=(x,a,b,module);return Tensor(add(mat(x.data,trans(module)),mul(mat(mat(x.data,trans(a.data)),trans(b.data)),2)))
    def grad(y,leaves,incoming):
        x,a,b,w=state['local_inputs'];assert leaves==(x,a,b)
        assert incoming.data==state['expected_incoming'],'Exactly one logical upstream gradient, no TP /4'
        actual=oracle(x.data,w,a.data,b.data,incoming.data)
        return tuple(Tensor(actual[name],'BF16' if name=='dX' else 'FP32') for name in ('dX','dA','dB'))
    def cat(values,dim):
        if dim==0:data=sum([v.data for v in values],[])
        else:data=[sum([v.data[row] for v in values],[]) for row in range(values[0].shape[0])]
        return Tensor(data,values[0].dtype)
    torch=types.SimpleNamespace(empty_like=lambda v:Tensor([[0]*v.shape[1] for _ in range(v.shape[0])],v.dtype),cat=cat,autograd=types.SimpleNamespace(grad=grad))
    original=types.SimpleNamespace(boundaries=source.boundaries,ordinary_peft=ordinary)
    checks=[];calls=0
    for zero in (False,True):
        b=[[0]*32 for _ in range(8)] if zero else B;full=oracle(X,W,A,b,G)
        fullnorm2=sum(v*v for name in ('dA','dB') for row in full[name] for v in row)
        for style in ('column','row'):
            partial=[];localW=[]
            for lo,hi in source.boundaries(8,128,style):
                w=W[lo:hi] if style=='column' else [line[lo:hi] for line in W];localW.append(w)
                partial.append(oracle(X if style=='column' else [line[lo:hi] for line in X],w,A if style=='column' else [line[lo:hi] for line in A],b[lo:hi] if style=='column' else b,[line[lo:hi] for line in G] if style=='column' else G))
            for rank in range(4):
                lo,hi=source.boundaries(8,128,style)[rank];state['expected_incoming']=[line[lo:hi] for line in G] if style=='column' else G;stage=[0]
                def all_gather(dest,src):
                    name=['Y','dX','dA','dB','norm'][stage[0]];assert (style,name) in (('column','Y'),('column','dB'),('row','dX'),('row','dA'))
                    assert src.data==partial[rank][name]
                    for i,part in enumerate(dest):part.data=copy.deepcopy(partial[i][name])
                    stage[0]+=1
                def all_reduce(value):
                    name=['Y','dX','dA','dB','norm'][stage[0]]
                    if name=='norm':
                        owned='dB' if style=='column' else 'dA';replicated='dA' if style=='column' else 'dB'
                        expected=sum(v*v for row in partial[rank][owned] for v in row)
                        if rank==0:expected+=sum(v*v for row in full[replicated] for v in row)
                        assert value.data==expected and value.dtype=='FP32','Replicated gradient norm counted exactly once'
                        value.data=fullnorm2
                    else:
                        assert value.data==partial[rank][name]
                        expected_dtype='BF16' if name in ('Y','dX') else 'FP32';assert value.dtype==expected_dtype
                        value.data=copy.deepcopy(full[name])
                    stage[0]+=1
                dist=types.SimpleNamespace(all_gather=all_gather,all_reduce=all_reduce);ledger=[]
                result,norm=worker.distributed_vjp(torch,dist,original,localW[rank],style,rank,Tensor(X),Tensor(A,'FP32'),Tensor(b,'FP32'),Tensor(G),ledger)
                assert {k:v.data for k,v in result.items()}==full and norm.data==fullnorm2**.5 and stage[0]==5
                assert len(ledger)==5;calls+=1
    checks.append('Actual helper sixteen rank/style/zeroB routes: gathers/SUMs and incoming G unchanged; BF16 Y/dX, FP32 A/B/norm; no /4 and replica norm once')
    plan=dict(root_authorized_once=True,source_review_passed=True,dispatch_allowed=True,boot_id='CPU',issued_unix=100,expires_unix=200,physical_GPUs=worker.PHYSICAL,GPU_UUIDs=worker.UUIDS,excluded_GPU=6,consumer_seconds=120,parent_seconds=150,queue_seconds=180,synthetic_only=True,manual_VJP_operation_only=True)
    for rank in range(4):worker.validate(plan,rank,'CPU',101)
    negatives=0
    for key,value in [('physical_GPUs',[0,1,2,5]),('GPU_UUIDs',list(reversed(worker.UUIDS))),('consumer_seconds',60),('manual_VJP_operation_only',False),('excluded_GPU',3)]:
        try:worker.validate({**plan,key:value},0,'CPU',101)
        except AssertionError:negatives+=1
        else:raise AssertionError('Wrong allocation/scope accepted')
    readout=H/'baseline32k-TP4-packed-LoRA-operation-closed-readout-v1.json';assert sha(readout)==worker.BASIS_SHA
    basis=json.loads(readout.read_text());assert basis['qualification']['native_and_single_GPU_shard_FW_BW'] and basis['consumer_closed_and_removed']
    assert sha(H/'baseline32k-TP4-packed-LoRA-operation-worker-v1.py')==worker.ORIGINAL_SHA
    run_ast=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='run')
    start=next(n.lineno for n in ast.walk(run_ast) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='direct_log_start')
    init=next(n.lineno for n in ast.walk(run_ast) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='init_process_group')
    gates=sorted(n.lineno for n in ast.walk(run_ast) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='direct_route_gate')
    payload=next(n.lineno for n in ast.walk(run_ast) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='generate_replay')
    assert start<init<gates[0]<payload<gates[1]
    checks.append('Per-communicator direct-log cursor/init/gate precedes all synthetic weight/input broadcasts; terminal direct gate repeated; unresolved hard SHA keeps runtime HELD')
    plain=subprocess.run([sys.executable,'-B',str(p)],capture_output=True,text=True,check=True);assert json.loads(plain.stdout)['default_off']
    assert not any(x in sys.modules for x in ('torch','triton','numpy'))
    checks.append('Hard-pinned earned source/readout, changed scope/allocation negatives, actual default-off invocation; no framework/GPU imports')
    return dict(schema=1,passed=True,checks=checks,actual_helper_CPU_routes=calls,negative_allocation_scope_checks=negatives,worker_sha256=sha(p),CPUproof_source_sha256=sha(pathlib.Path(__file__)),single_GPU_basis_sha256=sha(readout),seconds=time.monotonic()-began,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,retained_preparation_failure='First CPU facade lacked one-dimensional row-slice __getitem__ support and raised TypeError before any result/GPU activity; corrected facade only, distributed worker unchanged.',qualification='CPU exact algebra/collective-interface facades only; no NCCL kernels/BF16 reduction rounding/native SM120 or collective-autograd/model qualification.')
if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));out=H/'baseline32k-TP4-packed-LoRA-distributed-operation-CPUproof-v1.json';assert not out.exists();report=run();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'passed':True,'seconds':report['seconds'],'actual_helper_routes':report['actual_helper_CPU_routes']}))
