"""Approved explicitCPU TorchDynamo replay of actual corrected attention hooks.

No model weights/payloads. The arithmetic is a toy boundary fixture only; this
proves observation/kwargs replay and unchanged fixture outputs, not vLLM/GPU.
"""
import argparse,ast,hashlib,json,os,sys,types
from pathlib import Path

def run(candidate):
    if set(os.sched_getaffinity(0))!={31}:raise ValueError('approved CPU31 required')
    source=candidate/'numerical/early_observer.py';buffers=candidate/'numerical/compiled_buffers.py'
    import torch
    tripwires=[]
    def tripwire(name):
        # Dynamo gives distinct CUDA API objects different rules; preserve
        # distinct callable identities while trapping every device operation.
        def prohibited(*args,**kwargs):tripwires.append(name);raise RuntimeError('CPU observer check attempted CUDA operation: '+name)
        return prohibited
    for name in ('init','_lazy_init','current_device','get_device_capability','get_device_properties','set_device'):setattr(torch.cuda,name,tripwire(name))
    torch.cuda.is_available=lambda:False;torch.cuda.device_count=lambda:0
    class Norm(torch.nn.Module):
        def forward(self,x):return x+torch.ones_like(x)
    class Inner(torch.nn.Module):
        def forward(self,q,k,v):return q+v.repeat(1,8)
    class Attention(torch.nn.Module):
        def __init__(self):super().__init__();self.q_norm=Norm();self.k_norm=Norm();self.attn=Inner()
        def forward(self,positions,hidden_states):
            q=self.q_norm(hidden_states.unflatten(-1,(8,256))).flatten(-2,-1)
            k=self.k_norm(hidden_states[:,:256].unflatten(-1,(1,256))).flatten(-2,-1)
            q=q+positions[:,None].to(torch.bfloat16);k=k+positions[:,None].to(torch.bfloat16)
            return self.attn(q,k,k)
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.self_attn=Attention()
        def forward(self,positions,hidden_states):
            # Exact pinned Gemma4DecoderLayer call style.
            return self.self_attn(positions=positions,hidden_states=hidden_states)
    row={key:torch.zeros(shape,dtype=torch.int64 if key=='positions' else torch.bfloat16,device='cpu') for key,shape in {'positions':(1,),'q':(1,2048),'k':(1,256),'q_out':(1,2048),'k_out':(1,256)}.items()}
    row['_counts']={key:torch.zeros(1,dtype=torch.int64,device='cpu') for key in row};row['_calls']=torch.zeros(1,dtype=torch.int64,device='cpu');row['_epoch_seen']=torch.zeros(1,dtype=torch.int64,device='cpu');row['_position_seen']=torch.full((1,),-1,dtype=torch.int64,device='cpu')
    epoch=torch.ones(1,dtype=torch.int64,device='cpu');position=torch.full((1,),-1,dtype=torch.int64,device='cpu')
    helpers=types.ModuleType('actual_observer_CPU_fixture');sys.modules[helpers.__name__]=helpers
    namespace=helpers.__dict__;namespace.update({'row':row,'layer':0,'epoch':epoch,'position':position})
    exec(compile(ast.parse(buffers.read_text()),str(buffers),'exec'),namespace)
    install=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='install')
    selected=[n for n in ast.walk(install) if isinstance(n,ast.FunctionDef) and n.name in ('copy','complete','attention_pre','q_post','k_post','attn_pre')]
    selected.sort(key=lambda n:n.lineno)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),namespace)
    model=Model();reference=Model();namespace['attn']=model.self_attn
    registrations=[n for n in ast.walk(install) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr.startswith('register_forward') and n.args and isinstance(n.args[0],ast.Name) and n.args[0].id in ('attention_pre','q_post','k_post','attn_pre')]
    if len(registrations)!=4:raise ValueError('actual hook registration ABI changed')
    handles=[eval(compile(ast.Expression(body=n),str(source),'eval'),namespace) for n in registrations]
    compiled=torch.compile(model,backend='eager',fullgraph=True)
    results=[]
    for i in (1,2):
        for count in row['_counts'].values():count.zero_()
        epoch.fill_(i);positions=torch.tensor([110+i],dtype=torch.int64,device='cpu');x=torch.full((1,2048),float(i),dtype=torch.bfloat16,device='cpu')
        with torch.no_grad():expected=reference(positions,x);actual=compiled(positions,x)
        checks={'native_fixture_output_exact':torch.equal(actual,expected),'positions_refreshed':torch.equal(row['positions'],positions),'epoch_refreshed':int(row['_epoch_seen'].item())==i,'calls_refreshed':int(row['_calls'].item())==i,'position_tag_exact':int(row['_position_seen'].item())==int(positions.item()),'row_counts_refreshed':all(int(c.item())==1 for c in row['_counts'].values()),'qk_outputs_match_unique_parent_input':torch.equal(row['q_out']+row['k_out'].repeat(1,8),actual)}
        if not all(checks.values()):raise ValueError('actual compiled observer fixture failed: '+str(checks))
        results.append({'execution':i,'position':int(positions.item()),'checks':checks})
    if tripwires:raise ValueError('CUDA initialization/device tripwire reached')
    return {'passed':True,'executions':results,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source,buffers,Path(__file__))},'backend':'TorchDynamo eager/fullgraph CPU','actual_source_callbacks':6,'actual_source_registrations':4,'explicitCPU':True,'model_weights_or_payloads':0,'CUDA_initialized':False,'scope':'actual corrected hooks/kwargs CPU compiled replay; not native vLLM, InductorGPU or CUDAgraph qualification'}
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--candidate',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    try:report=run(args.candidate)
    except Exception as error:report={'passed':False,'error_type':type(error).__name__,'error':str(error)}
    if args.output.exists():raise ValueError('never overwrite proof')
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));raise SystemExit(0 if report['passed'] else 1)
