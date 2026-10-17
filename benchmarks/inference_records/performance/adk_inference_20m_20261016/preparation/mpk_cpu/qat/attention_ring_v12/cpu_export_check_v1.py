"""Admitted CPU Torch check of actual source gather/scatter statements only.

No native payloads/model execution. Explicit temporary BF16 representation-bit
fixtures verify indexing/copy, not arithmetic quality or GPU dispatch.
"""
import argparse,ast,hashlib,importlib.util,json,os,sys
from pathlib import Path

def run(root):
    if set(os.sched_getaffinity(0))!={31}:raise ValueError('approved CPU31 only')
    source=root/'benchmarks/training_perf/mpk_staging/qat/attention_ring_v12/cache_export.py'
    spec=importlib.util.spec_from_file_location('original_ring_export_cpu_check',source);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    tree=ast.parse(source.read_text());pack=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='pack')
    statements=[]
    for node in ast.walk(pack):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('source_k','source_v') for t in node.targets):statements.append(node)
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='index_copy_':statements.append(node)
    statements.sort(key=lambda n:n.lineno)
    if len(statements)!=4:raise ValueError('actual pack source gather/scatter ABI changed')
    extracted=ast.Module(body=statements,type_ignores=[]);code=compile(extracted,str(source),'exec')
    config=json.loads((root/'models/gemma-4-31b-it-qat-w4a16-ct/config.json').read_text())
    import torch
    def prohibited(*args,**kwargs):raise RuntimeError('CPU indexing check attempted CUDA access')
    for name in ('_lazy_init','init','is_available','device_count','current_device','get_device_capability','get_device_properties','set_device','Event','stream'):setattr(torch.cuda,name,prohibited)
    rows=[]
    for prompt,full in ((1,False),(1023,False),(1024,False),(1025,False),(26000,False),(32767,False),(65,True)):
        layer=next(i for i,k in enumerate(config['text_config']['layer_types']) if (k=='full_attention')==full);nk,d=(4,512) if full else (16,256)
        blocks=40 if not full else 8;bs=32;physical_shape=(blocks,bs,nk,2*d+8);elements=1
        for dim in physical_shape:elements*=dim
        bits=torch.arange(elements,dtype=torch.int32,device='cpu').to(torch.int16).reshape(physical_shape)
        cache=bits.view(torch.bfloat16).permute(0,2,1,3)[...,:2*d]
        table=[-1]*((prompt+bs-1)//bs);first=0 if full else max(0,prompt-1024)
        for number,logical in enumerate(range(first//bs,(prompt-1)//bs+1)):table[logical]=blocks-1-number
        p=module.plan(config,layer,'CPU-fixture',table,tuple(cache.shape),tuple(cache.stride()),prompt,1 if prompt==32767 else 2,module.BACKEND)
        keys=torch.full((p.slots,nk,d),-1,dtype=torch.int16,device='cpu').view(torch.bfloat16);values=torch.full_like(keys.view(torch.int16),-2).view(torch.bfloat16)
        module.disjoint(cache,keys,values)
        namespace={'cache':cache,'keys':keys,'values':values,'p':p,'pages':torch.tensor(p.pages,dtype=torch.int64,device='cpu'),'offsets':torch.tensor(p.offsets,dtype=torch.int64,device='cpu'),'slots':torch.tensor(p.destination_slots,dtype=torch.int64,device='cpu')}
        exec(code,namespace)
        if namespace['source_k'].shape!=(p.stop-p.start,nk,d):raise ValueError('actual advanced-index axis order differs')
        slots=namespace['slots']
        if not torch.equal(keys.index_select(0,slots).view(torch.int16),namespace['source_k'].view(torch.int16)) or not torch.equal(values.index_select(0,slots).view(torch.int16),namespace['source_v'].view(torch.int16)):raise ValueError('BF16 source bits changed during ring scatter')
        for local in sorted({0,(p.stop-p.start)//2,p.stop-p.start-1}):
            for h in (0,nk//2,nk-1):
                for channel in (0,d//2,d-1):
                    slot=p.destination_slots[local];page=p.pages[local];offset=p.offsets[local]
                    if keys.view(torch.int16)[slot,h,channel].item()!=cache.view(torch.int16)[page,h,offset,channel].item() or values.view(torch.int16)[slot,h,channel].item()!=cache.view(torch.int16)[page,h,offset,d+channel].item():raise ValueError('independent head/token/channel address mismatch')
        rows.append({'prompt':prompt,'full':full,'NK':nk,'D':d,'source_shape':list(cache.shape),'source_stride':list(cache.stride()),'copied_tokens':p.stop-p.start,'actual_source_statements':4,'all_BF16_bits_exact':True,'independent_head_token_channel_spots':True,'device':str(cache.device)})
        del bits,cache,keys,values,namespace
    return {'passed':True,'cases':rows,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'actual_statement_AST_sha256':hashlib.sha256(ast.dump(extracted).encode()).hexdigest(),'helper_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'CUDA_API_calls':0,'model_payloads_read':0,'scope':'actual CPU Torch advanced gather/index_copy semantics on temporary representation-bit fixtures; not GPU/native-model qualification'}
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    try:report=run(args.root)
    except Exception as error:report={'passed':False,'error_type':type(error).__name__,'error':str(error)}
    if args.output.exists():raise ValueError('never overwrite evidence')
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='cases'}));raise SystemExit(0 if report['passed'] else 1)
