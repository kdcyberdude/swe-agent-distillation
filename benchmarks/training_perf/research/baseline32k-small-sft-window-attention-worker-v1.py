"""Original seven-FD ingress for one historical8166 local-window operation."""
import ast
import inspect
from pathlib import Path
from types import FunctionType
import uuid

old=__import__('baseline32k-large-attention-fused-op-numerical-worker-v1')
screen=__import__('baseline32k-small-sft-window-attention-screen-v1')
HERE,ROOT,native=old.HERE,old.ROOT,old.native
require,read,write,sha,stable_stat=old.require,old.read,old.write,old.sha,old.stable_stat
PREFIX='baseline32k-small-sft-window-attention-'
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v1.json');AP=HERE/(PREFIX+'admitted-v1.json')
EXECUTION=dict(old.EXECUTION,host_RAM_bytes=4*2**30,GPU_peak_reserved_bytes=8*2**30,
    output_reserve_bytes=256*2**20)


def validate_plan(prep,plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan)==set(prep)|{'root_admission'}
        and all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')),
        'Exact held sources/represented fixture/policy/budgets; explicit root admission')
    require(plan['reserved_gpus']==list(range(6)) and plan['active_compute_physical_gpu']==2
        and plan['physical6_excluded'] is True and len(set(plan['GPU_UUIDs']))==6
        and plan['execution']==EXECUTION and plan['timeout_seconds']==120
        and plan['policy']==screen.POLICY and plan['cost']==screen.LIMITS,
        'Fixed original7FD all6/GPU2 historical operation90/110/120s4GiBhost8GiBdevice')
    meta=plan['fixture_metadata']
    require(plan['cohort']=='historical8166_E2B_local_numerical_only' and meta['kind']=='local'
        and meta['layer']==0 and meta['head_dim']==256 and meta['groups']==8
        and meta['sliding_window']==512 and meta['scaling']==1.0
        and meta['dropout']==0.0 and meta['softcap'] is None
        and meta['source_repetition']==2 and meta['source_batch_index']==1
        and meta['source_batch_sha256']=='305c1d33bf75b32311ebe106773e2d3fbd1758491ab57b70a0e1bd669b6e3aef'
        and meta['source_preupdate_adapter_sha256']=='893f597843b5b5686a9e89da9810671131b24f5991a21b2d40558caf3b93baa2',
        'Actual older8166 input/incoming cohort; no current32K training qualification')
    shape={'query':[1,8,8166,256],'key':[1,1,8166,256],'value':[1,1,8166,256],
        'upstream_gradient':[1,8166,8,256],'output':[1,8166,8,256],'mask':[1,1,8166,8166]}
    header=plan['fixture_header']
    require(set(header)==set(shape) and all(header[n]['shape']==s and header[n]['dtype']=='BF16'
        for n,s in shape.items()) and plan['payload_bytes']==242073424,
        'Exact actual retained safetensor header geometry/bytes')
    admission=plan['root_admission']
    require(set(admission)=={'review','attempt_id','admitted'} and admission['admitted'] is True
        and uuid.UUID(hex=admission['attempt_id']).hex==admission['attempt_id'],'Original root attempt/review identity')
    return plan


scope=dict(vars(old),AP=AP,PREP=PREP,ENTRY=ENTRY,EXECUTION=EXECUTION,operation=screen,
    validate_plan=validate_plan,__file__=__file__,__doc__=__doc__)
for name in ('admission','queue_sources','identity_gate'):
    function=getattr(old,name)
    scope[name]=FunctionType(function.__code__,scope,name,function.__defaults__,function.__closure__)
    globals()[name]=scope[name]


def restore(torch,cpu,shape,stride):
    require(cpu.dtype==torch.bfloat16 and list(cpu.shape)==shape,'Original represented BF16 shape')
    value=torch.empty_strided(shape,stride,dtype=torch.bfloat16,device='cuda:0')
    value.copy_(cpu)
    require(list(value.stride())==stride,'Original postRoPE QKV/incoming layout')
    return value


def dense_incoming_stride(meta):
    # The captured output gradient was serialized dense in B,T,H,D. Its
    # original stride was not witnessed; do not infer it from output strides.
    return [8166*8*256,8*256,256,1]


source=inspect.getsource(old.run);tree=ast.parse(source)
loop=next(n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.iter,ast.Call)
    and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='sorted')
before=''.join(source.splitlines(keepends=True)[loop.lineno-1:loop.end_lineno])
after='''        from safetensors.torch import load
        review=read(plan['root_admission']['review']['path'])
        path=plan['fixture_payload']['path'];digest=review['fixture_payload_sha256'][path]
        require(len(digest)==64 and all(c in '0123456789abcdef' for c in digest), 'Root-streamed actual payload SHA pinned in hashed original review')
        item=dict(plan['fixture_payload'],sha256=digest)
        data=read_operand(item,plan);cpu=load(bytes(data));del data
        require(set(cpu)==set(plan['fixture_header']), 'Actual retained fixture keys')
        meta=plan['fixture_metadata'];headers=plan['fixture_header']
        q,k,v=(restore(torch,cpu[n],headers[n]['shape'],meta['strides'][n]) for n in ('query','key','value'))
        incoming=restore(torch,cpu['upstream_gradient'],headers['upstream_gradient']['shape'],dense_incoming_stride(meta))
        mask=cpu['mask'].to('cuda');del cpu
        require(all(bool(torch.isfinite(t).all().item()) for t in (q,k,v,incoming)), 'Finite actual represented QKV/incoming')
        norm=float(incoming.float().norm().item())
        require(math.isfinite(norm) and norm>0 and bool(torch.count_nonzero(incoming).item()), 'Real nonzero retained incoming')
        result=operation.run(torch,q,k,v,incoming,mask,enabled=True)
        result.update(fixture_manifest=witness,fixture_payload_sha256=digest,source_sha256=plan['source_sha256'],
            incoming_stride_scope='Retained dense BTHD; original incoming stride not witnessed, shared identically by native/window/FP32',incoming_norm_FP32=norm)
        result_path=output/'local8166.result.json';write(result_path,result)
        results.append(dict(label='local8166',status=result['status'],path=str(result_path),sha256=sha(result_path),
            incoming_norm_FP32=norm,peak_reserved_bytes=result['peak_reserved_bytes']))
        del q,k,v,incoming,mask,result
        torch.cuda.empty_cache()
'''
manifest_before="""    require(sha(witness['path']) == witness['sha256'] and manifest['records'] == plan['fixture_records']
        and manifest['checkpoint_identity'] == plan['checkpoint_identity']
        and manifest['root_attempt'] == plan['capture_root_admission']['attempt_id'], 'Earned capture manifest join')"""
edits=[(manifest_before,"    require(sha(witness['path'])==witness['sha256'] and manifest==plan['fixture_metadata'], 'Exact actual historical local metadata join')"),
    (before,after),('Original packed global dK/dV contraction only; full/tail from one real native warmup VJP',
     'Historical8166 local native/window FW+VJP and independentFP32; no32K performance or quality'),
    ("('provisional_contraction_screen_pass','stop_clearly_slower')","('provisional_operation_screen_pass','stop_clearly_slower')")]
private=__import__('baseline32k-large-attention-fused-op-numerical-worker-v2').private
scope.update(restore=restore,dense_incoming_stride=dense_incoming_stride)
run=private(old.run,edits,scope);scope['run']=run
main=FunctionType(old.main.__code__,scope,'main')
if __name__=='__main__':main()
