"""Original seven-FD ingress; one retained historical global whole-FW/VJP screen."""
import ast
from pathlib import Path
from types import FunctionType
import uuid

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'
import importlib.util
spec=importlib.util.spec_from_file_location('integration_operation',HERE/(PREFIX+'integration-v1.py'))
operation=importlib.util.module_from_spec(spec);spec.loader.exec_module(operation)
old=operation.numeric.old
native,ROOT,require,read,write,sha=old.native,old.ROOT,old.require,old.read,old.write,old.sha
AP=HERE/(PREFIX+'integration-admitted-v1.json');PREP=HERE/(PREFIX+'integration-PREP-v1.json');ENTRY=Path(__file__).resolve()
EXECUTION=dict(old.EXECUTION,compilation_cache_scope='job_owned_TRITON_CACHE_DIR',
    incoming_finite_and_nonzero_required=True)
read_operand,stable_stat=old.read_operand,old.stable_stat


def validate_plan(prep,plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan)==set(prep)|{'root_admission'}
        and all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')),
        'Exact original source/fixture/policy/cost admission; held is default off')
    require(plan['reserved_gpus']==list(range(6)) and plan['active_compute_physical_gpu']==2
        and plan['physical6_excluded'] is True and len(set(plan['GPU_UUIDs']))==6
        and plan['execution']==EXECUTION and plan['timeout_seconds']==120
        and plan['policy']==operation.POLICY and plan['cost']==operation.LIMITS,
        'Same actual all6 reserved/GPU2-only controlled90/110/120s4GiB scope')
    admission=plan['root_admission']
    require(set(admission)=={'review','attempt_id','admitted'} and admission['admitted'] is True
        and uuid.UUID(hex=admission['attempt_id']).hex==admission['attempt_id'],'Original root attempt identity')
    meta=plan['fixture_metadata']
    require(plan['cohort']=='historical1924_global_numerical_only' and meta['completed'] is True
        and meta['kind']=='global' and meta['mode']=='control' and meta['rank']==1 and meta['layer']==5
        and meta['source_repetition']==1 and meta['source_batch_index']==0 and meta['global_target_tokens']==417
        and meta['window'] is None and meta['mask_window'] is None and meta['mask_length']==1924
        and meta['scaling']==1.0 and meta['dropout']==0.0 and meta['groups']==8
        and meta['module_is_causal'] is True and meta['caller_scalars']==dict(dropout=0.0,scaling=1.0,sliding_window=None)
        and meta['source_sha256']=='ecd19262757be22d0217a2aae561c2fb955ab92b202787960c9ad5907c61351e',
        'Identical captured represented global inputs/mask/queryscale, not current32K performance cohort')
    shapes=dict(Q=[1,32,1924,512],K=[1,4,1924,512],V=[1,4,1924,512],gO=[1,1924,32,512])
    require(all(meta['tensors'][n]['shape']==s and meta['tensors'][n]['dtype']=='torch.bfloat16'
        for n,s in shapes.items()),'Original G8D512QKV/incoming layout')
    require(len(plan['fixture_records'])==1 and plan['fixture_records'][0]['label']=='global1924'
        and plan['fixture_records'][0]['metadata']==meta
        and plan['fixture_records'][0]['tensors']['payload']==meta['payload'],'One unchanged complete represented fixture')
    row=plan['fixture_records'][0]
    require(row['tensors']['reference']==plan['retained_FP32_reference']
        and row['tensors']['reference']['sha256']=='67df7e9675b928929f61338e4308bcebbe2f348c438fdf461aa16f96ccbe997b',
        'Same-input original FP32 ideal reference retained despite failed historical implementation')
    expected={r['path']:r['sha256'] for r in row['tensors'].values()}
    require(len(expected)==2 and plan['fixture_payload_sha256']==expected
        and set(expected)==set(plan['fixture_stable_stat'])
        and plan['payload_bytes']==sum(r['bytes'] for r in row['tensors'].values())<=2**30,
        'Two unchanged represented-input/reference payloads under1GiB')
    return plan


scope=dict(vars(old),AP=AP,PREP=PREP,ENTRY=ENTRY,EXECUTION=EXECUTION,operation=operation,
    validate_plan=validate_plan,__file__=__file__,__doc__=__doc__)
for name in ('admission','queue_sources','identity_gate'):
    fn=FunctionType(getattr(old,name).__code__,scope,name,getattr(old,name).__defaults__,getattr(old,name).__closure__)
    scope[name]=fn;globals()[name]=fn


def restore(torch,cpu,meta):
    require(cpu.dtype==torch.bfloat16 and list(cpu.shape)==meta['shape']
        and __import__('hashlib').sha256(cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            ==meta['represented_sha256'],'Identical represented CPU fixture values beforeGPU copy')
    value=torch.empty_strided(meta['shape'],meta['stride'],dtype=torch.bfloat16,device='cuda:0')
    value.copy_(cpu);require(list(value.stride())==meta['stride'],'Original input strides')
    return value


source=__import__('inspect').getsource(old.run)
tree=ast.parse(source)
loop=next(n for n in ast.walk(tree) if isinstance(n,ast.For)
    and isinstance(n.iter,ast.Call) and isinstance(n.iter.func,ast.Name) and n.iter.func.id=='sorted')
before=''.join(source.splitlines(keepends=True)[loop.lineno-1:loop.end_lineno])
after='''        from safetensors.torch import load
        row=plan['fixture_records'][0];meta=row['metadata']
        data=read_operand(row['tensors']['payload'],plan);all_inputs=load(bytes(data));del data
        inputs={n:all_inputs[n] for n in ('Q','K','V','gO')};del all_inputs
        data=read_operand(row['tensors']['reference'],plan);reference=load(bytes(data));del data
        q,k,v,incoming=(restore(torch,inputs[n],meta['tensors'][n]) for n in ('Q','K','V','gO'))
        require(all(bool(torch.isfinite(t).all().item()) for t in (q,k,v,incoming)), 'Finite actual represented QKV/incoming')
        norm=float(incoming.float().norm().item())
        require(math.isfinite(norm) and norm>0 and bool(torch.count_nonzero(incoming).item()), 'Real nonzero retained incoming gradient')
        fixture_receipt=dict(cohort=plan['cohort'],metadata=meta,fixture_manifest=witness,
            retained_FP32_reference=plan['retained_FP32_reference'],old_FP32_reference_failure=plan['old_FP32_reference_failure'])
        result=operation.run(torch,q,k,v,incoming,fixture_receipt=fixture_receipt,
            reference_tensors=reference,enabled=True)
        result_path=output/'global1924.result.json';write(result_path,result)
        results.append(dict(label='global1924',status=result['status'],path=str(result_path),sha256=sha(result_path),
            incoming_norm_FP32=norm,peak_reserved_bytes=result['peak_reserved_bytes']))
        del inputs,reference,q,k,v,incoming,result
        torch.cuda.empty_cache()
'''
manifest_before="""    require(sha(witness['path']) == witness['sha256'] and manifest['records'] == plan['fixture_records']
        and manifest['checkpoint_identity'] == plan['checkpoint_identity']
        and manifest['root_attempt'] == plan['capture_root_admission']['attempt_id'], 'Earned capture manifest join')"""
edits=[(manifest_before,"    require(sha(witness['path'])==witness['sha256'] and manifest==plan['fixture_metadata'], 'Actual historical complete fixture metadata join')"),
    (before,after),
    ('Original packed global dK/dV contraction only; full/tail from one real native warmup VJP',
     'Historical1924 global wholeFW/VJP arithmetic integration only; no32K performance/quality claim'),
    ("('provisional_contraction_screen_pass','stop_clearly_slower')",
     "('provisional_operation_screen_pass','stop_clearly_slower')")]
scope['restore']=restore
run=operation.numeric.private(old.run,edits,scope);scope['run']=run
main=FunctionType(old.main.__code__,scope,'main')
if __name__=='__main__':main()
