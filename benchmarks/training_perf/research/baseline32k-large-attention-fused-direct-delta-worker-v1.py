"""Original seven-FD ingress; unchanged candidate VJP and earned native outputs."""
import hashlib
import importlib.util
from pathlib import Path
from types import FunctionType

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-direct-delta-'


def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,HERE/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


old=load('_direct_delta_original_worker','baseline32k-large-attention-fused-op-integration-worker-v1.py')
operation=load('_direct_delta_operation',PREFIX+'operation-v1.py')
ROOT,native,require,read,write,sha=old.ROOT,old.native,old.require,old.read,old.write,old.sha
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v1.json');AP=HERE/(PREFIX+'admitted-v1.json')
EXECUTION=dict(old.EXECUTION,worker_seconds=30,controller_seconds=40,queue_seconds=45,
    native_or_FP32_reference_execution=False)
scope=dict(old.scope,operation=operation,EXECUTION=EXECUTION,ENTRY=ENTRY,PREP=PREP,AP=AP,__file__=__file__)
code=old.validate_plan.__code__
require(code.co_consts.count(120)==1,'One original queue timeout constant')
original_validate=FunctionType(code.replace(co_consts=tuple(45 if v==120 else v for v in code.co_consts)),scope,'original_validate')


def validate_plan(prep,plan):
    original_validate(prep,plan)
    require(plan['direct_delta_contract']==operation.CONTRACT and plan['job_label']==
        'baseline32k-large-attention-fused-direct-delta1924-AD102-v1','One exact candidate-only diagnostic')
    baseline=plan['native_VJP_baseline']
    for name in ('readout','manifest'):
        item=baseline[name]
        require(sha(item['path'])==item['sha256']==plan['source_sha256'][item['path']],
            'Pinned closed native baseline metadata')
    report=read(baseline['readout']['path']);manifest=read(baseline['manifest']['path'])
    require(report['closed'] and report['actual_queue_exit_code']==0 and report['capture_complete']
        and report['worker_passed'] and report['controller_passed'] and report['cleanup_error'] is None
        and report['manifest']==baseline['manifest'] and report['payload']==baseline['payload']
        and manifest['completed'] and manifest['source_inverse_verified']
        and manifest['native_calls_completed']==dict(FW=1,VJP=1)
        and manifest['fixture_receipt']['metadata']==plan['fixture_metadata']
        and manifest['payload']==baseline['payload'],'Original complete native VJP/source/cleanup/input join')
    require(baseline['gKV_fields']==manifest['retained_native_KV']
        and set(baseline['gKV_fields'])=={'gK','gV'} and baseline['payload']['bytes']<=32*2**20
        and len(baseline['payload_stable_stat'])==5 and baseline['payload_stable_stat'][2]==baseline['payload']['bytes'],
        'Earned bounded native gradient payload')
    expected=[dict(head=r['head'],position=r['position'],tensor=r['tensors']['native_gQ'])
        for r in manifest['rows'] if r['phase']=='backward']
    require(baseline['gQ_samples']==expected and len(expected)==8,'All original eight gQ witness rows')
    pointwise=operation.original.sources(False)[1]
    require(manifest['original_forward_pointwise_sha256']==hashlib.sha256(pointwise.encode()).hexdigest(),
        'Captured native pointwise geometry equals unchanged candidate input-gradient contract')
    return plan


def read_native_baseline(torch,plan):
    baseline=plan['native_VJP_baseline'];item=baseline['payload'];path=Path(item['path'])
    require(old.stable_stat(path)==baseline['payload_stable_stat'],'Native output stable before bounded read')
    raw=path.read_bytes()
    require(len(raw)==item['bytes']<=32*2**20 and hashlib.sha256(raw).hexdigest()==item['sha256']
        and old.stable_stat(path)==baseline['payload_stable_stat'],'Actual retained native represented bytes')
    def tensor(field,shape):
        offset,count=field['offset'],field['bytes'];piece=raw[offset:offset+count]
        require(field['dtype']=='torch.bfloat16' and field['shape']==shape and count==2*__import__('math').prod(shape)
            and len(piece)==count and hashlib.sha256(piece).hexdigest()==field['sha256'],
            'Identical native BF16 gradient field')
        cpu=torch.frombuffer(bytearray(piece),dtype=torch.bfloat16).reshape(shape)
        value=cpu.to('cuda:0',non_blocking=False)
        require(bool(torch.isfinite(value).all().item()),'Finite captured native gradient')
        return value
    outputs={name:tensor(field,[1,4,1924,512]) for name,field in baseline['gKV_fields'].items()}
    outputs['gQ_samples']=[dict(head=r['head'],position=r['position'],value=tensor(r['tensor'],[512]))
        for r in baseline['gQ_samples']]
    outputs['witness']={k:baseline[k] for k in ('readout','manifest','payload')}
    return outputs


scope.update(validate_plan=validate_plan,read_native_baseline=read_native_baseline)
for name in ('admission','queue_sources','identity_gate'):
    fn=getattr(old,name);bound=FunctionType(fn.__code__,scope,name,fn.__defaults__,fn.__closure__)
    scope[name]=bound;globals()[name]=bound
edits=old.edits+[
    ("        data=read_operand(row['tensors']['reference'],plan);reference=load(bytes(data));del data",
     '        native_baseline=read_native_baseline(torch,plan)  # No native/FP32 oracle execution or reference tensor load.'),
    ('reference_tensors=reference,enabled=True)','native_baseline=native_baseline,enabled=True)'),
    ('del inputs,reference,q,k,v,incoming,result','del inputs,native_baseline,q,k,v,incoming,result'),
    ("        receipt.update(passed=True,completed_cases=results,diagnostic_screen_pass=all(\n            r['status'] in ('provisional_operation_screen_pass','stop_clearly_slower') for r in results),",
     "        receipt.update(passed=True,completed_cases=results,diagnostic_screen_pass=False,\n            candidate_native_delta_complete=all(r['status']=='candidate_native_delta_complete' for r in results),"),
]
run=old.operation.numeric.private(old.old.run,edits,scope);scope['run']=run
main=FunctionType(old.main.__code__,scope,'main',old.main.__defaults__)
stable_stat,read_operand=old.stable_stat,old.read_operand
if __name__=='__main__':main()
