"""Original seven-FD operation ingress; actual failed-pilot warmup operands."""
from pathlib import Path
from types import FunctionType
import uuid

old=__import__('baseline32k-small-sft-window-attention-worker-v1')
operation=__import__('baseline32k-small-sft-window32k-diagnostic-operation-v1')
HERE,ROOT,native=old.HERE,old.ROOT,old.native
require,read,write,sha,stable_stat,private,restore=old.require,old.read,old.write,old.sha,old.stable_stat,old.private,old.restore
PREFIX='baseline32k-small-sft-window32k-diagnostic-'
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v1.json');AP=HERE/(PREFIX+'admitted-v1.json')
EXECUTION=dict(old.EXECUTION,worker_seconds=70,controller_seconds=80,queue_seconds=90,
    deterministic_algorithms=False,max_stock_workspace_bytes=operation.MAX_WORKSPACE_BYTES)


def validate_plan(prep,plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan)==set(prep)|{'root_admission'}
        and all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')),
        'Exact held current32K fixture/source/flags/policy/resources, root-only admission')
    require(plan['reserved_gpus']==list(range(6)) and plan['active_compute_physical_gpu']==2
        and plan['physical6_excluded'] is True and len(set(plan['GPU_UUIDs']))==6
        and plan['execution']==EXECUTION and plan['timeout_seconds']==90
        and plan['cost']==operation.LIMITS and plan['policy']==operation.POLICY,
        'Exact ordinaryFalse70/80/90 all6/GPU2/4GiBhost8GiBdevice diagnostic')
    meta=plan['fixture_metadata']
    require(meta['source_repetition']==0 and meta['layer']==33 and meta['rank']==2 and meta['kind']=='local'
        and meta['groups']==8 and meta['dimension']==256 and meta['window']==512
        and meta['scale']==1. and meta['dropout']==0. and meta['softcap'] is None
        and meta['actual_initial_adapter_sha256']=='80f3fcfe0e7112f4b7562867410ffd6219eac5aee24baeb920ecbb431b710fd2'
        and meta['inputs_sha256']=='0c50d3602c63a73c8cca7c553625e6e307a3e71f2c24b6c14e5571e1b87d6fac',
        'Actual candidate warmup primal/real masked-loss incoming before Adam1 reset')
    expected={'query':[1,8,32212,256],'key':[1,1,32212,256],'value':[1,1,32212,256],
        'output':[1,32212,8,256],'upstream_gradient':[1,32212,8,256]}
    require(set(plan['fixture_header'])==set(expected) and all(plan['fixture_header'][key]['dtype']=='BF16'
        and plan['fixture_header'][key]['shape']==value for key,value in expected.items())
        and plan['payload_bytes']==428806584 and plan['mask_source_derived'] is True
        and plan['mask_captured'] is False and plan['ordinary_deterministic_algorithms'] is False,
        'Exact five original tensors and honest source-derived BOOL mask')
    receipt=plan['closed_failed_pilot']
    require(sha(receipt['readout']['path'])==receipt['readout']['sha256'],'Exact actual failed-pilot readout')
    actual=read(receipt['readout']['path'])
    require(actual['actual_outer_exit_code']==1 and actual['all6_genuine_updates_completed'] is True
        and actual['candidate_accepted'] is False,'Failed accuracy held despite completed native model update')
    admission=plan['root_admission']
    require(set(admission)=={'review','attempt_id','admitted'} and admission['admitted'] is True
        and uuid.UUID(hex=admission['attempt_id']).hex==admission['attempt_id'],'Original actual root review/attempt identity')
    operation.workspace_bound()
    return plan


def dense_incoming_stride(meta):return meta['original_incoming_stride']
scope=dict(vars(old.old),AP=AP,PREP=PREP,ENTRY=ENTRY,EXECUTION=EXECUTION,operation=operation,
    validate_plan=validate_plan,restore=restore,dense_incoming_stride=dense_incoming_stride,__file__=__file__,__doc__=__doc__)
for name in ('admission','queue_sources','identity_gate'):
    function=getattr(old.old,name);scope[name]=FunctionType(function.__code__,scope,name,function.__defaults__,function.__closure__)
    globals()[name]=scope[name]
after=old.after.replace("mask=cpu['mask'].to('cuda');del cpu",'del cpu;mask=operation.native_mask(torch,q.device)')
after=after.replace("output/'local8166.result.json'","output/'window32k.result.json'").replace("label='local8166'","label='window32k'")
after=after.replace('Retained dense BTHD; original incoming stride not witnessed, shared identically by native/window/FP32',
    'Actual captured BTHD incoming stride restored; same represented tensors in all three ordinaryFalse families')
edits=[(old.manifest_before,"    require(sha(witness['path'])==witness['sha256'] and manifest==plan['fixture_metadata'], 'Exact actual current32K candidate-warmup metadata join')"),
    (old.before,after),('torch.use_deterministic_algorithms(True,warn_only=False)','torch.use_deterministic_algorithms(False,warn_only=False)'),
    ('Original packed global dK/dV contraction only; full/tail from one real native warmup VJP',
     'Actual current32K local same-input native/windowNone/windowS1 completeVJP; failed-pilot provenance and absolute accuracy holds retained'),
    ("('provisional_contraction_screen_pass','stop_clearly_slower')","('completed_native_comparison',)")]
run=private(old.old.run,edits,scope);scope['run']=run
main=FunctionType(old.old.main.__code__,scope,'main')
if __name__=='__main__':main()
