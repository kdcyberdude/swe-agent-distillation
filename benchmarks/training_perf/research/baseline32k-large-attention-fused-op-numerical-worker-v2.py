"""Same contraction screen: masked-zero full regression plus meaningful tail."""
import importlib.util
import inspect
from pathlib import Path
from types import FunctionType

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'
spec=importlib.util.spec_from_file_location('frozen_numerical_worker1',HERE/(PREFIX+'numerical-worker-v1.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
ROOT,native,operation,require,read,write,sha=old.ROOT,old.native,old.operation,old.require,old.read,old.write,old.sha
PREP=HERE/(PREFIX+'numerical-PREP-v2.json');AP=HERE/(PREFIX+'numerical-admitted-v2.json')
ENTRY=Path(__file__).resolve()
ROLES=dict(full256='masked_zero_gradient_regression',tail='nonzero_general_gradient')
EXECUTION=dict(old.EXECUTION,incoming_finite_and_nonzero_required='at_least_one_general_case_tail',
    case_roles=ROLES,compilation_cache_scope='job_owned_TRITON_CACHE_DIR')
validate_record,stable_stat,read_operand=old.validate_record,old.stable_stat,old.read_operand


def private(original,edits,scope):
    source=inspect.getsource(original);changed=source
    for before,after in edits:
        require(changed.count(before)==1,'One exact masked-case source seam');changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(edits):
        require(inverse.count(after)==1,'Unique inverse seam');inverse=inverse.replace(after,before,1)
    require(inverse==source,'Original operation/guards unchanged outside exact case routing')
    namespace=dict(original.__globals__,**scope)
    exec(compile(changed,str(ENTRY)+':private','exec'),namespace)
    fn=namespace[original.__name__];fn.source_inverse_verified=True
    return fn


scope=dict(vars(old),PREP=PREP,AP=AP,ENTRY=ENTRY,EXECUTION=EXECUTION,__file__=__file__,__doc__=__doc__)
original_validate=FunctionType(old.validate_plan.__code__,scope,'original_validate')


def validate_plan(prep,plan):
    original_validate(prep,plan)
    require(plan['case_roles']==ROLES and plan['supervision_scope']==dict(rank=2,T=32212,loss_start=32165,
        target_tokens=47,supervised_hidden_start=32164,supervised_hidden_end_inclusive=32210,
        full256_supervised_rows=0,tail_supervised_rows=47), 'Actual unchanged47 target-token mask correspondence')
    stats_path=Path(plan['actual_fixture_bit_statistics']['path'])
    require(sha(stats_path)==plan['actual_fixture_bit_statistics']['sha256']
        ==plan['source_sha256'][str(stats_path)],'Actual closed same-pass BF16 bit evidence')
    stats=read(stats_path)
    require(stats['fixture_manifest']==plan['fixture_manifest'] and stats['actual_payload_bytes_streamed']==plan['payload_bytes'],
        'Same real12 operand identities')
    for row in stats['cases']:
        expected=next(r for r in plan['fixture_records'] if r['label']==row['label'])
        require(all(row['operands'][name]['sha256']==expected['tensors'][name]['sha256']
            and row['operands'][name]['nonfinite_count']==0 for name in expected['tensors']), 'Same finite real BF16 operands')
        if row['label']=='full256':
            require(all(row['operands'][n]['nonzero_magnitude_count']==0 for n in ('incoming','ds_high','ds_low')),
                'Exact masked-zero regression rather than invented general gradient')
        else:
            require(row['label']=='tail' and row['incoming_nonzero'] and row['dS_nonzero'], 'Required real supervised tail')
    return plan


def classify_case(row,statistics,plan):
    require(plan['case_roles']==ROLES and statistics['q']['nonzero'] and statistics['q']['norm_FP32']>0,
        'Original represented nonzero queries and fixed case roles')
    role=ROLES[row['label']]
    if role=='masked_zero_gradient_regression':
        require(row['query_end']<=plan['supervision_scope']['supervised_hidden_start']
            and all(not statistics[n]['nonzero'] and statistics[n]['norm_FP32']==0
                for n in ('incoming','ds_high','ds_low')), 'Zero incoming and both dS planes outside the loss mask')
    else:
        require(row['query_start']<=plan['supervision_scope']['supervised_hidden_start']<row['query_end']
            and statistics['incoming']['nonzero'] and statistics['incoming']['norm_FP32']>0
            and any(statistics[n]['nonzero'] and statistics[n]['norm_FP32']>0 for n in ('ds_high','ds_low')),
            'At least one genuine nonzero supervised-gradient case required')
    return role


scope.update(validate_plan=validate_plan,classify_case=classify_case)
for name in ('admission','queue_sources','identity_gate'):
    fn=FunctionType(getattr(old,name).__code__,scope,name,getattr(old,name).__defaults__,getattr(old,name).__closure__)
    scope[name]=fn;globals()[name]=fn
guard='''            require(statistics['incoming']['nonzero'] and statistics['incoming']['norm_FP32']>0
                and statistics['q']['nonzero'] and statistics['ds_high']['nonzero'],
                'Actual nonzero incoming/q/dS required for a meaningful gradient screen')'''
edits=[(guard,'            role=classify_case(row,statistics,plan)'),
    ("            result['actual_operand_statistics']=statistics\n",
     "            result['actual_operand_statistics']=statistics\n            result['case_role']=role\n            result['general_VJP_qualification_eligible']=role=='nonzero_general_gradient'\n"),
    ("                incoming_norm_FP32=statistics['incoming']['norm_FP32'],peak_reserved_bytes=result['peak_reserved_bytes']))",
     "                incoming_norm_FP32=statistics['incoming']['norm_FP32'],peak_reserved_bytes=result['peak_reserved_bytes'],case_role=role))"),
    ("        receipt.update(passed=True,completed_cases=results,diagnostic_screen_pass=all(",
     "        require(any(r['case_role']=='nonzero_general_gradient' and r['incoming_norm_FP32']>0 for r in results),'No general gradient case completed')\n        receipt.update(passed=True,completed_cases=results,case_roles=plan['case_roles'],diagnostic_screen_pass=all(")]
run=private(old.run,edits,scope);scope['run']=run
main=FunctionType(old.main.__code__,scope,'main')
if __name__=='__main__':main()
