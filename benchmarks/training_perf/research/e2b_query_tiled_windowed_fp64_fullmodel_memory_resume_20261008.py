"""Default-off original13187 full-model local-window F64 unit-VJP memory screen."""
import argparse
import ast
import json
import os
from pathlib import Path
import types
import e2b_query_tiled_attention_fullmodel_memory_resume_20261008 as original
import e2b_query_tiled_attention_windowed_fp64_operation_resume_20261008 as operation

HERE=Path(__file__).resolve().parent;WORKER=Path(__file__).resolve()
KERNEL=operation.KERNEL;UUID=original.UUID
POLICY={**original.POLICY,'worker_seconds':170,'queue_seconds':180}
require,sha=original.require,original.sha
ORIGINAL_SHA='1e3617ab99b4ad525fd1156cb3de0ce654ebdf67cd4f02dc93483c7ab9597254'
READER=HERE/'e2b_query_tiled_attention_windowed_fp64_readout_resume_20261008.py'
QUALIFIED_RESULT=HERE/'e2b-query-tiled-attention-windowed-fp64-readout-resume-20261008-result-v1.json'


def qualification(plan):
    required=plan['required_operation_qualification']
    require(required=={'result_path':str(QUALIFIED_RESULT),'reader_path':str(READER),'reader_sha256':sha(READER),
        'worker_path':str(operation.WORKER),'worker_sha256':sha(operation.WORKER),'kernel_sha256':sha(KERNEL),
        'status':'RETAINED_CASES_WINDOWED_F64_TILED_ACCURACY_CONTROL_PASS',
        'all_original_generated_operation_accuracy_gates_pass':True},
        'Exact prospective new kernel/original-case numerical qualification required')
    bound=plan['qualified_operation']
    require(bound is not None and bound['path']==str(QUALIFIED_RESULT) and bound['sha256']==sha(QUALIFIED_RESULT),
        'Actual new operation PASS must be earned before memory admission')
    verdict=json.loads(QUALIFIED_RESULT.read_text())
    require(verdict['schema']=='e2b_query_tiled_attention_windowed_fp64_independent_readout_v1'
        and verdict['status']==required['status'] and verdict['all_original_generated_operation_accuracy_gates_pass'] is True
        and verdict['policy']==operation.POLICY and len(verdict['cases'])==4
        and all(c['all_candidate_original_accuracy_gates_pass'] is True for c in verdict['cases'])
        and verdict['original_failures_reinterpreted_or_budgets_relaxed'] is False
        and verdict['actual_model13187_numerically_qualified'] is False and verdict['automatic_promotion'] is False,
        'Original strict case scope/budgets and nonpromotion must survive qualification')
    op=verdict['operation']
    for name in ('preparation','admitted_plan','manifest'):
        require(sha(op[name]['path'])==op[name]['sha256'],'Pinned actual earned operation packet changed')
    actual=json.loads(Path(op['admitted_plan']['path']).read_text())
    require(actual['kernel_sha256']==sha(KERNEL) and actual['worker_sha256']==sha(operation.WORKER)
        and actual['cases']==operation.CASES and actual['policy']==operation.POLICY,
        'Qualified generated-case operation is the exact memory candidate')
    receipt=json.loads((Path(op['job'])/'receipt.json').read_text())
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['timed_out'] is False
        and not receipt.get('resource_violation'),'Qualified original operation requires a clean actual GPU receipt')


def source(name):
    require(sha(original.__file__)==ORIGINAL_SHA,'Original actual13187 memory worker changed')
    raw=Path(original.__file__).read_text()
    node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name==name)
    code=ast.get_source_segment(raw,node)
    replacements=[
        ("'e2b_query_tiled_attention_resume_20261008.py'","'e2b_query_tiled_attention_windowed_fp64_resume_20261008.py'"),
        ('import e2b_query_tiled_attention_resume_20261008 as tiled','import e2b_query_tiled_attention_windowed_fp64_resume_20261008 as tiled'),
        ("'Fullmodel memory110s'","'Windowed F64 fullmodel memory170s'"),
        ('time.monotonic() - began <= 110','time.monotonic() - began <= 170'),
        ("'e2b_query_tiled_fullmodel_retained13187_memory_screen_v1'","'e2b_windowed_fp64_fullmodel_retained13187_memory_screen_v1'"),
        ("'ACTUAL_13187_QUERY_TILED_POLICY_FORWARD_AND_UNIT_VJP_MEMORY_SCREEN_COMPLETED'","'ACTUAL_13187_WINDOWED_F64_POLICY_FORWARD_AND_UNIT_VJP_MEMORY_SCREEN_COMPLETED'"),
        ("'fullmodel-memory-screen.json'","'windowed-fp64-fullmodel-memory-screen.json'")]
    for before,after in replacements:
        if before in code:code=code.replace(before,after)
    if name=='admit':
        code=operation.replace(code,"    checkpoint_identity(plan['checkpoint_identity'])",
                                    "    qualification(plan)\n    checkpoint_identity(plan['checkpoint_identity'])")
    if name=='run':
        code=operation.replace(code,"'attention_kernel_sha256': sha(HERE/'e2b_query_tiled_attention_windowed_fp64_resume_20261008.py'),",
                                    "'attention_kernel_sha256': sha(HERE/'e2b_query_tiled_attention_windowed_fp64_resume_20261008.py'),\n                  'qualified_generated_operation': plan['qualified_operation'],")
    return code


def run(plan,output):
    scope={**vars(original),'__file__':str(WORKER),'POLICY':POLICY,'qualification':qualification}
    for name in ('admit','run'):exec(compile(source(name),__file__+':original-geometry-memory-lifecycle-'+name,'exec'),scope)
    return scope['run'](plan,output)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true')
    p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"dispatch_allowed":false,"GPU_calls":0,"framework_imports":0}');return
    require(a.plan and a.output,'Exact admitted fresh memory plan/output required');run(a.plan,a.output)

if __name__=='__main__':main()
