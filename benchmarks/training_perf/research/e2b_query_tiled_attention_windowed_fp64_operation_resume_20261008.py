"""Default-off local-window F64 accuracy control on the four original retained cases."""
import argparse
import types
from pathlib import Path
import e2b_query_tiled_attention_fp64_operation_resume_20261008 as previous

HERE=Path(__file__).resolve().parent
WORKER=Path(__file__).resolve();KERNEL=HERE/'e2b_query_tiled_attention_windowed_fp64_resume_20261008.py'
CASES,POLICY,UUID=previous.CASES,previous.POLICY,previous.UUID
require,sha,replace=previous.require,previous.sha,previous.replace
OLD_RESULT,OLD_RESULT_SHA=previous.OLD_RESULT,previous.OLD_RESULT_SHA
prior,original=previous.prior,previous.original
ARMS=('windowed_fp64_candidate','windowed_fp64_candidate_repeat')
PREVIOUS_SHA='c1f1b5d7b4696e4cd91013f7dce3f149920de94a324f35cff77babc71c7d2b39'


def source():
    require(sha(previous.__file__)==PREVIOUS_SHA,'Original retained-input operation changed')
    code=previous.source()
    for before,after in [
        ('import e2b_query_tiled_attention_fp64_resume_20261008 as tiled',
         'import e2b_query_tiled_attention_windowed_fp64_resume_20261008 as tiled'),
        ("'fp64_candidate'","'windowed_fp64_candidate'"),
        ("'fp64_candidate_repeat'","'windowed_fp64_candidate_repeat'"),
        ("'e2b_query_tiled_attention_fp64_operation_v1'","'e2b_query_tiled_attention_windowed_fp64_operation_v1'"),
        ("'fp64-tiled-attention-operation.json'","'windowed-fp64-tiled-attention-operation.json'")]:
        code=replace(code,before,after)
    return code


def run(plan,output):
    scope={**vars(original),'__file__':str(WORKER),'KERNEL':KERNEL,'prior':prior}
    scope['admit']=types.FunctionType(original.admit.__code__,scope,original.admit.__name__,original.admit.__defaults__)
    exec(compile(source(),__file__+':original-retained-inputs-resource-envelope','exec'),scope)
    return scope['run'](plan,output)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true')
    p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}');return
    require(a.plan and a.output,'Exact root plan/fresh output required');run(a.plan,a.output)

if __name__=='__main__':main()
