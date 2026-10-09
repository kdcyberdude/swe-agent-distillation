"""Default-off current AV-chain two-update QK correctness diagnostic."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path[:0]=[str(HERE),str(HERE.parent)]
from e2b_compact_sft_resume_20261008 import sha
import e2b_sft_critical_path_av_cache_resume_20261008 as pilot
from e2b_sft_critical_path_av_cache_config_resume_20261008 import require

STEM='e2b-global-triangular-qk-current-sft2-resume-20261008'


def prepared(arm):
    before=inspect.getsource(pilot.main)
    patches=[('e2b-sft-critical-path-av-cache-resume-20261008',STEM),
        ('{args.cache_arm}',"{_QK_ARM}"),('admitted-plan-v2.json','admitted-plan-v1.json'),
        ("index('--repeats')+1]=='6'","index('--repeats')+1]=='2'"),
        ("counts['saved_calls']==counts['reused_calls']==245","counts['saved_calls']==counts['reused_calls']==105")]
    after=before
    for old,new in patches:require(after.count(old) in (1,2),'Unique counted current pilot seam required');after=after.replace(old,new)
    recovered=after
    for old,new in reversed(patches):recovered=recovered.replace(new,old)
    require(recovered==before,'Original selected AV cache/softmax/norm/worker main inverse differs')
    scope={**vars(pilot),'__file__':str(Path(__file__).resolve()),'_QK_ARM':arm};exec(compile(after,__file__+':original-cache2-main','exec'),scope)
    return scope['main']


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);p.add_argument('--qk-arm',choices=('native','triangle'))
    args=p.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_calls":0}');return
    require(args.plan and args.output and args.qk_arm,'Exact held QK pilot arm required')
    plan=json.loads(args.plan.read_text());require(plan['qk_arm']==args.qk_arm and plan['dispatch_admitted'] is True and plan['evaluation_budget']['updates']==2,'Root admitted original two-update current QK diagnostic required')
    audit=plan['real_backward_audit'];require(sha(audit['path'])==audit['sha256'],'Earned operation VJP evidence changed')
    a=json.loads(Path(audit['path']).read_text());require(a['status']=='ACTUAL_REAL_NATIVE_BACKWARD_SOURCE_AND_ALL_OUTPUT_BYTES_PASS' and a['operation_fixture_native_equivalent_full_VJP_qualified'] is True,'Earned real native-backward operation gate required')
    import torch
    import fused_softmax
    from e2b_global_triangular_qk_current_sft_install_resume_20261008_v1 import install
    from e2b_global_triangular_qk_operation_resume_20261008_v2 import owned_sources
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);state=install(torch,fused_softmax,args.qk_arm,args.output,rank);completed=False
    try:
        sys.argv=[str(Path(__file__).resolve()),'--run','--plan',str(args.plan),'--output',str(args.output),'--cache-arm','av']
        prepared(args.qk_arm)();require(len(state['records'])==42 and all(all(r['head_active_bytes_exact_and_future_positive_zero']) for r in state['records']),'Original3passes×7global×FW/replay current QK oracle coverage required')
        require(state['state']['backward_calls']==(21 if args.qk_arm=='triangle' else 0),'Original3passes×7 actual native QK backwards required')
        completed=True
    finally:
        restored=state['restore']();artifacts={}
        args.output.mkdir(parents=True,exist_ok=True)
        for n,handle in state['compiled_handles'].items():
            items={}
            for kind,data in (('ptx',handle.asm['ptx'].encode()),('cubin',handle.asm['cubin'])):
                path=args.output/f'global-QK-current-rank{rank}-T{n}.{kind}';path.write_bytes(data);items[kind]=dict(path=str(path),bytes=len(data),sha256=sha(path))
            artifacts[str(n)]=dict(n_regs=handle.n_regs,n_spills=handle.n_spills,shared=handle.metadata.shared,artifacts=items)
        witness=dict(schema='current_original_SFT_raw_QK_diagnostic_v1',rank=rank,qk_arm=args.qk_arm,completed=completed,plan_sha256=sha(args.plan),entry_sha256=sha(__file__),original_attention_restored=restored,
            source_inverse_exact=state['source_inverse_exact'],original_attention_source_sha256=state['original_attention_source_sha256'],candidate_attention_source_sha256=state['candidate_attention_source_sha256'],records=state['records'],state=state['state'],compiled_kernel=artifacts,
            actual_owned_sources=owned_sources(plan),current_training_provenance=True,operation_fixture_owner_gap_not_relabelled=True,
            full_training_quality_qualified=False,whole_training_speed_qualified=False,oracle_and_domain_guards_in_timed_loop=True,automatic_promotion=False)
        with (args.output/f'global-QK-current-runtime-rank{rank}.json').open('x') as f:json.dump(witness,f,indent=2,allow_nan=False);f.write('\n')


if __name__=='__main__':main()
