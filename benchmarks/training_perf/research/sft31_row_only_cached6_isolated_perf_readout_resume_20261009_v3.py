"""Exact carried-over manifest prose; admission comes from signed source/flags."""
from sft31_row_only_cached6_isolated_perf_readout_resume_20261009_v2 import *
import sft31_row_only_cached6_isolated_perf_readout_resume_20261009_v1 as first

VERSION='v3'
PREP, BOUND, AP = (HERE/(STEM+x+'-'+VERSION+'.json') for x in ('preparation','bound-preparation','admitted-plan'))
RESULT=HERE/(STEM+'result-'+VERSION+'.json')
HELD_MANIFEST=HERE/'sft31-row-only-cached6-isolated-perf-resume-20261009-manifest-preparation-v1.json'
HELD_MANIFEST_SHA='30e289ae3bfa5b853eefc343b2ba5ce39ff53dc44899490b453383f66a35a779'
HELD_REASON='Root source/resource and quiet-host admission; allprep/archive/dashboard/storage work must settle before atomic full-six lease.'


def held_reason_provenance(job, plan):
    require(sha(HELD_MANIFEST)==HELD_MANIFEST_SHA, 'Immutable original held manifest provenance')
    held=read(HELD_MANIFEST);root=plan['root_source_admission']
    require(held['hold_reason']==job['hold_reason']==HELD_REASON and held['default_off'] is True
        and held['dispatch_allowed'] is False, 'Exact original carried-over held prose')
    require(job=={**held,'default_off':False,'dispatch_allowed':True,
        'source_sha256':{**plan['source_sha256'],str(gpu.AP):sha(gpu.AP)}}, 'Only actual root admission flags/source closure differ from held manifest')
    require(sha(root['path'])==root['sha256'], 'Actual signed root source review')
    review=read(root['path'])
    require(review['schema']=='sft31_isolated_cached6_root_source_review_v1'
        and review['status']=='SOURCE_REVIEW_PASS_RESOURCE_WINDOW_REQUIRED_AT_DISPATCH'
        and review['preparation']==dict(path=str(gpu.PREP),sha256=sha(gpu.PREP))
        and review['held_controller_and_rank_read'] is True
        and review['original_six_update_schedule_and_exports_preserved'] is True
        and review['quality_evaluation_omitted_symmetrically_via_existing_optional_CLI'] is True
        and review['runtime_quality_and_performance_qualified'] is False,
        'Signed root review of this original source/workload; no prose-only admission or prior runtime promotion')
    return True


_outer=lift(old.outer, (
    ('MATCHED_WARM_CHECKPOINT_CACHED6_LOADER_ONLY_PAIR_COMPLETED_PENDING_CPU_QUALIFICATION',
     'ISOLATED_PERFORMANCE_ONLY_CACHED6_PAIR_COMPLETED_PENDING_CPU_REUSE_AND_ISOLATION_QUALIFICATION'),
    ("job.get('hold_reason') is None", 'held_reason_provenance(job,plan)'),
), gpu=gpu, PAIR=PAIR, held_reason_provenance=held_reason_provenance)
outer=lift(first.outer, _outer=_outer)
original_child_seams=next(p['seams'] for p in ADAPTER_PROOFS if p['function']=='child')
child=lift(old.child, tuple((p['before'],p['after'].replace("result['heldout_quality'] is None", "'heldout_quality' not in result"))
    for p in original_child_seams), gpu=gpu, PAIR=PAIR, protocol=protocol, export=export, witness=witness, quality_reference=quality_reference)
analyze=lift(first.analyze, outer=outer, isolation=isolation, child=child)
admission=lift(old.admission, PREP=PREP, BOUND=BOUND, AP=AP)
main=lift(first.main, AP=AP, RESULT=RESULT, admission=admission, analyze=analyze)


if __name__=='__main__':main()
