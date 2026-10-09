"""Bounded metadata regressions for the declared layout publication branch."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import improvement_timeline as timeline


def run():
    started=time.monotonic()
    path=HERE/'sft31-current-cached6-layout-reuse-readout-resume-20261009-result-v2.json'
    data=json.loads(path.read_text());directory=Path(data['operation']['job'])
    launch=json.loads((directory/'launch.json').read_text());receipt=json.loads((directory/'receipt.json').read_text())
    job=dict(status='completed',gpus=list(range(6)),start_utc=timeline.instant(launch['started_utc']),finish_utc=timeline.instant(receipt['finished_utc']))
    jobs={directory.name:job};cpu=timeline.OUTPUT/'sft31_current_layout_CPU_readout_resume_20261009_v2'
    decision=json.loads((cpu/'receipt.json').read_text())['finished_utc']
    base=timeline.Metadata();accepted={arm:timeline.loader_pair_arm(data,arm,base,jobs,decision) for arm in ('candidate','control')}
    assert all(accepted.values()),base.warnings
    assert accepted['candidate']['metrics']['job_seconds']==206.06895074800013
    assert accepted['control']['metrics']['job_seconds']==415.03831147099936
    assert all(row['qualification_utc']==timeline.instant(decision) for row in accepted.values())
    cases=[]

    def reject(name,alter,expected):
        candidate=deepcopy(data);meta=timeline.Metadata();meta.cache=deepcopy(base.cache);meta.links=deepcopy(base.links)
        clock=alter(candidate,meta) or decision
        assert timeline.loader_pair_arm(candidate,'candidate',meta,jobs,clock) is None,name
        assert any(expected in warning for warning in meta.warnings),(name,meta.warnings)
        cases.append(dict(name=name,rejected=True,warning=meta.warnings[-1]))

    def wrong_pin(d,m):d['evidence_SHA256'][d['operation']['admitted_plan']]='0'*64
    reject('wrong_GPU_plan_pin',wrong_pin,'metadata SHA join missing')
    reject('wrong_CPU_decision_clock',lambda d,m:launch['started_utc'],'CPU decision clock mismatch')
    def wrong_child_clock(d,m):d['arms']['candidate']['receipt']['started_utc']=receipt['finished_utc']
    reject('wrong_child_clock',wrong_child_clock,'child receipt/source SHA join missing')
    def wrong_versions(d,m):
        d['layout_receipts']['candidate'][0]['stats']['immutable_versions_unchanged']=False
        m.cache[str(directory/'worker/candidate/layout-reuse-rank0.json')]=deepcopy(d['layout_receipts']['candidate'][0])
    reject('changed_immutable_versions',wrong_versions,'immutable versions/cap/cleanup mismatch')
    def wrong_tokens(d,m):d['performance']['candidate']['input_tokens']=58911
    reject('wrong_original6_token_denominator',wrong_tokens,'original6 denominator mismatch')
    def wrong_peak(d,m):d['resource_utilization_reference']['nominal_dense_BF16_TFLOPs']=1125.1
    reject('wrong_MFU_reference_denominator',wrong_peak,'utilization denominator mismatch')
    def wrong_command(d,m):m.cache[str(cpu/'receipt.json')]['command'][-1]=str(path.with_name('wrong-result.json'))
    reject('wrong_direct_CPU_command',wrong_command,'direct CPU command/manifest mismatch')
    def wrong_manifest_pin(d,m):m.cache[str(cpu/'launch.json')]['manifest']['sha256']='0'*64
    reject('wrong_direct_CPU_manifest_pin',wrong_manifest_pin,'metadata SHA join missing')
    def wrong_source(d,m):m.cache[str(directory/'worker/candidate/packed-retention-rank0.json')]['executed_SFT_source_sha256']='0'*64
    reject('wrong_actual_current_SFT_source',wrong_source,'rank source/UUID/lease mismatch')
    old_path=HERE/'sft31-row-only-cached6-isolated-perf-readout-resume-20261009-result-v3.json'
    old_data=json.loads(old_path.read_text());old_meta=timeline.Metadata();old_jobs={}
    for label,kind,gpus in (('sft31_row_only_cached6_isolated_perf_pair_resume_20261009_v1','performance',list(range(6))),('sft31_row_only_cached6_isolated_perf_pair_CPU_readout_resume_20261009_v1','cpu',[])):
        old_dir=timeline.QUEUE/label;old_launch=old_meta.load(old_dir/'launch.json');old_receipt=old_meta.load(old_dir/'receipt.json')
        old_jobs[label]=dict(kind=kind,gpus=gpus,status='completed',start_utc=timeline.instant(old_launch['started_utc']),finish_utc=timeline.instant(old_receipt['finished_utc']),evidence=[])
    old_clock=old_jobs['sft31_row_only_cached6_isolated_perf_pair_CPU_readout_resume_20261009_v1']['finish_utc']
    assert all(timeline.loader_pair_arm(old_data,arm,old_meta,old_jobs,old_clock) for arm in ('candidate','control')),old_meta.warnings
    assert timeline.loader_pair_arm(old_data,'candidate',old_meta,old_jobs,old_data['created_utc']) is None
    assert 'actual CPU decision clock missing' in old_meta.warnings[-1]
    result=dict(status='CURRENT_LAYOUT_PUBLICATION_METADATA_GUARDS_PASS',at_utc=datetime.now(timezone.utc).isoformat(),
        builder_sha256=hashlib.sha256(Path(timeline.__file__).read_bytes()).hexdigest(),readout_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        accepted_arms=list(accepted),qualification_utc=timeline.instant(decision),negative_cases=cases,
        preserved_v6_actual_arms=['candidate','control'],preserved_v6_wrong_decision_clock_rejected=True,
        metadata_bytes_read=base.bytes_read,seconds=time.monotonic()-started,CPU_affinity=sorted(__import__('os').sched_getaffinity(0)),
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        framework_imports=0,GPU_calls=0,dashboard_build=False,HTTP_checks=False,renderer_changes=False,
        held='Full data refresh, HTTP evidence checks and browser rendering are deferred during the controlled full-six profile.')
    assert not any(name in sys.modules for name in ('torch','triton','safetensors'))
    output=HERE/'improvement-timeline-layout-publication-20261009-guard-result-v1.json'
    output.write_text(json.dumps(result,indent=2)+'\n');print(result['status'])


if __name__=='__main__':run()
