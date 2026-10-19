"""Independently close the short request-isolated pipeline comparison."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_request_screen import matched
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS,boards,hardware
from inference_adk_flops import coefficients,request_flops

HERE=Path(__file__).resolve().parent
def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def audit(version='v2'):
    JOB=ROOT/('benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-request-isolated-pipeline-screen-20261018-'+version)
    if not (JOB/'receipt.json').exists():
        print(json.dumps(dict(closed=False,pending=True)));return
    receipt=json.loads((JOB/'receipt.json').read_text());job=json.loads((JOB/'job.json').read_text())
    specpath=HERE/('request_pipeline_spec_'+version+'.json');spec=json.loads(specpath.read_text())
    changed=[name for name,digest in job['source_sha256'].items() if sha(Path(name))!=digest]
    result=dict(closed=True,completed=receipt['exit_code']==0 and not receipt['timed_out'],
        promoted=False,receipt=receipt,changed_sources=changed,source_pins_unchanged=not changed,
        full_candidate_quality_qualified=False,sustained_50pct_qualified=False,
        source_sha256={str(p):sha(p) for p in [JOB/'job.json',JOB/'receipt.json',specpath,Path(__file__).resolve()]})
    location=JOB/'worker/campaign_location.json'
    if location.exists():
        directory=Path(json.loads(location.read_text())['directory']);folder=directory/'request_pipeline_screen'
        responsepath=folder/'responses.jsonl'
        responses=[json.loads(line) for line in responsepath.read_text().splitlines()] if responsepath.exists() else []
        data=json.loads(Path(spec['data']).read_text());phases={};histories={(i,t) for i in range(6) for t in range(3)}
        complete=True;work=0;ledger=coefficients(json.loads((Path(spec['overrides']['model_dir'])/'config.json').read_text()))
        for phase in ['native_before','isolated6','native_after']:
            rows=[r for r in responses if r['phase']==phase and not r['warmup']]
            bykey={(r['session'],r['turn']):r for r in rows}
            complete &= len(rows)==18 and bykey.keys()==histories
            phases[phase]=[bykey[k] for k in sorted(bykey)]
        matched_checks={phase:complete and matched(phases['native_before'],phases[phase]) and all(
            a['reply']['choices'][0][key]==b['reply']['choices'][0][key]
            for a,b in zip(phases['native_before'],phases[phase],strict=True) for key in ('text','finish_reason'))
            for phase in ['isolated6','native_after']}
        preemptions=[]
        for p in folder.glob('*.metrics.json'):
            values=json.loads(p.read_text())['metrics'];c=[v for k,v in values.items() if k.startswith('vllm:num_preemptions_total{')]
            preemptions.append(bool(c) and all(v==0 for v in c))
            result['source_sha256'][str(p)]=sha(p)
        witnesspath=directory/'request_pipeline_steps.jsonl'
        steps=[json.loads(line) for line in witnesspath.read_text().splitlines()] if witnesspath.exists() else []
        candidate=[r for r in steps if r['phase']=='isolated6' and r['total_tokens']]
        isolation=bool(candidate) and all(r['isolated'] and len(r['scheduled'])==1 and r['pipeline_batches']==7 for r in candidate)
        def peak(rows):
            events=sorted([(r['before_ns'],1) for r in rows]+[(r['after_ns'],-1) for r in rows]);active=maximum=0
            for _,change in events:active+=change;maximum=max(maximum,active)
            return maximum
        work_complete=all(len(r['reply']['choices'])==1 and len(r['reply']['choices'][0].get('token_ids',[]))==128
            and r['reply']['usage']['completion_tokens']==128 and r['reply']['usage']['prompt_tokens_details']['cached_tokens']==0
            and r['reply']['usage']['prompt_tokens']==len(data['sessions'][r['session']]['turns'][r['turn']]['prompt_token_ids'])
            for r in responses)
        result.update(run=str(directory),observed_responses=len(responses),complete_18histories_each_phase=complete,
            all_consumed_work_complete_uncached=work_complete,
            independent_frozen_checks=matched_checks,zero_preemptions=len(preemptions)==6 and all(preemptions),
            actual_single_request_candidate_batches=isolation,candidate_nonempty_batches=len(candidate),
            HTTP_peak_by_phase={k:peak(v) for k,v in phases.items()})
        summarypath=directory/'summary.json'
        summary=json.loads(summarypath.read_text()) if summarypath.exists() else {}
        result['summary']=summary
        result['short_screen_passed']=(result['completed'] and not changed and work_complete and len(responses)==57 and all(matched_checks.values())
            and result['zero_preemptions'] and isolation and result['HTTP_peak_by_phase']==dict(native_before=1,isolated6=6,native_after=1))
        if all((folder/(p+'.json')).exists() for p in phases):
            work=sum(request_flops(ledger,len(t['prompt_token_ids']),0,128)['total'] for s in data['sessions'] for t in s['turns'])
            measurements={}
            for phase in phases:
                p=folder/(phase+'.json');v=json.loads(p.read_text());start,end=v['start_monotonic'],v['end_monotonic']
                measurements[phase]=dict(wall_seconds=end-start,useful_BF16_reference_MFU_pct=100*work/((end-start)*sum(BF16_FP32_ACCUM_TFLOPS)*1e12),
                    completed_output_tokens_per_wall_second=2304/(end-start),
                    completed_uncached_prefill_tokens_per_wall_second=sum(len(t['prompt_token_ids']) for s in data['sessions'] for t in s['turns'])/(end-start),
                    decode_tokens_excluding_first_per_full_wall_second=2286/(end-start),
                    hardware=hardware(directory/'performance',start,end,spec['serving_gpu_uuids']),
                    power_energy=boards(directory/'performance/boards.csv',start,end,spec['serving_gpu_uuids']))
                result['source_sha256'][str(p)]=sha(p)
            result['measurements']=measurements
            result['conservative_gain']=(min(measurements[p]['wall_seconds'] for p in ['native_before','native_after'])/
                measurements['isolated6']['wall_seconds']) if result['short_screen_passed'] else None
        for p in [responsepath,witnesspath,summarypath]:
            if p.exists():result['source_sha256'][str(p)]=sha(p)
    result['scope']='Short same-engine fixed-work screen only. Raw speed is not qualified when any frozen gate fails. Hardware counters retain coverage/units; no full1501/no-loss, real600s actor or50% milestone inferred.'
    (HERE/('request_pipeline_closed_audit_'+version+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    retainer=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'
    retain=runpy.run_path(str(retainer))['retain'];retain(JOB,HERE.parent/('request_pipeline_'+version)/'queue')
    if location.exists():retain(directory,HERE.parent/('request_pipeline_'+version)/'run')
    print(json.dumps({k:v for k,v in result.items() if k not in ['receipt','measurements','source_sha256','summary','scope']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',choices=['v1','v2'],default='v2')
    audit(parser.parse_args().version)
