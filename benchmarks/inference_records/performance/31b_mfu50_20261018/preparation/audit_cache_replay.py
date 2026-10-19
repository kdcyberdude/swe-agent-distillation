"""Close cache A/B replays and compare their outputs to the frozen source runs."""
import json
from pathlib import Path
import runpy
import sys

from audit_partition import ROOT,HERE,collector_closure,sha
from audit_prefix_replay import evaluate
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_31b_cache_replay import cache_contract,choices_from_records,snapshot_choices
from inference_adk_readout_10m import boards,hardware


def source_matches(requests,responses,source_requests,source_responses):
    if len(source_requests)<7 or len(source_responses)<7:raise ValueError('Missing original source prefix')
    source={r['index']:(r['payload'],row['reply']['choices'][0]) for r,row in zip(source_requests[:7],source_responses[:7],strict=True)}
    if set(source)!={85,408,340,828,829,830,831}:raise ValueError('Changed source prefix')
    result=[]
    for call,row in zip(requests,responses,strict=True):
        payload,expected=source[call['index']];choice=row['reply']['choices'][0]
        result.append(dict(call=call['call'],index=call['index'],original_source_payload_identical=call['payload']==payload,
            source_tokens_text_finish_identical=all(choice[k]==expected[k] for k in ('token_ids','text','finish_reason'))))
    return result


def audit():
    reports={};retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    for name in ('failed','passed'):
        job=ROOT/('benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-cache-replay-'+name+'-20261018-v1');receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
        for source,digest in manifest['source_sha256'].items():
            if sha(job/'sources'/digest)!=digest:raise ValueError('Archived source changed')
        path=HERE/('cache_replay_'+name+'_spec_v1.json');seed_copy=HERE/('diagnostic_cache_'+name+'_manifest_v1.json')
        if sha(path)!=manifest['source_sha256'][str(path)] or sha(seed_copy)!=manifest['source_sha256'][str(seed_copy)]:raise ValueError('Admitted spec/cache manifest changed')
        spec=json.loads(path.read_text())
        if sha(seed_copy)!=spec['diagnostic_cache_seed']['manifest_sha256']:raise ValueError('Cache seed is not source-bound')
        cache,seed=cache_contract(spec);location=job/'worker/campaign_location.json';run=Path(json.loads(location.read_text())['directory']) if location.exists() else None
        report=dict(closed=True,receipt=receipt,diagnostic_complete=receipt['exit_code']==0,full_quality_qualified=False,sustained_50pct_qualified=False)
        if receipt['exit_code']==0:
            report.update(evaluate(run,spec));binding=json.loads((run/'cache_replay/cache_binding.json').read_text())
            expected={str(Path(row['relative']).relative_to('cache/vllm')):json.loads((cache['directory']/row['relative']).read_text()) for row in cache['files'] if row['relative'].startswith('cache/vllm/') and row['relative'].endswith('.best_config')}
            if binding['expected']!=expected or binding['seed']!=spec['diagnostic_cache_seed'] or binding['source_case']!=seed['source_case']:raise ValueError('Cache observation is not bound to seed')
            before=choices_from_records(binding['before'])==choices_from_records(expected);after=choices_from_records(binding['after'])==choices_from_records(expected)
            if (binding['choices_match_before'],binding['choices_match_after'])!=(before,after) or snapshot_choices(run,spec)!=binding['after']:raise ValueError('Recorded/native runtime cache choices differ')
            report.update(cache_choices_match_before_and_after=before and after,collector_closure=collector_closure(run/'performance'))
            start,end=report['quality_start_monotonic'],report['quality_end_monotonic'];report['power_energy']=boards(run/'performance/boards.csv',start,end,spec['serving_gpu_uuids']);report['hardware']=hardware(run/'performance',start,end,spec['serving_gpu_uuids'])
            report['observation_coverage_passed']=report['power_energy']['min_power_coverage']>=.995 and report['hardware']['all_six_DRAM_PCIe_coverage_passed']
            source=Path(seed['source_run'])/('budget_canary' if seed['source_case']=='heterogeneous_failed' else 'prefix_replay')
            def rows(path):return [json.loads(l) for l in path.read_text().splitlines()]
            pairs=source_matches(rows(run/'prefix_replay/requests.jsonl'),rows(run/'prefix_replay/responses.jsonl'),rows(source/'requests.jsonl'),rows(source/'responses.jsonl'))
            report.update(source_comparisons=pairs,all_source_outputs_reproduced=all(r['original_source_payload_identical'] and r['source_tokens_text_finish_identical'] for r in pairs))
        else:
            report['failure_log_tail']='\n'.join((job/'log.txt').read_text().splitlines()[-14:])
            if run is not None and (run/'cache_replay/cache_binding.json').exists():report['startup_cache_binding']=json.loads((run/'cache_replay/cache_binding.json').read_text())
        destination=HERE.parent/('cache_replay_'+name+'_v1');retain(job,destination/'queue')
        if run is not None:retain(run,destination/'run')
        reports[name]=report
    complete=all(r['diagnostic_complete'] for r in reports.values())
    separates=complete and all(r['cache_choices_match_before_and_after'] and r['all_source_outputs_reproduced'] for r in reports.values()) and reports['passed']['all21_public_correct'] and all(any(g['index']==831 and g['repeat']==i and not g['public_grader_passed'] for g in reports['failed']['grades']) for i in range(3))
    result=dict(closed=True,diagnostics=reports,cache_treatment_reproduces_original_answer_difference=separates,full_quality_qualified=False,sustained_50pct_qualified=False,
        scope='Two matched native heterogeneous engines differ only in the frozen initial compiler-cache treatment. Require actual startup/after launch choices and exact source-response reproduction before attributing this sample difference to cache state. No general numerical or full1501/no-loss/sustained promotion; original failed gates remain retained.',
        source_sha256={str(Path(__file__).resolve()):sha(Path(__file__).resolve())})
    output=HERE/'cache_replay_closed_audit_v1.json';output.write_text(json.dumps(result,indent=2)+'\n');print(output)


if __name__=='__main__':audit()
