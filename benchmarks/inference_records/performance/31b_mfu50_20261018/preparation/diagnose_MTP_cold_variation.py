"""Retain failed negative controls; do not attribute cold-start drift to MTP."""
import json
from pathlib import Path

from prepare_partition import ROOT,HERE,sha,save
from audit_cast_mixed_history import difference


def first_probability_difference(left,right):
    a,b=[row['reply']['choices'][0] for row in (left,right)]
    for i,(u,v) in enumerate(zip(a['logprobs']['top_logprobs'],b['logprobs']['top_logprobs'])):
        if u.keys()!=v.keys() or any(abs(u[k]-v[k])>.0005 for k in u.keys()&v.keys()):
            return dict(position=i,native_token=a['token_ids'][i],candidate_token=b['token_ids'][i],native_top5=u,candidate_top5=v)
    return None


def diagnose():
    report_path=HERE/'MTP_history_closed_audit_v3.json';closed=json.loads(report_path.read_text())
    assert closed['closed'] and not closed['frozen_long_history_MTP_gate_passed'] and not closed.get('audit_failure')
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-MTP-natural-history-20261018-v3/worker'
    rows={};paths=[];prefill={};counts={}
    for phase in ('native_before','MTP','native_after'):
        run=Path(json.loads((job/phase/'campaign_location.json').read_text())['directory'])
        path=run/'mtp_history/responses.jsonl';paths.append(path)
        recorded=[json.loads(l) for l in path.read_text().splitlines()];counts[phase]=len(recorded);rows[phase]=recorded[0];assert rows[phase]['session']==0
        rid=rows[phase]['reply']['id']+'-0-';steps_path=run/'mtp_history_steps.jsonl';paths.append(steps_path)
        total=0;pieces=[]
        for step in map(json.loads,steps_path.read_text().splitlines()):
            for key,n in step['scheduled'].items():
                if key.startswith(rid) and total<4101:
                    pieces.append(dict(own=n,total_batch=step['total_tokens']));total+=n
        assert total==4101;prefill[phase]=pieces
    comparisons={phase:dict(**difference(rows['native_before'],row),
        first_probability_difference=first_probability_difference(rows['native_before'],row),
        first_request_wall_seconds=(row['after_ns']-row['before_ns'])/1e9) for phase,row in rows.items()}
    assert not comparisons['native_after']['frozen_5e_4_passed'] and comparisons['native_after']['tokens_identical']
    cache_path=Path('/tmp/MTP-cache-inventory-v3.json');inventory=json.loads(cache_path.read_text())
    sets={phase:{r['normalized_sha256'] for region in regions.values() for r in region if 'normalized_sha256' in r} for phase,regions in inventory.items()}
    cache=dict(normalized_python_code_counts={k:len(v) for k,v in sets.items()},
        native_common_normalized_python_codes=len(sets['native_before']&sets['native_after']),
        native_code_sets_identical=sets['native_before']==sets['native_after'],
        actual_selected_launches_proven_identical=False,
        scope='Read original root-owned cache through a CPU-only read-only container. Matching cached source sets do not prove identical chosen kernels, workspace or runtime inputs.')
    save(HERE/'MTP_history_cache_inventory_v3.json',dict(CPU_only=True,original_artifacts_unchanged=True,
        collector_sha256=sha(Path('/tmp/MTP_cache_inventory_cpu.py')),runs=json.loads(Path('/tmp/MTP_cache_paths_v3.json').read_text()),inventory=inventory))
    collector=Path('/tmp/MTP_cache_inventory_cpu.py');archive=HERE/'audit_sources'/(sha(collector)+'.py')
    if archive.exists():assert archive.read_bytes()==collector.read_bytes()
    else:archive.write_bytes(collector.read_bytes())
    value=dict(original_frozen_gate_failed=True,MTP_quality_qualified=False,performance_gain_qualified=False,
        native_cold_negative_control_also_failed=True,MTP_specific_probability_cause_identified=False,
        observed_response_counts=counts,observed_responses=sum(counts.values()),scope_wording_correction_to_v3=True,first_request_comparisons=comparisons,first_request_prefill_schedules=prefill,
        all_three_prefill_schedules_equal=len({json.dumps(p) for p in prefill.values()})==1,
        cache_observations=cache,
        research=[dict(url='https://docs.nvidia.com/cuda/archive/13.0.3/cublas/index.html#results-reproducibility',
            relevance='Primary CUDA13 documentation describes possible multi-stream workspace-dependent implementation selection and reproducibility controls. This is a hypothesis only; neither cuBLAS nor any specific kernel is identified as the cause here. No setting change or tolerance relaxation follows.')],
        scope='First-attempt replies across three fresh engines (four observed, not five as the earlier v3 scope wording stated). Native controls and MTP agree on first373 token/text/finish sequence but violate frozen probability comparisons. Cross-cold numerical variation prevents attribution to MTP alone. Original gates and failed receipts remain; no retry/reselection or full corpus/native task-quality claim.',
        source_sha256={str(p):sha(p) for p in [report_path,*paths,Path(__file__).resolve()]})
    save(HERE/'MTP_cold_probability_variation_v4.json',value)
    print(json.dumps(dict(native_control_drift=True,prefill_equal=value['all_three_prefill_schedules_equal'],cache=cache)))


if __name__=='__main__':diagnose()
