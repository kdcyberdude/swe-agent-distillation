"""Compact immutable projection of the already independently checked candidate.

No reference recomputation or large-outlier JSON parsing. The complete 387MiB
readout and old native failures remain unchanged and are linked by streamed SHA.
"""
import json
import os
from pathlib import Path

from e2b_public_episode_v1 import sha

HERE=Path(__file__).resolve().parent
JOB=HERE.parents[2]/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_geometry_v2_gpu2'
COMPLETE_SHA='10cc2e7e1bb5c2f8e3497b9b947481865eb20cd2be512f89cb31940529591393'


def binding(path):
    stat=path.stat()
    return {'path':str(path),'sha256':sha(path),
        'stat':[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]}


def main():
    os.sched_setaffinity(0,[36,37])
    complete=JOB/'independent-attention-geometry-readout-v2.json'
    assert sha(complete)==COMPLETE_SHA
    record_path=JOB/'worker/attention-geometry.json';record=json.loads(record_path.read_text())
    plan_path=HERE/'e2b_attention_geometry_v2_plan.json';plan=json.loads(plan_path.read_text())
    manifest=json.loads((JOB/'job.json').read_text());receipt=json.loads((JOB/'receipt.json').read_text())
    assert receipt['exit_code']==0 and not receipt['timed_out'] and record['component_supported']
    assert record['status']=='geometry_components_assessed' and record['plan_sha256']==sha(plan_path)
    cases={}
    fields=('finite','strict_original_pass','cancellation_aware_pass','strict_element_failures',
        'aware_element_failures','elements','relative_RMSE','cosine','absolute_error','error_over_global_RMS')
    for name,case in record['cases'].items():
        metrics={key:{**{field:m[field] for field in fields},'row_failures_count':len(m['row_failures'])}
            for key,m in case['metrics'].items()}
        assert set(metrics)=={'Y','gQ','gK','gV'} and all(m['finite'] and m['cancellation_aware_pass'] for m in metrics.values())
        cases[name]={'geometry':case['geometry'],'metrics':metrics,
            'all_signals_strict_pass':case['all_signals_strict_pass'],
            'all_signals_cancellation_aware_pass':case['all_signals_cancellation_aware_pass'],
            'unequal_bytes_vs_retained_current_FP32':case['unequal_bytes_vs_retained_current_FP32']}
    paths=[JOB/'job.json',JOB/'launch.json',JOB/'receipt.json',record_path,plan_path,
        Path(record['outputs']),Path(plan['prior']['reference']['path']),complete]
    report={'schema':'e2b_attention_geometry_numerical_admission_v2','status':'component_accuracy_supported',
        'arithmetic_mode':record['arithmetic_mode'],'component_supported':True,'cases':cases,
        'serialized_operands_and_FP64_reference_recomputed':True,'predeclared_policy_unchanged':True,
        'original_strict_failures_preserved':True,'precision_flags_restored':record['precision_flags_restored'],
        'original_strict_policy_retained':plan['original_strict_policy_retained'],
        'cancellation_aware_policy':plan['cancellation_aware_policy'],
        'reader_source_sha256':sha(HERE/'e2b_attention_geometry_v2_readout.py'),
        'projection_source_sha256':sha(__file__),'source_sha256':manifest['source_sha256'],
        'evidence_sha256':{str(path):sha(path) for path in paths},
        'independent_complete_report':{**binding(complete),'reader_path':str(HERE/'e2b_attention_geometry_v2_readout.py'),
            'reader_sha256':sha(HERE/'e2b_attention_geometry_v2_readout.py')},
        'full_native_outliers_retained':plan['prior']['record'],
        'projection_contract':'Candidate-only compact stats derived from the source-bound actual record already exactly matched by completed independent reader; full report SHA checked, not reparsed. No new reference assessment.',
        'synthetic_not_captured':True,'cancellation_bound_proved_for_CUDA_library':False,
        'wholecycle_admission':False,'training_quality':'UNMEASURED'}
    target=HERE/'e2b-attention-geometry-v2-numerical-admission.json'
    with target.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'path':str(target),'sha256':sha(target),'bytes':target.stat().st_size,'schema':report['schema']}))


if __name__=='__main__':main()
