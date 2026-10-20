"""Close exact high-store words, composed FP64 and paired forward/backward costs."""
import hashlib,json,math,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
D=A.parent/'gpu_queue/jobs/large-sft50-GPU4-high-stats-20261020-v1'
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
def write(path,value):
    with Path(path).open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
began=time.monotonic()
while not (D/'receipt.json').exists():
    assert time.monotonic()-began<21600,'Inspect existing receipt; no duplicate work'
    time.sleep(60)
receipt=read(D/'receipt.json');status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
write(A/'GPU4_high_stats_completion_status_v1.json',status)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
if receipt['exit_code']!=0:
    write(A/'GPU4_high_stats_failed_closure_v1.json',dict(receipt=ref(D/'receipt.json'),log=ref(D/'log.txt'),source=ref(archive),
        worker_report=ref(D/'worker/result.json') if (D/'worker/result.json').exists() else None,model_admitted=False,MFU_qualified=False))
    print(json.dumps(dict(complete=True,worker_exit_code=receipt['exit_code'],model_admitted=False)));raise SystemExit(0)
job=read(D/'job.json');launch=read(D/'launch.json');plan_path=job['command'][job['command'].index('--plan')+1]
assert receipt['reason']=='completed' and not receipt['timed_out']
assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
assert ref(D/'job.json')['sha256']==launch['job_sha256'] and launch['source_sha256']==job['source_sha256']
plan=read(D/'sources'/job['source_sha256'][plan_path]);assert plan['physical_gpus']==[4] and plan['worker_seconds']==240
report=read(D/'worker/result.json');assert report['passed'] and report['complete'] and report['source_sha256']==plan['source_sha256']
assert not report['model_admitted'] and report['actual_SFT_FLOPs_credited']==0
cases=report['cases'];assert len(cases)==5 and all(row['physical_gpu']==4 and row['all_forward_and_FP32_statistics_words_exact'] for row in cases)
assert {(row['total'],row['pattern']) for row in cases if row['kind']=='geometry'}=={(32140,'normal'),(32212,'normal'),(16384,'zero'),(16384,'outlier')}
actual=[row for row in cases if row['kind']=='actual'];assert len(actual)==1 and actual[0]['pattern']=='47' and actual[0]['total']==32212
metrics=[]
for row in cases:
    high=row['high_only_word_checks'];assert set(high)=={'dq','dk','dv'}
    assert all(entry['changed_BF16_words']==0 and entry['relative_L2']==0 for entry in high.values())
    if row['kind']=='actual' or row['pattern']=='outlier':
        expected={'0','3'} if row['kind']=='actual' else {'0'}
        for arm in ('native_FP64','FP64'):
            assert set(row[arm])==expected
            for head in row[arm].values():
                assert set(head['metrics'])=={'Y','gQ','gK','gV'};metrics.extend(head['metrics'].values())
    if row['pattern']=='zero':assert row['full_analytic_zero_passed']
assert len(metrics)==24 and all(row['passed'] and row['significant_outlier_count']==row['exact_zero_row_leakage_count']==0 for row in metrics)
costs=report['performance'];assert len(costs)==4 and {(row['total'],row['repeat'],row['physical_gpu']) for row in costs}=={(total,repeat,4) for total in (32140,32212) for repeat in (0,1)}
for row in costs:
    native=row['native']['backward_seconds'];candidate=row['candidate']['backward_seconds'];assert native>0 and candidate>0
    assert math.isclose(row['speedup'],native/candidate,rel_tol=1e-12)
    assert math.isclose(row['projected_12_global_docs_saving_seconds'],12*(native-candidate),rel_tol=1e-12,abs_tol=1e-12)
for row in costs:
    native=row['native'];candidate=row['candidate'];assert native['forward_seconds']>0 and candidate['forward_seconds']>0
    assert math.isclose(row['forward_speedup'],native['forward_seconds']/candidate['forward_seconds'],rel_tol=1e-12)
    expected=12*(native['forward_seconds']+native['backward_seconds']-candidate['forward_seconds']-candidate['backward_seconds'])
    assert math.isclose(row['projected_12_global_docs_total_service_saving_seconds'],expected,rel_tol=1e-12,abs_tol=1e-12)
gate=all(row['native']['forward_seconds']>=row['candidate']['forward_seconds'] and row['native']['backward_seconds']>=row['candidate']['backward_seconds'] for row in costs) and min(row['projected_12_global_docs_total_service_saving_seconds'] for row in costs)>=1.25
assert report['prospective_cost_gate_passed']==gate
target=A/'GPU4_high_stats_readout_v1.json'
write(target,dict(passed=True,numerical_screen_passed=True,both_native_and_candidate24_fixed_FP64_metrics_passed=True,
    full_zero_forward_statistics_and_natural_tail_checks_passed=True,all5_high_only_full_gradient_word_checks_passed=True,
    low_store_removal_only_represented_arithmetic_changed=False,cached_exporter_method_runtime_qualified=False,
    prospective_cost_gate_passed=gate,performance=costs,
    receipt=ref(D/'receipt.json'),plan=ref(D/'sources'/job['source_sha256'][plan_path]),worker_report=ref(D/'worker/result.json'),source=ref(archive),
    cost_scope='forward_plus_backward',each_phase_nonregressing_required=True,minimum_each_pair_projected_GPU4_total_service_saving_seconds=1.25,
    actual_model_admitted=False,MFU_qualified=False,training_quality_qualified=False))
print(json.dumps(dict(complete=True,readout=ref(target),numerical_screen_passed=True,prospective_cost_gate_passed=gate,actual_model_admitted=False)))
