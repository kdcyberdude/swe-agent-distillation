"""Join both longer quality seeds with actual complete-job time/energy bounds.

Candidate execution includes its training job and separate common-native scoring
job. Native execution includes training and inline scoring. Queue waiting is
excluded; all admitted execution costs remain included. This is matched12/13-
update noninferiority under the original policy, not convergence time.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

try:
    from . import large_sft_whole_job_energy as whole
    from . import large_sft_quality_pair as quality
    from . import large_sft_fresh_long_retained_quality_readout as paired_reader
except ImportError:
    import large_sft_whole_job_energy as whole
    import large_sft_quality_pair as quality
    import large_sft_fresh_long_retained_quality_readout as paired_reader

R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(path):return dict(path=str(path),sha256=sha(path))
def read(path):return json.loads(Path(path).read_text())


def validate_endpoint(performance,paired,seed):
    assert type(seed) is int and seed in (7,11)
    assert performance['passed'] and performance['seed']==seed and paired['passed'] and paired['seed']==seed
    assert performance['actual_GPU_execution_source_and_all_update_diagnostics_verified']
    assert performance['all6_same600_DRAM_PCIe_energy_and_ten_windows_verified']
    updates=performance['updates'];assert updates in (12,13) and paired['updates']==updates
    assert paired['matched_seed_and_actual_longer_update_identity_verified'] and paired['longer_heldout_endpoint_passed']
    heldout=paired['paired_heldout'];assert heldout['policy']==quality.POLICY and heldout['passed']
    assert heldout['repositories']==23 and heldout['target_tokens']==2850
    assert math.isfinite(heldout['delta_nats_per_target']) and math.isfinite(heldout['upper_one_sided_95pct'])
    assert heldout['delta_nats_per_target']<=.01 and heldout['upper_one_sided_95pct']<=.01
    measurement=performance['measurement'];common=measurement['common600'];start,stop=common['start_ns'],common['end_ns']
    assert type(start) is type(stop) is int and stop-start==600_000_000_000
    coverage=measurement['operation_coverage']
    assert coverage['measured_updates']==updates and coverage['packet_bounds']==2310*updates and coverage['native_operation_bounds']==23046*updates
    assert coverage['exact_natural_native_operation_coverage'] and not coverage['extra_helper_or_replay_work_credited']
    work=measurement['useful_work'];interval=work['interval'];windows=work['windows']
    assert work['hardware_dense_BF16_TFLOPs']==1124.1 and work['useful_FLOPs_per_update']==29661715347275776
    expected=100*interval['useful_FLOPs']/(600*1124.1e12)
    assert math.isclose(interval['MFU_percent'],expected,rel_tol=0,abs_tol=1e-12)
    above50=interval['MFU_percent']>50
    assert work['conservative_interval_above50']==measurement['conservative_measured_MFU_above50']==above50
    if seed==7:assert above50,'Canonical seed7 sustained milestone must exceed50'
    assert len(windows)==10 and all(math.isfinite(window['MFU_percent']) and window['MFU_percent']>=0 for window in windows)
    energy=measurement['energy600'];assert energy['start_ns']==start and energy['end_ns']==stop and energy['boundary_brackets_complete']
    minutes=measurement['energy_minutes'];assert len(minutes)==10
    for index,row in enumerate(minutes):
        assert row['start_ns']==start+index*60_000_000_000 and row['end_ns']==start+(index+1)*60_000_000_000 and row['boundary_brackets_complete']
    counters=measurement['counters'];assert len(counters)==6
    for rank,counter in enumerate(counters):
        assert counter['gpu']==rank and counter['integrity_passed'] and len(counter['windows'])==11
        assert all(row['full_window_counter_coverage'] for row in counter['windows'])
    return dict(seed=seed,updates=updates,conservative600_MFU_percent=interval['MFU_percent'],conservative600_above50=above50,
        minute_MFU_percent=[row['MFU_percent'] for row in windows],heldout=heldout,
        all_ten_minutes_reported=True,all_ten_minutes_above50=all(row['MFU_percent']>50 for row in windows))


def compare_costs(candidate,native):
    assert len(candidate)==2
    for row in [*candidate,native]:
        assert math.isfinite(row['queue_execution_seconds']) and row['queue_execution_seconds']>0
        energy=row['whole_job']['energy'];assert energy['boundary_brackets_complete']
        assert math.isfinite(energy['joules_lower']) and math.isfinite(energy['joules_upper']) and 0<energy['joules_lower']<=energy['joules_upper']
    seconds=math.fsum(row['queue_execution_seconds'] for row in candidate)
    lower=math.fsum(row['whole_job']['energy']['joules_lower'] for row in candidate)
    upper=math.fsum(row['whole_job']['energy']['joules_upper'] for row in candidate)
    native_energy=native['whole_job']['energy'];nseconds=native['queue_execution_seconds']
    return dict(candidate_execution_seconds=seconds,native_execution_seconds=nseconds,speedup=nseconds/seconds,
        candidate_joules_lower=lower,candidate_joules_upper=upper,native_joules_lower=native_energy['joules_lower'],native_joules_upper=native_energy['joules_upper'],
        energy_saving_fraction_lower=1-upper/native_energy['joules_lower'],energy_saving_fraction_upper=1-lower/native_energy['joules_upper'],
        whole_job_execution_faster=seconds<nseconds,whole_job_energy_upper_below_native_lower=upper<native_energy['joules_lower'],
        candidate_training_and_separate_scoring_both_included=True,native_inline_scoring_included=True,queue_wait_excluded=True)


def job_cost(label):
    directory=Q/label;job=read(directory/'job.json');launch=read(directory/'launch.json');receipt=read(directory/'receipt.json')
    inner=read(directory/'worker/launch.json');summary=read(directory/'worker/summary.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6)) and launch['job_sha256']==sha(directory/'job.json')
    tail_path=A/(label+'.whole_job_tail_v1.json');tail=read(tail_path)
    for key,path in [('job',directory/'job.json'),('receipt',directory/'receipt.json'),('inner_launch',directory/'worker/launch.json'),('summary',directory/'worker/summary.json')]:
        assert tail[key]['sha256']==sha(path) and Path(tail[key]['path']).resolve()==path.resolve()
    assert tail['boot_id']==launch['boot_id'] and tail['GPU_UUIDs']==launch['uuids'] and tail['end_upper_ns']==whole.end_upper(inner,summary)
    assert Path(tail['helper']['path']).resolve()==Path(whole.__file__).resolve() and tail['helper']['sha256']==sha(whole.__file__)
    trace=directory/'worker/energy.jsonl';assert trace.stat().st_size<=64*2**20
    with trace.open() as file:records=[json.loads(line) for line in file if line.strip()]
    result=whole.interval(inner,summary,launch['uuids'],records,tail['records'])
    return dict(job=ref(directory/'job.json'),receipt=ref(directory/'receipt.json'),tail=ref(tail_path),trace=ref(trace),
        queue_execution_seconds=receipt['wall_seconds'],whole_job=result)


def closed():
    seeds=[]
    for seed in (7,11):
        performance_path=A/f'async_sustained_seed{seed}_readout_v1.json';paired_path=A/f'long_eval_seed{seed}_readout_v1.json'
        performance=read(performance_path);paired=read(paired_path)
        assert paired['reader_sha256']==sha(paired_reader.__file__)
        for path,digest in paired['evidence_sha256'].items():assert sha(path)==digest,path
        endpoint=validate_endpoint(performance,paired,seed)
        labels={name:f'large-sft50-{kind}-seed{seed}-20261020-v1' for name,kind in [('training','async-sustained'),('native','native-long-quality'),('evaluation','long-eval')]}
        for key,name in [('candidate_training_job','training'),('native_training_job','native'),('evaluation_job','evaluation')]:assert Path(paired[key]).resolve()==(Q/labels[name]).resolve()
        costs={name:job_cost(label) for name,label in labels.items()}
        comparison=compare_costs([costs['training'],costs['evaluation']],costs['native'])
        seeds.append(dict(**endpoint,quality=ref(paired_path),performance=ref(performance_path),jobs=costs,comparison=comparison))
    return dict(schema='large_sft_fresh_two_seed_equivalent_quality_job_pair_v1',passed=True,seeds=seeds,
        both_seed_longer_quality_verified=True,canonical_seed7_actual600_above50_verified=True,
        both_seed_whole_job_time_and_energy_improved=all(row['comparison']['whole_job_execution_faster'] and row['comparison']['whole_job_energy_upper_below_native_lower'] for row in seeds),
        first_principles_hardware_denominator_unchanged=True,reader_sha256=sha(__file__),
        broader_convergence_qualified=False,goal_completed=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    with args.output.open('x') as file:file.write(json.dumps(closed(),indent=2,allow_nan=False)+'\n')
