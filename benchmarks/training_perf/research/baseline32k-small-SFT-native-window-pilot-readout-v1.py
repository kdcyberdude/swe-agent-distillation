"""Closed metadata only: genuine update completion is separate from failed bounds."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-native-window32K-pilot-v1'

def read(path):
    path=Path(path)
    if path.stat().st_size>2**20:raise ValueError('Compact closed metadata only')
    raw=path.read_bytes();return json.loads(raw),dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def build():
    receipt,a=read(JOB/'receipt.json');summary,b=read(JOB/'worker/summary.json')
    pilot,c=read(JOB/'worker/window-pilot.json');result,d=read(JOB/'worker/result.json')
    fixture,e=read(JOB/'worker/warmup-local33/metadata.json')
    if not receipt['finished_utc'] or receipt['exit_code']!=1 or not summary['passed'] or pilot['passed'] is not False:
        raise ValueError('Exact actual completed runtime and failed diagnostic scope')
    if len(result['per_rank'])!=6 or not all(len(row['rows'])==2 and row['rows'][1]['optimizer_step']==1 for row in result['per_rank']):
        raise ValueError('All6 original warmup/reset/genuine Adam1 completion')
    evidence={ref['path']:ref['sha256'] for ref in (a,b,c,d,e)}
    ledgers=[]
    for rank in range(6):
        ledger,ref=read(JOB/f'worker/rank{rank}.window-binding.json')
        if not ledger['passed']:raise ValueError('Incomplete native layer/replay/capture ledger')
        evidence[ref['path']]=ref['sha256'];ledgers.append(ledger)
    rows=[]
    for observed,diagnostic in zip(result['per_rank'],pilot['per_rank']):
        row=observed['rows'][1]
        components={name:{key:value for key,value in group.items() if key!='worst8'} for name,group in diagnostic['components'].items()}
        rows.append(dict(rank=observed['rank'],started_UTC=row['started_utc'],ended_UTC=row['ended_utc'],
            genuine_optimizer_step=row['optimizer_step'],step_seconds=row['step_seconds'],
            forward_seconds=row['forward_seconds'],backward_seconds=row['backward_seconds'],
            input_tokens=row['input_tokens'],target_tokens=row['target_tokens'],
            board_energy=row['energy'],diagnostic_passed=diagnostic['passed'],components=components,
            loss_absolute_delta=diagnostic['loss_absolute_delta'],gradient_norm_relative_delta=diagnostic['gradient_norm_relative_delta'],
            worst_retained_raw_gradient=diagnostic['components']['raw_gradient']['worst8'][0]))
    slowest=max(row['step_seconds'] for row in rows)
    return dict(schema='baseline32k_small_SFT_native_window_pilot_closed_readout_v1',passed=True,
        evidence_sha256=evidence,actual_outer_exit_code=1,actual_outer_wall_seconds=receipt['wall_seconds'],
        failure_phase='Post-trainer CPU declared native raw-gradient/Adam1 diagnostics; all6 genuine updates completed',
        all6_genuine_updates_completed=True,all6_Adam_step=1,reset_warmup_completed=True,
        candidate_accepted=False,numerical_qualified=False,training_quality_qualified=False,sustained_MFU_qualified=False,
        provisional_slowest_rank_update_seconds=slowest,provisional_input_tokens_per_second=sum(row['input_tokens'] for row in rows)/slowest,
        whole_job_seconds=receipt['wall_seconds'],per_rank=rows,policy=pilot['policy'],
        represented_fixture=fixture,fixture_payload_read=False,
        baseline_timing_scope='Paid profile-v6 rank2 measured step had profiling; no native/candidate timing-ratio qualification. Current unprofiled17-update native baseline is separate sustained reference.',
        diagnosis=dict(all6_reduced_replica_differences_do_not_locate_six_independent_faults=True,
            whole_zero_raw_gradient_components=50,nonzero_components_failed=50,
            near_zero_Adam_sign_sensitivity_insufficient_to_explain_large_raw_gradient_deltas=True,
            earliest_execution_divergence=None,
            source_differences_to_screen=['Historical8166 strict deterministicTrue forced1 key split; original32K fullSFT flagFalse preserved.',
                'Window VJP passes causaltype1/window512/no bias versus original SDPA dense causal512 mask/no custom causaltype.',
                'Window parameter also changes native backward workspace-zeroing and prunedquery/key iteration; defaultkey split actualdispatch unprofiled.',
                'Layer33 captured after candidate upstream layers; common represented inputs isolate affected operation but do not locate first fullmodel divergence.']),
        next_decision='On actual retained32212 Layer33 BF16 qkv/incoming, compare original exact mask/nativeFalse vs windowNone vs windowS1 complete first-order VJP. Keep objective, currentflags, represented inputs and FP32 diagnostic hold. No fresh fullmodel/600/reward or tolerance relaxation.')

if __name__=='__main__':
    path=HERE/'baseline32k-small-SFT-native-window-pilot-readout-v1.json'
    with path.open('x') as stream:json.dump(build(),stream,indent=2,allow_nan=False);stream.write('\n')
