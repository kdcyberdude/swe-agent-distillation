"""Retain the intentionally interrupted profiler and close its real-constructor fix."""
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
D=A.parent/'gpu_queue/jobs/large-sft50-GPU0-packet-profile-20261020-v1'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
receipt=read(D/'receipt.json');summary=read(D/'worker/summary.json');job=read(D/'job.json');launch=read(D/'launch.json')
assert receipt['exit_code']==1 and receipt['reason']=='completed' and not receipt['timed_out']
assert summary['error']=='InterruptedError: Controller terminated: 2'
assert read(A/'GPU0_packet_profile_stop_request_v1.json')['controller_PID']==launch['pid']
assert not Path('/proc',str(launch['pid'])).exists()
workers=[]
for path in sorted(D.glob('worker/rank*.boot.json')):
    pid=read(path)['pid'];assert not Path('/proc',str(pid)).exists();workers.append(pid)
assert len(workers)==6
old_source=H/'large_sft_fresh_GPU0_packet_profile.py';old_sha=job['source_sha256'][str(old_source)]
assert ref(D/'sources'/old_sha)['sha256']==old_sha
red=A/'GPU0_capture_lifecycle_CPU_v1.log';green=A/'GPU0_capture_lifecycle_CPU_v2.log'
assert "has no attribute 'capture_open'" in red.read_text() and '6 passed in 1.72s' in green.read_text()
report=dict(schema='large_sft_first_principles_review_v168',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),previous=ref(A/'first_principles_review_v167.json'),
    goal_status='active',current_goal_turn_classification='progress',
    interrupted_diagnostic=dict(job=ref(D/'job.json'),receipt=ref(D/'receipt.json'),summary=ref(D/'worker/summary.json'),
        old_worker_source=dict(path=str(D/'sources'/old_sha),sha256=old_sha),stop_request=ref(A/'GPU0_packet_profile_stop_request_v1.json'),
        withdrawal_attempt=ref(A/'GPU0_packet_profile_withdrawal_attempt_v1.json'),withdrawal_script=ref(H/'restart_20261019_retained/large_sft50_withdraw_GPU0_profile_v1.py'),
        whole_queue_seconds=receipt['wall_seconds'],controller_and_all6_workers_verified_dead=True,worker_PIDs=workers,
        actual_trace_and26_input_capture_completed=False,numerical_or_MFU_qualification_claimed=False,
        reason='Review found capture_open absent from actual current NativeCache. Original CPU capture test manually created that flag on an uninitialized object and missed the constructor bug. Pending-withdrawal precheck found the job already launched, so no dispatch pause or ready entry was changed. SentSIGINT only to exact owned controller with verified command/boot identity; original finally cleaned all six ranks. This is an intentional diagnostic interruption, not a training arithmetic/GPU failure.'),
    real_constructor_regression=dict(red=ref(red),green=ref(green),test=ref(H/'test_large_sft_fresh_GPU0_capture_lifecycle.py'),
        red_result='1failed0.43s:actualCacheconstructorlacksflag',green_result='6passed1.72s',
        worker_source=ref(old_source),fix='Initialize own warm-capture flag in the real cache constructor; close it explicitly after checking all26warm captures. Later updates assert it remains closed. Native profile hook is exercised without assuming it owns this new flag. All original5 profiler/capture/owner/recipe checks rerun because the code changed.'),
    observer_failure=dict(command='nvidia-smi -q -x',timeout_seconds=10,phase='completion',GPU_job_restarted_due_to_observation_timeout=False,
        interpretation='Preparer completion sensing timed out after the interrupted GPU job. The existing job was verified through its authoritative receipt, controller summary and all6boot PIDs. A sensing timeout is not evidence that a GPU worker stopped. V2 will retain completion sensing failure independently of the actual job/reader outcome.'),
    next_diagnostic=dict(new_label='large-sft50-GPU0-packet-profile-20261020-v2',GPU_admitted=False,
        policy_unchanged=True,arithmetic_caps_and_all_original_diagnostics_unchanged=True,
        decision='Complete the same missing GPU0trace/26actual-input task with the corrected capture lifecycle; preserve all v1 source/log/receipt bytes. No successful GPU proof is repeated. SixCPU checks pass before new FIFO admission; original best50.79468control and720/780/810s164GiB limits retained.'),
    historical_unique_CPU_tests=1260,best_short_readout=ref(A/'decode_reuse_readout_v1.json'),best_short_MFU_percent=read(A/'decode_reuse_readout_v1.json')['measured_loop_MFU_percent'],
    sustained_admitted=False,goal_completed=False,MFU_qualified=False,training_quality_qualified=False)
output=A/'first_principles_review_v168.json'
with output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(output),constructor_fix_verified=True,all6_prior_workers_dead=True,goal_status='active')))
