"""Bound the first current32-cache model fit and actual speed test."""
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_rows_cache32_model as worker,large_sft_fresh_rows_cache32_readout as reader
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-rows-cache32-model-20261020-v1';old_label='large-sft50-async-completion-model-20261020-v1'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
control=queue.DEFAULT_QUEUE/'jobs'/old_label;control_plan=A/(old_label+'.plan.json');control_readout=A/'async_completion_readout_v1.json'
plan=read(control_plan);worker.parent.validate_plan(plan)
for path,digest in plan['source_sha256'].items():assert sha(path)==digest,('Original source drift',path)
embedding=A/'fresh_embedding_rows_readout_v1.json';operation=read(embedding);assert operation['passed'] and operation['all4531_native_scaled_rows_and_release_passed']
profile=queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU2-current-kernel-profile-20261020-v1';profile_readout=A/'GPU2_kernel_profile_readout_v1.json';assert read(profile_readout)['passed']
baseline=read(control/'worker/rank2.result.json');measured=read(profile/'worker/rank2.result.json')
assert baseline['external_KV_physical_bytes']==measured['external_KV_physical_bytes'] and 'frozen_input_embedding_rows' not in baseline
assert all(row['host']['3']['peak_live_slots']==40 for row in measured['overlap_lifetimes'])
peak=max(baseline['peak_GPU_allocated_bytes'],measured['peak_GPU_allocated_bytes']);extra=40*(2*1024*48384+4*(1024*48384//128));freed=operation['frozen_rows']['freed_logical_bytes']
scratch=128*2**20;conditional=peak+baseline['external_KV_physical_bytes']+extra-freed+scratch
partial=A/'async_sustained_seed7_first_failure_v1.json';old_long=read(partial)['partial_training']['unqualified_loop_MFU_percent'];margin=50*read(control_readout)['measured_loop_MFU_percent']/old_long
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='FreshGPU2nativefactoryproofretainsall4531scaledrows/24358656BF16wordsandactuallyreleases2767757824GPUbytes. Profileandall18gradients/880statesmatchcontrol;mostcopiesoverlapcomputeand2.81msrecompute/finiteguardalonearenotadmitted. ReusefreedinputtablememoryforoneLOCALlayer3originalintegerMLPcache:GPU2[4,6,7,8]becomes[3,4,6,7,8],allother31placements/global47unchanged,total32. Noarithmetic,globalcacheallowlist,document/objective/AVG6/clip/Adam/220adapter/finite/SHA/gradientfile/observer/FP64kernelchange. GPU5full262144x5376tiedheadmustremain. Conditionalupperreviewusesmaximumactualcontrol/profileliveallocation,40worst-all-escapeintegerrecordsand128MiBextrascratch,subtractsonlyactualrowrelease:about21.56GiBvsoriginal22GiB;allocatorfragmentation/reservationsremainUNQUALIFIED. Startup-onlyemptycacheafterexactrowreleasebeforeoriginalstageconstruction. Cheaperword/release/slot/codecproofcannotestablishfullmodelfit,partialfieldlifetimesorend-to-endperformance,soadmitone720worker780controller810queue164trainer/176queueRAM/26CPU2math2-updatepilot,original22/28GiBGPUcaps/all0-5exclusive/no6. FourCPUregressions.53sbindbothcachelistsandactualunchangedworker/diagnostics/observer,rank2rowsetup/rank5fullhead,andrejectobjective/cap/source/memorychanges. Historical1230uniquenotafreshsuite. Preservealloriginal3-updatefinite/Adam/SHA/18files/880replicaguards;readercomparesactual18gradients/880statewordstothealreadyquality-pairedasync-diagnosticcontrol. NoCUPTIprofileorfrozenmodeloutput. Shortspeedimprovementandfitareseparatefrom600qualification. Prior50.304shortvs48.263partiallongimpliesconservativeshortMFUabout52.115beforeanother600;reportthatprospectivecheckwithoutclaimingitisaguarantee. DoNOTautomaticallylaunch600/nativequality;strictgraphicsownershipisolationstillunresolved. AppendFIFO/quiet60sownterminalwatcher.'
memory=A/'rows_cache32_memory_review_v1.json';write(memory,dict(control_plan=ref(control_plan),embedding_operation=ref(embedding),profile_readout=ref(profile_readout),
    old_GPU2_sites=[4,6,7,8],new_GPU2_sites=[3,4,6,7,8],total_cache_sites=32,fixed_live_packet_bound=40,baseline_peak_allocated_bytes=peak,
    external_KV_bytes=baseline['external_KV_physical_bytes'],extra_record_bytes=extra,embedding_release_bytes=freed,scratch_allowance_bytes=scratch,
    conditional_live_bytes=conditional,GPU2_cap_bytes=22*2**30,actual_model_memory_qualified=False,
    conservative_short_MFU_before_new600=margin,prior_failed_sustained=ref(partial),decision=why))
assert conditional<22*2**30 and 52<margin<53
cost=A/'rows_cache32_cost_review_v1.json';write(cost,dict(decision=why,control_readout=ref(control_readout),embedding_operation=ref(embedding),memory_review=ref(memory),
    worker_seconds=720,controller_seconds=780,queue_seconds=810,trainer_host_GiB=164,CPU_threads=26,math_threads=2,
    CPU_tests='4passed0.68s(finalreader);initial4passed0.53s',historical_unique_CPU_tests=1230,MFU_qualified=False,actual_model_memory_qualified=False))
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,memory,control_plan,control_readout,control/'job.json',control/'receipt.json',embedding,
    profile_readout,A/'GPU2_kernel_profile_CPU_closure_v1.json',A/'first_principles_review_v164.json',partial,
    H/'test_large_sft_fresh_rows_cache32.py',H/'restart_20261019_retained/large_sft50_watch_rows_cache32_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.add(p)
sources={**plan['source_sha256'],**operation['source_sha256'],**{str(p):sha(p) for p in paths}}
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(schema='large_sft_fresh_rows_cache32_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,token_GPU_MLP=list(worker.GPU_MLP),
    row_cache_control_plan=ref(control_plan),row_cache_control_readout=ref(control_readout),embedding_rows_operation=ref(embedding),row_cache_memory_review=ref(memory))
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=why,source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job)
began=time.monotonic();print(json.dumps(dict(preparer_PID=os.getpid(),label=label,poll_seconds=60)),flush=True)
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared pilot retained;180GiB admission guard did not clear'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB);memory_available=available();disk=shutil.disk_usage(A).free
admission=A/'rows_cache32_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=memory_available,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory_available>=180*2**30 and disk>=16*2**30
preflight=A/'rows_cache32_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),memory_review=ref(memory),MFU_qualified=False,actual_model_memory_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_rows_cache32_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained model/reader failure; do not repeat successful GPU work'
