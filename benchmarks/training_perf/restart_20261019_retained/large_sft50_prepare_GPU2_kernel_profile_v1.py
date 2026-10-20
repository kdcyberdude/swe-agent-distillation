"""Bound one current-recipe kernel trace after the host-codec gate failed."""
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU2_kernel_profile as worker,large_sft_fresh_GPU2_kernel_profile_readout as reader
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def read(p):return json.loads(Path(p).read_text())
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def available():return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
label='large-sft50-GPU2-current-kernel-profile-20261020-v1';control_label='large-sft50-async-diagnostics-model-20261020-v1'
assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
control=queue.DEFAULT_QUEUE/'jobs'/control_label;control_plan=A/(control_label+'.plan.json');control_readout=A/'async_model_readout_v1.json'
plan=read(control_plan);worker.parent.validate_plan(plan)
for path,digest in plan['source_sha256'].items():assert sha(path)==digest,('Original source drift',path)
codec=A/'host_MLP_codec_readout_v1.json';costs=read(codec);layouts=A/'host_MLP_exponent_layout_review_v1.json';layout=read(layouts)
assert costs['complete'] and costs['all_actual_full_tail_and_adversarial_words_exact'] and not costs['passed']
assert costs['conditional_gain_after_tail_penalties']<read(A/'async_sustained_seed7_first_failure_v1.json')['partial_training']['additional_average_saving_needed_seconds']
assert 0<1-layout['best_per_record_bytes']/layout['original_encoded_bytes']<.01
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='FreshactualGPU2hostMLPcodecpassesallBF16wordsand18.796percentcomponentspeedbut1.15265secondsconditionalgainisbelow1.89893seconds/updategap;standalonegatefailsandnocodecintegration. ExactCPUbytecost20block/widthlayoutsperactualgroupfindsoptimisticadditional.684percentpackedbytesavingonly,soanothercompressionkernelisnotjustified. ExistingcurrentpartialGPU2packetspansgrowfrom46.99to51.71secondsacross10updateswhileotherstagesgrowless;spansincludeGPUwaits/CPUenqueueandcannotidentifycause. Cheapestmissingcausalevidenceisoneactualcurrent-recipeGPU2kernel/copytrace,notanotherunmodified600attempt. Preserveoriginalasyncdiagnosticworkerbytecode,allmath/cacheplacement/QAT/masks/nativeAVG6/clip/Adam/3finite-SHA/18gradientfiles/880replicachecksand164GiBtrainerbound. CUDAactivitiescoveronlyfirstmeasuredUpdate;CPUactivities/ownerlabelsonly8doc2backward1024packets;nosystemwideprofiling/physical6/newcaptures/frozenexports. AnnotateactualfrozenVJP,weightdecode,host/encodedreads,integerencode. Originaltorch2.13commitcf30153officialprofilerprimarysourceconfirmsdynamicCPU/CUDAcollectionandshaperecordingreferences;record_shapes/stack/memory/flopsdisabled. Boundtrace3GiB;failedpeerkeepsoriginalcleanupwithoutprofilerstopwait. InstrumentedtimingEXCLUDEDfrompromotion;kernelintervalscanselectnextbottleneckbutcannotcausallyexplainlongrundriftalone. FourCPUtests1.19sverifyunchangedworkerbytecode/globalbindings,allrankdispatch,exact8windows,exceptionrestoration,allhookrestoreandrecipe/resourcegate. Historical1218uniquenotafreshsuite. Same720worker780controller810queue/26CPU2math/original22/28GiBGPUcaps/all0-5exclusive/no6/180GiBMemAvailableguard. KeepFIFO/strictcounterownership/unrelatedservicesunchanged. Quiet60sownterminalwatcher.'
cost=A/'GPU2_kernel_profile_cost_review_v1.json';write(cost,dict(decision=why,control=ref(control_readout),host_codec_gate_failure=ref(codec),CPU_layout_review=ref(layouts),
    worker_seconds=720,controller_seconds=780,queue_seconds=810,host_GiB=164,CPU_threads=26,math_threads=2,trace_max_bytes=3*2**30,
    policy=worker.POLICY,CPU_tests='4passed1.19s',historical_unique_CPU_tests=1218,performance_promotion_allowed=False,MFU_qualified=False,
    primary_source='https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/profiler/profiler.py',
    documentation_2_13_URL_unavailable=True))
paths={archive,Path(worker.__file__),Path(reader.__file__),cost,codec,layouts,control_plan,control_readout,control/'job.json',control/'receipt.json',
    A/'async_sustained_seed7_first_failure_v1.json',H/'test_large_sft_fresh_GPU2_kernel_profile.py',
    H/'restart_20261019_retained/large_sft50_watch_GPU2_kernel_profile_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**plan['source_sha256'],**{str(path):sha(path) for path in paths}}
path=A/(label+'.plan.json');manifest=A/(label+'.manifest.json')
plan.update(schema='large_sft_fresh_GPU2_kernel_profile_plan_v1',job_label=label,plan_path=str(path),queue_directory=str(queue.DEFAULT_QUEUE/'jobs'/label),
    artifact_directory=str(A/label),source_sha256=sources,decision=why,kernel_profile_control_plan=ref(control_plan),kernel_profile_control_readout=ref(control_readout),kernel_profile_policy=worker.POLICY)
worker.validate_plan(plan);write(path,plan)
job=read(control/'job.json');job.update(label=label,decision=why,source_sha256={**sources,str(path):sha(path)})
job['command']=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}']
queue.validate(job);write(manifest,job)
began=time.monotonic();print(json.dumps(dict(preparer_PID=os.getpid(),label=label,poll_seconds=60)),flush=True)
while available()<180*2**30:
    assert time.monotonic()-began<1800,'Prepared profile retained;180GiB admission guard did not clear'
    time.sleep(60)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
memory=available();disk=shutil.disk_usage(A).free
admission=A/'GPU2_kernel_profile_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,actual_owners_and_leases=owners,
    MemAvailable_bytes=memory,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and memory>=180*2**30 and disk>=16*2**30
preflight=A/'GPU2_kernel_profile_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),performance_promotion_allowed=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_GPU2_kernel_profile_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained trace/diagnostic failure; do not repeat successful GPU work'
