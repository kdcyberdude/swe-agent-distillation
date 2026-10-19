"""Append a bounded actual GPU4 BF16/FP32 VJP screen after CPU guards pass."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_VJP_probe as worker
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,data):
    with p.open('x') as file:file.write(json.dumps(data,indent=2,allow_nan=False)+'\n')
label='large-sft50-fresh-VJP-20261019-v1';control_label='large-sft50-fresh-global47-20261019-v1'
control=queue.DEFAULT_QUEUE/'jobs'/control_label;control_readout=A/'fresh_global47_readout_v3.json'
proof=read(control_readout);remaining=proof['measured_loop_seconds']/2-proof['useful_FLOPs_per_update']/(.5*1124.1e12)
assert proof['passed'] and remaining>0
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
validation=A/'fresh_VJP_CPU_validation_v1.json'
write(validation,dict(tests='4passed0.29s;aftertailcostguard3passed2deselected0.24s',new_unique_tests=5,historical_unique_tests=1086,
    first_principles_review=ref(A/'fresh_GPU4_VJP_first_principles_review_v1.json'),native_and_candidate_FP64_policy=worker.POLICY,
    all16_cases_and6_tail_prefix_sizes_required=True,source_layouts_preserved=True,no_FP16_TF32_or_scaling=True,
    arithmetic_qualified=False,model_gain_proven=False))
paths={archive,Path(worker.__file__),validation,control_readout,control/'worker/rank4.result.json',control/'job.json',control/'receipt.json',
    H/'test_large_sft_fresh_VJP_probe.py',H/'large_sft_bf16_linear.py',H/'large_sft_triton_mm_attention.py',
    H/'large_sft_actual_vjp_probe.py',H/'large_sft_dense_linear_probe.py',H/'large_sft_rmsnorm_oracle.py',
    H/'research/sft31_w4_input_vjp_v1.py',H/'restart_20261019_retained/large_sft50_watch_fresh_VJP_v1.py'}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={**read(A/'large-sft50-fresh-global41-20261019-v1.plan.json')['source_sha256'],**{str(path):sha(path) for path in paths}}
for path,digest in sources.items():assert sha(path)==digest,('Unreviewed source drift',path)
decision='Bestfreshshortloop49.544592percentneeds0.485094s/updatefor50. Cache41andv4decodefullmodeltrialsdidnotimproveit;retainbestcache47/v3/nativeTorchVJP. GPU4backward~32.3sremainscritical. Existing16actualresetwarmup1024rowGPU4gate/up/globalQincomingmatricescoverall7stage layersandboth21504/16384innerwidths,allcontiguous;originalW4checkpoint/statsunchanged. Cheapestboundedcomponentprofile:currentTorchBF16matmulandthreeexistingBF16input/FP32accumulatorTritontiles,allcapturedcoordinatesagainstFP64fornativeandcandidate,zeroandall6naturaltailprefixrowcounts. Recomputednativeoutputsarelabelledrecomputed;originalreturnedVJPswerenotretained. OriginalrelativeL2 .005/maxrepresentationexcess .02/significantoutliers0unchanged,noFP16/TF32/scaling. Original2Dshape1024x5376output;conditionalserializedfullpacketgain186times16casetimingsmustexceedremaininggap,aggregate>=1.05speedupandnosinglecase>1.05costregressionbeforeawholemodeltrial;nostandaloneMFUclaim/tailtimingcredit. Warmcallsbefore5x8CUDA-eventtimings;full/tailJIToutsidetimings. Original220worker250queue/8GiBGPU8GiBhost/2CPU2math/physicalGPU4onlybutexclusive0-5/no6/0trainingupdates. CPU4contract/accuracy/tail/speed/serializationguardspassed. PreservecurrentglobalFP64jobFIFO;appendnextboundedscreen,nofrozenmodelartifacts/duplicatedinputs.'
plan=dict(physical_gpu=4,worker_seconds=220,GPU_cap_bytes=8*2**30,host_bound_GiB=8,updates=0,policy=worker.POLICY,
    tiles=[list(tile) for tile in worker.TILES],tail_prefix_rows=list(worker.TAILS),minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,
    remaining_seconds_to50=remaining,control_readout=ref(control_readout),case_report=ref(control/'worker/rank4.result.json'),
    source_sha256=sources,decision=decision)
plan['decision']+=' Tailtimingsaremeasuredtoo;anyserializedtailregressionischargedagainstfullpacketgain,whilepositivetailgainsreceivenocredit.'
decision=plan['decision']
worker.validate_plan(plan);path=A/(label+'.plan.json');write(path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=8,timeout_seconds=250,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(i):10*1024 for i in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],
    source_sha256={**sources,str(path):sha(path)},decision=decision)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
admission=A/'fresh_VJP_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=16*2**30 and shutil.disk_usage(A).free>=4*2**30
preflight=A/'fresh_VJP_preflight_v1.json';write(preflight,dict(manifest=ref(manifest),plan=ref(path),admission=ref(admission),
    CPU_validation=ref(validation),model_gain_proven=False,arithmetic_qualified=False,MFU_qualified=False))
queue.enqueue(queue.DEFAULT_QUEUE,job)
print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),running=status['running'],pending=status['pending'],FIFO_preserved=True)))
