"""Bound a lossless host-transfer screen; do not repeat the completed capture."""
import hashlib,json,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_host_MLP_codec_probe as worker
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
def write(p,value):
    with p.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
label='large-sft50-GPU2-host-MLP-codec-20261020-v1';assert not (queue.DEFAULT_QUEUE/'jobs'/label).exists()
capture=A/'host_MLP_capture_readout_v1.json';failure=A/'async_sustained_seed7_first_failure_v1.json'
records=worker.validate_cases(read(capture)['host_MLP_inputs']);remaining=read(failure)['partial_training']['additional_average_saving_needed_seconds']
assert remaining>0 and read(A/'first_principles_review_v161.json')['historical_unique_CPU_tests']==1209
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
why='Original600attemptfailedstrictGPU0graphicsownershipandpartial10updates48.263percentneeds1.89893seconds/updatefor50;no600orlongerqualityclaim. FreshGPU2capturealreadyclosedall5actualrawhostMLPlayers0/1/2/3/5withalloriginalfinite/Adam/SHA/gradientfiles/replicas;donotrepeatcapture. Testoriginalintegerbitcodecwithseparategate/upanddowngroupsandrawfallbackunlessstrictlysmallerthanoriginalslot. OnecurrentstreamordersD2H/hostreuse/H2D;oneboundedpinnedbufferpercase,nohostCPUreads. Includeconcatenation,codec.itemCPUsync,encode,D2H,H2D,decode;earlydownreadbeforegate/up. All5full1024plus6natural-tailprefixes;prefixvaluesnotactualtailactivations. Directall65536BF16patternspluszeroverifylosslessnessincludingNaNpayloads/signedzero/escapes;noFPtolerance. FivealternatingroundsofeightcallsafterwarmJIT,allactualwordschecked. Gateaggregatefullspeed>=1.05,worstfullcost<=1.05,worstearlydownreadcost<=1.05;conditional186fullpacketcreditsminustailregressionsmustexceed1.89893,positive-tailcreditzero. Root/Oandactualtrainingoverlapoutsidecomponent;nohardwarebound/modelgain/lifetime/MFUclaim. CPU5passed0.17scoverfallback,packetconservation,exactness,allindependentcostgates,malformedsamples,andclosedcapture/resourceadmission;historical1214uniqueisnotafreshsuite. Budget120worker150queue8GiBGPU8host2CPU2math,reserveall0-5/execonlyphysical2/no6/0SFTupdates/nofrozenexports. PreserveFIFOandoriginalcounterownershipguard. Onlyaftercomponentpasspreparemodelmultistream/slotlifetimeproofandboundedtwo-updatepilot.'
cost=A/'host_MLP_codec_cost_review_v1.json';write(cost,dict(decision=why,capture_readout=ref(capture),failed_sustained=ref(failure),
    worker_seconds=120,queue_seconds=150,host_GiB=8,GPU_allocator_GiB=8,CPU_threads=2,math_threads=2,
    remaining_seconds_to50=remaining,CPU_tests='5passed0.17s',historical_unique_CPU_tests=1214,MFU_qualified=False,model_gain_proven=False))
paths={archive,Path(worker.__file__),H/'large_sft_lossless_boundary.py',H/'test_large_sft_host_MLP_codec_probe.py',
    H/'restart_20261019_retained/large_sft50_watch_host_MLP_codec_v1.py',capture,failure,cost,A/'first_principles_review_v161.json',
    queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU2-host-MLP-capture-20261020-v1/job.json',
    queue.DEFAULT_QUEUE/'jobs/large-sft50-GPU2-host-MLP-capture-20261020-v1/receipt.json',
    *[Path(row['path']) for row in records]}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        path=Path(name).absolute()
        if path.is_file() and path.suffix=='.py' and path.is_relative_to(R) and not path.is_relative_to(R/'benchmarks/.venv'):paths.add(path)
sources={str(path):sha(path) for path in paths}
plan=dict(physical_gpu=2,worker_seconds=120,GPU_cap_bytes=8*2**30,host_bound_GiB=8,updates=0,tail_prefix_rows=list(worker.TAILS),
    minimum_speedup=1.05,maximum_single_case_cost_ratio=1.05,maximum_down_read_cost_ratio=1.05,
    remaining_seconds_to50=remaining,capture_readout=ref(capture),failed_sustained=ref(failure),source_sha256=sources,decision=why)
worker.validate_plan(plan);path=A/(label+'.plan.json');write(path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=8,timeout_seconds=150,
    max_gpu_memory_mib={str(rank):10*1024 for rank in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(path),'--output','{output}'],
    source_sha256={**sources,str(path):sha(path)},decision=why)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
status=json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True));owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024;disk=shutil.disk_usage(A).free
admission=A/'host_MLP_codec_admission_v1.json';write(admission,dict(utc=datetime.now(timezone.utc).isoformat(),queue_status=status,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=disk,ports=subprocess.check_output(['ss','-ltn'],text=True)))
assert not status['paused'] and available>=16*2**30 and disk>=4*2**30
preflight=A/'host_MLP_codec_preflight_v1.json';write(preflight,dict(plan=ref(path),manifest=ref(manifest),admission=ref(admission),cost_review=ref(cost),MFU_qualified=False,model_gain_proven=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(enqueued=True,label=label,preflight=ref(preflight),FIFO_preserved=True)),flush=True)
run=subprocess.run([sys.executable,str(H/'restart_20261019_retained/large_sft50_watch_host_MLP_codec_v1.py')],cwd=R,timeout=21600)
assert run.returncode==0,'Inspect retained operation/reader failure; do not repeat successful GPU work'
