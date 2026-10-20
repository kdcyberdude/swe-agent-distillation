"""CPU-build then screen two native Marlin MLP launch families, in existing FIFO."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
site=R/'benchmarks/.venv/lib/python3.12/site-packages';sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import gpu_queue as queue,large_sft_fresh_GPU0_Marlin_forward_probe as worker
def read(path):return json.loads(Path(path).read_text())
def ref(path):
    path=Path(path)
    with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
    return dict(path=str(path),sha256=digest)
def write(path,value):
    with path.open('x') as file:file.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def status():return json.loads(subprocess.check_output([sys.executable,str(H/'gpu_queue.py'),'status'],text=True))
def wait(directory):
    began=time.monotonic()
    while not (directory/'receipt.json').is_file():
        assert time.monotonic()-began<21600,'Inspect existing queue entry after six-hour wait bound'
        time.sleep(60)
    return read(directory/'receipt.json')
build_label='large-sft50-GPU0-Marlin-forward-build-20261020-v1';label='large-sft50-GPU0-Marlin-forward-screen-20261020-v1'
assert all(not (queue.DEFAULT_QUEUE/'jobs'/name).exists() for name in (build_label,label))
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as file:file.write(Path(__file__).read_bytes())
upstream=A/'research_sources/GPU0_Marlin_upstream_v1';upstream.mkdir(exist_ok=False)
digests={'marlin.cu':'ee705342620ac13ee019e18129cf499b6031d5aa7f7a9e5b9fd649cb75f688b3',
    'marlin_template.h':'972ffd66fdfb6781dad13daea1167981821a78b86a93d865baa2b3c3ed11cd19',
    'marlin.cuh':'8a129f1f3086d83c7f33ee8fdb38a0d68c0b167c99c9cef60394c3219ede86b7',
    'generate_kernels.py':'3f09a57ef6a1ce2289029c57622851182bc8285ace5d2d16eaf47fd4ce2c472f',
    'scalar_type.hpp':'8d3671759c43a0219f51e3a1f32c94ef5d70ecc99e264100f4015a781d94bb99'}
for name,digest in digests.items():
    path=Path('/tmp/large_sft_GPU0_Marlin_research')/name;assert ref(path)['sha256']==digest
    with (upstream/name).open('xb') as file:file.write(path.read_bytes())
salvage=A/'GPU0_failed_profile_operation_salvage_v1.json';proof=read(salvage)
assert proof['admitted_for_operation_FP64_screen'] and not proof['model_admitted'] and proof['all18_owned_gradient_words_exact']
test=A/'GPU0_Marlin_forward_CPU_v1.log';assert '3 passed in 0.18s' in test.read_text()
decision='Current GPU0 sixteen-packet trace retains exact18gradientwords but failed close ownership and has no endpoint; only sampled costs/26finitewarm inputs admitted. Forward samples spend.379814s in384native Marlin kernels, a substantial sampled cost; this is not a whole-update causal budget. Prior19GPU2operand-representative5090VJP tiles all slower; do not repeat unchanged. Pinned vLLMced6857 Marlin dispatcher selects first valid large tile64x256/256threads; generator also instantiates64x128/128threads at Mblocks1..4. Existing operation-only native-kernel launcher can test64row-oneCTA and48row-twoCTA families, using same installed BF16/FP32/group32/non-atomic kernels. CPU build only changes allowedM/N/K to two actual layer20MLP geometries and all6natural tails; source inverse checks, compiled partition/coverage checks and null rejection precede GPU. No CUDA kernel build, runtime upgrade, altered weights, W4A8/FP8 or model export. GPU screen uses seeded forward proxies, explicitly not captured actual forward inputs. Require default170ABIalloutputbitidentity, full-coordinate native/candidate FP64 relativeL2<=.005/excess<=.02/0outliers, zero+basis/all6tail checks. Balanced rotated5x8 timing, >=1.05full aggregate, <=1.05eachfullcase, conditional12layer186packetgain minus tail regressions>1s; no positive tail credit. Conditional projection is not modelgain/criticalpath/hardwarebound. CPUbuild1thread8GiB90worker110queue; GPUphysical0only/all0-5exclusive/no6,2CPU8GiBhost8GiBTorch220worker250queue, no updates. Preserve all failures. A passed component still needs actual-input/model/quality and sustained600 validation. ExistingFIFO preserved; no service changes.'
cost=A/'GPU0_Marlin_forward_cost_review_v1.json';write(cost,dict(decision=decision,salvage=ref(salvage),CPU_tests=ref(test),
    pinned_upstream_commit='ced6857afa0ea7b2e3f0846a62e1394e90f15607',primary_source='https://raw.githubusercontent.com/vllm-project/vllm/ced6857afa0ea7b2e3f0846a62e1394e90f15607/csrc/libtorch_stable/quantization/marlin/marlin.cu',
    CPU_build_seconds=110,GPU_screen_seconds=250,model_integration_admitted=False,MFU_qualified=False))
paths={archive,Path(worker.__file__),Path(worker.launch.__file__),Path(worker.launch.parent.__file__),
    Path(worker.launch.parent.__file__).with_suffix('.cpp'),H/'test_large_sft_fresh_GPU0_Marlin_forward_probe.py',
    H/'gpu_queue.py',R/'benchmarks/gpu_setup/run.py',cost,test,salvage,*upstream.iterdir()}
build_job=dict(label=build_label,kind='cpu',gpus=[],cpu_threads=1,worker_threads=1,max_ram_gib=8,timeout_seconds=110,
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.launch.__file__)),'--header',str(upstream/'scalar_type.hpp'),'--output','{output}'],
    source_sha256={str(path):ref(path)['sha256'] for path in paths},decision=decision)
queue.validate(build_job);build_manifest=A/(build_label+'.manifest.json');write(build_manifest,build_job)
current=status();available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
assert available>=16*2**30 and shutil.disk_usage(A).free>=4*2**30
write(A/'GPU0_Marlin_build_preflight_v1.json',dict(queue_status=current,manifest=ref(build_manifest),MemAvailable_bytes=available))
queue.enqueue(queue.DEFAULT_QUEUE,build_job);print(json.dumps(dict(CPU_build_enqueued=True,label=build_label,preparer_PID=os.getpid())),flush=True)
B=queue.DEFAULT_QUEUE/'jobs'/build_label;receipt=wait(B);current=status()
write(A/'GPU0_Marlin_build_closure_v1.json',dict(receipt=ref(B/'receipt.json'),queue_status=current))
if receipt['exit_code']!=0:
    print(json.dumps(dict(GPU_enqueued=False,CPU_build_failed=True)));sys.exit(0)
build=B/'worker/build.json';built=read(build);assert built['passed'] and not built['CUDA_initialized']
assert len(built['compiled_partition_checks'])==len(worker.ROWS)*len({n for n,k in worker.launch.SHAPES})*2
old=read(A/'large-sft50-GPU0-packet-profile-20261020-v2.plan.json')
paths.update({build,B/'receipt.json',B/'worker/large_SFT_launch.cpp',B/'worker/adapter.so',H/'large_sft_run.py',H/'large_sft_rmsnorm_oracle.py',H/'research/sft31_w4_input_vjp_v1.py'})
for name in ('torch/version.py','vllm/_custom_ops.py','vllm/scalar_type.py','vllm/model_executor/layers/quantization/utils/marlin_utils.py'):
    paths.add(site/name)
sources={str(path):ref(path)['sha256'] for path in paths}
plan=dict(physical_gpu=0,rows=list(worker.ROWS),modes=list(worker.MODES),policy=worker.POLICY,updates=0,worker_seconds=220,
    GPU_cap_bytes=8*2**30,host_bound_GiB=8,minimum_speedup=1.05,maximum_full_case_cost_ratio=1.05,conditional_gain_min_seconds=1.,
    build=ref(build),adapter_library=str(B/'worker/adapter.so'),vllm_library=str(site/'vllm/_C_stable_libtorch.abi3.so'),
    checkpoint_identity=old['checkpoint_identity'],source_sha256=sources,decision=decision)
worker.validate(plan);plan_path=A/(label+'.plan.json');write(plan_path,plan)
job=dict(label=label,kind='diagnostic',gpus=list(range(6)),cpu_threads=2,worker_threads=2,max_ram_gib=8,timeout_seconds=250,
    environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},max_gpu_memory_mib={str(index):10*1024 if index==0 else 2048 for index in range(6)},
    command=[str(R/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',str(plan_path),'--output','{output}'],
    source_sha256={**sources,str(plan_path):ref(plan_path)['sha256']},decision=decision)
queue.validate(job);manifest=A/(label+'.manifest.json');write(manifest,job)
current=status();owners=queue.sample(queue.LAB)
available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
assert not current['paused'] and available>=16*2**30 and shutil.disk_usage(A).free>=4*2**30
write(A/'GPU0_Marlin_forward_preflight_v1.json',dict(manifest=ref(manifest),plan=ref(plan_path),queue_status=current,
    actual_owners_and_leases=owners,MemAvailable_bytes=available,disk_free_bytes=shutil.disk_usage(A).free,
    ports=subprocess.check_output(['ss','-ltn'],text=True),model_integration_admitted=False))
queue.enqueue(queue.DEFAULT_QUEUE,job);print(json.dumps(dict(GPU_screen_enqueued=True,label=label,FIFO_preserved=True)),flush=True)
D=queue.DEFAULT_QUEUE/'jobs'/label;receipt=wait(D);result=None
if receipt['exit_code']==0:
    raw=read(D/'worker/result.json');assert raw['complete'] and raw['source_sha256']==sources
    assert raw['physical_gpu']==0 and raw['policy']==worker.POLICY and raw['updates']==raw['actual_SFT_FLOPs_credited']==0
    assert raw['peak_GPU_reserved_bytes']<=8*2**30 and raw['peak_host_RSS_bytes']<=8*2**30
    launch=read(D/'launch.json');assert launch['job_sha256']==ref(D/'job.json')['sha256'] and launch['source_sha256']==job['source_sha256']
    for digest in set(job['source_sha256'].values()):assert ref(D/'sources'/digest)['sha256']==digest
    result=dict(schema='large_sft_GPU0_Marlin_forward_operation_readout_v1',complete=True,**worker.summarize(raw['cases']),
        job=ref(D/'job.json'),receipt=ref(D/'receipt.json'),result=ref(D/'worker/result.json'),scope=worker.__doc__)
    write(A/'GPU0_Marlin_forward_readout_v1.json',result)
current=status();write(A/'GPU0_Marlin_forward_closure_v1.json',dict(receipt=ref(D/'receipt.json'),queue_status=current,
    operation_readout=ref(A/'GPU0_Marlin_forward_readout_v1.json') if result else None,MFU_qualified=False))
print(json.dumps(dict(complete=True,GPU_exit_code=receipt['exit_code'],operation_shortlisted=result['passed'] if result else False)),flush=True)
