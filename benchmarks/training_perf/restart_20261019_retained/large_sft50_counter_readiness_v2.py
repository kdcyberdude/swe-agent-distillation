from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,subprocess,time
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
B=H/'research/baseline32k-pm20-collector-v1-build';binary=B/'baseline32k-pm20-collector-v1';source=H/'research/baseline32k-pm20-collector-v1.cpp'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
archive=A/'research_sources'/Path(__file__).name
with archive.open('xb') as f:f.write(Path(__file__).read_bytes())
build=json.loads((B/'build-command.json').read_text())
assert sha(source)==build['source_sha256']=='27ad705e09c6aa33210ade956b628d1d1722c06c87064339e4581160e4386f86'
assert sha(binary)==build['binary_sha256']=='2744ff5cfaa566fd630d484700bbfabb6fadf746e7674ff4da4e72992801fcfd'
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','LD_LIBRARY_PATH':str(B)+':/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64'}
results=[]
for name,args in [('self-test',['--self-test']),('ad102',['--offline','ad102']),('gb202',['--offline','gb202'])]:
    stdout=A/f'counter_readiness_{name}_v1.jsonl';stderr=A/f'counter_readiness_{name}_v1.stderr';began=time.monotonic();reused=stdout.is_file()
    if not reused:
        with stdout.open('x') as out,stderr.open('x') as err:run=subprocess.run([str(binary),*args],env=env,stdout=out,stderr=err,timeout=30)
        assert run.returncode==0,(name,run.returncode,stderr)
    rows=[json.loads(line) for line in stdout.read_text().splitlines()]
    if name=='self-test':assert rows==[dict(type='self_test',status='passed',rejection_cases=rows[0]['rejection_cases'],gpu_calls=0)]
    else:
        metrics=[r for r in rows if r['type']=='metric']
        assert [r['name'] for r in metrics]==(['dram__bytes_read.sum','dram__bytes_write.sum'] if name=='ad102' else ['dram__bytes_op_read.sum','dram__bytes_op_write.sum'])+['dram__bytes.sum','pcie__read_bytes.sum','pcie__write_bytes.sum']
        assert all(r['unit']=='byte' and r['scope']=='device' for r in metrics)
        config=next(r for r in rows if r['type']=='config');assert config['num_passes']==1 and not config['availability_verified_on_device']
        assert rows[-1]['type']=='resources' and rows[-1]['peak_rss_bytes']<=2**30
    results.append(dict(mode=name,exit_code=None if reused else run.returncode,reused_successful_CPU_output=reused,seconds=time.monotonic()-began,stdout=ref(stdout),stderr=ref(stderr),rows=rows))
libraries=[]
for p in [B/'libcupti.so.13',B/'libnvperf_host.so',Path('/usr/lib/x86_64-linux-gnu/libcuda.so.1'),Path('/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1')]:
    target=p.resolve();stat=target.stat();libraries.append(dict(path=str(p),resolved_path=str(target),sha256=sha(target),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns))
d=dict(schema='large_sft_counter_CPU_readiness_v1',utc=datetime.now(timezone.utc).isoformat(),source=ref(archive),collector_source=ref(source),binary=ref(binary),build=ref(B/'build-command.json'),
    all_offline_checks_passed=True,results=results,libraries=libraries,loaded_driver=ref('/proc/driver/nvidia/version'),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    GPU_calls=0,all_six_GPU_live_counter_qualified=False,MFU_qualified=False,
    scope='Surviving original binary/source hashes match original build; CPU-only guard self-test and offline host metric configuration on both chips. No rebuild required. This does not prove live hardware availability, all6 collection coverage or current training bandwidth. Fresh leased sustained capture must qualify those.')
d['CPU_reader_correction']=dict(previous_source=ref(A/'research_sources/large_sft50_counter_readiness_v1.py'),reason='AD102 uses dram__bytes_read/write; GB202 uses dram__bytes_op_read/write. Preserve both native lists and one-pass gates. Reuse existing self-test/AD102 outputs; only GB202 was not yet run. No GPU call or rerun.')
path=A/'counter_CPU_readiness_v2.json'
with path.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(output=ref(path),all_offline_checks_passed=True,GPU_calls=0)))
