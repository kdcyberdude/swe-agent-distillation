"""Admit one architecture capability probe only after completed CPU prerequisites."""
import argparse,datetime,hashlib,json,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs';H=R/'benchmarks/training_perf'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',type=int,choices=(0,2),required=True);a=p.parse_args()
label='small-sft70-compressed-pool-CPU-20261018-v1';receipt=read(Q/label/'receipt.json');cpu=read(Q/label/'job.json');assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
folder=O/'compressed-pool-CPU-v1';result=read(folder/'result.json');build=read(folder/'build/result.json');assert result['passed'] and build['passed'] and len(result['commands'])==3 and all(c['exit_code']==0 for c in result['commands'])
xml=ET.parse(folder/'pytest.xml').getroot();assert len(xml.findall('.//testcase'))==1 and not xml.findall('.//failure') and not xml.findall('.//error')
assert all(sha(Q/label/'sources'/h)==h for h in cpu['source_sha256'].values())
assert all(sha(Path(n))==h for n,h in cpu['source_sha256'].items()
           if Path(n).name!='small_sft_compressed_pool_probe.py')
cli_label='small-sft70-compressed-pool-scope-CLI-CPU-20261018-v2'
cli_receipt=read(Q/cli_label/'receipt.json');cli=read(Q/cli_label/'job.json')
assert cli_receipt['exit_code']==0 and cli_receipt['reason']=='completed' and not cli_receipt['timed_out']
assert all(sha(Path(n))==h and sha(Q/cli_label/'sources'/h)==h for n,h in cli['source_sha256'].items())
lib=folder/'build/compressed_pool.so';assert sha(lib)==build['library_sha256']
paths=[folder/'result.json',folder/'pytest.xml',folder/'build/result.json',lib,Q/label/'receipt.json',Q/cli_label/'receipt.json',Q/cli_label/'job.json',Path(__file__)]
pins=dict(cpu['source_sha256']);pins.update(cli['source_sha256']);pins.update({str(p):sha(p) for p in paths})
job=dict(label=f'small-sft70-compressed-pool-GPU{a.device}-20261018-v2',kind='diagnostic',gpus=[a.device],cpu_threads=2,worker_threads=2,max_ram_gib=8,timeout_seconds=120,max_gpu_memory_mib={str(a.device):11000},environment={'PYTORCH_ALLOC_CONF':'expandable_segments:True'},command=[str(R/'benchmarks/.venv/bin/python'),str(H/'small_sft_compressed_pool_probe.py'),'--library',str(lib),'--output',f'/alex/gemma_swe_artifacts/small_sft70_20261016/compressed-pool-GPU{a.device}-v2'],source_sha256=pins,decision=json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision='Corrected separate caller-only/callback-only scopes after completed CLI-v2; reuse unchanged allocator binary and CPU guard test. Retain both failed-v1 partials. Standalone capability only afterCPUbuild/zero-statics/native0+oversize+unknownfree guards/noCUDA andcompleteprobeCLI. Verifiedgenericcompression flageverycuMemCreate, standardTorchMemPoolcache ownsreturned tensorlifetimes. All65536BF16bits/F32signedzeros+NaNpayloads/noncontiguousviews/changedtemporarybuffers/cross-streamearlyfree+reuse/pool-handledeletion/autogradparentvsinsidecallbackTLS routedallocs/globalnative+pool+physicalbyteinventory. No globalallocator ortraining change.',bounds='Diagnostic120s2CPU2math8GiBRAM, oneexplicitGPU0SM120orGPU2SM89/no6,8GiBcombined/4GiBphysicalprivatepool/2GiBperalloc/11000MiBboard. Originalexpandable_segments:True retainedtoactuallytestcompatibility. Smalltensors, no model checkpoint orCUDAmathbackend changes. No timinggain orMFU claim.',gate='Stoponanypayload/lifetime/stream/accounting/TLS/error/cleanup failure. Botharchitectures mustpass beforeallocations inactualbackwardcallbacks are considered. Original23/30GiBtrainingcaps andall3MLPVJP/all4attentiongrad/math/qualitymargins unchanged. NCCL/privatepoolinteropnotqualifiedbythissingleGPUprobe.')))
p=O/(job['label']+'.json')
with p.open('x') as f:f.write(json.dumps(job,indent=2)+'\n')
status=json.loads(subprocess.check_output([str(R/'benchmarks/.venv/bin/python'),str(H/'gpu_queue.py'),'status'],text=True));print({k:status[k] for k in ('utc','running','pending','orphaned_jobs')})
subprocess.run([str(R/'benchmarks/.venv/bin/python'),str(H/'gpu_queue.py'),'enqueue',str(p)],check=True)
