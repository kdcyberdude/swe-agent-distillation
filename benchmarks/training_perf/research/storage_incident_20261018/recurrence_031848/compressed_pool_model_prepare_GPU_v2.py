"""Admit one diagnostic actual update after the model wrapper CPU gate."""
import datetime,hashlib,json,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs';H=R/'benchmarks/training_perf'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
label='small-sft70-compressed-pool-model-CPU-20261018-v2';d=Q/label;r=read(d/'receipt.json');cpu=read(d/'job.json');launch=read(d/'launch.json')
assert r['exit_code']==0 and r['reason']=='completed' and not r['timed_out']
assert launch['job_sha256']==sha(d/'job.json') and launch['source_sha256']==cpu['source_sha256']
assert all(sha(Path(n))==h and sha(d/'sources'/h)==h for n,h in cpu['source_sha256'].items())
folder=O/'compressed-pool-model-CPU-v2';result=read(folder/'result.json');assert result['passed'] and len(result['commands'])==2 and all(c['exit_code']==0 for c in result['commands'])
xml=ET.parse(folder/'pytest.xml').getroot();assert len(xml.findall('.//testcase'))==3 and not xml.findall('.//failure') and not xml.findall('.//error')
assert read(folder/'cli/rank0.compressed-pool.json')['CLI_only']
base_label='small-sft70-compressed-MLP-scratch-verify1-20261018-v1';base=Q/base_label;old=read(base/'job.json');old_receipt=read(base/'receipt.json');assert old_receipt['exit_code']==0
assert all(sha(Path(n))==h and sha(base/'sources'/h)==h for n,h in old['source_sha256'].items())
for p in ['compressed_pool_add_cost_closed_v1.json','compressed_pool_backward_coverage_closed_v1.json','compressed_pool_capability_closed_v2.json']:assert read(O/p)['passed']
paths=[Path(__file__),d/'receipt.json',d/'job.json',folder/'result.json',folder/'pytest.xml',folder/'cli/rank0.compressed-pool.json',O/'compressed_pool_add_cost_closed_v1.json',O/'compressed_pool_backward_coverage_closed_v1.json',O/'compressed_pool_capability_closed_v2.json']
pins=old['source_sha256'].copy();pins.update(cpu['source_sha256']);pins.update({str(p):sha(p) for p in paths})
job=old.copy();job['label']='small-sft70-compressed-pool-verify1-20261018-v2'
job['source_sha256']=pins
job['command']=[v.replace('small_sft_compressed_mlp_scratch_model_run.py','small_sft_compressed_pool_model_run.py').replace('compressed-MLP-scratch-verify1-v1','compressed-pool-verify1-v2') for v in old['command']]
job['command']+=['--compressed-pool-library',str(O/'compressed-pool-CPU-v1/build/compressed_pool.so')]
job['decision']=json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),decision='After preserved v1 external scratchOOM, measure phase-release allocation mechanism with same pool binary/cap and both release costs included. One warmup+one actual Adam update with original945 same-represented FP32/cache/400state/35layer/source/LoRA/fullMLP3VJP/fullattention4gradient gates. Allocation-only: documented caller-thread backward context and verified lossless MemPool. CPU3 meaningful restoration/composition regressions plus completeCLI passed. Both architectures rawbits/streams/lifetimes/native engine sums/checkpoint/exceptions passed. Sparse hidden-add screen saves78-81%, dense unchanged, mixed onlySM89 gains32%; actual full-model allocation/memory evidence needed before any pilot.',bounds='Original all0-5exclusive/no6,24CPU4math128GiBhost/240queue180worker, original23/30GiB combined native plus8external stores and same boardcaps. Native reserved includes private pool; no additional pool double-count, all private segments must be in native snapshot. Fixed4GiBpool/2GiBperalloc binary unchanged. Explicit native-cache release before backward and tensor-owned phase-pool release after backward; both costs timed. No precision/threshold/schedule/objective/quantization changes. Stop on first local error/cap/retry/rejection/leak/numerical failure.',gate='Diagnostic timing only; no performance or quality promotion. Preserve failures/partial perbackward native+pool inventory. Strict original945FP32 checks plus all400state byteequality percohort/all6 and unchanged combinedcaps required before new timing pilot. Same4GiBpool; do not widenboard/objective/qualitycaps. Candidatev1 externalOOM preserved; cache phase release is new mechanism, not numerical fix.'))
p=O/(job['label']+'.json')
with p.open('x') as f:f.write(json.dumps(job,indent=2)+'\n')
status=json.loads(subprocess.check_output([str(R/'benchmarks/.venv/bin/python'),str(H/'gpu_queue.py'),'status'],text=True));print({k:status[k] for k in ['utc','running','pending','orphaned_jobs']})
subprocess.run([str(R/'benchmarks/.venv/bin/python'),str(H/'gpu_queue.py'),'enqueue',str(p)],check=True)
print(job['label'],len(pins))
