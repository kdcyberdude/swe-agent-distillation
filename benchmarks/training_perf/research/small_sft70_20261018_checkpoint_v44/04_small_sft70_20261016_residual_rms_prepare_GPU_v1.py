"""Primary-only GPU admission after original CPU/strict cost gates."""
import hashlib,json
from pathlib import Path
import xml.etree.ElementTree as ET
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';O=R/'benchmarks/results/training_perf/small_sft70_20261016';Q=R/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
paths=[H/n for n in ('small_sft_residual_rms.py','small_sft_rmsnorm.py','small_sft_residual_rms_probe.py','gpu_queue.py')]
paths.append(R/'benchmarks/gpu_setup/run.py')
for label in ('small-sft70-residual-rms-CPU-20261018-v2','small-sft70-operator-shapes-costs-CPU-20261018-v2'):
 j=Q/label;r=read(j/'receipt.json');assert r['exit_code']==0 and r['reason']=='completed' and not r['timed_out']
 pins=read(j/'job.json')['source_sha256'];assert all(sha(j/'sources'/v)==v for v in pins.values())
 if 'residual-rms' in label:
  for p,digest in pins.items():assert sha(Path(p))==digest
 paths += [j/n for n in ('job.json','launch.json','receipt.json')]
xml=O/'residual-rms-CPU-v2/pytest.xml';suites=list(ET.parse(xml).getroot().iter('testsuite'))
assert sum(int(s.attrib['tests']) for s in suites)==10 and all(int(s.attrib.get(k,0))==0 for s in suites for k in ('failures','errors','skipped'))
assert read(O/'residual-rms-CPU-v2/result.json')['passed'] and read(O/'operator-shapes-costs-CPU-v2/result.json')['passed']
cost=O/'operator_shapes_costs_v1.json';summary=read(cost);assert summary['passed'] and len(summary['rows'])==6
for p,digest in summary['evidence_sha256'].items():assert sha(Path(p))==digest
status=read(R/'benchmarks/results/training_perf/gpu_queue/status.json');assert not status['paused'] and not status['orphaned_jobs'] and not status['sensing_error']
paths += [xml,O/'residual-rms-CPU-v2/result.json',O/'operator-shapes-costs-CPU-v2/result.json',O/'residual_rms_reason_v1.json',O/'residual_rms_CPU_reference_correction_v1.json',O/'operator-shapes-nsys-stats-v1/result.json',Path(__file__)]
m=dict(label='small-sft70-residual-rms-synthetic-GPU-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=4,worker_threads=2,max_ram_gib=8,timeout_seconds=180,max_gpu_memory_mib={str(d):10240 for d in range(6)},command=[str(R/'benchmarks/.venv/bin/python'),str(H/'small_sft_residual_rms_probe.py'),'--output',str(O/'residual-rms-synthetic-GPU-v1')],source_sha256={str(p):sha(p) for p in paths},decision='After ten CPU branch/alias/checkpoint/source guards and exact six-device operator-cost replay: ONE synthetic natural-row D1536 RMS+residual operation screen on physical0/2, all0-5 exclusive/no6. BF16 normoutput BEFORE sum and normgradient BEFORE identity sum retained, original FP32 stats/derivative/noFMA. Full native-byte equality plus up-to1024row independent FP64 oracle for full/zero/outlier cases (Y .01/.10, dX .02/.20). 9x20 native-before/candidate/native-after CUDAevent AND wall samples for postforward and prebackward. 8GiB allocator cap/zeroOOM/retries perdevice, 8GiB host/4CPU2math/180s. STOP actual-input/model if no positive phase gains and conditional210post+70pre >37.289ms; counts nominal, not trace-proven or causal savings. Synthetic bytes give no native-activation/model/quality/MFU proof. No training update/checkpoints; finite smallJSON output. Preserve failures.')
p=O/'residual_rms_synthetic_GPU_manifest_v1.json';p.open('x').write(json.dumps(m,indent=2)+'\n');print(json.dumps(dict(manifest=str(p),pins=len(m['source_sha256']))))
