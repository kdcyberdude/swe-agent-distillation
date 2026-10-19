import hashlib,json,os,signal,time
from pathlib import Path
from datetime import datetime,timezone
os.sched_setaffinity(0,{31});os.nice(10);signal.alarm(1800)
root=Path('/home/kd/Desktop/proj/gemma_swe');art=root/'benchmarks/results/training_perf/large_sft_mfu40_20261015';q=root/'benchmarks/results/training_perf/gpu_queue/jobs'
output=art/'stage3_connections_hardware_observation_v2';output.mkdir(exist_ok=False)
source=art/'research_sources/large_sft50_observe_connection_stage_hardware_v2.py';source.write_bytes(Path(__file__).read_bytes())
import pynvml as nv
nv.nvmlInit();uuid='GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7';handle=nv.nvmlDeviceGetHandleByUUID(uuid)
labels=[f'large-sft50-stage3-connections{n}-profile-20261018-v2' for n in (8,32)]
metadata=dict(utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),GPU_UUID=uuid,physical_gpu=3,maximum_seconds=1800,CPU_affinity=[31],NVML_only=True,CUDA_contexts_created=False,worker_files_changed=False,quiet_local=True,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),jobs=labels)
(output/'launch.json').write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(dict(observer_pid=os.getpid(),output=str(output))),flush=True)
def read(p):return json.loads(p.read_text())
def call(function,*args):
 try:return function(*args)
 except nv.NVMLError:return None
records=[]
try:
 for label in labels:
  job=q/label;rows=0
  while not (job/'launch.json').exists() and not (job/'receipt.json').exists():time.sleep(1)
  with (output/(label+'.jsonl')).open('x') as file:
   while not (job/'receipt.json').exists():
    launch=read(job/'launch.json');pid=launch['pid'];proc=Path('/proc')/str(pid)
    if not proc.exists():break
    command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert 'large_sft_connection_stage_probe_v2.py' in command and label+'.plan.json' in command
    sample=dict(monotonic_seconds=time.monotonic(),worker_pid=pid,uuid=uuid,
     sm_clock_mhz=call(nv.nvmlDeviceGetClockInfo,handle,nv.NVML_CLOCK_SM),memory_clock_mhz=call(nv.nvmlDeviceGetClockInfo,handle,nv.NVML_CLOCK_MEM),
     board_power_mW=call(nv.nvmlDeviceGetPowerUsage,handle),power_limit_mW=call(nv.nvmlDeviceGetEnforcedPowerLimit,handle),
     temperature_C=call(nv.nvmlDeviceGetTemperature,handle,nv.NVML_TEMPERATURE_GPU),clock_event_reason_mask=call(nv.nvmlDeviceGetCurrentClocksThrottleReasons,handle))
    file.write(json.dumps(sample,allow_nan=False)+'\n');file.flush();rows+=1;time.sleep(.2)
  records.append(dict(label=label,rows=rows,receipt_present=(job/'receipt.json').exists()))
 (output/'receipt.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),complete=True,records=records),indent=2)+'\n')
 print(json.dumps(dict(observer_complete=True,records=records)),flush=True)
finally:nv.nvmlShutdown()
