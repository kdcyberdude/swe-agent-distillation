import argparse,json,os,shlex,signal,subprocess,sys,time
from pathlib import Path
BASE=Path('/alex/gemma_swe_artifacts/ce-optimize/agentic-coding-5090/measurements/20261105T220656Z-4914ecb0/agentic-e2b-20261105T220656Z-4914ecb0')
OUT=Path('/alex/gemma_swe_artifacts/ce-optimize/agentic-coding-5090/exp-004/hardware60-e2b')
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
a=argparse.ArgumentParser();a.add_argument('--ready',type=Path);args=a.parse_args()
if args.ready:
 write(args.ready,dict(monotonic_ns=time.monotonic_ns(),realtime_ns=time.time_ns()));sys.exit(0)
OUT.mkdir()
model=BASE/'gemma-4-e2b-it-qat-w4a16-ct'
assert (model/'fork_ready.json').exists()
containers=subprocess.check_output(['docker','ps','--filter','label=gemma_eval_campaign=agentic-e2b-20261105T220656Z-4914ecb0','--format','{{.Names}}'],text=True).split()
assert len(containers)==1 and 'e2b' in containers[0]
ready=OUT/'ready.json'
command=['/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2/bin/nsys','profile',
 '--sample=none','--cpuctxsw=none','--trace=none','--gpu-metrics-devices=0','--gpu-metrics-set=gb20x',
 '--gpu-metrics-frequency=100','--duration=60','--export=sqlite',
 '--after-collection-start='+shlex.join([sys.executable,str(Path(__file__).resolve()),'--ready',str(ready)]),
 '--output='+str(OUT/'gb20x'),'/usr/bin/sleep','60']
write(OUT/'command.json',dict(command=command,observed_container=containers[0],
 gpu_uuid='GPU-1738707b-dfa6-96df-839a-a291d4272011',
 scope='Read-only60-second locating profile on the owned128-agent E2B cohort. This is not a sustained600-second milestone and is not a matched window to the baseline600-second capture.'))
env=dict(os.environ,CUDA_VISIBLE_DEVICES='GPU-1738707b-dfa6-96df-839a-a291d4272011')
with (OUT/'nsys.log').open('w') as log:
 proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
 try:
  end=time.monotonic()+110
  while proc.poll() is None and time.monotonic()<end:
   summary=model/'summary.json'
   if summary.exists() and json.loads(summary.read_text()).get('complete'):
    proc.send_signal(signal.SIGINT);break
   time.sleep(2)
  try:code=proc.wait(timeout=55)
  except subprocess.TimeoutExpired:proc.kill();code=proc.wait()
 finally:
  if proc.poll() is None:proc.kill();proc.wait()
write(OUT/'completion.json',dict(exit_code=code,finished_monotonic_ns=time.monotonic_ns(),
 finished_realtime_ns=time.time_ns(),read_only_observer=True))
print(json.dumps(dict(output=str(OUT),exit_code=code)))
