"""Matched17 launch-to-exit wall time and six-board energy, including cold caches/export."""
import argparse,ctypes,importlib.util,json,os,signal,subprocess,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main(output):
 base=load(HERE/'pm_sft_pcie_controller_v1.py','sft50_pair_owner')
 energy=load(HERE/'sft_mfu_20261013/energy_windows.py','sft50_pair_energy')
 assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==list(base.UUIDS)
 fds=tuple(base.inherited_leases(base.LAB,list(base.UUIDS)).values())
 cores=sorted(os.sched_getaffinity(0));assert len(cores)==26
 trainer_cores=cores[:24];os.sched_setaffinity(0,cores[24:])
 output.mkdir(parents=True,exist_ok=False);assert __import__('shutil').disk_usage(output).free>=4*2**30
 sampler=energy.Sampler(output/'board-energy.jsonl',list(base.UUIDS));parent=os.getpid()
 def child():
  os.sched_setaffinity(0,trainer_cores)
  if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=parent:os._exit(1)
 rows=[];process=None
 try:
  time.sleep(.2)
  for label,worker in [('BF16',HERE.parent/'small_sft_run.py'),('mixed',HERE.parent/'small_sft_mixed_run.py')]:
   cache=output/(label+'-cache');cache.mkdir()
   env=dict(os.environ)
   for name,leaf in [('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('CUDA_CACHE_PATH','cuda')]:
    path=cache/leaf;path.mkdir();env[name]=str(path)
   command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(worker),
    '--output',str(output/label),'--candidate','optimized','--attention-cache','--repeats','17']
   with (output/(label+'.log')).open('x') as log:
    start=time.monotonic_ns()
    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,pass_fds=fds,preexec_fn=child)
    while process.poll() is None:
     if time.monotonic_ns()-start>240_000_000_000:raise TimeoutError('Bounded240s matched17 case')
     if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>4*2**30:raise RuntimeError('Bounded4GiB pair output')
     time.sleep(.2)
    end=time.monotonic_ns()
   if process.returncode!=0:raise RuntimeError(label+' child failed')
   rows.append(dict(label=label,command=command,start_ns=start,end_ns=end,seconds=(end-start)/1e9,exit_code=process.returncode))
   with (output/'case-boundaries.json').open('w') as f:json.dump(rows,f,indent=2)
  time.sleep(.2);sampler.close();sampler=None
  for row in rows:row['board_energy']=energy.readout(output/'board-energy.jsonl',list(base.UUIDS),row['start_ns'],end_ns=row['end_ns'])['windows'][0]
  result=dict(cases=rows,scope='Whole torchrun launch through process exit: imports, model load, per-case cold caches/compilation, warmup, reset,17 Adam updates, all waits/state export/teardown. Six-board energy includes waits; excludes CPU/RAM/PSU. Same seed7/model/docs/masks/loss/optimizer; equivalent-quality qualification requires exact endpoint heldout scores, never inferred from update count.')
  with (output/'result.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 finally:
  if process and process.poll() is None:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=10)
  if sampler:sampler.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.output.resolve())
