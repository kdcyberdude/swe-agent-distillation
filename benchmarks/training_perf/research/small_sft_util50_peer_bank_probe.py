"""Real six-GPU MLP exchange: full32K same-input FP32 gates, physical row conservation and timing."""
import argparse,importlib.util,json,os,signal,time
from pathlib import Path
HERE=Path(__file__).resolve().parent

def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--rows',type=int,choices=(8192,12288,16384),default=16384);a=p.parse_args()
 signal.alarm(270)
 import torch,torch.distributed as dist
 from safetensors.torch import load_file
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.set_num_threads(4);torch.set_num_interop_threads(1)
 torch.cuda.set_per_process_memory_fraction(14*2**30/torch.cuda.get_device_properties(rank).total_memory)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
 assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==6
 dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
 core=load(HERE/'small_sft_util50_peer_bank.py','peer_core');peer=core.PeerMLP(torch,dist,rank,a.rows)
 fast=load(HERE/'small_sft_util50_bf16_lean_epilogues.py','peer_bf16');metrics=load(HERE/'sft_mfu_20261013/attention_probe.py','peer_metrics')
 metrics.POLICY.update(forward_relative_L2_max=.01,gradient_relative_L2_max=.02,forward_max_error_over_reference_peak=.1,gradient_max_error_over_reference_peak=.2)
 cases={};metadata=json.loads((a.capture/'metadata.json').read_text())
 a.output.mkdir(parents=True,exist_ok=True)
 try:
  for width,meta in metadata.items():
   print(json.dumps(dict(rank=rank,width=width,event='case_start')),flush=True)
   path=a.capture/(width+'.safetensors');assert meta['completed'] and __import__('hashlib').sha256(path.read_bytes()).hexdigest()==meta['sha256']
   cpu=load_file(str(path));x=cpu['inputs'].cuda().roll(-rank*137,1);g=cpu['incoming'].cuda().roll(-rank*137,1)
   wg,wu,wd=(cpu[n].cuda() for n in ('gate_proj','up_proj','down_proj'));owner=object()
   chunk=(8192 if int(width)==12288 else 2048) if rank in (2,3,4) else 16384
   def forward(_,v):return torch.cat([fast.forward(torch,z,wg,wu,wd) for z in v.split(chunk,dim=1)],1)
   def backward(_,v,dy):return torch.cat([fast.input_vjp(torch,z,d,wg,wu,wd) for z,d in zip(v.split(chunk,dim=1),dy.split(chunk,dim=1))],1)
   reference_y=[];reference_dx=[]
   for z,dy in zip(x.split(2048,dim=1),g.split(2048,dim=1)):
    z=z.float().requires_grad_(True)
    y=torch.nn.functional.linear(torch.nn.functional.gelu(torch.nn.functional.linear(z,wg.float()),approximate='tanh')*torch.nn.functional.linear(z,wu.float()),wd.float())
    reference_y.append(y.detach().cpu());reference_dx.append(torch.autograd.grad(y,z,dy.float())[0].cpu())
   reference={'Y':torch.cat(reference_y,1).unsqueeze(2),'dX':torch.cat(reference_dx,1).unsqueeze(1)}
   del reference_y,reference_dx,y,z
   print(json.dumps(dict(rank=rank,width=width,event='FP32_ready')),flush=True)
   tail_nonzero=int(torch.count_nonzero(g[:,-a.rows:]).item())
   if peer.source:assert tail_nonzero>0
   native={'Y':forward(owner,x).cpu().unsqueeze(2),'dX':backward(owner,x,g).cpu().unsqueeze(1)}
   dist.barrier();torch.cuda.synchronize();started=time.monotonic()
   output=peer.forward(owner,x,forward);dx=peer.backward(owner,x,g,backward)
   torch.cuda.synchronize();elapsed=time.monotonic()-started
   returned_nonzero=int(torch.count_nonzero(dx[:,-a.rows:]).item())
   if peer.source:assert returned_nonzero>0
   actual={'Y':output.cpu().unsqueeze(2),'dX':dx.cpu().unsqueeze(1)}
   comparisons={label:{n:metrics.metrics(torch,v[n],reference[n],n) for n in reference} for label,v in [('native',native),('peer',actual)]}
   passed=all(m['passed'] for c in comparisons.values() for m in c.values())
   print(json.dumps(dict(rank=rank,width=width,event='peer_oracle',passed=passed)),flush=True)
   samples=[]
   for _ in range(3):
    dist.barrier();torch.cuda.synchronize();started=time.monotonic()
    output=peer.forward(owner,x,forward);dx=peer.backward(owner,x,g,backward)
    torch.cuda.synchronize();samples.append(time.monotonic()-started)
   cases[width]=dict(passed=passed,comparisons=comparisons,seconds=samples,first_seconds=elapsed,
     offloaded_incoming_nonzero=tail_nonzero,returned_tail_nonzero=returned_nonzero,logical_rows=x.shape[1],physical_rows=x.shape[1]+(-a.rows if peer.source else a.rows),chunk=chunk)
   (a.output/f'rank{rank}.partial.json').write_text(json.dumps(dict(rank=rank,cases=cases),indent=2)+'\n')
   del x,g,wg,wu,wd,reference,native,actual,output,dx,cpu
  result=dict(rank=rank,GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'].split(',')[rank],passed=all(c['passed'] for c in cases.values()),cases=cases,peer=peer.receipt(),policy=metrics.POLICY,
    scope='Actual6GPU3pairNCCLforward+VJP, same represented BF16 inputs/weights/incoming vsFP32, no loss rescaling; timings include communication and waits. RealSFT/DDP/600/quality not yetqualified.')
  (a.output/f'rank{rank}.json').write_text(json.dumps(result,indent=2)+'\n');assert result['passed']
 finally:dist.destroy_process_group()
if __name__=='__main__':main()
