"""Default-off bounded native/candidate operation screen; no actor or learner."""
import argparse,hashlib,importlib.util,json,os,random,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
P='e2b-grpo-inference-megakernel-resume-20261011-'
UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
CASES=((1536,),(2048,256,256),(12288,12288))
BUDGET=dict(CPU_threads=3,RAM_bytes=4<<30,GPU_reserved_bytes=1<<30,wall_seconds=180,artifact_bytes=2<<20)
def require(value,message):
 if not value:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def run(plan_path,output):
 began=time.monotonic();require(plan_path.is_absolute() and plan_path.is_file() and plan_path.stat().st_size<=1<<20,'Bounded absolute admission required')
 plan=json.loads(plan_path.read_bytes())
 require(plan['schema']=='root_admitted_e2b_lora_expand_SM120_operation_v1' and plan['root_admitted'] is True and plan['default_off'] is False
  and plan['independent_source_review_passed'] is True and plan['budget']==BUDGET and plan['GPU_UUID']==UUID and plan['cases']==[list(c) for c in CASES],
  'Root/independent admission and exact operation scope required')
 require(os.environ.get('CUDA_VISIBLE_DEVICES')==UUID and len(os.sched_getaffinity(0))==3
  and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Exact root GPU/CPU allocation required')
 for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Admitted source changed: '+path)
 preparation=json.loads((HERE/(P+'preparation-v1.json')).read_bytes())
 require(plan['source_sha256']==preparation['source_sha256'] and sha(HERE/(P+'preparation-v1.json'))==plan['preparation_sha256'],'Complete exact prepared source closure required')
 require(output.is_absolute() and not output.exists() and output.parent.is_dir(),'New owned output file required')
 # Root queue enforces process-tree RSS. CUDA virtual reservations are not RSS.
 import torch
 from vllm.lora.ops.triton_ops import lora_expand_op as native
 from vllm.lora.ops.triton_ops import LoRAKernelMeta
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.set_num_threads(1);require(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0),'One leased SM120 device required')
 spec=importlib.util.spec_from_file_location('_e2b_expand_launch',HERE/(P+'candidate-v1.py'));candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
 modified=candidate.make_expand(native,enabled=True,capability=(12,0));baseline=native._lora_expand
 require(candidate.make_expand(native) is baseline,'Default-off identity differs')
 meta=LoRAKernelMeta.make(max_loras=1,max_num_tokens=1,device='cuda');meta.prepare_tensors(torch.tensor([0],dtype=torch.int64,device='cuda'))
 args=meta.meta_args(1,False);rng=random.Random(731731);torch.manual_seed(731731);torch.cuda.reset_peak_memory_stats()
 records=[]
 for widths in CASES:
  for input_dtype in (torch.float32,torch.bfloat16):
   require(time.monotonic()-began<BUDGET['wall_seconds'],'Operation wall cap exceeded')
   x=(torch.randn((len(widths),1,32),device='cuda')*.1).to(input_dtype)
   weights=[(torch.randn((1,1,n,32),device='cuda')*.1).bfloat16() for n in widths]
   initial=(torch.randn((1,sum(widths)),device='cuda')*.1).bfloat16();outputs={a:initial.clone() for a in ('native','candidate')}
   reference=torch.cat([(x[i,0].bfloat16().float()@w[0,0].float().T).bfloat16() for i,w in enumerate(weights)]).unsqueeze(0)
   reference=(reference+initial).bfloat16()
   methods={'native':baseline,'candidate':modified}
   for arm,method in methods.items():method(x,weights,outputs[arm],*args,offset_start=0,add_inputs=True)
   torch.cuda.synchronize();errors={}
   for arm,value in outputs.items():
    difference=(value.float()-reference.float()).abs();bound=1/512+reference.float().abs()/128
    require(torch.isfinite(value).all().item() and torch.all(difference<=bound).item(),'Predeclared BF16-boundary reference error gate failed: '+arm)
    errors[arm]=dict(max_abs=float(difference.max()),rms_abs=float(difference.square().mean().sqrt()),outliers=int((difference>bound).sum()))
   pairdiff=(outputs['native'].float()-outputs['candidate'].float()).abs()
   require(torch.all(pairdiff<=1/512+outputs['native'].float().abs()/128).item(),'Native/candidate pointwise gate failed')
   # add_inputs remains True for every replay: reset before each sample, outside events.
   for arm in methods:
    for _ in range(8):outputs[arm].copy_(initial);methods[arm](x,weights,outputs[arm],*args,offset_start=0,add_inputs=True)
   torch.cuda.synchronize();trials=[]
   orders=[('native','candidate'),('candidate','native')]*6;rng.shuffle(orders)
   for order in orders:
    require(time.monotonic()-began<BUDGET['wall_seconds'],'Operation wall cap exceeded')
    trial={'order':list(order)}
    for arm in order:
     # Each invocation must represent the original one-shot add, rather than accumulating updates.
     outputs[arm].copy_(initial);torch.cuda.synchronize();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
     start.record();methods[arm](x,weights,outputs[arm],*args,offset_start=0,add_inputs=True);end.record();end.synchronize()
     trial[arm+'_milliseconds']=start.elapsed_time(end)
    trials.append(trial)
   require(torch.cuda.max_memory_reserved()<=BUDGET['GPU_reserved_bytes'],'Operation reserved CUDA cap exceeded')
   records.append(dict(widths=list(widths),input_dtype=str(input_dtype),input_shape=list(x.shape),output_shape=list(initial.shape),reference='FP32 product of represented BF16-cast input and BF16 weights, then original BF16 product/add boundaries',errors=errors,native_candidate_max_abs=float(pairdiff.max()),native_candidate_unequal=int((pairdiff!=0).sum()),trials=trials))
 result=dict(schema='e2b_lora_expand_SM120_operation_screen_v1',passed=True,plan_sha256=sha(plan_path),source_sha256=plan['source_sha256'],GPU_UUID=UUID,device_name=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),cases=records,wall_seconds=time.monotonic()-began,peak_reserved_CUDA_bytes=torch.cuda.max_memory_reserved(),energy_joules=None,energy_scope='Single short CUDA event intervals; no trustworthy isolated energy comparison claimed',sampling_modified=False,model_loaded=False,learner_invoked=False,fullcycle_qualified=False,quality_qualified=False,performance_qualified=False)
 raw=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode();require(len(raw)<=BUDGET['artifact_bytes'],'Output artifact cap exceeded')
 with output.open('xb') as stream:stream.write(raw)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
 if not args.run:print('HELD default-off; explicit root-admitted operation plan required');return
 require(args.plan is not None and args.output is not None,'Actual plan/output required');run(args.plan,args.output)
if __name__=='__main__':main()
