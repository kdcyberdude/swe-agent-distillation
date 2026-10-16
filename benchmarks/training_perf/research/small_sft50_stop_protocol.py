"""Bounded real-six-GPU MIN protocol for private and shared600s stop predicates."""
import argparse,importlib.util,json,os,signal
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
signal.alarm(45)
import torch
import torch.distributed as dist
torch.set_num_threads(2);torch.set_num_interop_threads(1)
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
torch.cuda.set_per_process_memory_fraction(2*2**30/torch.cuda.get_device_properties(rank).total_memory)
spec=importlib.util.spec_from_file_location('stop6',HERE/'small_sft50_sustained_controller_v6.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
rows=[]
try:
 for index,(private,shared,expected) in enumerate([(599.998822 if rank==4 else 600.002575,600.001,0),(604.498822 if rank==4 else 604.502575,604.501,1),(600.2,599.999 if rank==2 else 600.2,0),(600.2,600.2,1)]):
  bridge=SimpleNamespace(ingress_record=dict(start_ns=10_000_000_000),inner=SimpleNamespace(observed_end_ns=10_000_000_000+int(shared*1e9)))
  local=m.ready600(private,0,600,bridge);flag=torch.tensor([int(local)],device=rank,dtype=torch.int32)
  dist.all_reduce(flag,op=dist.ReduceOp.MIN);actual=int(flag.item());assert actual==expected
  rows.append(dict(case=index,private_elapsed=private,shared_elapsed=shared,local_ready=local,cohort_ready=actual))
 a.output.mkdir(parents=True,exist_ok=True);(a.output/f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,passed=True,cases=rows,scope='ActualNCCL MIN int32 flags; sameonecollectiveperupdateasoldbroadcast, nocollectiveinsidehelper/noepsilon orshortened600guard.'),indent=2)+'\n')
finally:dist.destroy_process_group()
