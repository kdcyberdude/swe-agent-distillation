"""Primary-only CPU IPC preflight: actual native generator + local ZMQ bind."""
import argparse,hashlib,json,os,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--spec',required=True);p.add_argument('--spec-sha256',required=True);p.add_argument('--output',required=True);args=p.parse_args()
if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU-only visibility required')
spec=json.loads(Path(args.spec).read_text());sys.path.insert(0,spec['bundle'])
from controller import read_spec
read_spec(args.spec,args.spec_sha256)
from transport import verify_alias,budget,IPC_BASE
proof=verify_alias(spec)
ipc=Path(IPC_BASE);ipc.mkdir(parents=True,exist_ok=True)
if not os.path.samefile(ipc,Path(spec['run_root'])/'generation/ipc'):raise ValueError('IPC directory aliases differ')
sentinel=ipc/'cpu_samefile_probe';sentinel.write_bytes(b'CPU ONLY')
if not os.path.samefile(sentinel,Path(spec['run_root'])/'generation/ipc/cpu_samefile_probe'):raise ValueError('Alias file identity differs')
import zmq
limit=getattr(zmq,'IPC_PATH_MAX_LEN',107);budget(proof['generated_endpoint'],min(107,limit))
context=zmq.Context();socket=context.socket(zmq.PAIR)
try:socket.bind(proof['generated_endpoint'])
finally:socket.close(linger=0);context.term()
sentinel.unlink()
proof.update(completed=True,CUDA_queries=0,model_startups=0,zmq_bind_passed=True,zmq_actual_IPC_PATH_MAX_LEN=limit,samefile_alias_file=True,CPU_alias_fixture_only=True,spec_sha256=args.spec_sha256)
output=Path(args.output)
if output.exists():raise ValueError('Never replace CPU preflight proof')
output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
