"""Validate a frozen candidate's exact mounts and schemas without GPU/model imports."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('retain previous preflight; choose a new output')
    spec=json.loads(args.spec.read_text());digest=hashlib.sha256(args.spec.read_bytes()).hexdigest()
    cmd=['docker','run','--rm','--runtime','runc','--network','none','--cpuset-cpus','31',
         '--cpus','1','--memory','2g','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void',
         '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH='+':'.join(spec['python_paths'])]
    bundle=Path(spec['bundle']);mounts={str(bundle):(str(bundle),True)}
    for entry in spec['readonly_mounts']:
        p=Path(entry['source'] if isinstance(entry,dict) else entry).resolve()
        target=entry['target'] if isinstance(entry,dict) else str(p)
        mounts[str(p)]=(target,True)
    for p,(target,_) in mounts.items():
        cmd+=['--mount',f'type=bind,source={p},target={target},readonly']
    code='import json,pathlib,sys; from gates import read_spec; from runtime_factory_v1.factory import validate_spec; p=pathlib.Path(sys.argv[1]); s,data,ref=read_spec(p,sys.argv[2]); env={"ADK_MPK_ADMITTED":s["queue_label"],"CUDA_VISIBLE_DEVICES":s["GPU_uuid"]}; [validate_spec(s[k],s["source_sha256"][s[k]],environ=env) for k in ("factory_spec_path","numerical_factory_spec_path")]; assert "torch" not in sys.modules and "vllm" not in sys.modules and "mirage" not in sys.modules; print(json.dumps({"passed":True,"source_pins":len(s["source_sha256"]),"reference_control_tokens":len(ref["token_ids"]),"actual_inputs":len(data["requests"]),"GPU_calls":0,"model_imports":0,"admission_marker_set":False}))'
    cmd+=['--entrypoint','/usr/bin/timeout',spec['image_id'],'45s','/usr/bin/python3','-c',code,str(args.spec),digest]
    start=time.monotonic();result=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
    receipt={'command':cmd,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr,
             'wall_seconds':time.monotonic()-start,'spec_sha256':digest,'GPU_jobs':0,'model_startups':0}
    args.output.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='command'}))
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
