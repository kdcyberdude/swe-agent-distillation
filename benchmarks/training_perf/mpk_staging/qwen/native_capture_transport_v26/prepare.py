"""Versioned transport-only child; no container/GPU/queue execution."""
import hashlib,json,shutil,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');OLD=ART/'qwen_native_capture_candidate_v22';NEW=ART/'qwen_native_capture_candidate_v26'
OLD_SHA='3966a13acbec71652d6d5e82f304f0ac89877919ea64fd0f00d702c583350914'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,row):p.write_text(json.dumps(row,indent=2)+'\n')
def prepare():
 if sha(OLD/'spec.json')!=OLD_SHA:raise ValueError('Queued V22 spec changed')
 old=json.loads((OLD/'spec.json').read_text())
 for path,digest in old['source_sha256'].items():
  if sha(path)!=digest:raise ValueError('Queued V22 source changed')
 if NEW.exists():raise ValueError('Never replace candidate')
 shutil.copytree(OLD,NEW)
 shutil.copyfile(HERE/'transport.py',NEW/'transport.py')
 native=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/vllm/utils/network_utils.py');shutil.copyfile(native,NEW/'native_network_utils_reference.py')
 controller=NEW/'controller.py';text=controller.read_text()
 text=text.replace(" return s,data\n", " from transport import validate_spec\n validate_spec(s)\n return s,data\n")
 old=" root=Path(s['run_root']);out=root/'generation';out.mkdir(exist_ok=False);ipc=out/'ipc';ipc.mkdir()"
 new=" root=Path(s['run_root'])\n from transport import verify_alias,IPC_BASE\n transport_proof=verify_alias(s)\n out=root/'generation';out.mkdir(exist_ok=False);ipc=Path(IPC_BASE);ipc.mkdir()\n if not os.path.samefile(ipc,out/'ipc'):raise ValueError('IPC alias escaped actual artifact directory')\n transport_proof['samefile_ipc_and_artifact_ipc']=True;write(out/'transport_proof.json',transport_proof)"
 if text.count(old)!=1:raise ValueError('Actual V22 worker transport boundary changed')
 text=text.replace(old,new);controller.write_text(text)
 def move(v):
  if isinstance(v,str):return v.replace(str(OLD),str(NEW)).replace('native_postconv_capture_v22','native_postconv_capture_v26').replace('20261017-v22','20261017-v26').replace('qwen-native-mtp5-v22','qwen-native-mtp5-v26')
  if isinstance(v,list):return [move(x) for x in v]
  if isinstance(v,dict):return {move(k):move(x) for k,x in v.items()}
  return v
 spec=move(json.loads((OLD/'spec.json').read_text()));spec['mounts'].append({'source':spec['run_root'],'target':'/out','readonly':False})
 spec['transport']={'alias':'/out','ipc_base':'/out/generation/ipc','max_ipc_path_bytes':107,'reference_source_path':str(NEW/'native_network_utils_reference.py'),'image_source_path':'/usr/local/lib/python3.12/dist-packages/vllm/utils/network_utils.py','network_utils_sha256':sha(native)}
 for path in list(spec['source_sha256']):spec['source_sha256'][path]=sha(path)
 for name in ('transport.py','native_network_utils_reference.py'):spec['source_sha256'][str(NEW/name)]=sha(NEW/name)
 write(NEW/'spec.json',spec)
 import sys;sys.path.insert(0,str(NEW));info=importlib.util.spec_from_file_location('V26_controller_CPU',controller);module=importlib.util.module_from_spec(info);info.loader.exec_module(module);module.read_spec(NEW/'spec.json',sha(NEW/'spec.json'))
 write(NEW/'unadmitted_command_v26.json',{'GPU_admitted':False,'GPU_executed':False,'command':module.command(spec,NEW/'spec.json',sha(NEW/'spec.json'))})
 return spec
if __name__=='__main__':prepare()
