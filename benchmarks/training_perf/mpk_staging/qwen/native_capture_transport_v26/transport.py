"""CPU-only short IPC alias contract; no CUDA/model imports."""
import ast,hashlib,json,os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
IPC_BASE='/out/generation/ipc';MAX_IPC_BYTES=107

def budget(address,limit=MAX_IPC_BYTES):
 if not address.startswith('ipc://'):raise ValueError('Native IPC endpoint required')
 payload=address[len('ipc://'):]
 if '\0' in payload or len(os.fsencode(payload))>limit:raise ValueError('Generated native IPC pathname exceeds UNIX byte budget')
 return len(os.fsencode(payload))
def generated(source,base=IPC_BASE,uuid_factory=uuid4):
 tree=ast.parse(source)
 function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_open_zmq_ipc_path')
 ns={'envs':SimpleNamespace(VLLM_RPC_BASE_PATH=base),'uuid4':uuid_factory}
 exec(compile(ast.Module(body=[function],type_ignores=[]),'pinned_native_network_utils.py','exec'),ns)
 return ns['get_open_zmq_ipc_path']()
def validate_spec(spec):
 t=spec['transport']
 if t['alias']!='/out' or t['ipc_base']!=IPC_BASE or t['max_ipc_path_bytes']!=107:raise ValueError('Exact bounded artifact alias required')
 root=spec['run_root'];matches=[m for m in spec['mounts'] if m['target'] in (root,'/out')]
 if len(matches)!=2 or any(m['source']!=root or m['readonly'] for m in matches) or {m['target'] for m in matches}!={root,'/out'}:raise ValueError('Both aliases must bind SAME writable artifact runroot')
 source=Path(t['reference_source_path']).read_bytes()
 if hashlib.sha256(source).hexdigest()!=t['network_utils_sha256']:raise ValueError('Native transport source changed')
 address=generated(source.decode());size=budget(address)
 return {'generated_endpoint':address,'pathname_bytes':size,'max_pathname_bytes':107,'longest_environment_prefix_bytes':max(len(os.fsencode(IPC_BASE)),len(os.fsencode(IPC_BASE))),'TMPDIR':IPC_BASE,'VLLM_RPC_BASE_PATH':IPC_BASE,'source_sha256':t['network_utils_sha256']}
def verify_alias(spec):
 result=validate_spec(spec)
 native=Path(spec['transport']['image_source_path']).read_bytes()
 if hashlib.sha256(native).hexdigest()!=spec['transport']['network_utils_sha256']:raise ValueError('Actual image native IPC generator source changed')
 if not os.path.samefile('/out',spec['run_root']):raise ValueError('Short alias is not the same actual artifact disk directory')
 result['samefile_out_and_artifact_runroot']=True
 result['generated_endpoint']=generated(native.decode());budget(result['generated_endpoint'])
 return result
