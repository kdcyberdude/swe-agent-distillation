"""Private namespace recovery and bounded owned HTTP readiness before one POST."""
import ast
import hashlib
from pathlib import Path
from types import ModuleType
import time
import urllib.error

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
PREFIX='grpo31-original-M1-compiler-ready-recovery-resume-20261011-'
PRIOR=H/'grpo31-original-M1-runtime-next-resume-20261011-runtime-v1.py'
raw=PRIOR.read_bytes()
if len(raw)!=15062 or hashlib.sha256(raw).hexdigest()!='3aef4b82884a9a79496b3176f154d529a0a4aa64a557d2a06df486a3fe50743a':raise ValueError('Frozen request/runtime source')
tree=ast.parse(raw);entry=tree.body.pop()
if not (isinstance(entry,ast.If) and ast.unparse(entry.test)=="__name__ == '__main__'"):raise ValueError('Original final runtime entry')
exec(compile(tree,str(PRIOR),'exec'),globals())
_request_and_capture=request_and_capture
CORE=H/(PREFIX+'core-v1.py');CORE_SHA='29a56676bc4c68d589e4ca36225e0b6867a9371238fbbf59ec174d69ce194c1e'

def capture_core():
    raw=CORE.read_bytes();require(hashlib.sha256(raw).hexdigest()==CORE_SHA,'Frozen compiler namespace provider')
    module=ModuleType('_private_M1_recovered_core');module.__file__=str(CORE)
    exec(compile(raw,str(CORE),'exec'),module.__dict__);return module

def wait_HTTP_ready(manifest,owner,owner_gate,deadline):
    require(callable(owner_gate) and type(deadline) in (int,float),'Bounded original owner/readiness collaborator')
    expected={key:owner[key] for key in ('pid','start_ticks','boot_id','invocation_id','cgroup')}
    model=manifest['actor_argv'][manifest['actor_argv'].index('--served-model-name')+1]
    url='http://127.0.0.1:'+str(manifest['resource_request']['ports'][0])+'/v1/models'
    received=0;attempts=0
    while time.monotonic()<deadline:
        live=owner_gate();require({key:live[key] for key in expected}==expected,'Same original owned unit through HTTP readiness')
        attempts+=1;require(attempts<=270,'Bounded readiness GET count')
        try:
            with urllib.request.urlopen(urllib.request.Request(url,method='GET'),timeout=min(1,max(.001,deadline-time.monotonic()))) as response:
                require(response.status==200,'Native model readiness status')
                raw=response.read(65537)
            received+=len(raw);require(len(raw)<=65536 and received<=2**20,'Bounded readiness metadata')
            row=json.loads(raw)
            require(type(row) is dict and type(row.get('data')) is list
                and len(row['data'])==1 and type(row['data'][0]) is dict
                and row['data'][0].get('id')==model,'Exact native served model readiness descriptor')
            live=owner_gate();require({key:live[key] for key in expected}==expected,'Owned unit still current before single original POST')
            return dict(schema='grpo31_original_M1_owned_HTTP_readiness_v1',GET_attempts=attempts,metadata_bytes=received,
                model=model,owner_identity=expected,ready=True,POST_attempts=0)
        except (urllib.error.URLError,TimeoutError,ConnectionError):
            time.sleep(min(1,max(0,deadline-time.monotonic())))
    raise TimeoutError('Owned native HTTP readiness deadline; no original POST attempted')

def request_and_capture(assembly,ops,owner,witness_row,witness_ref,manifest,out,*,owner_gate,ready_deadline):
    ready=wait_HTTP_ready(manifest,owner,owner_gate,ready_deadline)
    # Original body/native2048 request helper is called once, unchanged; never retried.
    result=_request_and_capture(assembly,ops,owner,witness_row,witness_ref,manifest,out)
    result['HTTP_readiness']=ready
    return result

if __name__=='__main__':print('DEFAULT_OFF: fresh original root authority/owner/ready deadline required')
