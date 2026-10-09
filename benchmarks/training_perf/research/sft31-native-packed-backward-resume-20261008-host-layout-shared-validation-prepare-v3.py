"""Held one-CPU validation packet for the actual immutable FULL240 build."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import sys
import time

resource.setrlimit(resource.RLIMIT_AS,(200*2**20,200*2**20))
assert os.sched_getaffinity(0)=={47} and os.environ['CUDA_VISIBLE_DEVICES']==''
began=time.monotonic();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='sft31-native-packed-backward-resume-20261008-host-layout-'
worker=HERE/(PREFIX+'shared-validation-v3.py')
spec=importlib.util.spec_from_file_location('held_shared_layout_validation_source_only',worker)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
sha=module.cache.sha;read=module.cache.read;write=module.write
ref=lambda path:{'path':str(path),'sha256':sha(path)}
full=HERE/(PREFIX+'full-admitted-plan-v3.json');ap=read(full)
producer={'admitted_plan':ref(full),'manifest':ref(HERE/(PREFIX+'full-manifest-v3.json')),
    'receipt':ref(Path(ap['expected_result']).parent.parent/'receipt.json'),'result':ref(Path(ap['expected_result'])),
    'data_manifest':{'path':str(Path(ap['derived_directory'])/'manifest.json'),'sha256':'52963c4e28709b12afc53ca58f527d178354545dd85610b7074a124e06a672df'}}
assert producer['result']['sha256']=='590258f8d6f3e51d84ea295b6f3186f626e168e79fcbefc3691e352e46a7c2e3'
module.producer_gate({'producer':producer,'derived_data_policy':ap['derived_data_policy']})
output=io.StringIO()
with contextlib.redirect_stdout(output):module.main()
assert json.loads(output.getvalue())=={'status':'DEFAULT_OFF','GPU_calls':0,'framework_imports':0}
assert not any(name.startswith(('torch','safetensors','numpy','triton')) for name in sys.modules)
sources={**ap['source_sha256'],**{pin['path']:pin['sha256'] for pin in producer.values()},str(worker):sha(worker),str(Path(__file__)):sha(__file__)}
assert all(sha(path)==digest for path,digest in sources.items())
peak=int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:')))*1024;assert peak<=128*2**20
proof=HERE/(PREFIX+'shared-validation-source-proof-v3.json')
write(proof,{'status':'PASS','schema':'FULL240_shared_validation_prospective_source_CPU_proof_v3',
    'checks':['Actual CLOSED0 full240 producer/manifest/data-policy pins','Default-off imports no numerical framework',
        'One original complete validate_data scan before exclusive GPU pair','Derived files remain immutable model data and are not source archives',
        'Actual CPU queue/archive/source/resource gates required before future validation'],'parent_validation_run':False,
    'resources':{'CPU':47,'math_threads':1,'RLIMIT_AS_bytes':200*2**20,'actual_VmHWM_bytes':peak,'seconds':time.monotonic()-began,'GPU_framework_calls':0}})
sources[str(proof)]=sha(proof)
queue={'label':module.JOB.name,'kind':'cpu','gpus':[],'cpu_threads':1,'worker_threads':1,'max_ram_gib':2,'timeout_seconds':120,
    'max_gpu_memory_mib':{},'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--run','--plan',str(module.ADMITTED),'--output','{output}'],
    'source_sha256':{},'environment':{},'diagnostic_timing':True,'default_off':True,'dispatch_allowed':True,
    'decision':'Hash all complete immutable FULL240 layer artifacts once on CPU before both exclusive GPU arms; preserve original producer/stat/header/full-byte/data-policy gates.'}
prep={'schema':'held_FULL240_shared_parent_validation_preparation_v3','default_off':True,'dispatch_allowed':False,
    'source_sha256':sources,'producer':producer,'derived_data_policy':ap['derived_data_policy'],'queue_template':queue,
    'budget':{'CPU_threads':1,'math_threads':1,'host_RAM_bytes':2*2**30,'AS_bytes':2*2**30,'worker_seconds':110,'external_seconds':120},
    'CPU_source_proof':ref(proof),'expected_result':str(module.JOB/'worker/result.json'),
    'cost_decision':'One streaming16.54GB derived-data scan, bounded120s/oneCPU/2GiB; no Torch/GPU. Cheaper stat-only evidence cannot independently establish the current complete payload before the storage integration screen.',
    'root_changes_allowed':['default_off true->false','dispatch_allowed false->true','root_source_admission path+SHA','source_sha256=prep sources+ownprep+rootreview'],
    'external_monitor_required':'Root retains launch/exit/timeout and actual process-group RSS<=2GiB; no dispatch during the exclusive timed pair.'}
write(module.PREP,prep)
manifest=HERE/(PREFIX+'shared-validation-manifest-preparation-v3.json')
write(manifest,{'status':'HELD','default_off':True,'dispatch_allowed':False,'preparation':ref(module.PREP),'prospective_manifest':queue,
    'root_manifest_changes':['default_off true->false','source_sha256=admitted plan sources+own admitted plan']})
print(json.dumps({'status':'HELD','preparation':ref(module.PREP),'manifest_preparation':ref(manifest),'source_proof':ref(proof),'actual_VmHWM_bytes':peak,'seconds':time.monotonic()-began}))
