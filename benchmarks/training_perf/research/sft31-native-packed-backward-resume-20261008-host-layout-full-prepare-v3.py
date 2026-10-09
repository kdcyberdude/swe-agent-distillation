"""Held full240 build using the unchanged qualified v3 subset worker."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

resource.setrlimit(resource.RLIMIT_AS,(200*2**20,200*2**20)); signal.alarm(110)
assert os.sched_getaffinity(0)=={47} and os.environ['CUDA_VISIBLE_DEVICES']==''
assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
began=time.monotonic()
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-native-packed-backward-resume-20261008-host-layout-'


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    assert Path(path).stat().st_size<8*2**20
    return json.loads(Path(path).read_text())


def ref(path): return {'path':str(path),'sha256':sha(path)}


def write(path,value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


old_path=HERE/(PREFIX+'full-preparation-v2.json');old=read(old_path)
screen_path=HERE/(PREFIX+'screen-preparation-v3.json');screen=read(screen_path)
screen_ap=HERE/(PREFIX+'screen-admitted-plan-v3.json');ap=read(screen_ap)
worker=HERE/(PREFIX+'worker-v3.py')
assert sha(worker)=='7082c5b663c6696be6f18cdf0a2a520a10fff91d309c66557c9a36509661ea15'
subset=Path(screen['expected_result']);actual=read(subset)
assert sha(subset)=='c9e5a7e316ea666d69f473a46d316e14964ec1a794453220ff0101c232a989a6'
assert actual['status']=='CPU_LAYOUT_SUBSET_BYTES_MAPPING_AND_ABBA_ASSESSED' and actual['next_full_build_decision']=='MERITED'
assert actual['all_native_layout_bytes_shapes_strides_exact'] is True and actual['mapping_and_exception_gates_passed'] is True
native=Path(old['native_source']);text=native.read_text()
assert '_CPU_SAFE_READERS' not in text
assert "with safe_open(spec['path'], framework='pt', device='cpu') as reader:" in text and 'del arrays' in text and 'del q_cpu, s_cpu' in text
assert '_CPU_INPUT_LAYOUT_CACHE.clear()' in text and 'CPU_LIMIT_BYTES = 306561024' in text
rust=HERE/(PREFIX+'safetensors-rust-source-v3.rs');rust_text=rust.read_text()
assert 'pub fn __exit__' in rust_text and 'self.inner = None;' in rust_text
audit=HERE/(PREFIX+'full-reader-lifetime-audit-result-v3.json')
write(audit, {'schema':'native_CPU_full240_local_reader_lifetime_source_audit_v3','status':'UNCHANGED_NATIVE_FULL_BUILD_HELD',
    'native_source':ref(native),'safetensors_version_source':ref(rust),'actual_qualified_subset':ref(subset),
    'reader_lifetime':'No persistent _CPU_SAFE_READERS exists in the pinned native adapter. safe_open is a local context; exit drops its inner owner. Arrays hold mapped tensor storage until cat copies their values, then del arrays releases aliases; contiguous transposes and cache entries are copied one-layer layouts.',
    'original_clear_scope':'clear_native_marlin_caches clears native copied CPU/GPU caches. It has no persistent reader to close. Per-layer original clear is unnecessary on this source route and is not added.',
    'bounded_native_copied_layer_bytes':306561024,'physical_RSS_limit_bytes_unchanged':8*2**30,
    'actual_subset_RSS_bytes':actual['resources']['actual_VmHWM_bytes'],
    'source_line_correction_for_frozen_screen_audit':{'Rust_mapping':684,'Torch_nbytes':780,'Torch_storage_class':783,'Torch_from_file':793,'safe_open_exit':[1502,1503],
        'reason':'References now follow the retained raw source SHA; cached web rendering had different line offsets. Semantic guards and mapping conclusion are unchanged.'},
    'limits':'Full60-layer allocator/RSS/time/disk behavior remains an actual externally monitored build gate. No full240 bytes or training improvement claimed.',
    'no_framework_GPU_Docker_calls':True})
prep=copy.deepcopy(old)
prep['schema']='held_native_original_CPU_layout_full_preparation_v3'
prep['budget']['AS_bytes']=64*2**30
prep['external_monitor_required']=old['external_monitor_required'].replace('AS40GiB','AS64GiB')
prep['virtual_address_cost_decision']=screen['virtual_address_cost_decision']
prep['memory_envelope_contract']=screen['memory_envelope_contract']
prep['reader_lifetime_audit']=ref(audit)
prep['expected_subset_result']=str(subset);prep['subset_gate']=None
label='sft31_native_CPU_layout_full_build_resume_20261008_v3'
prep['expected_result']=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker/result.json')
prep['derived_directory']=str(Path(old['derived_directory']).with_name(Path(old['derived_directory']).name[:-1]+'3'))
assert not Path(prep['derived_directory']).exists() and not Path(prep['expected_result']).parent.parent.exists()
prep['queue_template']['label']=label
prep['queue_template']['command']=[x.replace('host-layout-worker-v2.py','host-layout-worker-v3.py').replace('full-admitted-plan-v2.json','full-admitted-plan-v3.json') for x in old['queue_template']['command']]
prep['source_sha256']={**old['source_sha256'],**ap['source_sha256'],str(old_path):sha(old_path),str(screen_ap):sha(screen_ap),str(subset):sha(subset),str(audit):sha(audit),str(Path(__file__)):sha(__file__)}
allowed={'schema','budget','external_monitor_required','expected_result','expected_subset_result','derived_directory','queue_template','source_sha256','virtual_address_cost_decision','memory_envelope_contract','reader_lifetime_audit'}
assert {k:v for k,v in prep.items() if k not in allowed}=={k:v for k,v in old.items() if k not in allowed}
assert {k:v for k,v in prep['budget'].items() if k!='AS_bytes'}=={k:v for k,v in old['budget'].items() if k!='AS_bytes'}
assert prep['layers']==list(range(60)) and prep['budget']['host_RAM_bytes']==8*2**30 and prep['budget']['disk_bytes']==64*2**30
assert prep['budget']['worker_seconds']==570 and prep['queue_template']['timeout_seconds']==600
assert {k:v for k,v in prep['queue_template'].items() if k not in ('label','command')}=={k:v for k,v in old['queue_template'].items() if k not in ('label','command')}
assert all(sha(path)==digest for path,digest in prep['source_sha256'].items())
peak=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
assert peak<=128*2**20
proof=HERE/(PREFIX+'full-source-proof-result-v3.json')
write(proof,{'status':'PASS','schema':'native_full240_v3_unchanged_worker_and_contract_CPU_source_proof',
    'worker':ref(worker),'actual_subset_source_gate':ref(subset),'subset_admission_still_required':True,
    'checks':['Exact frozen qualified worker3 reused without new per-layer clears or arithmetic','Source proves local reader and copied one-layer native cache',
        'Original full240 layers and exact byte/shape/stride/file/data-policy gates preserved','AS64GiB aligned; RSS8GiB/CPU4/math4/570-600/disk64GiB/GPU[] unchanged',
        'Full admission still requires actual exact MERITED subset result plus new root source/data-policy review','Fresh full3 paths and unchanged default-off template',
        'All retained source/admission/actual subset pins current; no full23GB hash repeated'],
    'resources':{'CPU':47,'math_threads':1,'RLIMIT_AS_bytes':200*2**20,'actual_VmHWM_bytes':peak,'wall_seconds':time.monotonic()-began,'framework_GPU_Docker_calls':0},
    'full240_or_training_qualification':False})
prep['source_sha256'][str(proof)]=sha(proof)
path=HERE/(PREFIX+'full-preparation-v3.json');write(path,prep)
mf=HERE/(PREFIX+'full-manifest-preparation-v3.json')
write(mf,{'schema':'held_CPU_native_layout_full_manifest_v3','default_off':True,'dispatch_allowed':False,'preparation':ref(path),
    'prospective_manifest':prep['queue_template'],'manifest_admission':prep['manifest_admission']})
freeze=HERE/(PREFIX+'full-source-freeze-v3.json')
write(freeze,{'status':'HELD','source_sha256':{str(p):sha(p) for p in (worker,path,mf,proof,audit,Path(__file__))},'root_dispatch_only':True})
signal.alarm(0)
print(json.dumps({'status':'HELD','full_preparation':ref(path),'manifest_preparation':ref(mf),'source_proof':ref(proof),'reader_audit':ref(audit),'freeze':ref(freeze),'CPU_VmHWM_bytes':peak,'wall_seconds':time.monotonic()-began}))
