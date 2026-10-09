"""Source-only v2 failure audit and held AS64GiB screen with memory diagnostics."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

resource.setrlimit(resource.RLIMIT_AS, (200*2**20, 200*2**20))
assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert all(os.environ[k] == '1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
signal.alarm(110)
began = time.monotonic()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-native-packed-backward-resume-20261008-host-layout-'


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    assert Path(path).stat().st_size < 8*2**20
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,allow_nan=False); stream.write('\n')


old_prep_path = HERE/(PREFIX+'screen-preparation-v2.json')
old_ap_path = HERE/(PREFIX+'screen-admitted-plan-v2.json')
old_mf_path = HERE/(PREFIX+'screen-manifest-v2.json')
old_worker = HERE/(PREFIX+'worker-v2.py')
worker_path = HERE/(PREFIX+'worker-v3.py')
old, ap, mf = read(old_prep_path), read(old_ap_path), read(old_mf_path)
job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/mf['label']
receipt, failed = read(job/'receipt.json'), read(job/'worker/result.json')
assert sha(old_prep_path)=='4fad1960b3b3f860c9c13b3b1611daf0b83e3360eee3978b2b113e4773d49298'
assert sha(old_worker)=='b2869bfff5a832df687f8d01ee056098f96f30d0c3ba8ed29f89a9b6f43dbec0'
assert receipt['exit_code']==1 and receipt['reason']=='completed' and not receipt['timed_out']
assert failed['status']=='FAILED' and failed['plan_sha256']==sha(old_ap_path)
assert failed['failure'].startswith('RuntimeError: unable to mmap 23265352448 bytes from file <') and failed['failure'].endswith('Cannot allocate memory (12)')
assert failed['resources']['AS_bytes']==40*2**30 and failed['resources']['actual_VmHWM_bytes']==530989056
data_before = Path(old['derived_directory'])
assert data_before.is_dir() and not list(data_before.iterdir())
package = ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
metadata = package/'safetensors-0.8.0.dist-info/METADATA'
binary = package/'safetensors/_safetensors_rust.abi3.so'
stub = package/'safetensors/__init__.pyi'
torch_version = package/'torch/version.py'
version_node = next(n for n in ast.parse(torch_version.read_text()).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='__version__')
installed_torch_version = ast.literal_eval(version_node.value)
assert tuple(map(int,installed_torch_version.split('+')[0].split('.')[:2])) >= (2,0)
rust_path = HERE/(PREFIX+'safetensors-rust-source-v3.rs')
rust = rust_path.read_text()
assert '\nVersion: 0.8.0\n' in metadata.read_text() and 'backend: str = "mmap"' in stub.read_text()
assert 'map_copy_read_only(&file)?' in rust and '.call_method("from_file", (py_filename,), Some(&kwargs))?' in rust
assert 'let size: Py<PyAny> = buffer.len().into_pyobject(py)?.into();' in rust and 'intern!(py, "UntypedStorage")' in rust
assert b'from_file' in binary.read_bytes() and b'UntypedStorage' in binary.read_bytes()
span = old['checkpoint_identity']['stat'][2]
assert span==23265352448 and 2*span>old['budget']['AS_bytes']
assert "with safe_open(spec['path'], framework='pt', device='cpu') as reader:" in Path(old['native_source']).read_text()
evidence_paths = [old_prep_path,old_ap_path,old_mf_path,old_worker,metadata,binary,stub,torch_version,rust_path,
    HERE/(PREFIX+'safetensors-primary-source-receipt-v3.json'), HERE/(PREFIX+'full-preparation-v2.json'),
    job/'receipt.json',job/'worker/result.json',job/'log.txt',job/'launch.json',job/'job.json',job/'worker/pre-framework-startup.json']
evidence = {str(p):sha(p) for p in evidence_paths}
audit_path = HERE/(PREFIX+'screen-AS-failure-audit-result-v3.json')
write(audit_path, {'schema':'native_CPU_layout_overlapping_checkpoint_mapping_audit_v3','status':'SOURCE_SUPPORTED_AS64_SCREEN_HELD',
    'actual_failed_job':str(job),'actual_receipt':receipt,'actual_failure':failed['failure'],
    'actual_peak_RSS_bytes':failed['resources']['actual_VmHWM_bytes'],'checkpoint_mapping_span_bytes':span,
    'overlapping_mapping_bytes':2*span,'old_RLIMIT_AS_bytes':old['budget']['AS_bytes'],
    'primary_source':{'path':str(rust_path),'sha256':sha(rust_path),'url':'https://raw.githubusercontent.com/huggingface/safetensors/v0.8.0/bindings/python/src/lib.rs',
        'installed_version':'0.8.0','installed_torch_version':installed_torch_version,'Rust_mapping_line':645,'Torch_mapping_lines':[734,746],'scope':'Version-matched upstream source, installed metadata/stub and binary token evidence; not a reproduced installed stack.'},
    'cause':'The native default-mmap Torch route first maps the entire checkpoint in Rust, then calls Torch UntypedStorage.from_file with buffer.len() while the Rust buffer remains in scope. Two overlapping mapping spans alone exceed40GiB before runtime allocations; the actual v2 Torch mmap error is consistent with this obstruction.',
    'limits':'No v2 VmSize/map sample or stack was retained, so the exact live allocation envelope and64GiB sufficiency remain unresolved. No completed native layout bytes or arithmetic/quality qualification exist.',
    'cost_decision':{'root_approved_conditional_AS64_after_source_supported_cause':True,'AS_before_bytes':40*2**30,'AS_after_bytes':64*2**30,
        'RSS_cap_bytes_unchanged':8*2**30,'CPU_threads_unchanged':4,'math_threads_unchanged':4,'worker_seconds_unchanged':270,
        'queue_seconds_unchanged':300,'disk_bytes_unchanged':2**30,'GPUs_unchanged':[],
        'on_failure':'Preserve diagnostics and stop; no automatic allowance, lifetime, gate or workload changes.'},
    'source_sha256':evidence,'frozen_v1_v2_and_empty_data_preserved':True})

helper = '''def memory_envelope(output, index, phase, checkpoint, **context):
    """Read-only process VM/map witness outside the timed ABBA body."""
    values = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.split(':',1)[0] in ('VmSize','VmRSS','VmHWM','VmPeak'):
            key, value, unit = line.split(); cache.require(unit == 'kB', 'Linux status byte unit')
            values[key[:-1]+'_bytes'] = int(value)*1024
    maps = Path('/proc/self/maps').read_text()
    entries = [line.split(None,5) for line in maps.splitlines()]
    spans = [(int(row[0].split('-')[1],16)-int(row[0].split('-')[0],16),row) for row in entries]
    stem = 'memory-envelope-'+str(index)+'-'+phase
    map_path = output/(stem+'.maps.txt')
    with map_path.open('x') as stream: stream.write(maps)
    record = {'schema':'read_only_CPU_process_memory_envelope_v3','phase':phase,'context':context,
        'proc_status':values,'proc_maps_entries':len(entries),'proc_maps_virtual_span_bytes':sum(size for size,row in spans),
        'checkpoint_mappings':[{'span_bytes':size,'native_map_fields':row} for size,row in spans if len(row)==6 and row[5]==checkpoint],
        'maps_artifact':{'path':str(map_path),'sha256':cache.sha(map_path)},'actual_RLIMIT_AS':list(resource.getrlimit(resource.RLIMIT_AS))}
    path = output/(stem+'.json'); write(path,record)
    return {'path':str(path),'sha256':cache.sha(path)}


'''
routes = [
    ("phase + '-preparation-v2.json'","phase + '-preparation-v3.json'"),
    ("phase + '-admitted-plan-v2.json'","phase + '-admitted-plan-v3.json'"),
    ('def admission(path, phase):',helper+'def admission(path, phase):'),
    ('    native = None\n    try:\n        import torch','    native = None\n    envelopes = []\n    try:\n        envelopes.append(memory_envelope(args.output,len(envelopes),"before-framework",plan["checkpoint_identity"]["path"]))\n        import torch'),
    ('        torch.set_num_interop_threads(1)\n','        torch.set_num_interop_threads(1)\n        envelopes.append(memory_envelope(args.output,len(envelopes),"after-framework-imports",plan["checkpoint_identity"]["path"]))\n'),
    ('                pair = original_layout(native_spec_for(layer, group))','                envelopes.append(memory_envelope(args.output,len(envelopes),"before-native-safe-open",checkpoint["path"],layer=layer,group_index=index))\n                pair = original_layout(native_spec_for(layer, group))'),
    ("        result['failure'] = type(error).__name__ + ': ' + str(error)","        result['failure'] = type(error).__name__ + ': ' + str(error)\n        import traceback\n        result['failure_traceback'] = traceback.format_exc()\n        envelopes.append(memory_envelope(args.output,len(envelopes),\"exception\",plan[\"checkpoint_identity\"][\"path\"]))"),
    ("    result.update(resources={'CPU_affinity':", "    result['memory_envelopes'] = envelopes\n    result.update(resources={'CPU_affinity':"),
]
original = old_worker.read_text(); changed = original
for before,after in routes:
    assert changed.count(before)==1 and after not in changed
    changed = changed.replace(before,after)
inverse = changed
for before,after in reversed(routes):
    assert inverse.count(after)==1
    inverse = inverse.replace(after,before)
assert inverse==original and ast.dump(ast.parse(inverse))==ast.dump(ast.parse(original))
with worker_path.open('x') as stream: stream.write(changed)
module_spec = importlib.util.spec_from_file_location('native_layout_v3_default_off_source_proof',worker_path)
worker = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(worker)
capture = io.StringIO()
with contextlib.redirect_stdout(capture): worker.main()
assert json.loads(capture.getvalue())=={'status':'DEFAULT_OFF','GPU_calls':0,'framework_imports':0}
assert not any(name.startswith(('torch','numpy','triton','safetensors')) for name in sys.modules)

prep = copy.deepcopy(old)
prep['schema'] = 'held_native_original_CPU_layout_screen_preparation_v3'
prep['budget']['AS_bytes'] = 64*2**30
prep['external_monitor_required'] = old['external_monitor_required'].replace('AS40GiB','AS64GiB')
prep['virtual_address_cost_decision'] = {'path':str(audit_path),'sha256':sha(audit_path)}
prep['memory_envelope_contract'] = {'schema':'read_only_CPU_process_memory_envelope_v3',
    'phases':['before-framework','after-framework-imports','before-native-safe-open','exception'],
    'fields':'Actual VmSize/VmPeak/VmRSS/VmHWM and original raw proc maps with checkpoint ranges; exception keeps native traceback.',
    'purpose':'Separate virtual mappings from physical RSS and preserve the first failed allocation envelope; no native routine or timed ABBA edits.'}
label = 'sft31_native_CPU_layout_mapping_screen_resume_20261008_v3'
result_path = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'worker/result.json'
prep['expected_result'] = prep['expected_subset_result'] = str(result_path)
prep['derived_directory'] = str(data_before.with_name(data_before.name[:-1]+'3'))
assert not Path(prep['derived_directory']).exists() and not result_path.parent.parent.exists()
prep['queue_template']['label'] = label
prep['queue_template']['command'] = [x.replace(str(old_worker),str(worker_path)).replace('screen-admitted-plan-v2.json','screen-admitted-plan-v3.json') for x in old['queue_template']['command']]
prep['source_sha256'] = {**ap['source_sha256'],**evidence,str(worker_path):sha(worker_path),str(audit_path):sha(audit_path),str(Path(__file__)):sha(__file__)}
allowed = {'schema','budget','external_monitor_required','expected_result','expected_subset_result','derived_directory','queue_template','source_sha256','virtual_address_cost_decision','memory_envelope_contract'}
assert {k:v for k,v in prep.items() if k not in allowed}=={k:v for k,v in old.items() if k not in allowed}
assert {k:v for k,v in prep['budget'].items() if k!='AS_bytes'}=={k:v for k,v in old['budget'].items() if k!='AS_bytes'}
assert {k:v for k,v in prep['queue_template'].items() if k not in ('label','command')}=={k:v for k,v in old['queue_template'].items() if k not in ('label','command')}
assert all(sha(p)==d for p,d in prep['source_sha256'].items())
assert all(prep['source_sha256'].get(p)==d for p,d in ap['source_sha256'].items())
rss = int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024
assert rss<=128*2**20
proof_path = HERE/(PREFIX+'screen-source-proof-result-v3.json')
write(proof_path, {'status':'PASS','schema':'native_CPU_layout_v3_namespace_diagnostic_exact_inverse_source_proof',
    'checks':['Actual v2 mapping failure and empty immutable data directory retained','Version-matched Rust and installed binary/metadata default-mmap route source-bound',
        'Two simultaneous whole-checkpoint mapping spans alone exceed40GiB','Worker exact inverse and AST recover frozen v2',
        'Read-only VM/map/traceback diagnostics outside timed ABBA; native arithmetic unchanged','Actual default-off imports no framework',
        'Only AS40to64GiB, fresh paths and diagnostic metadata differ','RSS8GiB/CPU4/math4/270-300/disk1GiB/GPU[] unchanged',
        'All original source/admission/explicit data-policy and actual failure pins retained and current','Subset byte/layout/lifetime/ABBA and full-build gates unchanged'],
    'worker_source_seams':routes,'source_sha256':prep['source_sha256'],
    'resources':{'CPU':47,'threads':1,'AS_bytes':200*2**20,'actual_VmHWM_bytes':rss,'seconds':time.monotonic()-began,'framework_imports':0,'GPU_calls':0},
    'actual_mapping_or_quality_qualification':False})
prep['source_sha256'][str(proof_path)] = sha(proof_path)
prep_path = HERE/(PREFIX+'screen-preparation-v3.json'); write(prep_path,prep)
mp = HERE/(PREFIX+'screen-manifest-preparation-v3.json')
write(mp, {'schema':'held_CPU_native_layout_manifest_v3','default_off':True,'dispatch_allowed':False,
    'preparation':{'path':str(prep_path),'sha256':sha(prep_path)},'prospective_manifest':prep['queue_template'],'manifest_admission':prep['manifest_admission']})
freeze = HERE/(PREFIX+'screen-source-freeze-v3.json')
write(freeze, {'status':'HELD','source_sha256':{str(p):sha(p) for p in (worker_path,prep_path,mp,proof_path,audit_path,Path(__file__))},
    'root_dispatch_only':True,'no_heavy_build_or_framework_GPU_calls':True})
signal.alarm(0)
print(json.dumps({'status':'HELD','preparation':str(prep_path),'preparation_sha256':sha(prep_path),'worker_sha256':sha(worker_path),
    'manifest_preparation_sha256':sha(mp),'proof_sha256':sha(proof_path),'failure_audit_sha256':sha(audit_path),'freeze_sha256':sha(freeze),
    'sources':len(prep['source_sha256']),'resources':{'actual_VmHWM_bytes':rss,'seconds':time.monotonic()-began}}))
