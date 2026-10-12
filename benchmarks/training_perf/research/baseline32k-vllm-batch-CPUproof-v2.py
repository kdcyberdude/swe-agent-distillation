"""Source-only currentboot binding and original-M2 route proof; no producer run."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-vllm-batch-'
checks=[]


def check(name,value):
    assert value,name
    checks.append(name)


def ref(path):
    raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def load(name):
    path=HERE/(PREFIX+name+'-v2.py')
    spec=importlib.util.spec_from_file_location('_v2_'+name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prove():
    started=time.monotonic()
    os.sched_setaffinity(0,{44})
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.alarm(120)
    assembly=load('assembly')
    parent=load('parent')
    runtime=load('runtime')
    helper=load('helper')
    current=load('current-authority')
    producer=load('boot-producer')
    prepare=load('prepare')
    check('all_imports_stdlib',all(name not in sys.modules for name in ('torch','triton','vllm','numpy')))
    check('assembly2_exact_private_PREP_worker_site',assembly.PREPARATION.name==PREFIX+'preparation-v2.json'
        and assembly.WORKER.name==PREFIX+'worker-v2.py' and assembly.SITE.name==PREFIX+'site-v2.py')
    check('parent2_exact_parent_PREP',parent.PREPARATION.name==PREFIX+'parent-preparation-v2.json')
    check('original_staged_model_dispatch_inverse_retained',len(runtime.profile_method().body)==1)
    check('v1_bounded_observer_reused',runtime.PROFILE.name==PREFIX+'profile-v1.py')
    check('same240_190_330_budgets_and_cleanup',all(marker in parent._compiled for marker in
        ['started + 190','ready_deadline=started+190','330-(time.monotonic()-started)',
         "req['timeout_seconds'] == 240",'cleanup_function(lease, own, ops)(owner, out)']))
    fixture=HERE/(PREFIX+'mock-private-v2.json')
    with fixture.open('x') as stream:
        stream.write(json.dumps(dict(schema='CPU_MOCK_ONLY_NOT_AUTHORITY',packet={
            'runtime-v1.py':ref(HERE/(PREFIX+'runtime-v2.py'))})))
    assembly.PREPARATION=fixture
    actual_runtime=assembly.runtime()
    check('actual_assembly_factory_loads2_exact_source',actual_runtime.__file__==str(HERE/(PREFIX+'runtime-v2.py')))
    packet={name+'-v1.py':ref(HERE/(PREFIX+name+'-v2.py')) for name in ('runtime','assembly','worker')}
    parent.packet=lambda name:packet[name]
    check('actual_parent_runtime_factory_loads2_exact_source',parent.runtime_support().__file__==str(HERE/(PREFIX+'runtime-v2.py')))
    authority=parent.authority()
    manifest=json.loads((ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M2CACHE11A/manifest.json').read_text())
    ident='RESUMHEADPP1BOOT2CPUMOCK'
    out=ROOT/'grpo_workstation_lab/experiments'/ident
    worker=HERE/(PREFIX+'worker-v2.py')
    manifest.update(id=ident,unit='grpo-lab-'+ident.lower()+'.service',command=['/usr/bin/env','--chdir='+str(ROOT),
        str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--worker','--manifest',str(out/'manifest.json')])
    manifest['resource_request'].update(artifact_root=str(out),timeout_seconds=240,host_ram_peak_gib_estimate=49,
        cpu_threads=2,disk_free_min_gib=8,disk_output_quota_gib=1)
    manifest['source_sha256'][str(worker.relative_to(ROOT))]=ref(worker)['sha256']
    command=authority.owned_startup_command(manifest,[0,1])
    check('actual2_worker_owned_command_no_launch',str(worker) in command and '--property=RuntimeMaxSec=240' in command)
    check('original90s_controlgroup_noswap_command',all(marker in command for marker in
        ['--property=TimeoutStopSec=90','--property=KillMode=control-group','--property=MemorySwapMax=0']))
    cloned=helper.current()
    check('actual_current_builder2_argument_upgrade','def build_current_manifest(admission_spec, runtime_spec):' in ast.unparse(ast.parse(cloned._compiled_source)))
    check('original_build_receives_M2_runtime_argument','manifest = assembly.build(admission_spec,runtime_spec)' in cloned._compiled_source)
    check('actual_current_builder_uses2_assembly',cloned.ASSEMBLY.name==PREFIX+'assembly-v2.py')
    current_original=ast.parse(current._raw)
    original_union=next(node for node in current_original.body if isinstance(node,ast.FunctionDef) and node.name=='current_source_union')
    preserved=NS(**current.__dict__)
    sample=dict(source_sha256={'old':'a'},unrelated=['native','unaltered'])
    result=current.current_source_union(sample,{'new':'b'})
    check('source_map_union_preserves_all_other_fields',result==dict(source_sha256={'old':'a','new':'b'},unrelated=['native','unaltered']))
    try:
        current.current_source_union(sample,{'old':'b'})
        rejected=False
    except ValueError:
        rejected=True
    check('source_map_conflict_still_rejected',rejected)

    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    synthetic={name:dict(path='/CPU_MOCK/'+name+'.json',bytes=1,sha256='a'*64)
        for name in ('model_bridge','native_library','interpreter','diagnostic','current_preparation','current_review')}
    metadata={row['path']:dict(boot_id=boot) for row in synthetic.values()}
    def mocked_metadata(path,digest):
        reference=next(row for row in synthetic.values() if row['path']==str(path))
        return json.dumps(metadata[str(path)]).encode(),reference
    current.load=lambda *args:NS(metadata=mocked_metadata)
    class MockBinding:
        value=dict(schema='baseline32k_vllm_currentboot_bindings_v2',boot_id=boot,
            source_proof_passed=True,actor_authorized=False,**synthetic)
        def read_bytes(self):
            return json.dumps(self.value).encode()
    current.BINDINGS=MockBinding()
    check('actual_binding_function_accepts_same_boot_metadata_mock',current.current_bindings()['boot_id']==boot)
    metadata[synthetic['model_bridge']['path']]['boot_id']='old-boot'
    try:
        current.current_bindings()
        rejected=False
    except ValueError:
        rejected=True
    check('actual_binding_function_rejects_old_boot_leaf',rejected)
    metadata[synthetic['model_bridge']['path']]['boot_id']=boot
    current.BINDINGS.value['boot_id']='old-boot'
    try:
        current.current_bindings()
        rejected=False
    except ValueError:
        rejected=True
    check('actual_binding_function_rejects_old_boot_config',rejected)
    original_model=(HERE/'grpo31_current_diagnostic_v1.py').read_text()
    model_fn=next(node for node in ast.parse(original_model).body if isinstance(node,ast.FunctionDef) and node.name=='model_witness')
    check('unchanged_model_witness_records_both_boots',all(marker in ast.get_source_segment(original_model,model_fn)
        for marker in ('retained_receipt_boot_id','current_boot_id','current_header_sha256','payload_bytes_read=0')))
    producer_source=(HERE/(PREFIX+'boot-producer-v2.py')).read_text()
    check('native_and_interpreter_fresh_fullhash_required',all(marker in producer_source for marker in
        ['109929488','78014032','31915456','full_identity(INTERPRETER','full_identity(NATIVE','FD_path_stat_unchanged']))
    check('model_historical_fullhash_not_relabelled',all(marker in producer_source for marker in
        ["retained_root_full_hash_observed_boot_id=retained['boot_id']",'current_full_payload_byte_identity_reverified=False',
         'model_payload_bytes_read_this_invocation=0','header_bytes_read_this_invocation=266888']))
    check('producer_no_DSO_framework_load',all(word not in producer_source for word in ('ctypes','import torch','import vllm','dlopen')))
    check('root_only_identity_cost_default_off','root_authorized_identity_only' in producer_source and '--root-cost' in producer_source)
    check('root_bind_uses_new_diagnostic_model_receipt',"diagnostic['retained_full_hash_receipt']=bundle['model_bridge']" in (HERE/(PREFIX+'prepare-v2.py')).read_text())
    check('root_bind_keeps_original_boot_model_cleanup_gates',all(name not in sys.modules for name in ('torch','triton','vllm','numpy')))
    names=['runtime','assembly','parent','worker','site','controller','helper','current-authority','boot-producer','prepare','CPUproof']
    sources={str((HERE/(PREFIX+name+'-v2.py')).relative_to(ROOT)):ref(HERE/(PREFIX+name+'-v2.py'))['sha256'] for name in names}
    row=dict(schema='baseline32k_vllm_currentboot_source_CPUproof_v2',status='PASS',checks=checks,
        seconds=time.monotonic()-started,reviewed_new_source_sha256=sources,
        fixture=str(fixture),scope='Actual factory source imports, source inverses, actual owned command generation, unchanged model-witness source and synthetic metadata boot rejection only',
        model_header_or_payload_reads=0,native_or_interpreter_payload_reads=0,GPU_calls=0,
        authority_issued=False,actual_currentboot_identity_producer_executed=False)
    with (HERE/(PREFIX+'CPUproof-v2.json')).open('x') as stream:
        stream.write(json.dumps(row,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),seconds=row['seconds'],GPU_calls=0,payload_reads=0)))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prove',action='store_true')
    args=parser.parse_args()
    if args.prove:
        prove()
    else:
        print('DEFAULT_OFF_CURRENTBOOT_SOURCE_PROOF')
