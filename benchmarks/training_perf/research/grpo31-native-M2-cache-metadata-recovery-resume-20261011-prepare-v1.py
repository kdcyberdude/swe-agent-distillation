"""Create held source preparations only; no authority, model reads or dispatch."""
import copy,hashlib,json
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf/research'
P='grpo31-native-M2-cache-metadata-recovery-resume-20261011-';OLD='grpo31-native-M2-warmup-recovery-resume-20261011-'
def ref(path):
    path=Path(path);s=path.stat();assert path==path.resolve() and not path.is_symlink() and 0<s.st_size<=2**21
    b=path.read_bytes();return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read(name):return json.loads((H/(OLD+name)).read_bytes())
def create(name,row):
    path=H/(P+name);path.open('x').write(json.dumps(row,indent=2,sort_keys=True)+'\n');return ref(path)
def main():
    private=read('preparation-v1.json');parent=read('parent-preparation-v1.json');dispatch=read('dispatch-preparation-v1.json')
    source=dict(dispatch['source_sha256'])
    # Complete frozen predecessor closures, including all15 owned files/PREPs.
    for name in ('preparation-v1.json','parent-preparation-v1.json','dispatch-preparation-v1.json'):
        row=read(name);source.update(row['source_sha256']);r=ref(H/(OLD+name));source[str(Path(r['path']).relative_to(R))]=r['sha256']
    proof_ref=ref(H/(P+'proof-v1.json'));proof=json.loads((H/(P+'proof-v1.json')).read_bytes());assert proof['passed'] and not proof['blockers']
    packet={}
    for name in ('runtime-v1.py','assembly-v1.py','parent-v1.py','worker-v1.py','site-v1.py','wrapper-v1.py','prepare-v1.py','proof-v1.py','proof-v1.json','cost-v1.json','guide-v1.md'):
        r=ref(H/(P+name));packet[name]=r;source[str(Path(r['path']).relative_to(R))]=r['sha256']
    for r in proof['source_pins'].values():
        key=str(Path(r['path']).relative_to(R));assert key not in source or source[key]==r['sha256'];source[key]=r['sha256']
    for row in (private,parent):
        row.update(packet=packet,source_sha256=source,source_count=len(source),source_proof=proof_ref,source_proof_passed=True,dispatch_ready=False)
        row['cache_metadata_predecessor']=ref(H/(OLD+'preparation-v1.json'))
        row['cache_accounting_contract']=dict(schema='grpo31_native_M2_single_shared_KV_backing_contract_v1',KV_pool_bytes=4831838208,positive_builtin_integer_num_blocks=True,positive_builtin_integer_descriptor_sizes=True,one_unique_backing_size_required=True,CUDA_allocator_exact_size=True,descriptor_sum_not_physical_allocation=True,context_export_before_require=True,context_and_success_export_cap_bytes_each=65536,cache_allocator_source_sha256={key:value for key,value in source.items() if key in ('benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/utils.py','benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/core/kv_cache_utils.py','benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/kv_cache_interface.py','benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py')},actual_guard_scalar_values_unknown=True,actual_fit_qualified=False,native_arithmetic_unchanged=True)
    private['startup_admission_template']['private_preparation']='EXACT_NEW_PRIVATE_PREPARATION_REF'
    parent['future_root_parent_permit']['parent_preparation']='EXACT_NEW_PARENT_PREPARATION_REF'
    private_ref=create('preparation-v1.json',private)
    parent['private_assembly_preparation']=private_ref;parent_ref=create('parent-preparation-v1.json',parent)
    original=(H/(OLD+'helper-v1.py')).read_text()
    seams=[(OLD,P),(dispatch['private_preparation']['sha256'],private_ref['sha256']),(str(dispatch['private_preparation']['bytes']),str(private_ref['bytes'])),(dispatch['runtime_parent_preparation']['sha256'],parent_ref['sha256']),(read('preparation-v1.json')['packet']['assembly-v1.py']['sha256'],packet['assembly-v1.py']['sha256'])]
    changed=original
    for before,after in seams:
        assert changed.count(before)>0;changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before)
    assert inverse==original
    helper=H/(P+'helper-v1.py');helper.open('x').write(changed);helper_ref=ref(helper)
    for r in (private_ref,parent_ref,helper_ref):source[str(Path(r['path']).relative_to(R))]=r['sha256']
    dispatch.update(runtime_parent_preparation=parent_ref,private_preparation=private_ref,helper=helper_ref,wrapper=packet['wrapper-v1.py'],source_sha256=source,source_count=len(source),source_proof=proof_ref,source_proof_passed=True,dispatch_ready=False,cache_metadata_source_contract=private['cache_accounting_contract'],helper_whole_source_inverse=dict(predecessor=ref(H/(OLD+'helper-v1.py')),seams=seams),source_read_scope='Exact source/compact preparation only; no model/tensor/header/DSO/archive or actual authority')
    create('dispatch-preparation-v1.json',dispatch)
if __name__=='__main__':main()
