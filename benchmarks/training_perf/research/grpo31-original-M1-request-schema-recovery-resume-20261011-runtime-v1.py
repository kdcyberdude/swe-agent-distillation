"""Private native request-ID/activation-nonce schema recovery; math unchanged."""
import ast
import hashlib
import json
from pathlib import Path

H=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research')
PRIOR=H/'grpo31-original-M1-owner-ready-recovery-resume-20261011-runtime-v1.py'
raw=PRIOR.read_bytes()
if len(raw)!=1428 or hashlib.sha256(raw).hexdigest()!='c4fd67b2a605f90d3aa42f1b68b01755e09576201e29438e30d4d6ea240e292c':raise ValueError('Frozen owner-ready runtime')
tree=ast.parse(raw);entry=tree.body.pop()
if not(isinstance(entry,ast.If) and ast.unparse(entry.test)=="__name__ == '__main__'"):raise ValueError('Original runtime final entry')
exec(compile(tree,str(PRIOR),'exec'),globals())


def hex_string(value,size):
    return type(value) is str and len(value)==size and all(c in '0123456789abcdef' for c in value)


def native_request_join(manifest,row,identity,request_path,request_raw,*,runner=None):
    directory=Path(manifest['resource_request']['artifact_root'])
    request=json.loads(request_raw)
    require(type(request) is dict,'Native request record object')
    native_id=request['native_request_id'];external_id='chatcmpl-'+row['root_request_id']
    require(type(native_id) is str and native_id.startswith(external_id+'-')
        and hex_string(native_id[len(external_id)+1:],8),'Exact native randomized internal request ID')
    require(request_path==directory/'resident'/('request-pp0-'+str(identity['pid'])+'-'+digest(native_id.encode())+'.json'),
        'Exact native request receipt filename')
    resident_path=directory/'resident'/('resident-pp0-'+str(identity['pid'])+'.json')
    resident_raw=content_read(resident_path);resident=json.loads(resident_raw)
    require(type(resident) is dict and request['resident_receipt_sha256']==digest(resident_raw)
        and resident_raw==(json.dumps(resident,sort_keys=True,separators=(',',':'))+'\n').encode(),
        'Exact original canonical resident content digest')
    require(request['schema_version']==resident['schema_version']==1
        and request['event']=='zero_adapter_request_registered'
        and request['pid']==resident['pid']==identity['pid']
        and request['invocation_id']==resident['invocation_id']==identity['invocation_id']
        and request['pp_rank']==resident['pp_rank']==0
        and request['boot_id']==resident['boot_id'] and hex_string(resident['boot_id'],16)
        and request['policy_version']==resident['policy_version']==identity['policy_version']=='base'
        and request['loaded_lora_adapter_ids']==resident['loaded_lora_adapter_ids']==[]
        and request['lora_request'] is None and hex_string(request['prompt_sha256'],64)
        and type(request['prompt_token_count']) is int and request['prompt_token_count']>0,
        'Native request/resident PID invocation nonce BASE rendered-input joins')
    require(identity['schema']=='grpo31_resident_decode_actual_startup_metadata_v1'
        and identity['selected_layer']==5
        and identity['private_startup_binding']['admission']==manifest['private_actor_startup']['admission']
        and identity['private_startup_binding']['manifest_path']==str(directory/'manifest.json'),
        'Exact original startup manifest authority joins resident request')
    model=manifest['model_witness'];checkpoint=resident['checkpoint']
    require(identity['boot_id']==model['current_boot_id']
        and checkpoint['path']==model['checkpoint']
        and dict(device=checkpoint['device'],inode=checkpoint['inode'],size=checkpoint['size_bytes'],mtime_ns=checkpoint['mtime_ns'])==model['current_file_identity']
        and checkpoint['header_sha256']==model['current_header_sha256']
        and checkpoint['recorded_full_sha256']==model['retained_full_sha256'],
        'Resident checkpoint joins retained current model identity without payload reread')
    geometry=resident['native_policy_geometry']
    require(geometry['kind']=='single5090_native_policy_geometry_v1'
        and geometry['tensor_parallel_size']==geometry['pipeline_parallel_size']==1
        and geometry['lora_rank']==32 and geometry['combined_token_ceiling']==32768
        and resident['pp_layers']==[0,60] and resident['max_model_len']==32768
        and resident['lora_rank_capacity']==32,'Original resident policy geometry')
    require(set(resident['installed_source_sha256'])=={
        'model_executor/kernels/linear/mixed_precision/marlin.py','model_executor/layers/layernorm.py',
        'model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py',
        'model_executor/model_loader/base_loader.py','model_executor/models/gemma4.py',
        'model_executor/models/gemma4_mm.py','model_executor/parameter.py'},'Complete original resident installed-source set')
    for relative,sha in resident['installed_source_sha256'].items():
        path=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'/relative
        require(manifest['source_sha256'][str(path.relative_to(ROOT))]==sha,'Resident installed source joins current manifest')
    if runner is not None:
        from vllm30_v2_resident_hook_v5 import _boot_id
        require(request['native_request_id']==runner._grpo_request_id_v5
            and runner._grpo_resident_identity_v5==resident
            and Path(runner._grpo_resident_receipt_v5)==resident_path
            and _boot_id()==resident['boot_id'],'Live original resident hook/cache/nonce identity')
    return dict(schema='grpo31_original_M1_native_request_protocol_join_v1',
        external_request_id=external_id,internal_request_id=native_id,
        resident_activation_nonce=resident['boot_id'],kernel_boot_id=identity['boot_id'],
        request_receipt=dict(path=str(request_path),bytes=len(request_raw),sha256=digest(request_raw)),
        resident_receipt=dict(path=str(resident_path),bytes=len(resident_raw),sha256=digest(resident_raw)))


def capture_request_join(capture,response_raw,row,manifest,witness_row,witness_ref,ref,out):
    metadata=capture['metadata'];request=metadata['request'];protocol=request['native_protocol']
    ready_path=out/'M1'/'owner-ready.json';ready_raw=content_read(ready_path);ready=json.loads(ready_raw)
    identity={key:witness_row[key] for key in ('pid','start_ticks','boot_id','invocation_id','cgroup')}
    require(ready['schema']=='grpo31_original_M1_owned_request_ready_v1'
        and ready['runtime_admission']==ref and ready['startup_witness']==witness_ref
        and ready['actual_GPU_UUID_owner_join_verified'] is True and ready['startup_identity']==identity
        and metadata['startup_identity']==witness_row and request['resident_identity']==identity,
        'Actual capture retains exact parent witnessed startup identity')
    source_join=request['prepared_token_witness']['source_join'];request_ref=source_join['request_receipt']
    staged='grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py'
    require(source_join['staged_runner_sha256']==manifest['source_sha256'][staged],
        'Capture prepared-token witness retains exact staged runner source')
    request_path=Path(request_ref['path']);request_raw=content_read(request_path)
    require(request_ref==dict(path=str(request_path),bytes=len(request_raw),sha256=digest(request_raw)),
        'Capture request receipt exact completed content')
    joined=native_request_join(manifest,row,witness_row,request_path,request_raw)
    native_request=json.loads(request_raw)
    require(protocol==joined and request['native_request_id']==request['prepared_token_witness']['native_request_id']==joined['internal_request_id']
        and request['body_sha256']==BODY_SHA and request['rendered_prompt_ids_sha256']==native_request['prompt_sha256']
        and request['root_runtime_authority']==dict(admission=ref,owner_ready=dict(path=str(ready_path),bytes=len(ready_raw),sha256=digest(ready_raw)))
        and json.loads(response_raw)['id']==joined['external_request_id'],
        'Native internal capture and external HTTP response identities joined to original body')
    return True


original_raw=(H/'grpo31-original-M1-runtime-next-resume-20261011-runtime-v1.py').read_bytes()
require(digest(original_raw)=='3aef4b82884a9a79496b3176f154d529a0a4aa64a557d2a06df486a3fe50743a','Frozen original request source')
_original_request_source=original_raw.decode()
before="""        expected_id = 'chatcmpl-' + row['root_request_id']
        require(request['event'] == 'zero_adapter_request_registered' and request['native_request_id'] == expected_id
                and request['native_request_id'] == runner._grpo_request_id_v5 == batch.req_ids[0]
                and len(request['prompt_sha256']) == 64 and request['prompt_token_count'] > 0
                and request['pid'] == identity['pid'] and request['boot_id'] == identity['boot_id']
                and request['invocation_id'] == identity['invocation_id'] and request['policy_version'] == 'base'
                and request['loaded_lora_adapter_ids'] == [], 'Exact native original first-ACTING rendered request')"""
after="""        protocol = native_request_join(manifest,row,identity,request_path,request_raw,runner=runner)
        expected_id = protocol['internal_request_id']
        require(expected_id == batch.req_ids[0], 'Exact prepared internal native request identity')"""
_changes=[(before,after),
    ("            rendered_prompt_ids_sha256=request['prompt_sha256'],body_sha256=digest(body),",
     "            rendered_prompt_ids_sha256=request['prompt_sha256'],body_sha256=digest(body),native_protocol=protocol,"),
    ("        and capture['metadata']['request']['native_request_id']=='chatcmpl-'+row['root_request_id']",
     "        and capture_request_join(capture,raw,row,manifest,witness_row,witness_ref,ref,out)")]
_compiled_request_source=_original_request_source
for old,new in _changes:
    require(_compiled_request_source.count(old)==1,'One exact native protocol seam')
    _compiled_request_source=_compiled_request_source.replace(old,new)
inverse=_compiled_request_source
for old,new in reversed(_changes):inverse=inverse.replace(new,old)
require(inverse==_original_request_source,'Whole request source inverse except three declared native protocol seams')
functions=[n for n in ast.parse(_compiled_request_source).body if isinstance(n,ast.FunctionDef) and n.name in ('install_capture','request_and_capture')]
require(len(functions)==2,'Only original install and parent request callbacks compiled')
for node in functions:
    if node.name=='request_and_capture':node.name='_request_and_capture'
exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),str(PRIOR)+':native_request_protocol','exec'),globals())

if __name__=='__main__':print('DEFAULT_OFF: native request protocol recovered; fresh root authority required')
