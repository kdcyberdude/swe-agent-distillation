"""Default-off CLOSED G metadata-only recovery; no POST, framework or payload."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import stat
from types import ModuleType,SimpleNamespace
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-postcheck-recovery-resume-20261011-';PREP=H/(P+'preparation-v1.json')
JOB=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M1CAP11G'
RUNTIME=H/'grpo31-original-M1-request-schema-recovery-resume-20261011-runtime-v1.py'
RUNTIME_SHA='b5cb28372adf67553d1658633a8f3778b88e8d0ca1464e3cc1f504c0b00287ef'
FAILURE="ValueError('Actual capture retains exact parent witnessed startup identity')"

def require(ok,message):
    if not ok:raise ValueError(message)

def digest(raw):return hashlib.sha256(raw).hexdigest()

def ref(path,raw):return dict(path=str(path),bytes=len(raw),sha256=digest(raw))

def read_pin(spec,cap=2**21):
    path=Path(spec['path']);before=path.lstat()
    identity=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_uid,stat.S_IMODE(s.st_mode))
    require(path.is_absolute() and path.resolve()==path and not path.is_symlink() and stat.S_ISREG(before.st_mode)
        and before.st_uid==os.getuid() and 0<before.st_size==spec['bytes']<=cap,'Canonical bounded pinned metadata/source before read')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,'rb') as stream:
        require(identity(os.fstat(stream.fileno()))==identity(before),'Opened pinned record identity')
        raw=stream.read(cap+1)
        require(identity(os.fstat(stream.fileno()))==identity(before),'Stable opened pinned record')
    require(identity(path.lstat())==identity(before) and ref(path,raw)==spec,'Exact stable completed metadata/source')
    return raw

def runtime():
    raw=RUNTIME.read_bytes();require(len(raw)==10832 and digest(raw)==RUNTIME_SHA,'Exact retained G runtime source')
    module=ModuleType('_closed_G_metadata_runtime');module.__file__=str(RUNTIME)
    exec(compile(raw,str(RUNTIME),'exec'),vars(module));return module

def recovered_checker(module):
    # Original exporter returns full written row plus exactly these three refs.
    original=next(n for n in ast.parse(module._original_request_source).body if isinstance(n,ast.FunctionDef) and n.name=='request_and_capture')
    require(any(isinstance(n,ast.With) for n in original.body),'Original one HTTP POST context before capture postcheck')
    physical=RUNTIME.read_text();fn=next(n for n in ast.parse(physical).body if isinstance(n,ast.FunctionDef) and n.name=='capture_request_join')
    source=ast.get_source_segment(physical,fn)
    before="and metadata['startup_identity']==witness_row and request['resident_identity']==identity,"
    after="and metadata['startup_identity']==dict(witness_row,exported_path=witness_ref['path'],exported_bytes=witness_ref['bytes'],exported_sha256=witness_ref['sha256']) and request['resident_identity']==identity,"
    response_before="        and json.loads(response_raw)['id']==joined['external_request_id'],"
    response_after="        and response_raw is None,"
    require(source.count(before)==source.count(response_before)==1,'Two exact closed metadata recovery seams')
    changed=source.replace(before,after).replace(response_before,response_after)
    require(changed.replace(response_after,response_before).replace(after,before)==source,'Whole checker inverse except exported refs and missing response-content scope')
    namespace=dict(vars(module));exec(compile(changed,str(RUNTIME)+':closed_G_metadata_only','exec'),namespace)
    return namespace['capture_request_join'],original,source,changed

def verify(bundle,pins,binary_stat):
    module=runtime();manifest=bundle['manifest'];capture=bundle['capture'];ready=bundle['ready'];startup=bundle['startup']
    failed=bundle['failure'];cleanup=bundle['cleanup'];request=bundle['request'];resident=bundle['resident'];post=bundle['post_request']
    require(manifest['id']=='RESUMHEADPP1M1CAP11G' and manifest['resource_request']['artifact_root']==str(JOB)
        and manifest['resource_request']['ports']==[18797],'Exact closed G source/request identity')
    require(failed['error']==FAILURE and failed['terminal_cleanup_verified'] is failed['lease_release_permitted'] is True
        and failed['root_permit']==pins['parent_permit']
        and cleanup['lease_reconciled'] is True and cleanup['owner']==failed['owner']
        and cleanup['terminal']==dict(unit=manifest['unit'],state='inactive',main_pid=0,invocation_id=''),
        'Only exact known G postcheck failure with original owned terminal and lease release')
    owner=failed['owner']
    require(owner['unit']==manifest['unit'] and owner['invocation_id']==startup['invocation_id']
        and owner['control_group'] in startup['cgroup'] and manifest['unit'] in Path(owner['control_group']).parts,
        'EngineCore capture joins exact owned parent unit/invocation/cgroup')
    require(manifest['private_actor_startup']['admission']==pins['startup_authority']
        and startup['private_startup_binding']['admission']==pins['startup_authority']
        and startup['private_startup_binding']['original_actor_argv']==manifest['actor_argv'],
        'Unchanged private startup authority and original native argv')
    ref_runtime=manifest['original_M1_runtime']['admission'];require(ref_runtime==pins['authority'],'Exact issued G runtime authority')
    records={spec['path']:bundle[key] for key,spec in pins.items() if key in bundle}
    assembly=SimpleNamespace(record=lambda spec,cap=2**20:copy.deepcopy(records[spec['path']]))
    row,given=module.admission(assembly,manifest);require(given==ref_runtime,'Unchanged original request authority predicates')
    _,body=module.diagnostic_request_body(assembly,manifest,row)
    require(digest(body)==capture['metadata']['request']['body_sha256'],'Original UTF8 body/2048/seed/BASE sampler source joins')
    require(ready['startup_witness']==pins['startup'] and startup['private_startup_binding']['manifest_sha256']==pins['manifest']['sha256'],
        'Exact serialized startup/manifest content references')
    raw_records={spec['path']:bundle['_raw'][key] for key,spec in pins.items() if key in bundle['_raw']}
    saved=module.content_read;module.content_read=lambda path,before=None,cap=65536:raw_records[str(path)]
    try:
        checker,original,before,after=recovered_checker(module)
        # No response bytes were retained. None cannot earn the missing HTTP content predicate.
        require(checker(capture,None,row,manifest,startup,pins['startup'],ref_runtime,JOB),'All represented closed capture postchecks')
    finally:module.content_read=saved
    metadata=capture['metadata'];token=metadata['request']['prepared_token_witness'];native_id=request['native_request_id']
    require(capture['schema']=='grpo31_original_M1_runtime_export_v1' and capture['runtime_admission']==ref_runtime
        and capture['calibration_eligible'] is capture['wholecycle_qualified'] is False
        and metadata['schema']=='grpo31_original_native_M1_once_capture_v1'
        and metadata['selected_layer']==5 and metadata['dtype']=='bfloat16'
        and metadata['represented_tensor_bytes']==150528 and metadata['device_flags_after_join']==[1,1]
        and metadata['dummy_run'] is False and metadata['graph_mode']=='FULL'
        and metadata['shapes']==[[1,5376],[1,43008],[1,21504],[1,5376]],'Exact source-produced M1 tensor/graph/completed-copy metadata')
    capture_prep=bundle['capture_preparation']
    require(metadata['source_sha256']==capture_prep['source_sha256'] and all(manifest['source_sha256'][str(Path(path).relative_to(ROOT))]==sha
        for path,sha in metadata['source_sha256'].items()),'Exact capture source provenance joins sealed G map')
    require(type(metadata['graph_object_id']) is int and metadata['graph_object_id']>0
        and type(metadata['stream']) is int and metadata['stream']>=0
        and len(metadata['capture_pointers'])==6 and len(set(metadata['capture_pointers']))==6
        and all(type(n) is int and n>0 for n in metadata['capture_pointers']), 'Six distinct capture buffers/flags and exact replay descriptor fields')
    require(token['native_request_id']==native_id and type(token['token_id']) is int and token['token_id']>=0
        and type(token['position']) is int and token['position']>=request['prompt_token_count']
        and token['model_step']==token['position']-request['prompt_token_count']+1
        and all(type(token['source_join'][key]) is int and token['source_join'][key]>0 for key in ('input_ids_pointer','positions_pointer')),
        'Actual prepared decode token/position/source pointers')
    require(post['schema_version']==1 and post['event']=='selected_base_unchanged_after_native_finish'
        and post['native_request_id']==native_id and post['pid']==startup['pid']
        and post['invocation_id']==startup['invocation_id'] and post['boot_id']==request['boot_id']==resident['boot_id']
        and post['pp_rank']==0 and post['policy_version']=='base' and post['loaded_lora_adapter_ids']==[]
        and post['resident_receipt_sha256']==pins['resident']['sha256'] and post['request_receipt_sha256']==pins['request']['sha256']
        and post['selected_base_identity_unchanged'] is post['all60_layer_identity_unchanged'] is True,
        'Original native request finished with selected resident identity unchanged')
    binary=capture['binary'];header=json.dumps(metadata,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    require(binary['path']==str(JOB/'M1/native-M1.bin') and binary['bytes']==8+len(header)+150528
        and len(header)<=65536 and binary['bytes']+pins['capture']['bytes']<=2**20 and module.hex_string(binary['sha256'],64)
        and binary_stat['path']==binary['path'] and binary_stat['bytes']==binary['bytes']
        and binary_stat['regular_owned_0600_canonical'] is True,'Exact binary envelope/stat only; no independent payload hash claimed')
    return dict(schema='grpo31_original_M1_closed_postcheck_metadata_recovery_v1',passed=True,native_capture_metadata_closed=True,
        original_failed_parent_immutable=pins['failure'],original_cleanup=pins['cleanup'],metadata_evidence=pins,
        capture_binary=binary,represented_tensor_bytes=150528,exported_binary_bytes=binary['bytes'],binary_header_bytes=len(header),
        exact_metadata_postchecks_passed=True,original_HTTP_content_postcheck_earned=False,
        HTTP_status_200_inferred_from_exact_immutable_parent_control_flow=True,
        GET_ready_200_inferred_from_exact_immutable_parent_control_flow=True,
        one_original_POST_source_protocol_verified=True,HTTP_response_content_independently_retained=False,
        HTTP_response_ID_independently_parsed=None,HTTP_response_sha256=None,
        payload_reads=0,raw_tensor_independent_hash_pass=False,actual_operand_finite_pass=False,
        native_export_once_source_protocol_verified=True,observed_export_counter=None,
        calibration_eligible=False,numerical_qualified=False,fit_qualified=False,whole_GRPO_cycle_qualified=False,gain_qualified=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify-metadata',action='store_true')
    parser.add_argument('--permit',type=Path);parser.add_argument('--permit-sha');parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.verify_metadata:
        require(not any((args.permit,args.permit_sha,args.output)),'Default-off has no actual inputs');print('DEFAULT_OFF_CLOSED_G_METADATA_ONLY');return
    require(args.permit and args.permit.is_absolute() and args.permit_sha and args.output==H/(P+'root-result-v1.json'),'Exact root permit and create-only owned metadata result')
    permit=json.loads(read_pin(dict(path=str(args.permit),bytes=args.permit.stat().st_size,sha256=args.permit_sha),65536))
    prep_spec=permit['preparation'];prep=json.loads(read_pin(prep_spec));require(prep_spec['path']==str(PREP),'Exact held preparation')
    require(permit['schema']=='grpo31_original_M1_closed_postcheck_metadata_readout_admission_v1'
        and permit['root_authorized_once'] is True and permit['payload_reads_allowed']==0
        and permit['known_failure_only']==FAILURE and permit['job']==str(JOB) and permit['metadata_refs']==prep['metadata_refs']
        and permit['source_review_passed'] is True and permit['CPU_affinity']==[43]
        and os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'Fresh root known-failure metadata-only admission')
    require(all(os.environ.get(key)=='1' for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
        and permit['cost']==prep['cost'],'Exact bounded root metadata-only cost and math threads')
    require(not args.output.exists() and not args.output.is_symlink(),'No repeated retained readout invocation')
    total=prep_spec['bytes']+args.permit.stat().st_size
    for spec in prep['source_refs'].values():
        total+=len(read_pin(spec));require(total<=32*2**20,'Source plus metadata aggregate32MiB cap')
    review=json.loads(read_pin(permit['independent_source_review']))
    require(review['source_review_passed'] is True and review['blockers']==[]
        and all(review['reviewed_source_sha256'].get(path)==spec['sha256'] for path,spec in prep['source_refs'].items())
        and review['preparation']==prep_spec,'Exact independently reviewed source/preparation before actual metadata')
    total+=permit['independent_source_review']['bytes']
    memory={};bundle={}
    for key,spec in prep['metadata_refs'].items():
        raw=read_pin(spec);total+=len(raw);require(total<=32*2**20,'Metadata aggregate32MiB cap');memory[key]=raw;bundle[key]=json.loads(raw)
    bundle['_raw']=memory
    binary=JOB/'M1/native-M1.bin';s=binary.lstat();binary_stat=dict(path=str(binary),bytes=s.st_size,
        regular_owned_0600_canonical=stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid() and stat.S_IMODE(s.st_mode)==0o600 and not binary.is_symlink() and binary.resolve()==binary)
    result=verify(bundle,prep['metadata_refs'],binary_stat)
    raw=(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();require(len(raw)<=65536,'Metadata result64KiB cap')
    fd=os.open(args.output,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as stream:require(stream.write(raw)==len(raw),'Complete immutable result');stream.flush();os.fsync(stream.fileno())
    print(json.dumps(ref(args.output,raw)))

if __name__=='__main__':main()
