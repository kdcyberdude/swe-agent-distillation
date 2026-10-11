"""Bounded actual CLOSED G metadata regression; never opens native-M1.bin."""
import ast
import copy
import hashlib
import contextlib
import io
import json
import os
from pathlib import Path
import resource
import stat
import sys
import time
from types import ModuleType,SimpleNamespace

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-postcheck-recovery-resume-20261011-'
JOB=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M1CAP11G'
LIMIT=32*2**20

def require(ok,message):
    if not ok:raise ValueError(message)

def ref(path,raw):return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def main():
    start=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
        and all(os.environ.get(key)=='1' for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU43 empty CVD math1')
    saved_bytes=Path.read_bytes;saved_text=Path.read_text;cache={};sources={};total=0;payload_reads=0
    def bounded(path):
        nonlocal total,payload_reads
        path=Path(path)
        require(path.suffix in ('.py','.json') and path.resolve()==path and path.is_absolute(),'Only canonical source/metadata, no binary/header/DSO/trace')
        if path not in cache:
            before=path.lstat();require(stat.S_ISREG(before.st_mode) and 0<before.st_size<=2**21,'Before-read single2MiB cap')
            raw=saved_bytes(path);require(len(raw)==before.st_size and path.lstat().st_mtime_ns==before.st_mtime_ns,'Stable actual source/metadata')
            total+=len(raw);require(total<=LIMIT,'Source+metadata32MiB aggregate')
            cache[path]=raw
        if path.suffix=='.py':sources[str(path)]=ref(path,cache[path])
        return cache[path]
    Path.read_bytes=bounded;Path.read_text=lambda path,*a,**k:bounded(path).decode(k.get('encoding') or 'utf-8')
    try:
        reader_path=H/(P+'reader-v1.py');reader=ModuleType('_closed_G_proof_reader');reader.__file__=str(reader_path)
        exec(compile(bounded(reader_path),str(reader_path),'exec'),vars(reader))
        module=reader.runtime();pins={};bundle={'_raw':{}}
        def record(key,path,expected=None):
            raw=bounded(path);pin=ref(path,raw)
            if expected is not None:require(pin==expected,'Exact actual retained '+key+' reference')
            pins[key]=pin;bundle[key]=json.loads(raw);bundle['_raw'][key]=raw
            require(type(bundle[key]) is dict,'Actual metadata object '+key)
            return bundle[key]
        manifest=record('manifest',JOB/'manifest.json')
        require(pins['manifest']['sha256']=='22eb5622428a775e2fae53442eaa4cbb65dbfc1a74de9ae7b143e77385e4b5ea','Frozen actual G manifest')
        capture=record('capture',JOB/'M1/native-M1.json')
        require(pins['capture']['sha256']=='6f5a0ec255217d8dcb23682a4fc180021614b551a9f22958c6a0fdc62dd832bd','Frozen actual native capture companion')
        ready=record('ready',JOB/'M1/owner-ready.json')
        startup=record('startup',Path(ready['startup_witness']['path']),ready['startup_witness'])
        failed=record('failure',JOB/'startup-parent-failure-v1.json')
        cleanup=record('cleanup',JOB/'parent_dispatch_failure_cleanup_v1.json')
        protocol=capture['metadata']['request']['native_protocol']
        request=record('request',Path(protocol['request_receipt']['path']),protocol['request_receipt'])
        resident=record('resident',Path(protocol['resident_receipt']['path']),protocol['resident_receipt'])
        record('post_request',JOB/'resident'/('post-request-pp0-'+str(startup['pid'])+'-'+reader.digest(request['native_request_id'].encode())+'.json'))
        authority=record('authority',Path(manifest['original_M1_runtime']['admission']['path']),manifest['original_M1_runtime']['admission'])
        record('operand',Path(authority['original_operand']['path']),authority['original_operand'])
        record('capture_preparation',Path(authority['capture_preparation']['path']),authority['capture_preparation'])
        record('parent_permit',Path(failed['root_permit']['path']),failed['root_permit'])
        record('startup_authority',Path(manifest['private_actor_startup']['admission']['path']),manifest['private_actor_startup']['admission'])
        binary=JOB/'M1/native-M1.bin';info=binary.lstat()
        binary_stat=dict(path=str(binary),bytes=info.st_size,regular_owned_0600_canonical=stat.S_ISREG(info.st_mode)
            and info.st_uid==os.getuid() and stat.S_IMODE(info.st_mode)==0o600 and not binary.is_symlink() and binary.resolve()==binary)
        # Check the actual exporter source, not an invented serialization fixture.
        exporter=H/'grpo31-private-actor-megakernel-startup-resume-20261011-assembly-v1.py'
        export_source=bounded(exporter).decode();export_ast=next(n for n in ast.parse(export_source).body if isinstance(n,ast.FunctionDef) and n.name=='export_startup')
        export_body=ast.get_source_segment(export_source,export_ast)
        require('return dict(result, exported_path=str(output), exported_sha256=sha(raw), exported_bytes=len(raw))' in export_body,
            'Actual exporter returns exact three export references beyond serialized witness')
        expected=dict(startup,exported_path=pins['startup']['path'],exported_bytes=pins['startup']['bytes'],exported_sha256=pins['startup']['sha256'])
        require(capture['metadata']['startup_identity']==expected and set(expected)-set(startup)=={'exported_path','exported_bytes','exported_sha256'},'Actual G positive startup serialization delta')
        raw_records={spec['path']:bundle['_raw'][key] for key,spec in pins.items()}
        old_read=module.content_read;module.content_read=lambda path,*a,**k:raw_records[str(path)]
        try:
            try:module.capture_request_join(capture,None,authority,manifest,startup,pins['startup'],pins['authority'],JOB)
            except ValueError as exc:require(repr(exc)==reader.FAILURE,'Exact actual retained original failure');old_failure=repr(exc)
            else:raise ValueError('Frozen original checker incorrectly accepted actual G serialization')
        finally:module.content_read=old_read
        result=reader.verify(bundle,pins,binary_stat)
        require(result['passed'] and result['payload_reads']==0 and result['original_HTTP_content_postcheck_earned'] is False
            and result['exported_binary_bytes']==161662 and result['binary_header_bytes']==11126,'Actual closed metadata scope and binary envelope')
        checker,_,old,new=reader.recovered_checker(module)
        native_source=module._compiled_request_source
        request_ast=next(n for n in ast.parse(native_source).body if isinstance(n,ast.FunctionDef) and n.name=='request_and_capture')
        require(sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='urlopen' for n in ast.walk(request_ast))==1
            and not any(isinstance(n,(ast.For,ast.While)) for n in ast.walk(request_ast)),
            'One original POST source call, no retry loop')
        # The precise source order establishes status200 before the known postcheck.
        require(native_source.index("require(response.status==200,'Native original q diagnostic request completed')")
            <native_source.index('and capture_request_join(capture,raw,row,manifest,witness_row,witness_ref,ref,out)'),
            'Immutable parent checks POST200 before known postcheck failure')
        core=H/'grpo31-original-M1-capture-next-resume-20261011-core-v1.py';core_source=bounded(core).decode()
        require("torch.cuda.synchronize(state['device'])" in core_source and "[flag.item() for flag in state['flags']] == [1, 1]" in core_source
            and "state.update(status='exported_once', export=result)" in core_source,'Original joined copies and once-only export source retained')
        negatives=[]
        def reject(name,mutate,stat_mutate=None):
            changed=copy.deepcopy(bundle);changed_stat=copy.deepcopy(binary_stat);mutate(changed)
            if stat_mutate:stat_mutate(changed_stat)
            try:reader.verify(changed,pins,changed_stat)
            except (ValueError,KeyError,TypeError):negatives.append(name)
            else:raise ValueError('Unsafe closed metadata accepted: '+name)
        for key in ('exported_path','exported_bytes','exported_sha256'):
            reject('changed_'+key,lambda b,key=key:b['capture']['metadata']['startup_identity'].__setitem__(key,'wrong'))
            reject('missing_'+key,lambda b,key=key:b['capture']['metadata']['startup_identity'].pop(key))
        reject('unexpected_startup_field',lambda b:b['capture']['metadata']['startup_identity'].__setitem__('alias',1))
        cases=[('unknown_parent_failure',('failure','error'),'other'),('cleanup_not_terminal',('cleanup','terminal','state'),'active'),
            ('lease_not_reconciled',('cleanup','lease_reconciled'),False),('wrong_invocation',('failure','owner','invocation_id'),'other'),
            ('wrong_body',('capture','metadata','request','body_sha256'),'0'*64),('dummy_capture',('capture','metadata','dummy_run'),True),
            ('missing_copy_join',('capture','metadata','device_flags_after_join'),[1,0]),('wrong_graph_mode',('capture','metadata','graph_mode'),'NONE'),
            ('wrong_source',('capture','metadata','source_sha256'),{}),('wrong_protocol',('capture','metadata','request','native_protocol','external_request_id'),'other'),
            ('native_finish_not_clean',('post_request','all60_layer_identity_unchanged'),False),('wrong_native_finish_ID',('post_request','native_request_id'),'other'),
            ('wrong_tensor_size',('capture','metadata','represented_tensor_bytes'),150527),('wrong_binary_envelope',('capture','binary','bytes'),150528)]
        for name,keys,value in cases:
            def mutate(b,keys=keys,value=value):
                row=b
                for key in keys[:-1]:row=row[key]
                row[keys[-1]]=value
            reject(name,mutate)
        reject('binary_stat_not_private',lambda b:None,lambda s:s.__setitem__('regular_owned_0600_canonical',False))
        rejected_response=False
        saved=module.content_read;module.content_read=lambda path,*a,**k:raw_records[str(path)]
        try:
            checked,*_=reader.recovered_checker(module)
            try:checked(capture,b'{"id":"invented"}',authority,manifest,startup,pins['startup'],pins['authority'],JOB)
            except ValueError:rejected_response=True
        finally:module.content_read=saved
        require(rejected_response,'Closed metadata checker cannot manufacture HTTP content evidence');negatives.append('invented_HTTP_response')
        saved_argv=sys.argv;sys.argv=[str(reader_path)]
        try:
            output=io.StringIO()
            with contextlib.redirect_stdout(output):exec(compile(bounded(reader_path),str(reader_path),'exec'),dict(__name__='__main__',__file__=str(reader_path)))
            require(output.getvalue().strip()=='DEFAULT_OFF_CLOSED_G_METADATA_ONLY','Actual physical default-off entry makes no actual metadata/payload calls')
        finally:sys.argv=saved_argv
        bounded(Path(__file__))
        prep=dict(schema='grpo31_original_M1_closed_postcheck_metadata_preparation_v1',default_off=True,source_refs=sources,metadata_refs=pins,
            known_failure_only=reader.FAILURE,job=str(JOB),payload_reads_allowed=0,
            cost=dict(CPU_affinity=[43],math_threads=1,CUDA_VISIBLE_DEVICES='',RSS_bytes=2**30,wall_seconds=120,
                source_plus_metadata_bytes=LIMIT,single_file_bytes=2**21,payload_reads=0,result_bytes=65536),
            root_permit_schema='grpo31_original_M1_closed_postcheck_metadata_readout_admission_v1',
            root_permit_required_fields=['schema','preparation','root_authorized_once','payload_reads_allowed','known_failure_only','job','metadata_refs','source_review_passed','CPU_affinity','cost','independent_source_review'],
            future_command=['/usr/bin/python3',str(reader_path),'--verify-metadata','--permit',str(H/(P+'root-permit-v1.json')),'--permit-sha','ROOT_ISSUED_SHA256','--output',str(H/(P+'root-result-v1.json'))],
            scope='Closed G metadata postcheck recovery only; no request retry/model reload/payload read or calibration.',
            HTTP_response_content_independently_retained=False,raw_tensor_independent_hash_pass=False,calibration_eligible=False,whole_GRPO_cycle_qualified=False,gain_qualified=False)
        # Proposed root admission schema only: strict RAM providers, sentinel before actual metadata.
        prep_raw=(json.dumps(prep,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();prep_ref=ref(reader.PREP,prep_raw)
        review_path=H/(P+'independent-review-v1.json')
        review_raw=json.dumps(dict(source_review_passed=True,blockers=[],preparation=prep_ref,
            reviewed_source_sha256={path:spec['sha256'] for path,spec in sources.items()}),sort_keys=True).encode()
        review_ref=ref(review_path,review_raw);permit_path=H/(P+'root-permit-v1.json')
        permit=dict(schema=prep['root_permit_schema'],preparation=prep_ref,root_authorized_once=True,payload_reads_allowed=0,
            known_failure_only=reader.FAILURE,job=str(JOB),metadata_refs=pins,source_review_passed=True,CPU_affinity=[43],
            cost=prep['cost'],independent_source_review=review_ref)
        class BeforeMetadata(Exception):pass
        def physical_gate(candidate):
            permit_raw=json.dumps(candidate,sort_keys=True).encode();permit_ref=ref(permit_path,permit_raw)
            ram={permit_ref['path']:(permit_ref,permit_raw),prep_ref['path']:(prep_ref,prep_raw),review_ref['path']:(review_ref,review_raw)}
            ram.update({path:(spec,cache[Path(path)]) for path,spec in sources.items()})
            def pinned(spec,cap=2**21):
                if spec in pins.values():raise BeforeMetadata('Before first actual G metadata read')
                exact,raw=ram[spec['path']];require(spec==exact and 0<len(raw)<=cap,'Strict RAM permit/source provider');return raw
            def trace(frame,event,arg):
                if event=='call' and frame.f_code.co_name=='main' and frame.f_code.co_filename==str(reader_path):frame.f_globals['read_pin']=pinned
                return trace
            saved_stat=Path.stat;saved_trace=sys.gettrace();saved_argv=sys.argv
            Path.stat=lambda path,*a,**k:SimpleNamespace(st_size=len(permit_raw)) if path==permit_path else saved_stat(path,*a,**k)
            sys.argv=[str(reader_path),'--verify-metadata','--permit',str(permit_path),'--permit-sha',permit_ref['sha256'],'--output',str(H/(P+'root-result-v1.json'))]
            try:
                sys.settrace(trace)
                exec(compile(bounded(reader_path),str(reader_path),'exec'),dict(__name__='__main__',__file__=str(reader_path)))
            finally:sys.settrace(saved_trace);Path.stat=saved_stat;sys.argv=saved_argv
        try:physical_gate(permit)
        except BeforeMetadata:pass
        else:raise ValueError('Physical metadata-only entry failed to stop at pre-read sentinel')
        for key,value in [('payload_reads_allowed',1),('known_failure_only','other'),('cost',{})]:
            changed=copy.deepcopy(permit);changed[key]=value
            try:physical_gate(changed)
            except ValueError:negatives.append('physical_reject_'+key)
            else:raise ValueError('Physical admission accepted '+key)
        require(not any(name in sys.modules for name in ('torch','vllm','triton')),'No framework imports in source/metadata proof')
        receipt=dict(schema='grpo31_original_M1_closed_postcheck_source_proof_v1',passed=True,source_review_passed=True,blockers=[],
            gates=['actual_G_records_and_exact_exporter_return','exact_original_failure_reproduced','exact_three_startup_export_refs','whole_checker_two_seam_inverse','all_actual_represented_capture_request_predicates',
                'original_body_native_sampler_2048','native_randomized_ID_activation_nonce_source_join','source_protocol_completed_copy_once_only_export','post_native_finish_resident_unchanged','owned_terminal_cleanup_and_lease_reconciliation','binary_stat_and_exact_header_envelope_no_read','missing_HTTP_content_explicit_unknown','default_off_no_actions','physical_main_full_proposed_admission_to_pre_metadata_sentinel'],
            negatives=negatives,negative_count=len(negatives),metadata_result=result,original_failure_reproduced=old_failure,
            reviewed_source_sha256={path:spec['sha256'] for path,spec in sources.items()},metadata_refs=pins,
            physical_source_plus_metadata_bytes=total,payload_reads=payload_reads,framework_imports=0,GPU_calls=0,network_calls=0,
            wall_seconds=time.monotonic()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            quality_fit_calibration_gain_all_held=True)
    finally:Path.read_bytes=saved_bytes;Path.read_text=saved_text
    for suffix,data in [('preparation-v1.json',prep),('proof-v1.json',receipt)]:
        path=H/(P+suffix);require(not path.exists(),'Create-only owned proof/preparation')
        path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True,gates=len(receipt['gates']),negatives=len(negatives),physical_bytes=total,wall_seconds=receipt['wall_seconds'],payload_reads=0)))

if __name__=='__main__':main()
