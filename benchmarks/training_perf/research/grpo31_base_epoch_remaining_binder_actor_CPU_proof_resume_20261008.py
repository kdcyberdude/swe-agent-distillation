"""Source-only actor kind integration: actual metadata bodies, passive payloads."""
import ast
import copy
from contextlib import redirect_stdout
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import ModuleType,SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_base_epoch_remaining_binder_actor_resume_20261008 as actor
import grpo31_base_epoch_remaining_binder_actor_contract_resume_20261008 as extension
import grpo31_base_epoch_next_supervisor_v4_resume_20261008 as namespace_audit


def main():
    began=time.monotonic();checks=[]
    os.sched_setaffinity(0,{46});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Actor source proof110s')));signal.alarm(110)
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def reject(name,function):
        try:function()
        except (ValueError,AssertionError,KeyError,TypeError):check(name,True)
        else:raise AssertionError('Expected rejection: '+name)
    sys.path[:0]=[str(actor.LAB/'orchestration'),str(actor.LAB/'adapters')]
    original=importlib.import_module('native_current_head_adapter_contract_v1')
    tree=extension.reader_tree(original);inverse=copy.deepcopy(tree);seams=0
    for node in ast.walk(inverse):
        if isinstance(node,ast.BoolOp) and isinstance(node.op,ast.And):
            for index,value in enumerate(node.values):
                if isinstance(value,ast.BoolOp) and isinstance(value.op,ast.Or) and any('_BASE_EPOCH_KIND' in ast.unparse(item) for item in value.values):
                    node.values[index]=value.values[0];seams+=1
    baseline=next(node for node in ast.parse(extension.SOURCE.read_text()).body if isinstance(node,ast.FunctionDef) and node.name=='_read_export_identity')
    check('Exact single kind source seam/full original tensor/export inverse AST',seams==1 and ast.dump(inverse.body[0],include_attributes=False)==ast.dump(baseline,include_attributes=False))
    before={name:getattr(original,name) for name in ('file_identities','require_immutable_export','_cached_export_identity','export_identity','admission')}
    n=actor.prepared();original_source=importlib.import_module('resume_head_updated_acting_actor_parent_v3')
    check('All original/new parent and nested actual code globals resolve',not namespace_audit.unresolved_globals(n)['missing'])
    check('All original/new contract and nested actual code globals resolve',not namespace_audit.unresolved_globals(vars(original))['missing'])
    check('Original all tensor/source/cache/immutability/admission helpers unchanged',all(getattr(original,name) is value for name,value in before.items()))
    vtree=actor.original_verify_tree(original_source);vinverse=copy.deepcopy(vtree)
    for index,node in enumerate(vinverse.body[0].body):
        if isinstance(node,ast.Assign) and ast.unparse(node)=='learner = _prepare_BASE_learner()':
            vinverse.body[0].body[index]=ast.parse('import resum_grpo_training_native_value_v4 as learner').body[0]
    vbase=next(node for node in ast.parse((actor.LAB/'orchestration/resume_head_updated_acting_actor_parent_v1.py').read_text()).body
        if isinstance(node,ast.FunctionDef) and node.name=='verify_actual_export')
    check('Original actual-export verification inverse AST exact after one learner import seam',ast.dump(vinverse.body[0],include_attributes=False)==ast.dump(vbase,include_attributes=False))
    btree=actor.original_build_tree(original_source);binverse=copy.deepcopy(btree)
    for node in ast.walk(binverse):
        if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='packet':
            node.value=ast.parse("LAB / 'reports/native_current_head_adapter_v1_CPU_candidate.json'",mode='eval').body
    bbase=next(node for node in ast.parse((actor.LAB/'orchestration/resume_head_updated_acting_actor_parent_v1.py').read_text()).body
        if isinstance(node,ast.FunctionDef) and node.name=='build')
    check('Original updated actor build inverse AST exact after one source packet seam',ast.dump(binverse.body[0],include_attributes=False)==ast.dump(bbase,include_attributes=False))
    fixture=Path(tempfile.mkdtemp(prefix='grpo31-base-remaining-actor-CPU-proof-',dir=HERE))
    previous_source=original.source;previous_export=original.export_identity
    saved_modules={name:sys.modules.get(name) for name in ('torch','safetensors','check_nonzero_lora')}
    try:
        def save(path,value):
            path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
            return {'path':str(path),'sha256':extension.sha(path)}
        directory=fixture/'experiments'/'synthetic-updated';directory.mkdir(parents=True)
        group={'status':'COMPLETE_K6_BASE_EPOCH_BINDING_ONLY','completed_attempts':6,'pending_attempts':0,
            'policy_version':'base','synthetic':False,'partition':'train','validation_only':False,'planned_rollouts':6,
            'records':[{'synthetic_fixture_index':i} for i in range(6)],'genuine_nonzero_reward_variance':True,
            'prespecified_seeds':list(range(2026092900,2026092906)),
            'episodes':[{'rollout_index':i,'seed':2026092900+i,'reward':i%2} for i in range(6)],
            'per_attempt_epochs':[{'binding_sha256':str(i)*64} for i in range(6)]}
        metadata={'kind':extension.METADATA_KIND,'learner_source_candidate':{'path':str(extension.CANDIDATE),'sha256':extension.CANDIDATE_SHA}}
        metadata['complete_group_binding']=save(fixture/'synthetic-group.json',group)
        for name in ('group_source_admission','prepared_rollouts','published_update_result','fresh_restore_result'):
            metadata[name]=save(fixture/(name+'.json'),{'synthetic_fixture_only':True,'kind':name})
        model_receipt=json.loads((actor.LAB/'reports/root_current_model_full_hash_and_identity_resume_v3.json').read_text())
        model_receipt['boot_id']=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        info=(actor.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors').stat()
        model_receipt['current_file_identity']={key:getattr(info,attribute) for key,attribute in
            (('device','st_dev'),('inode','st_ino'),('size','st_size'),('mtime_ns','st_mtime_ns'))}
        model_receipt['synthetic_current_boot_receipt_fixture_only']=True
        metadata['current_BASE_model_identity']=save(fixture/'synthetic-current-model-identity.json',model_receipt)
        contract={'kind':extension.KIND,'rank':32,'alpha':64,'base_model':'gemma-4-31b-it-qat-w4a16-ct',
            'group_size':6,'world_size':6,'combined_token_ceiling':32768,'steps_per_fresh_complete_group':1,
            'same_group_reuse':False,'native_exact_backward_claim':False}
        state={'contract':contract,'source_sha256':json.loads(extension.CANDIDATE.read_text())['source_sha256'],
            'updates_completed':1,'applied_prepared_sha256':[metadata['prepared_rollouts']['sha256']],
            'policy_version':'synthetic-grpo31-first-update','adapter_sha256':'a'*64,
            'base_sha256':original.BASE_SHA,'status':'update_export_reload_complete_gpu_resume_evaluation_still_required',
            'rank_state_sha256':{}}
        for rank in range(6):
            state['rank_state_sha256'][str(rank)]={}
            for name in ('optimizer','rng'):
                path=directory/f'{name}-rank{rank}.pt';path.write_bytes(b'synthetic-state-file-'+str(rank).encode())
                state['rank_state_sha256'][str(rank)][name]=extension.sha(path)
        (directory/'adapter_model.safetensors').write_bytes(b'synthetic-no-tensor-payload')
        save(directory/'adapter_config.json',{'r':32,'lora_alpha':64,'target_modules':['q_proj','v_proj'],'bias':'none',
            'lora_dropout':0,'peft_type':'LORA','base_model_name_or_path':str(actor.ROOT/'models'/contract['base_model'])})
        save(directory/'adapter_manifest.json',{'adapter_dtype':'bfloat16','tensor_sha256':'a'*64,
            'safetensors_file_sha256':extension.sha(directory/'adapter_model.safetensors')})
        save(directory/'training_state.json',state)
        config={'policy_version':state['policy_version'],'policy_alias':'synthetic-grpo31-adapter','policy_checkpoint':'a'*64,
            'base_checkpoint_sha256':original.BASE_SHA,'adapter_lora_id':1,'adapter_directory':str(directory),
            'adapter_files_sha256':{name:extension.sha(directory/name) for name in original.FILES},
            'BASE_epoch_update_handoff':metadata}
        paths=(Path(actor.__file__).resolve(),Path(extension.__file__).resolve(),actor.SITE/'sitecustomize.py',actor.ACTOR_SOURCE_PACKET,extension.CANDIDATE)
        review={'kind':extension.REVIEW_KIND,'status':'PASS','learner_contract':contract,
            'policy_version':config['policy_version'],'policy_checkpoint':config['policy_checkpoint'],
            'adapter_directory':config['adapter_directory'],'adapter_files_sha256':config['adapter_files_sha256'],
            'evidence':{key:value for key,value in metadata.items() if key not in ('kind','learner_source_candidate')},
            'source_sha256':{str(path.relative_to(actor.ROOT)):extension.sha(path) for path in paths}}
        flags=('actual_complete_K6_verified','genuine_nonzero_population_variance_verified','actual_one_step_update_verified',
            'actual_atomic_export_verified','actual_fresh_six_rank_Adam_RNG_restore_verified','current_factory25_32768_backward_and_fit_verified',
            'current_BOOT_BASE_model_identity_verified')
        review.update({key:True for key in flags});review_path=fixture/'synthetic-review.json'
        metadata['independent_handoff_review']=save(review_path,review)
        check('Actual new epoch metadata helper accepts full synthetic root shape',extension.verify_new_epoch({'current_head_capture':config},state) is True)
        for flag in flags:
            review[flag]=False;metadata['independent_handoff_review']=save(review_path,review)
            reject('Missing independent '+flag,lambda:extension.verify_new_epoch({'current_head_capture':config},state))
            review[flag]=True;metadata['independent_handoff_review']=save(review_path,review)
        for key,value in (('updates_completed',2),('policy_version','wrong'),('applied_prepared_sha256',['b'*64])):
            changed=dict(state,**{key:value})
            reject('Wrong first-update state '+key,lambda:extension.verify_new_epoch({'current_head_capture':config},changed))
        invalid=copy.deepcopy(state);invalid['source_sha256']={}
        reject('Old or unreviewed learner source closure',lambda:extension.verify_new_epoch({'current_head_capture':config},invalid))
        torch=ModuleType('torch');safe=ModuleType('safetensors');shape=ModuleType('check_nonzero_lora')
        class TensorBoundary(RuntimeError):pass
        safe.safe_open=lambda *_args,**_kwargs:(_ for _ in ()).throw(TensorBoundary('Original tensor payload boundary reached'))
        shape_tree=next(node for node in ast.parse((actor.LAB/'adapters/check_nonzero_lora.py').read_text()).body
            if isinstance(node,ast.FunctionDef) and node.name=='expected_shapes')
        shape.PREFIX='base_model.model.model.language_model.layers.'
        exec(compile(ast.Module(body=[shape_tree],type_ignores=[]),'<exact original expected_shapes>','exec'),shape.__dict__)
        for module in (torch,safe,shape):sys.modules[module.__name__]=module
        original.source=SimpleNamespace(**{**vars(previous_source),'LAB':fixture})
        try:original._read_export_identity({'current_head_capture':config})
        except TensorBoundary:check('Actual original full export metadata/shape checks reach controlled tensor payload boundary',True)
        else:raise AssertionError('Expected original tensor boundary')
        configured=[]
        passive_learner=SimpleNamespace(POLICY_FACTORIES=('qat_bf16_recomputed_policy_v25',),CONTRACT=contract,
            configure_policy_factory=lambda name:configured.append(name))
        n['_prepare_BASE_learner']=lambda:passive_learner
        identity={'path':str(directory),'policy_version':config['policy_version'],'alias':config['policy_alias'],
            'rank':32,'alpha':64,'adapter_tensor_sha256':'a'*64,'adapter_file_sha256':config['adapter_files_sha256'][original.FILES[0]],
            'files_sha256':{name:config['adapter_files_sha256'][name] for name in original.FILES[1:]}}
        original.export_identity=lambda _manifest:identity
        n['configure_namespace']('RESUMHEADUPDATEDBASEOCT08SOURCE',8078,metadata)
        original_source.configure_namespace('RESUMHEADUPDATEDBASEOCT08SOURCE',8078)
        check('Original native worker bytecode/constants/defaults/closure retained at exact namespace',
            n['worker'].__code__.co_code==original_source.worker.__code__.co_code
            and n['worker'].__code__.co_consts==original_source.worker.__code__.co_consts
            and n['worker'].__defaults__==original_source.worker.__defaults__
            and n['worker'].__kwdefaults__==original_source.worker.__kwdefaults__
            and n['worker'].__closure__==original_source.worker.__closure__)
        result=n['configure_actual_export'](directory,config['policy_version'],config['policy_alias'],config['policy_checkpoint'],config['adapter_files_sha256'])
        check('Actual original configure/export body reaches all six optimizer/RNG SHA gates',result['BASE_epoch_update_handoff']==metadata and configured)
        manifest=n['build']()
        check('Actual original full build uses new source/learner/contract/site routes',manifest['current_head_capture']['BASE_epoch_update_handoff']==metadata
            and manifest['BASE_epoch_update_handoff']==metadata and manifest['current_head_capture']['adapter_directory']==str(directory))
        check('Actual current-boot original model/build guards and exact3300 bounded lifetime',manifest['resource_request']['timeout_seconds']==3300
            and manifest['original_service_lifetime_seconds']==12000 and manifest['resource_request']['physical_gpu_indices']==[0,1,5])
        argv=manifest['actor_argv'];check('Original native actor argv except real namespace/adapter metadata preserved',argv==n['_numeric_argv']()+['--lora-modules',config['policy_alias']+'='+str(directory)])
        saved_prepared,saved_argv,saved_path=actor.prepared,sys.argv,actor.Path
        saved_worker=n['worker'];saved_configure=n['_BASE_original_configure'];workers=[]
        try:
            actor.prepared=lambda:n
            handoff_path=fixture/'synthetic-handoff.json';save(handoff_path,metadata)
            sys.argv=[actor.__file__,'--prepare','--handoff',str(handoff_path),'--id',manifest['id'],'--port','8078',
                '--adapter',str(directory),'--policy-version',config['policy_version'],'--policy-alias',config['policy_alias'],
                '--policy-checkpoint',config['policy_checkpoint']]
            output=io.StringIO()
            with redirect_stdout(output):actor.main()
            check('Actual argparse prepare branch reaches original configured build without launch',json.loads(output.getvalue())['status']=='ACTUAL_EXPORT_SOURCE_PREPARED_NO_GPU_LAUNCH')
            manifest_path=n['OUT']/'manifest.json'
            class PassivePath:
                def __init__(self,path):self.path=Path(path)
                def __fspath__(self):return str(self.path)
                def resolve(self):return self.path.resolve()
                def read_text(self):return json.dumps(manifest) if self.path==manifest_path else self.path.read_text()
            actor.Path=PassivePath
            def passive_configure(identity,port):
                saved_configure(identity,port)
                n['worker']=lambda path:workers.append(path.resolve())
            n['_BASE_original_configure']=passive_configure
            sys.argv=[actor.__file__,'--worker','--manifest',str(manifest_path)]
            actor.main()
            check('Actual argparse worker branch verifies full manifest and routes to original worker boundary',workers==[manifest_path])
            prior_kind=manifest['actor_manifest_kind'];manifest['actor_manifest_kind']='foreign'
            reject('Worker CLI rejects foreign original actor kind',actor.main);manifest['actor_manifest_kind']=prior_kind
            prior_tmp=manifest['private_TMP'];manifest['private_TMP']='copied-predecessor-TMP'
            reject('Worker CLI rejects wrong identity-derived TMP',actor.main);manifest['private_TMP']=prior_tmp
        finally:
            actor.prepared,sys.argv,actor.Path=saved_prepared,saved_argv,saved_path
            n['worker']=saved_worker;n['_BASE_original_configure']=saved_configure
        verifier=extension.prepared_verifier()
        check('CPU updated verifier/resident/capture share the exact installed original contract object',verifier.contract is original
            and sys.modules['native_current_head_adapter_capture_v1'].contract is original
            and importlib.import_module('native_current_head_adapter_resident_v1').contract is original)
    finally:
        original.source=previous_source;original.export_identity=previous_export
        for name,module in saved_modules.items():
            if module is None:sys.modules.pop(name,None)
            else:sys.modules[name]=module
        shutil.rmtree(fixture)
    for path in (Path(actor.__file__),Path(extension.__file__)):
        result=subprocess.run(['/usr/bin/python3',str(path)],capture_output=True,text=True,timeout=30)
        check('Actual default-off '+path.name,result.returncode==0 and json.loads(result.stdout)['payload_reads']==0)
    check('No real framework/model/rollout modules imported',not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','triton','litellm','minisweagent')))
    print(json.dumps(dict(schema='grpo31_BASE_epoch_actor_contract_source_CPU_proof_v1',status='PASS',check_count=len(checks),checks=checks,
        synthetic_metadata_and_state_files_only=True,actual_native_tensor_payload_or_framework_checks=False,
        actual_original_verify_configure_and_build_bodies_executed=True,original_tensor_and_native_scoring_arithmetic_unchanged=True,
        actual_model_stat_read=True,current_boot_model_identity_receipt_synthetic_fixture_only=True,
        actual_model_full_hash_or_current_boot_receipt_qualified=False,real_GPU_HTTP_framework_update_restore_rollouts=0,
        source_sha256={str(path):extension.sha(path) for path in (Path(__file__),Path(actor.__file__),Path(extension.__file__),actor.SITE/'sitecustomize.py',actor.ACTOR_SOURCE_PACKET)},
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)),indent=2,allow_nan=False))


if __name__=='__main__':main()
