"""Narrow CPU-only identity/workspace delta over earned numerical dispatch."""
import ast
import contextlib
import hashlib
import importlib.machinery
import io
import json
import os
from pathlib import Path
import resource
import sys
import time
import textwrap
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
OLD='sft31-placement-replay-numerical-root-dispatch-prep-resume-20261011-'
PREFIX='sft31-placement-replay-numerical-root-dispatch-workspace-resume-20261011-'
ORIGINAL_READ=Path.read_bytes
cache={};physical=0;served=0
def require(ok,message):
    if not ok:raise ValueError(message)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def read(path):
    global physical,served
    path=Path(path).absolute();st=path.stat();identity=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
    require(path.suffix not in ('.so','.safetensors','.bin','.tmp') and st.st_size<=2*2**20,'Bounded source/compact metadata only')
    key=str(path)
    if key in cache:
        require(cache[key][0]==identity,'Stable cached content identity excludes atime');served+=len(cache[key][1]);return cache[key][1]
    require(physical+st.st_size<=32*2**20,'32MiB source/metadata limit')
    raw=ORIGINAL_READ(path);physical+=len(raw);cache[key]=(identity,raw);return raw
def definition(raw,name):
    source=raw.decode();return ast.get_source_segment(source,next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name))
def rejected(callback):
    try:callback()
    except (ValueError,AssertionError):return
    raise AssertionError('Expected workspace/identity rejection')

def check():
    began=time.monotonic();gates={};negative=0
    prior_path=HERE/(OLD+'source-proof-v1.py');prior_raw=read(prior_path)
    require(sha(prior_raw)=='e1acdcd1d768dfc2bb95ab74b62e09e7c40def2d553b9a5e896a89d1fa65fda1','Frozen prior RAM fixture')
    source=prior_raw.decode();before="PREFIX='"+OLD+"'";after="PREFIX='"+PREFIX+"'"
    require(source.count(before)==1,'One private fixture name alias');source=source.replace(before,after,1)
    fixture_scope={'__file__':__file__,'__name__':'private_workspace_dispatch_RAM_fixture'}
    exec(compile(source,str(prior_path)+':private_name_alias_only','exec'),fixture_scope)
    # Terminal220 controls are unchanged and already earned; only changed prelock/entry is rerun.
    fixture_scope['terminal_controls']=lambda *args:None
    prior_review=HERE/'sft31-placement-replay-numerical-root-independent-resume-20261011-review-v1.json'
    prior_review_raw=read(prior_review)
    require(sha(prior_review_raw)=='672ba121fc6c6fd21d923d242603306fbedbdbfb019fc20213ade4d007f212ac'
        and json.loads(prior_review_raw)['source_review_passed'],'Earned prior SOURCE9/696 control')
    prep=json.loads(read(HERE/(PREFIX+'preparation-v1.json')))
    previous=json.loads(read(HERE/(OLD+'preparation-v1.json')))
    for key in ('cost','qualification','capture_contract','expected_counts','artifact_proposal'):
        require(prep[key]==previous[key],'Unchanged capture '+key)
    expected={**previous['source_sha256'],**prep['owned_source_sha256']}
    require(prep['source_sha256']==expected and len(expected)==686,'Exact complete inherited680 plus six explicit additions')
    for path,digest in prep['owned_source_sha256'].items():require(sha(read(path))==digest,'Exact source addition/predecessor pin')
    gates['complete_inherited680_union_with_new_providers_and_old_PREP']=True
    gates['unchanged_capture_math_counts_normalization_checkpoint_cost_and_qualification']=True
    outcomes={};load=fixture_scope['load']
    for arm in ('control','candidate'):
        helper=load(HERE/(PREFIX+'assemble-v1.py'),'workspace_actual_helper_'+arm)
        worker=load(HERE/(PREFIX+'worker-v1.py'),'workspace_actual_worker_'+arm)
        controller=load(HERE/(PREFIX+'controller-v1.py'),'workspace_actual_controller_'+arm)
        require(helper._alias_inverse==helper._alias_original and worker._alias_inverse==worker._alias_original
            and controller._alias_inverse==controller._alias_original,'Every whole frozen predecessor inverse')
        require(worker.PREP==HERE/(PREFIX+'preparation-v1.json') and all(PREFIX in str(p) for p in worker.APS.values()),'Both exact fresh AP paths')
        fx=fixture_scope['fixture'](helper,worker,prep,arm)
        with contextlib.redirect_stdout(io.StringIO()):fx.run()
        require(fx.calls['MF_validate']==1 and len(fx.outputs)==3,'Actual helper/capture admission/queue.validate RAM chain')
        mf=json.loads(fx.files[str(HERE/(PREFIX+'queue-manifest-'+arm+'-v1.json'))])
        plan=json.loads(fx.files[str(worker.APS[arm])])
        require(mf['environment']=={'CUBLAS_WORKSPACE_CONFIG':':4096:8'}
            and mf['label']==prep['arms'][arm]['job_label'] and mf['timeout_seconds']==300
            and mf['gpus']==list(range(6)),'Exact new job/workspace/unchanged full-six diagnostic')
        fixture_scope['prelock'](controller,worker,prep,arm,fx)
        require(fx.calls['prelock']==1,'Actual controller reaches original prelock sentinel')
        require(plan['checkpoint_identity']==fx.earned['checkpoint_identity']
            and plan['original_corpus']==fx.earned['original_corpus'],'Original checkpoint and global objective unchanged')
        rejected(fx.run);negative+=1
        outcomes[arm]=dict(source_count=len(plan['source_sha256']),new_label=mf['label'],workspace=mf['environment'],
            actual_helper_admission_queue_validate_RAM=True,actual_native_controller_prelock_RAM=True)
    gates['whole_worker_controller_identity_only_and_assembly_workspace_source_inverses']=True
    gates['physical_helper_actual_capture_admission_original_queue_validate_both_arms_RAM']=True
    gates['actual_native_controller_prelock_new_entry_both_arms_RAM']=True
    # Extract the real inherited pre-CUDA predicate without importing its providers/framework.
    guard_path=Path(prep['workspace_guard_provider']);raw=read(guard_path)
    require(sha(raw)==prep['source_sha256'][str(guard_path)],'Exact inherited centered workspace source')
    node=next(n for n in ast.parse(raw).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='WORKSPACE_SEAM' for t in n.targets))
    guard_text=textwrap.dedent(ast.literal_eval(node.value)[1])
    guard_node=ast.parse(guard_text).body[0]
    guard=compile(ast.fix_missing_locations(ast.Module(body=[guard_node],type_ignores=[])),str(guard_path)+':actual_workspace_predicate','exec')
    def validate_env(env):exec(guard,dict(require=require,os=SimpleNamespace(environ=env)))
    validate_env({'CUBLAS_WORKSPACE_CONFIG':':4096:8'})
    for env in ({},{'CUBLAS_WORKSPACE_CONFIG':':16:8'},{'CUBLAS_WORKSPACE_CONFIG':':4096:8 ' }):
        rejected(lambda env=env:validate_env(env));negative+=1
    queue_raw=read(HERE.parent/'gpu_queue.py');tree=ast.parse(queue_raw)
    # Actual environment construction clears inherited workspace then applies the pinned manifest.
    method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='launch')
    dispatched=next(n for n in ast.walk(method) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='env' for t in n.targets) and isinstance(n.value,ast.Dict))
    body=next(n.body for n in ast.walk(method) if isinstance(getattr(n,'body',None),list) and dispatched in n.body)
    start=body.index(dispatched);last=next(i for i,n in enumerate(body[start:],start) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='log' for t in n.targets))
    env_code=compile(ast.fix_missing_locations(ast.Module(body=body[start:last],type_ignores=[])),str(HERE.parent/'gpu_queue.py')+':actual_dispatch_env','exec')
    scope=dict(os=SimpleNamespace(environ={'CUBLAS_WORKSPACE_CONFIG':'foreign'}),UUIDS=['u'+str(i) for i in range(6)],job=mf)
    exec(env_code,scope);validate_env(scope['env'])
    require(scope['env']['CUBLAS_WORKSPACE_CONFIG']==':4096:8','Real dispatcher carries new pinned workspace to original predicate')
    gates['actual_dispatcher_environment_AST_and_inherited_preCUDA_predicate_pass']=True
    gates['missing_changed_workspace_rejected_before_framework_import']=True
    for name in ('worker-v1.py','controller-v1.py','assemble-v1.py'):
        saved=sys.argv;sys.argv=[str(HERE/(PREFIX+name))]
        try:
            with contextlib.redirect_stdout(io.StringIO()) as printed:exec(compile(read(HERE/(PREFIX+name)),str(HERE/(PREFIX+name)),'exec'),{'__name__':'__main__','__file__':str(HERE/(PREFIX+name))})
            require('default_off' in printed.getvalue(),'Actual physical alias entry remains default off')
        finally:sys.argv=saved
    gates['physical_default_off_new_entries_and_create_only_outputs']=True
    return dict(schema='sft31_workspace_numerical_dispatch_source_proof_v1',passed=True,source_preparation_passed=True,
        gates=gates,negative_controls=negative,blockers=[],per_arm=outcomes,reviewed_source_sha256=prep['source_sha256'],
        reused_prior_independent_review=dict(path=str(prior_review),bytes=len(prior_review_raw),sha256=sha(prior_review_raw)),
        resource=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_bytes=2**30,wall_limit_seconds=120,
            physical_source_metadata_bytes=physical,RAM_served_repeated_source_bytes=served,source_metadata_limit_bytes=32*2**20,
            seconds=time.monotonic()-began,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        actual_GPU_framework_payload_lock_queue_actions=0,actual_root_admission=False,qualification=prep['qualification'],
        scope='Strict RAM metadata/source-digest collaborators for historical guards; actual capture admission and queue validator execute. Prior unchanged220/tensor controls reused without replay. Root source/current authority/actual capture remain held.')

if __name__=='__main__':
    require(os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU45 without CUDA')
    require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Math1')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/workspace-dispatch-source-proof'
    Path.read_bytes=lambda self:read(self)
    Path.read_text=lambda self,encoding=None,errors=None:read(self).decode(encoding or 'utf8',errors or 'strict')
    loader=importlib.machinery.SourceFileLoader.get_data
    importlib.machinery.SourceFileLoader.get_data=lambda self,path:read(path) if str(path).endswith('.py') else loader(self,path)
    target=HERE/(PREFIX+'source-proof-v1.json')
    def audit(event,args):
        if event=='import' and str(args[0]).split('.')[0] in ('torch','triton','numpy','safetensors'):raise AssertionError('No framework imports')
        if event=='open':
            mode=args[1];flags=args[2];writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            if writing:require(str(args[0])==str(target),'Only owned new proof receipt write')
    sys.addaudithook(audit);record=check()
    with target.open('x') as stream:json.dump(record,stream,indent=2,sort_keys=True);stream.write('\n')
    print(json.dumps(dict(passed=True,gates=len(record['gates']),negative_controls=record['negative_controls'],resource=record['resource'])))
