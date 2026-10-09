"""Tiny source/qualification/owned-container proof, no Docker or framework."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
WORKER = HERE/'e2b_graph_patch_collection_regrade_resume_20261008.py'
PREP = HERE/'e2b-graph-cycle-resume-patch-collection-regrade-resume-20261008-preparation-v1.json'


def run():
    began = time.monotonic(); assert len(os.sched_getaffinity(0)) == 1
    spec = importlib.util.spec_from_file_location('patch_regrade_source', WORKER)
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    checks = []
    def check(name, ok):
        assert ok, name
        checks.append({'name': name, 'passed': True})
    def reject(name, callback):
        try: callback()
        except (ValueError, KeyError): check(name, True)
        else: check(name, False)
    plan = json.loads(PREP.read_text())
    reject('held CPU plan rejects', lambda: worker.admit(plan, {45}, {'CUDA_VISIBLE_DEVICES': ''}))
    actual = copy.deepcopy(plan); actual.update(dispatch_allowed=True, default_off=False)
    missing = copy.deepcopy(actual); missing['grader_image']['id'] = None
    reject('missing root image ID fails before Docker', lambda: worker.admit(missing, {45}, {'CUDA_VISIBLE_DEVICES': ''}))
    actual['grader_image']['id'] = 'sha256:'+'a'*64
    # Source checks here use immutable tiny synthetic link; full pinned source scan is root-run admission.
    actual['source_sha256'] = {str(WORKER): worker.sha(WORKER)}
    worker.admit(actual, {45}, {'CUDA_VISIBLE_DEVICES': ''})
    check('contract-shaped CPU admission with explicit synthetic image ID', True)
    for key,value in [('default_off', True), ('genuine_K6_update_or_quality_qualified', True),
                       ('original_GPU_receipt_failed_retained', False), ('old_qualification_guard_failed_retained', False)]:
        wrong=copy.deepcopy(actual);wrong[key]=value
        reject('reject '+key, lambda wrong=wrong: worker.admit(wrong,{45},{'CUDA_VISIBLE_DEVICES':''}))
    wrong=copy.deepcopy(actual);wrong['policy']['new_rollouts']=1
    reject('cannot create or repeat rollout',lambda:worker.admit(wrong,{45},{'CUDA_VISIBLE_DEVICES':''}))
    reject('cannot initialize CUDA',lambda:worker.admit(actual,{45},{'CUDA_VISIBLE_DEVICES':'0'}))
    reject('oneCPU only',lambda:worker.admit(actual,{44,45},{'CUDA_VISIBLE_DEVICES':''}))
    wrong=copy.deepcopy(actual);wrong['source_sha256'][str(WORKER)]='0'*64
    reject('source pin changed',lambda:worker.admit(wrong,{45},{'CUDA_VISIBLE_DEVICES':''}))
    log=Path(plan['old_pytest_log']['path']).read_text();result={'resolved':False,'failure_stage':'pytest','pytest_exit_code':2}
    check('specific immutable changed-line collection error accepted',worker.classify(result,log)['canonical_reward']==0.)
    for text in ('KeyboardInterrupt','INTERNALERROR','Fatal Python error','ModuleNotFoundError','ImportError:','TimeoutError','No space left on device'):
        reject('reject actual '+text,lambda text=text:worker.classify(result,log+'\n'+text))
    for key,value in [('resolved',True),('failure_stage','test_patch_apply'),('pytest_exit_code',1),('pytest_exit_code',3)]:
        changed=copy.deepcopy(result);changed[key]=value
        reject('reject changed canonical '+key,lambda changed=changed:worker.classify(changed,log))
    reject('generic collection error not sufficient',lambda:worker.classify(result,'ERROR collecting tests/test_other.py\n1 error during collection'))
    node=next(n for n in ast.parse(Path(plan['patched_project_source']['path']).read_text()).body
              if isinstance(n,ast.FunctionDef) and n.name=='get_parameterless_sub_dependant')
    check('single generated changed-line return seam',isinstance(node.body[0],ast.Return)
          and ast.unparse(node.body[0])=='return get_dependant(path=path, call=depends.dependency, security_scopes=use_security_scopes, scope=depends.scope)')
    params=SimpleNamespace(Depends=object,Security=type('Security',(),{}))
    namespace={'params':params,'Dependant':object,'List':list,'get_dependant':lambda **x:x}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'immutable-patch-function','exec'),namespace)
    depends=SimpleNamespace(dependency=lambda:None,scope='request')
    try:namespace['get_parameterless_sub_dependant'](depends=depends,path='/')
    except UnboundLocalError as error:check('generated-line local binding deterministically fails without environment imports',"use_security_scopes" in str(error))
    else:check('generated-line must fail',False)
    original=copy.deepcopy(node);original.body=original.body[1:]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[original],type_ignores=[])),'baseline-function','exec'),namespace)
    check('same function before patch succeeds under same pure fixture',namespace['get_parameterless_sub_dependant'](depends=depends,path='/')['security_scopes']==[])
    name='e2b-regrade-owner';nonce='nonce';workspace=Path('/fixture/workspace');image='image'
    owned=[{'Id':'a'*64,'Name':'/'+name,'Config':{'Image':image,'Labels':{'e2b.regrade_nonce':nonce},'Cmd':['sleep','130']},'HostConfig':{'Memory':7*2**30,'NanoCpus':10**9,'CpusetCpus':','.join(map(str, sorted(os.sched_getaffinity(0)))),'NetworkMode':'none','DeviceRequests':None,'Devices':[],'Privileged':False},'Mounts':[{'Source':str(workspace),'Destination':'/workspace'}]}]
    check('exact owned immutable CID recognized',worker.owned_container(owned,name,nonce,workspace,image,'a'*64)=='a'*64)
    for key,value in [('Id','b'*64),('Name','/foreign')]:
        changed=copy.deepcopy(owned);changed[0][key]=value
        reject('reject recycled/foreign container '+key,lambda changed=changed:worker.owned_container(changed,name,nonce,workspace,image,'a'*64))
    for key,value in [('Image','foreign'),('Labels',{'e2b.regrade_nonce':'foreign'})]:
        changed=copy.deepcopy(owned);changed[0]['Config'][key]=value
        reject('reject container '+key,lambda changed=changed:worker.owned_container(changed,name,nonce,workspace,image,'a'*64))
    changed=copy.deepcopy(owned);changed[0]['Mounts'][0]['Source']='/foreign'
    reject('reject foreign workspace mount',lambda:worker.owned_container(changed,name,nonce,workspace,image,'a'*64))
    for key,value in [('Memory',8*2**30),('NanoCpus',2*10**9),('CpusetCpus','0,1'),('NetworkMode','bridge'),('DeviceRequests',[{'Count':-1}]),('Privileged',True)]:
        changed=copy.deepcopy(owned);changed[0]['HostConfig'][key]=value
        reject('reject actual Docker '+key,lambda changed=changed:worker.owned_container(changed,name,nonce,workspace,image,'a'*64))
    changed=copy.deepcopy(owned);changed[0]['Config']['Cmd']=['sleep','365d']
    reject('reject inherited365day container lifetime',lambda:worker.owned_container(changed,name,nonce,workspace,image,'a'*64))
    raw=WORKER.read_text();tree=ast.parse(raw)
    check('original canonical verify body unchanged delegated once',raw.count('runner.verify(task, patch,')==1 and '.resolved =' not in raw)
    check('outer cleanup independent of original verify chown',raw.index('runner.command, runner.docker_args = original_command, original_docker_args')<raw.index("if launched:")<raw.index("require(not launched or cleanup['verified_closed']"))
    check('bounded lifetime plus cleanup reserves total150',worker.POLICY['work_seconds']+worker.POLICY['cleanup_seconds']==worker.POLICY['worker_seconds']==150
          and 'args[-1] = str(lifetime)' in raw and 'min(actual_timeout, 5)' in raw)
    check('top-level stdlib imports only',all(not (isinstance(n,ast.Import) and any(a.name.startswith(('torch','numpy','triton','transformers')) for a in n.names)) for n in tree.body))
    proc=subprocess.run([sys.executable,str(WORKER)],capture_output=True,text=True,check=True,timeout=5,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    check('default-off no Docker/GPU/framework',json.loads(proc.stdout)=={'dispatch_allowed':False,'GPU_HTTP_Docker_framework_calls':0})
    return {'schema':'e2b_patch_collection_regrade_CPU_source_proof_v1','status':'PASS','worker_sha256':worker.sha(WORKER),'proof_source_sha256':worker.sha(__file__),'checks':checks,'checks_count':len(checks),'CPU_affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,'maximum_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'Docker_GPU_HTTP_framework_model_or_raw_density_calls':0,'specific_patch_and_retained_log_source_checked':True,'new_actual_reward_assessed':False,'scope':'Pure classifier/changed-line AST/owner identity/source/defaultoff; actual Docker regrade and container lifecycle not executed.'}

if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True))
