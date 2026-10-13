"""Stdlib-only source/identity/ingress proof; paid numeric checks are reused."""
import argparse
import ast
import copy
import fcntl
import hashlib
import importlib.util
import json
from numbers import Real
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-B1-tail-trim-learner-'
TRIM=HERE/'rl32k_baseline_audit_20261012/native_completion_tail_trim_PREP_v1/trim.py'


def load(name):
    path=HERE/(PREFIX+name+'-v1.py');spec=importlib.util.spec_from_file_location('_CPU_B1_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class Array:
    def __init__(self,rows,parent=None):self.rows=rows;self.shape=(len(rows),len(rows[0]));self.ndim=2;self.parent=parent
    def __getitem__(self,key):
        row,column=key;rows=self.rows[row]
        return Array([x[column] for x in rows],self)
    def __eq__(self,value):return Array([[x==value for x in row] for row in self.rows])
    def __or__(self,other):return Array([[x or y for x,y in zip(a,b)] for a,b in zip(self.rows,other.rows)])
    def all(self):return all(x for row in self.rows for x in row)
    def sum(self):return SimpleNamespace(item=lambda:sum(x for row in self.rows for x in row))


def proof():
    began=time.monotonic();checks=[]
    def check(name,value):assert value,name;checks.append(name)
    def rejects(name,call):
        try:call()
        except (AssertionError,ValueError):checks.append(name)
        else:raise AssertionError('Missing rejection: '+name)
    worker,parent=load('worker'),load('controller')
    native,_,_=worker.original().render_worker('large');changed,delta=worker.transform(native)
    inverse=changed
    for item in reversed(delta):inverse=inverse.replace(item['after'],item['before'],1)
    check('Whole native learner source inverse; loss/backward/objective unchanged',inverse==native)
    rejects('Wrong rendered native source rejects',lambda:worker.transform(native+'\n'))
    control=parent.source_control();transformed,changes=parent.transform(control)
    inverse=transformed
    for item in reversed(changes):inverse=inverse.replace(item['after'],item['before'])
    check('Whole copied-parent inverse',inverse==control)
    check('Preserved original backward scaling',"trainer.current_gradient_accumulation_steps=8" in changed
          and 'external_extra_divide_by8=False' in changed and 'trainer.accelerator.backward(loss)' in changed)
    check('No actor/optimizer inserted',"diagnostic_no_actor=True" in changed and 'trainer.train()' not in changed)
    ns=parent.namespace()
    check('Actual new AP/owner globals',ns['AP'].name==parent.AP_NAME and ns['OWNER']==parent.LABEL)
    accepted=transformed[transformed.index('passed=process.returncode == 0'):transformed.index('                             and footprint(durable)',transformed.index('passed=process.returncode == 0'))]
    check('Diagnostic acceptance has no2step/genuine-update gate',"result.get('actual_global_step')" not in accepted
          and "result.get('verified_genuine_GRPO_updates', 0) >= 1" not in accepted)
    check('Success requires native finite loss/nonzero gradient/closed trace/no optimizer',all(x in transformed for x in
          ["result.get('native_loss_finite') is True","result.get('nonzero_actual_gradient') is True","result.get('actual_optimizer_calls')==0","result.get('learner_memory_trace',{}).get('closed') is True"]))
    # Execute the EXACT frozen trim function using a Python-only metadata facade.
    # It is not a Tensor/gradient/CUDA numerical qualification.
    tree=ast.parse(TRIM.read_text());statements=[n for n in tree.body if isinstance(n,(ast.Assign,ast.FunctionDef))]
    module=ast.fix_missing_locations(ast.Module(body=statements,type_ignores=[]))
    scope=dict(torch=SimpleNamespace(is_tensor=lambda x:isinstance(x,Array)),Real=Real)
    exec(compile(module,str(TRIM)+':CPU-facade','exec'),scope);trim=scope['trim_completion_tail']
    def inputs():
        return dict(completion_ids=Array([[3]*155+[106]+[0]*9]),completion_mask=Array([[1]*156+[0]*9]),
                    prompt_ids=object(),prompt_mask=object(),advantages=object(),num_items_in_batch=object(),
                    old_per_token_logps=Array([[.5]*165]),ref_per_token_logps=None,
                    sampling_per_token_logps=Array([[.4]*165]),tool_mask=Array([[1]*165]),importance_sampling_ratio=.75)
    original=inputs();trimmed=trim(original)
    check('165→156 completion views, original dict untouched',trimmed is not original and trimmed['completion_ids'].shape==(1,156)
          and original['completion_ids'].shape==(1,165) and trimmed['completion_ids'].parent is original['completion_ids'])
    check('Original prompt/advantage/num_items scalar object identity',all(trimmed[k] is original[k] for k in ('prompt_ids','prompt_mask','advantages','num_items_in_batch','importance_sampling_ratio')))
    check('All per-completion correspondence shortened equally',all(trimmed[k].shape==(1,156) for k in ('old_per_token_logps','sampling_per_token_logps','tool_mask','completion_mask')))
    check('Original native stop token preserved',trimmed['completion_ids'].rows[0][-1]==106)
    full=inputs();full['completion_mask']=Array([[1]*165]);check('Unpadded input identity preserved',trim(full) is full)
    for name,mutate in [('nonbinary_mask',lambda d:d['completion_mask'].rows[0].__setitem__(0,.5)),
                        ('mask_hole',lambda d:d['completion_mask'].rows[0].__setitem__(0,0)),
                        ('nonPAD_tail',lambda d:d['completion_ids'].rows[0].__setitem__(164,4)),
                        ('correspondence_mismatch',lambda d:d.__setitem__('old_per_token_logps',Array([[.5]*164])))]:
        bad=inputs();mutate(bad);rejects(name,lambda:trim(bad))
    bad=inputs();bad['completion_ids']=Array([[3]*165,[3]*165]);rejects('B2 rejects conditional B1 adapter',lambda:trim(bad))
    check('Trim source exact frozen hash',hashlib.sha256(TRIM.read_bytes()).hexdigest()==worker.TRIM_SHA)
    check('No clone/copy/offload calls in trim',not any(isinstance(n,ast.Attribute) and n.attr in ('clone','cpu','to','contiguous') for n in ast.walk(tree)))
    plan=dict(GPU_UUIDs=['GPU-'+str(i) for i in range(6)],allowed_CPU_ids=list(range(26)),
              private_cache_path=str(ns['DURABLE_BASE']/(parent.LABEL+'-cache')),
              worker=dict(path=str(HERE/(PREFIX+'worker-v1.py'))),read_only_model_mounts=[],environment=ns['PRIVATE_CACHE_ENV'])
    command=ns['consumer_command'](plan,ns['DURABLE_BASE']/parent.LABEL,[0,1,2,3])
    check('Actual command600s/kill5/48GiB/4CPU/DAC/readonly copied env', '600s' in command and '--kill-after=5s' in command
          and command[command.index('--memory')+1]=='48g' and command[command.index('--cpus')+1]=='4'
          and command[command.index('--cap-add')+1]=='DAC_READ_SEARCH' and not any('keeper' in x for x in command))
    with tempfile.TemporaryDirectory(prefix='B1-trim-ingress-') as tmp:
        root=Path(tmp);lab=root/'grpo_workstation_lab/orchestration';(lab/'gpu-leases').mkdir(parents=True)
        uuids=plan['GPU_UUIDs'];paths=[lab/'lease.lock',*[lab/'gpu-leases'/(u+'.lock') for u in sorted(uuids)]];handles=[]
        try:
            for i,path in enumerate(paths):
                h=path.open('w+');fcntl.flock(h,fcntl.LOCK_SH if i==0 else fcntl.LOCK_EX);handles.append(h)
            job=root/parent.LABEL;output=job/'worker';output.mkdir(parents=True);ap=root/'AP.json';ap.write_text('{}\n')
            ns['ROOT']=root;ns['AP']=ap
            queued=dict(gpus=list(range(6)),timeout_seconds=700,kind='diagnostic',cpu_threads=4,max_ram_gib=64,
                max_gpu_memory_mib=parent.CAPS,source_sha256={str(ap):hashlib.sha256(ap.read_bytes()).hexdigest()})
            launch=dict(pid=os.getpid(),uuids=uuids,source_sha256=queued['source_sha256'])
            joined=dict(queue_label=parent.LABEL,GPU_UUIDs=uuids,learner_caps_mib=parent.CAPS)
            def write(q=queued,l=launch):
                raw=(json.dumps(q)+'\n').encode();(job/'job.json').write_bytes(raw)
                (job/'launch.json').write_text(json.dumps({**l,'job_sha256':hashlib.sha256(raw).hexdigest()}))
            write();check('Actual all7 temporary ownFD ingress',ns['queue_ingress'](output,joined)['requested_lock_count']==7)
            for name,key,value in [('wrong_kind','kind','performance'),('wrong_timeout','timeout_seconds',180),('missing_GPU','gpus',[0,1,2,3,4]),('wrong_RAM','max_ram_gib',48)]:
                bad=dict(queued);bad[key]=value;write(bad);rejects(name,lambda:ns['queue_ingress'](output,joined))
            write();fcntl.flock(handles[-1],fcntl.LOCK_UN);rejects('Unheld lease rejects',lambda:ns['queue_ingress'](output,joined));fcntl.flock(handles[-1],fcntl.LOCK_EX)
        finally:
            for h in handles:h.close()
    sources={str(HERE/(PREFIX+x+'-v1.py')):hashlib.sha256((HERE/(PREFIX+x+'-v1.py')).read_bytes()).hexdigest() for x in ('worker','controller','CPUproof')}
    return dict(schema='baseline32k_large_B1_tail_trim_learner_CPUproof_v1',passed=True,CPU_only=True,
                checks=checks,check_count=len(checks),seconds=time.monotonic()-began,source_sha256=sources,
                native_worker_render_sha256=hashlib.sha256(native.encode()).hexdigest(),rendered_worker_sha256=hashlib.sha256(changed.encode()).hexdigest(),
                worker_inverse=delta,parent_inverse=changes,framework_GPU_Docker_queue_calls=0,
                reused_numeric_proofs=['Frozen native_completion_tail_trim CPUproof_v2; no framework rerun',
                    'Root closed native-tail-trim CUDAv2 all12 FW+dQ/dK/dV sameCPUFP64 reference cases on SM120/SM89'],
                held=['Actual nativeB1 full loss/backward capacity','finite/nonzero fullmodel gradients','training quality','complete GRPO/q/optimizer','performance/MFU'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prove',action='store_true')
    if parser.parse_args().prove:
        value=proof();output=HERE/(PREFIX+'CPUproof-v1.json');assert not output.exists()
        output.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:value[k] for k in ('passed','check_count','seconds')}))
    else:print('{"default_off":true,"framework_GPU_Docker_calls":0}')
