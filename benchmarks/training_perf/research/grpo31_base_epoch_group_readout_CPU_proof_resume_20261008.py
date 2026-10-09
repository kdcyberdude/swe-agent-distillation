"""Tiny source/restore/admission proof for future seed1; no new GPU data read."""
import ast
import copy
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
CHECKS=[]


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load(name):
    p=HERE/(name+'_resume_20261008.py');spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def check(name,value):
    if not value:raise AssertionError(name)
    CHECKS.append(dict(name=name,PASS=True))


def reject(name,fn):
    try:fn()
    except (ValueError,KeyError,TypeError):check(name,True)
    else:raise AssertionError('Expected rejection: '+name)


def main():
    began=time.monotonic();os.sched_setaffinity(0,{36,37});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    sys.path.insert(0,str(HERE));m=load('grpo31_base_epoch_group_readout')
    inverse=copy.deepcopy(m._tree);replacements={v:k for k,v in m.REPLACEMENTS.items()}
    for parent in ast.walk(inverse):
        if isinstance(parent,ast.Constant) and isinstance(parent.value,str) and parent.value in replacements:parent.value=replacements[parent.value]
        if isinstance(parent,ast.Compare) and ast.unparse(parent) in ("manifest['bounded_attempt_index'] == 1","actual['rollout_index'] == 1"):parent.comparators[0].value=0
        if isinstance(parent,ast.Subscript) and ast.unparse(parent) in ("manifest['episodes'][1]","plan['seeds'][1]"):parent.slice.value=0
        if isinstance(parent,ast.BoolOp):
            for i,n in enumerate(parent.values):
                if isinstance(n,ast.BoolOp) and ast.unparse(n).startswith("episode['source_function_code_unchanged'] is False and"):
                    parent.values[i]=ast.parse("episode['source_function_code_unchanged'] is True",mode='eval').body
    check('all original strict reader AST exact after metadata inverse',ast.dump(inverse,include_attributes=False)==ast.dump(m.prior._tree,include_attributes=False))
    old_assess=next(n for n in m.prior._tree.body if isinstance(n,ast.FunctionDef) and n.name=='assess')
    new_assess=next(n for n in m._tree.body if isinstance(n,ast.FunctionDef) and n.name=='assess')
    def density(fn):return next(n for n in fn.body if isinstance(n,ast.For) and ast.unparse(n.target)=='(index, (call, training, case))')
    check('original all-action density loop AST exact',ast.dump(density(old_assess),include_attributes=False)==ast.dump(density(new_assess),include_attributes=False))
    check('same source all-row/affinity helpers',m.numeric_episode_gate is m.prior.numeric_episode_gate
        and m.service_affinity_gate is m.prior.service_affinity_gate and m.episode_affinity_gate is m.prior.episode_affinity_gate)
    original_episode={'result':{'toy':'complete'}};original_result={'toy':'report'};original_verification={'current_native_logprobs':[-1.]}
    oldread=lambda p:original_episode
    oldverify=lambda *a,**k:original_verification
    namespace={'read':oldread};authority=SimpleNamespace(verify_call=oldverify)
    def body():
        check('passive read returns exact original object',namespace['read'](Path('bounded-episode-result.json')) is original_episode)
        check('passive CURRENT returns exact original object',authority.verify_call({'policy':'toy'},{'generated':[3]},{'path':'toy','sha256':'toy'},{'path':'capacity','sha256':'toy'}) is original_verification)
        return original_result
    captured=m.observe(body,authority,namespace)
    check('exact report/episode/current objects retained',captured[0] is original_result and captured[1] is original_episode['result']
        and captured[2][0]['verified'] is original_verification)
    check('successful read/verify restoration',namespace['read'] is oldread and authority.verify_call is oldverify)
    reject('failed original assessment propagated',lambda:m.observe(lambda:(_ for _ in ()).throw(ValueError('original')),authority,namespace))
    check('failed read/verify restoration',namespace['read'] is oldread and authority.verify_call is oldverify)
    reject('missing episode cannot export',lambda:m.observe(lambda:original_result,authority,namespace))
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        t=Path(temp);prep=t/'prep.json';gpuplan=t/'GPUplan.json';manifest=t/'GPUmanifest.json';peer=t/'peer.json';admitted=t/'CPUplan.json'
        for p in (prep,gpuplan,manifest,peer):p.write_text('{}')
        m.CPU_PREP=prep;m.ADMITTED=admitted
        prepared=dict(dispatch_admitted=False,default_off=True,GPU_manifest=None,GPU_admitted_plan=None,source_sha256={},policy='unchanged')
        pin=lambda p:dict(path=str(p),sha256=sha(p))
        actual=dict(prepared,dispatch_admitted=True,default_off=False,GPU_manifest=pin(manifest),GPU_admitted_plan=pin(gpuplan),root_source_admission=pin(peer))
        actual['source_sha256']={str(p):sha(p) for p in (prep,gpuplan,manifest,peer)}
        m.admission(actual,prepared,admitted);check('synthetic actual root CPU metadata admission',True)
        for name,mutation in [('held CPU rejected',lambda p:p.__setitem__('default_off',True)),
            ('changed policy rejected',lambda p:p.__setitem__('policy','changed')),
            ('missing actual GPU pin',lambda p:p.__setitem__('GPU_manifest',None)),
            ('extra source rejected',lambda p:p['source_sha256'].__setitem__('extra','0'*64)),
            ('changed root review rejected',lambda p:p['root_source_admission'].__setitem__('sha256','0'*64)),
            ('unapproved metadata extra',lambda p:p.__setitem__('extra',True))]:
            changed=copy.deepcopy(actual);mutation(changed);reject(name,lambda:m.admission(changed,prepared,admitted))
    check('original mean.02/max.10 preserved',"dict(mean_abs=.02,max_abs=.10)" in m.prior.PRIOR.with_name('grpo31_genuine_readout_resume_20261008.py').read_text())
    check('no framework imports',not any(n in sys.modules for n in ('torch','numpy','vllm','transformers','triton','litellm','minisweagent')))
    paths=[Path(__file__),Path(m.__file__),m.PRIOR,HERE/'grpo31_base_epoch_group_v2_resume_20261008.py',
        HERE/'grpo31_base_epoch_group_episode_resume_20261008.py',HERE/'grpo31_base_epoch_group_supervisor_resume_20261008.py']
    value=dict(schema='grpo31_BASE_epoch_seed1_readout_CPU_proof_v1',status='PASS',checks=CHECKS,
        new_actual_sourcearchives_read=False,new_actual_episode_or_CURRENT_values_assessed=False,
        original_density_loop_AST_exact=True,source_sha256={str(p):sha(p) for p in paths},
        reused_proofs=['Original archived recovery all21/9821 earned','169case/current/partial/full math synthetic checks','20seed1 source/index/kwdefaults/handoff checks'],
        scope='Source-route, passive same-object capture/restoration and root CPU metadata synthetic checks; actual archive/runtime gates remain original pinned functions.',
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,framework_imports=0,services=0))
    path=HERE/'grpo31-base-epoch-group-seed1-resume-20261008-readout-CPU-proof-v1.json'
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(CHECKS),path=str(path),sha256=sha(path),CPU_resources=value['CPU_resources'])))


if __name__=='__main__':main()
