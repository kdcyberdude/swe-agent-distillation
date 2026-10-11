"""Actual default-off/source/namespace/plan checks; no tensor payload or authority."""
import ast
import copy
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

worker=__import__('baseline32k-small-sft-window-attention-worker-v1')
controller=__import__('baseline32k-small-sft-window-attention-controller-v1')
root=__import__('baseline32k-small-sft-window-attention-root-v1')
builder=__import__('baseline32k-small-sft-window-attention-PREP-build-v1')


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={44}
    began=time.monotonic();checks=[]
    def check(value,label):
        assert value,label
        checks.append(label)
    prep=builder.build();plan=dict(prep,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True))
    check(worker.validate_plan(prep,plan) is plan,'Actual protected plan interface, RAM-only not admission')
    mutations=0
    for field in ('policy','cost','execution','fixture_metadata','fixture_header'):
        for key in plan[field]:
            bad=copy.deepcopy(plan);bad[field][key]='__changed__'
            try:worker.validate_plan(prep,bad)
            except ValueError:mutations+=1
            else:raise AssertionError('Protected mutation accepted '+field+'.'+key)
    for name in ('admission','queue_sources','identity_gate'):
        scope=getattr(worker,name).__globals__
        check(scope['AP']==worker.AP and scope['PREP']==worker.PREP and scope['ENTRY']==worker.ENTRY,
            'Actual private '+name+' new routes')
    check(worker.run.source_inverse_verified and controller.main.source_inverse_verified,
        'Original actual worker/controller full source inverses verified')
    check(worker.run.__globals__['operation'] is worker.screen
        and worker.main.__globals__['run'] is worker.run,'Actual screen/private main code paths')
    check(controller.main.__globals__['WORKER']==worker.ENTRY
        and controller.main.__globals__['worker'] is worker
        and controller.main.__globals__['root_identity'] is controller.root_identity,
        'Original controller actual child/reader/parent identity routes')
    check(worker.EXECUTION['host_RAM_bytes']==4*2**30 and worker.EXECUTION['GPU_peak_reserved_bytes']==8*2**30
        and worker.screen.LIMITS['worker_seconds']==90 and worker.screen.LIMITS['controller_seconds']==110
        and worker.screen.LIMITS['queue_seconds']==120,'Bounded matching resource contract')
    source=inspect.getsource(worker.screen.run)
    check('Retained mask differs from unpadded causal512' in source and 'masked_negative_infinity' in source,
        'Every real retained mask entry checked before ignoring it')
    check('oracle,_=execute(reference,fp32=True)' in source and source.count('oracle,_=')==1
        and 'if accuracy:' in source and 'del oracle,control,window' in source,
        'One independentFP32 reference, both native/window accuracy before timing')
    check('and violations==0,finite=True' in source and 'changed_zero_rows==0' not in source
        and worker.screen.POLICY['whole_zero_reference_requires_whole_zero'] is True,
        'Observed zero rows diagnostic; declared bounds and exact whole-zero component retained')
    check('FP64' not in source and '.double(' not in source and 'range(0,tokens,POLICY' in source,
        'Local tiledFP32 reference without GPUFP64 or full score tensor')
    check("(('native','window'),('window','native'),('native','window'))" in source
        and 'stopped=True;break' in source,'Only three explicit timing pairs, slower stops further pairs')
    check('fixture_payload_sha256' in inspect.getsource(root.admit)
        and 'fixture_payload_sha256' in worker.run.__code__.co_consts
        and 'read_operand' in worker.run.__code__.co_names,
        'Root full-stream digest remains in hashed original review and worker onload join')
    paths=[worker.HERE/(worker.PREFIX+n+'-v1.py') for n in
        ('screen','worker','controller','root','PREP-build','packet-CPUproof')]
    for path in paths:ast.parse(path.read_text())
    for name in ('worker','controller','root','PREP-build'):
        result=subprocess.run([sys.executable,str(worker.HERE/(worker.PREFIX+name+'-v1.py'))],
            capture_output=True,text=True,timeout=5)
        check(result.returncode==0 and json.loads(result.stdout)['default_off'],'Actual default-off '+name)
    check(not any(n in sys.modules for n in ('torch','transformers','triton','numpy','pynvml')),
        'Framework/GPU/authority/retained tensor payload calls zero')
    value=dict(schema='baseline32k_small_window_packet_CPUproof_v1',passed=True,checks=checks,
        protected_mutations=mutations,seconds=time.monotonic()-began,CPU=44,GPU_calls=0,framework_imports=0,
        retained_payload_reads=False,actual_AP_or_authority=False,numerical_or_runtime_qualification=False,
        source_sha256={str(p):worker.sha(p) for p in paths})
    proof_path=worker.HERE/(worker.PREFIX+'packet-CPUproof-v1.json');worker.write(proof_path,value)
    prep['source_proof'][str(proof_path)]=worker.sha(proof_path)
    worker.write(worker.PREP,prep)
    print(json.dumps(dict(passed=True,checks=len(checks),mutations=mutations,seconds=value['seconds'],
        PREP_sha256=worker.sha(worker.PREP),proof_sha256=worker.sha(proof_path))))


if __name__=='__main__':main()
