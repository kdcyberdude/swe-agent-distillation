"""Focused new namespace/source/Adam1 proof; no saved tensor reads."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import runpy
import sys
import time
import types

H=Path(__file__).resolve().parent
P='sft31-current-attention-centered-BF16-training-resume-20261010-finite-'
def run():
    began=time.monotonic()
    own=runpy.run_path(str(H/(P+'reader-v1.py')))
    module=own['load']()
    checks=0
    def check(ok,reason):
        nonlocal checks
        if not ok:raise AssertionError(reason)
        checks+=1
    def reject(fn,reason):
        try:fn()
        except (ValueError,AssertionError):check(True,reason)
        else:check(False,reason)
    raw=own['SCANNER'].read_text()
    check(own['inverse'](own['transform'](raw))==raw,'Exact inverse to frozen original reader')
    check(module.main.__globals__['validate_binding'] is own['validate_binding']
          and module.main.__globals__['RUNTIME_PIN'] is own['RUNTIME_PIN']
          and module.COST==own['COST'],'Actual compiled-main namespace bindings')
    stdout=io.StringIO();saved=sys.argv
    try:
        sys.argv=[str(H/(P+'reader-v1.py'))]
        with contextlib.redirect_stdout(stdout):module.main()
    finally:sys.argv=saved
    check(json.loads(stdout.getvalue())==dict(default_off=True,tensor_payload_bytes=0,GPU_calls=0),
          'Actual compiled main default-off without a payload pass')
    runtime_path=Path(own['RUNTIME_PIN']['path'])
    raw=runtime_path.read_bytes()
    check(len(raw)==own['RUNTIME_PIN']['bytes'] and hashlib.sha256(raw).hexdigest()==own['RUNTIME_PIN']['sha256'],
          'Closed exact runtime metadata pin')
    closure=json.loads(raw)
    proposal={'job_label':own['JOB'],'metadata_closure':own['RUNTIME_PIN'],'cost':own['COST'],
              'single_full_payload_pass':True,'logical_payload_bytes':351104240,
              'files':[dict(path=p,bytes=n) for p,n in zip(own['FILES'],own['EXPECTED_BYTES'])]}
    module.main.__globals__['validate_binding'](closure,proposal)
    check(True,'Actual compiled-main helper accepts only joined centered Adam1 metadata')
    bad=copy.deepcopy(proposal);bad['files'][0]['path']=bad['files'][1]['path']
    reject(lambda:own['validate_binding'](closure,bad),'Wrong terminal path rejected before stream')
    bad=copy.deepcopy(closure);bad['measured_loop_diagnostic']['updates']=6
    reject(lambda:own['validate_binding'](bad,proposal),'Adam6 metadata rejected before stream')
    bad=copy.deepcopy(closure);bad['source_archive_closure']['job_label']='other_job'
    reject(lambda:own['validate_binding'](bad,proposal),'Other job namespace rejected before stream')
    data=own['PROVIDER'].read_bytes()
    check(hashlib.sha256(data).hexdigest()==own['PROVIDER_SHA'],'Exact original stream provider')
    provider=types.ModuleType('finite_source_proof_provider');provider.__file__=str(own['PROVIDER'])
    exec(compile(data,str(own['PROVIDER']),'exec'),provider.__dict__)
    tree=ast.parse(data.decode())
    validate=ast.get_source_segment(data.decode(),next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_state'))
    check(validate.count('actual["scalar"] == 6')==1,'Original exact Adam scalar seam')
    scope=dict(provider.__dict__)
    exec(compile(validate.replace('actual["scalar"] == 6','actual["scalar"] == 1'),str(__file__)+':same_original_Adam1_seam','exec'),scope)
    names=[f'p{i}' for i in range(220)]
    geometry={name:[6] for name in names}
    metadata=dict(format='sft_local_adapter_adam_state_v1',rank=0,world_size=6,
                  parameter_names=names,full_adapter_file='adapters.full.safetensors',tensors={})
    record=dict(tensors={})
    for i,name in enumerate(names):
        keys=[f'parameter_{i}',f'optimizer_{i}_exp_avg',f'optimizer_{i}_exp_avg_sq',f'optimizer_{i}_step']
        for key in keys:
            step=key.endswith('_step');dtype='torch.bfloat16' if key.startswith('parameter') else 'torch.float32'
            declared=dict(parameter_name=name,global_shape=[6],local_shape=[] if step else [1],dtype=dtype,
                          distributed=True,mesh_ranks=list(range(6)),mesh_coordinate=[0],placements=['S(0)'])
            if key.startswith('optimizer'):declared['optimizer_key']=key.split('_',2)[2]
            metadata['tensors'][key]=declared
            record['tensors'][key]=dict(shape=[] if step else [1],dtype='BF16' if key.startswith('parameter') else 'F32',finite=True)
            if step:record['tensors'][key]['scalar']=1.0
    scope['validate_state'](record,metadata,names,geometry,0)
    check(True,'Original validator accepts synthetic complete880 Adam1 descriptors')
    bad=copy.deepcopy(record);bad['tensors']['optimizer_219_step']['scalar']=2.0
    reject(lambda:scope['validate_state'](bad,metadata,names,geometry,0),'Actual original validator rejects Adam2')
    bad=copy.deepcopy(metadata);bad['tensors']['parameter_0']['placements']=['R']
    reject(lambda:scope['validate_state'](record,bad,names,geometry,0),'Actual original validator rejects changed shard geometry')
    check('torch' not in sys.modules and 'triton' not in sys.modules,'No framework imports')
    return dict(schema='centered_Adam1_finite_focused_source_proof_v1',passed=True,checks=checks,
                seconds=time.monotonic()-began,CPU_affinity=list(os.sched_getaffinity(0)),
                host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                actual_state_payload_bytes=0,GPU_calls=0,framework_imports=0,
                original_integer_stream_replayed=False,
                scope='New namespace/runtime binding and unchanged Adam1 descriptor semantics only; existing original stream evidence reused.')
if __name__=='__main__':
    print(json.dumps(run(),indent=2,sort_keys=True))
