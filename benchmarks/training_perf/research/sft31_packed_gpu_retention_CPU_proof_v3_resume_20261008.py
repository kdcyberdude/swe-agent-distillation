"""Supplementary stdlib proof; not part of prepared GPU execution inventories."""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import signal
import struct
import tempfile
import time
from types import MethodType, SimpleNamespace

import sft31_packed_gpu_retention_sft_resume_20261008 as entry
import sft31_packed_gpu_retention_readout_resume_20261008 as reader
from sft31_packed_gpu_retention_sft_resume_20261008 import HERE, ROOT, require, read, sha, write


def main():
    began = time.monotonic()
    require(sorted(os.sched_getaffinity(0)) == [47] and os.environ['CUDA_VISIBLE_DEVICES'] == '', 'Owned CPU47/noGPU')
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU120s')))
    signal.alarm(120)
    checks = []
    def check(value, name):
        require(value, name)
        checks.append(name)
    selected = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_six_varying_quality_cached_v1_r6'
    original = read(selected/'job.json')
    check(all(sha(p) == digest == sha(selected/'sources'/digest) for p,digest in original['source_sha256'].items()),
          'All63 selected sources/fixtures current and archived exact')
    prep_paths = [HERE/('sft31-packed-gpu-retention-'+middle+'resume-20261008-preparation-v1.json')
                  for middle in ('','operation-','operation-readout-','sft-readout-')]
    for path in prep_paths:
        prep = read(path)
        check(prep['default_off'] is True and prep['dispatch_allowed'] is False, 'Default-off preparation '+path.name)
        check(all(sha(p) == digest for p,digest in prep['source_sha256'].items()), 'Exact prepared source inventory '+path.name)
    native_path = ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
    class Linear:
        def __init__(self, shape):
            self.weight = SimpleNamespace(shape=tuple(shape), requires_grad=False, is_meta=True, dtype='BF16')
            self.bias = None
    scope = {'json':json, 'struct':struct, 'Path':Path, 'MethodType':MethodType,
             'BASE':ROOT/'models/gemma-4-31b-it-qat-w4a16-ct', 'CPU_LIMIT_BYTES':306561024,
             'GPU_LAYER_LIMIT_BYTES':306561024, 'torch':SimpleNamespace(nn=SimpleNamespace(Linear=Linear),bfloat16='BF16'),
             '_native_linear_forward':lambda *_:None}
    names = {'require','checkpoint_stat','checkpoint_header','make_native_marlin_spec','select_native_marlin_base'}
    for node in ast.parse(native_path.read_text()).body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(native_path),'exec'),scope)
    header = scope['checkpoint_header'](scope['BASE']/'model.safetensors')
    modules = {}
    for name,item in header.items():
        if name.startswith('model.language_model.layers.') and name.endswith('.weight_packed'):
            stem = name.removesuffix('.weight_packed')
            module_name = 'text_model.'+stem.removeprefix('model.language_model.')+'.base_layer'
            n,k = item['shape']
            modules[module_name] = Linear((n,k*8))
    policy = SimpleNamespace(parameters=lambda: (m.weight for m in modules.values()),
        named_parameters=lambda: ((n+'.weight',m.weight) for n,m in modules.items()),
        named_modules=lambda: iter(modules.items()), state_dict=lambda: {n+'.weight':None for n in modules})
    scope['select_native_marlin_base'](policy,scope['BASE'])
    check(len(modules)==410, 'Original selected selector executes on actual410 projection metadata')
    native = SimpleNamespace(**scope)
    operation_path = HERE/'sft31_packed_gpu_retention_operation_resume_20261008.py'
    body = next(n.body for n in ast.parse(operation_path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    index = next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='specs' for t in n.targets))
    op_scope = {'native':native,'header':header}
    exec(compile(ast.Module(body=body[index:index+2],type_ignores=[]),str(operation_path),'exec'),op_scope)
    expected = {(m._actor_native_marlin_spec['layer'],m._actor_native_marlin_spec['stem'].split('.',4)[4]):m._actor_native_marlin_spec
                for m in modules.values() if m._actor_native_marlin_spec['layer'] in (4,5)}
    check(op_scope['specs']==expected, 'Every operation grouped spec/output slice exact to original selector on actual checkpoint header')
    check(len(expected)==13, 'Actual sliding7/global6 projection modules; shared globalK/V respected')
    for rank in range(6):
        state = read(selected/'worker'/('rank'+str(rank)+'.training-state.json'))
        file = selected/'worker'/('rank'+str(rank)+'.training-state.safetensors')
        offset,items = reader.entries(file)
        check(len(state['parameter_names'])==220 and set(items)==set(state['tensors']) and len(items)==880,
              'Independent complete original raw state header: rank'+str(rank))
        steps = [item for name,item in items.items() if name.endswith('_step')]
        check(len(steps)==220, 'Independent all220 original Adam steps: rank'+str(rank))
        with file.open('rb') as stream:
            for item in steps:
                stream.seek(offset+item['data_offsets'][0])
                check(item['dtype']=='F32' and item['shape']==[] and struct.unpack('<f',stream.read(4))[0]==6.,
                      'Original measured step6 scalar: rank'+str(rank))
        _,grads = reader.entries(selected/'worker'/('rank'+str(rank)+'.gradients.safetensors'))
        check(set(grads)=={'parameter_'+str(i) for i in range(220)}, 'Independent complete original220 gradients: rank'+str(rank))
    with tempfile.TemporaryDirectory(prefix='sft31-cache-metadata-') as temp:
        directory = Path(temp)
        payload,review,prep_path,plan_path = (directory/n for n in ('payload','review.json','prep.json','plan.json'))
        payload.write_bytes(b'fixed represented fixture')
        review.write_text('{}\n')
        prep = {'default_off':True,'dispatch_allowed':False,'source_sha256':{str(payload):sha(payload)},
                'fixture_sha256':{},'budget':{'CPU_threads':1,'GPU_memory_MiB':4096},'worker_arguments':['original-masks']}
        write(prep_path,prep)
        plan = {**prep,'default_off':False,'dispatch_allowed':True,
                'root_source_admission':{'path':str(review),'sha256':sha(review)},
                'source_sha256':{**prep['source_sha256'],str(prep_path):sha(prep_path),str(review):sha(review)}}
        previous = entry.PREP,entry.ADMITTED
        entry.PREP,entry.ADMITTED = prep_path,plan_path
        try:
            plan_path.write_text(json.dumps(plan))
            check(entry.admission(plan_path)==plan,'Positive exact root admission binding without GPU')
            for name,mutation in [('off',lambda p:p.update(dispatch_allowed=False)),
                ('resource',lambda p:p['budget'].update(GPU_memory_MiB=8192)),
                ('mask',lambda p:p.update(worker_arguments=['changed-masks'])),
                ('closure',lambda p:p['source_sha256'].update({str(payload):'0'*64})),
                ('extra',lambda p:p.update(unreviewed_arithmetic=True))]:
                bad=copy.deepcopy(plan);mutation(bad);plan_path.write_text(json.dumps(bad))
                try:entry.admission(plan_path)
                except ValueError:check(True,'Fail-closed root admission mutation: '+name)
                else:raise AssertionError('Accepted '+name)
        finally:
            entry.PREP,entry.ADMITTED = previous
        tensor = directory/'tiny.safetensors'
        header_bytes=json.dumps({'a':{'dtype':'BF16','shape':[2],'data_offsets':[0,4]},'b':{'dtype':'BF16','shape':[2],'data_offsets':[4,8]}}).encode()
        tensor.write_bytes(len(header_bytes).to_bytes(8,'little')+header_bytes+b'ABCDABCD')
        offset,items=reader.entries(tensor)
        check(reader.tensor_sha(tensor,offset,items['a'])==reader.tensor_sha(tensor,offset,items['b']), 'Independent streamed equal tensor bytes')
        tensor.write_bytes(tensor.read_bytes()[:-1])
        try:reader.entries(tensor)
        except ValueError:check(True,'Truncated raw tensor payload rejected')
        else:raise AssertionError('Accepted truncated payload')
    paths=[Path(__file__),native_path,operation_path,HERE/'sft31_packed_gpu_retention_readout_resume_20261008.py',*prep_paths]
    result={'status':'SUPPLEMENTARY_SELECTOR_READOUT_AND_ADMISSION_CPU_PROVED','checks':checks,
        'source_sha256':{str(p):sha(p) for p in paths},'original_selector_projection_count':410,'operation_projection_count':13,
        'all_selected_source_pins_exact':63,'resources':{'CPU':47,'threads':1,'RAM_cap_GiB':2,'seconds':time.monotonic()-began,
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'framework_imports':0,'GPU_calls':0},
        'scope':'Supplementary proof outside prospective GPU inventories; selector metadata and reader parsing only. No CUDA operation/cost/memory/quality result.'}
    path=HERE/'sft31-packed-gpu-retention-resume-20261008-CPU-proof-v3.json'
    write(path,result)
    print(json.dumps({'status':result['status'],'checks':len(checks),'proof':str(path),'sha256':sha(path),'resources':result['resources']}))


if __name__=='__main__':
    main()
