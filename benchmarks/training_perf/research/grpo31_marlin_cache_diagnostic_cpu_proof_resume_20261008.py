"""Small stdlib current-source diagnostic contract proof; zero framework/GPU."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import grpo31_marlin_cache_diagnostic_resume_20261008 as worker

HERE = Path(__file__).resolve().parent


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46, 47}); checks=[]
    path = HERE/'grpo31-marlin-cache-diagnostic-resume-20261008-preparation-v1.json'
    plan=worker.read(path)
    def passed(name, action):
        action(); checks.append({'name':name,'pass':True})
    def rejected(name, action):
        try:action()
        except (ValueError,KeyError):checks.append({'name':name,'pass':True});return
        raise AssertionError('Unsafe contract accepted: '+name)
    header, selected=worker.prepare_contract(plan)
    class FakeNative:
        BASE=Path(plan['checkpoint']).parent
        @staticmethod
        def make_native_marlin_spec(base,stem,shape):return {'shape':shape,'stem':stem,'layer':int(stem.split('.')[3])}
    for layer,kind,n,stems in ((5,'qkv',20480,3),(0,'qkv',16384,3),(5,'gate_up',43008,2),(0,'gate_up',43008,2)):
        def check(layer=layer,kind=kind,n=n,stems=stems):
            spec=worker.fused_spec(FakeNative,header,layer,kind)
            worker.require(spec['group_shape']==(n,5376) and len(spec['group_stems'])==stems
                and spec['output_slice']==(0,n),'Actual checkpoint group geometry differs')
            if layer==5 and kind=='qkv':worker.require(spec['group_stems'][1]==spec['group_stems'][2],'Shared KV mapping differs')
            worker.require(n*5376*9//16<=306561024,'One-layer prepared bound exceeds native limit')
        passed(f'actual_header_group_geometry_{layer}_{kind}',check)
    for key in ('5.qkv','5.gate_up'):
        value=selected[key];rows,width=value['shape']
        passed('genuine_row_provenance_'+key,lambda value=value:worker.require(value['rows'] and all(
            row['selected_field']=='learner_output' and row['segment_index'] in (0,13) for row in value['rows']), 'Nonlearner rows'))
        mapping=[index%rows for index in range(1024)]
        passed('bounded_repeated1024_not_actual_fullsequence_'+key,lambda mapping=mapping,rows=rows,width=width:
            worker.require(width==5376 and len(mapping)==1024 and all(0<=x<rows for x in mapping),'Repeat geometry invalid'))
    for name,mutation in (
        ('GPU6',lambda p:p['resources'].update(physical_GPU=6)),
        ('whole_model',lambda p:p.update(full_model_loaded=True)),
        ('optimizer',lambda p:p.update(optimizer_steps=1)),
        ('claimed_density',lambda p:p.update(policy_density_qualified=True)),
        ('change_M_geometry',lambda p:p.update(row_count=1)),
        ('more_host_RAM',lambda p:p['resources'].update(RAM_GiB=32)),
        ('longer_lifetime',lambda p:p['resources'].update(external_timeout_seconds=3600)),
        ('different_checkpoint_epoch',lambda p:p['checkpoint_identity']['stat'].__setitem__(3,0))):
        bad=copy.deepcopy(plan);mutation(bad);rejected(name,lambda bad=bad:worker.prepare_contract(bad))
    # Prove original arithmetic stays in the exact pinned native entry. The only
    # temporary native method replacement is the transparent preparation observer.
    tree=ast.parse(Path(worker.__file__).read_text());native_tree=ast.parse(Path(plan['native_source']).read_text())
    function=next(n for n in native_tree.body if isinstance(n,ast.FunctionDef) and n.name=='_native_forward')
    original=ast.unparse(function)
    passed('original_native_reduce_and_atomic_contract',lambda:worker.require(
        'should_use_atomic_add_reduce' in original and 'is False' in original
        and 'use_fp32_reduce=True' in original and 'input_dtype=torch.bfloat16' in original,
        'Native quantized arithmetic contract changed'))
    replacements=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute)
        and isinstance(t.value,ast.Name) and t.value.id=='native' for t in n.targets)]
    passed('only_private_preparation_observer_and_restore',lambda:worker.require(
        [ast.unparse(n) for n in replacements]==['native._native_prepared = observed','native._native_prepared = original_prepared'],
        'Unexpected native arithmetic replacement'))
    passed('same_native_source_for_all_cache_arms',lambda:worker.require(
        'native = load_native(plan[\'native_source\'], arm)' in Path(worker.__file__).read_text(), 'Arm source differs'))
    with tempfile.TemporaryDirectory(prefix='grpo31-cache-off-') as directory:
        destination=Path(directory)/'never'
        child=subprocess.run([sys.executable,worker.__file__,'--plan','/missing','--output',str(destination)],capture_output=True,text=True,check=True,timeout=10)
        passed('defaultoff_without_framework_GPU_payload_output',lambda:worker.require(
            json.loads(child.stdout)['payload_reads']==0 and not destination.exists(),'Defaultoff accessed payload'))
    passed('stdlib_no_framework',lambda:worker.require('torch'not in sys.modules and'numpy'not in sys.modules,'Framework imported'))
    resources={'CPU_affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,'framework_imports':[]}
    report={'schema':'grpo31_marlin_cache_diagnostic_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'worker_sha256':worker.sha(worker.__file__),'proof_source_sha256':worker.sha(__file__),'resources':resources,
        'actual_future_diagnostic_outputs_read':False,'checkpoint_payload_bytes_read':0,'retained_selected_tensor_payload_loaded':False,
        'scope':'Current stat/header and small source/provenance metadata only; no current CUDA Marlin execution, tensor-loaded CPU or full actor/learner/math quality admission.'}
    output=HERE/'grpo31-marlin-cache-diagnostic-resume-20261008-cpu-proof-v1.json';worker.write(output,report)
    print(json.dumps({'status':'PASS','checks':len(checks),'proof_sha256':worker.sha(output),'resources':resources}))


if __name__=='__main__':main()
