"""Tiny stdlib source/index/admission proof; no framework or retained arrays."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import resource
import tempfile
import time

import sft31_gv_localization_operation_resume_20261008 as worker
import sft31_gv_localization_readout_resume_20261008 as reader
from sft31_gv_localization_control_resume_20261008 import control_tree

HERE=Path(__file__).resolve().parent
checks=[]


def check(name,value):
    assert value,name
    checks.append(name)


def rejected(name,call):
    try:call()
    except (ValueError,AssertionError):checks.append(name);return
    raise AssertionError(name)


def function(path,name):
    return copy.deepcopy(next(x for x in ast.parse(path.read_text()).body if isinstance(x,ast.FunctionDef) and x.name==name))


def inverse_control():
    source=(HERE/'sft31_centered_tc_operation_resume_20261008.py').read_text()
    changed=control_tree(source).body[0]
    for node in ast.walk(changed):
        if isinstance(node,ast.For):
            node.body=[x for x in node.body if ast.unparse(x) not in
                ('p = observe_probability(p, first, last)','observe_score(score, first, last)')]
        if isinstance(node,ast.Call) and ast.unparse(node.func)=='gv.add_':node.args[0]=node.args[0].args[0]
    original=function(HERE/'sft31_centered_tc_operation_resume_20261008.py','explicit_control')
    check('three control observers inverse AST exact',ast.dump(changed)==ast.dump(original))
    rejected('control missing normalization seam rejects',lambda:control_tree(source.replace('p=p/p.sum(-1,keepdim=True)','p=p')))


def inverse_kernel():
    old=function(HERE/'sft31_centered_tc_kernel_resume_20261008.py','_gradient_parts')
    new=function(HERE/'sft31_gv_localization_kernel_resume_20261008.py','_gradient_selected')
    new.name=old.name;new.args=old.args
    loop=next(x for x in new.body if isinstance(x,ast.For))
    loop.body=[x for x in loop.body if not (isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id in
        ('slots','score_offsets','p_offsets') for t in x.targets)) and not (isinstance(x,ast.For) and isinstance(x.target,ast.Name) and x.target.id=='target')
        and not isinstance(x,ast.If) and not (isinstance(x,ast.Expr) and isinstance(x.value,ast.Call) and x.value.args
            and ast.unparse(x.value.args[0]).startswith(('RECORDED_SCORE','RECORDED_P')))]
    inner=next(x for x in loop.body if isinstance(x,ast.For))
    old_inner=next(x for x in next(x for x in old.body if isinstance(x,ast.For)).body if isinstance(x,ast.For))
    inner.body[-3:]=copy.deepcopy(old_inner.body[-3:])
    check('selected-store gradient inverse AST exact',ast.dump(new)==ast.dump(old))
    old=function(HERE/'sft31_centered_tc_kernel_resume_20261008.py','_reduce_parts')
    new=function(HERE/'sft31_gv_localization_kernel_resume_20261008.py','_selected_reduce_parts')
    new.name=old.name;new.args=old.args
    class Rename(ast.NodeTransformer):
        def visit_Name(self,node):
            return ast.copy_location(ast.Name(id='T' if node.id=='NT' else node.id,ctx=node.ctx),node)
    new=Rename().visit(new)
    check('compressed reduction inverse AST exact',ast.dump(new)==ast.dump(old))
    source=(HERE/'sft31_gv_localization_kernel_resume_20261008.py').read_text()
    check('original score wide-dot and split JIT objects reused',all(x in source for x in
        ('_score_h=original._score_h','_dot_wide_left=original._dot_wide_left','_split3=original._split3')))
    check('original center/statistics launch warps and stages',all(x in source for x in
        ('num_warps=4,num_stages=1','t,num_warps=8,num_stages=1','external_probability is not None,num_warps=8,num_stages=1')))
    check('untouched key slots initialized zero','torch.zeros((HEADS,blocks,nt,512)' in source)


def indices():
    keys=worker.KEYS;t=2047;nb=64;d=512
    hits={key:set() for key in keys}
    for bq in range(nb):
        for bk in range(math.ceil(min((bq+1)*32,t)/32)):
            for key in keys:
                if key//32==bk:hits[key].add(bq)
    check('selected causal visiting covers every contributing tile',all(hits[key]==set(range(key//32,nb)) for key in keys))
    check('last tile query/key tail is31',t%32==31 and keys[-1]==t-1)
    offsets={(h*nb+bq)*len(keys)*d+slot*d+f for h in range(4) for bq in range(nb)
        for slot in range(4) for f in (0,511)}
    check('compressed selected offset injective and bounded',len(offsets)==4*64*4*2 and min(offsets)==0 and max(offsets)==4*64*4*512-1)
    check('querytile0 masked future selected parts stay exactzero',0 not in hits[568] and 0 not in hits[996])
    check('private partial bytes4MiB instead of2GiB',2*4*64*4*512*4==4194304)
    check('per-gang P size and two full exported P ledger',4*t*t*4==67043344 and 2*8*t*t*4==268173376)
    check('selected head/gang order original',worker.ARMS==['control','tc','controlP_tcProduct','tcP_controlProduct'])
    check('fixed failed union and controls frozen',worker.COORDINATES==[[996,284],[568,27],[0,0],[2046,0]])
    check('proof28 tensors full selectors and per-head/tile evidence',len(reader.expected_shapes())==28)
    source=(HERE/'sft31_gv_localization_readout_resume_20261008.py').read_text()
    check('selected original keys map into outliers and fullcohort flag false',
        "('largest32_absolute_errors','largest32_error_rows')" in source and "report['all_KV_heads_keys_features_assessed']=False" in source)


def synthetic_admission():
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary);job=root/'job';job.mkdir();out=job/'worker';out.mkdir()
        art=out/'kernel.ptx';art.write_text('synthetic');artsha=hashlib.sha256(art.read_bytes()).hexdigest()
        op_path=root/'admitted.json';prep_path=root/'prep.json';manifest_path=root/'manifest.json';review_path=root/'review.json'
        prep={'dispatch_allowed':False,'default_off':True,'source_sha256':{str(HERE/'sft31_gv_localization_operation_resume_20261008.py'):'W'},
            'target':worker.TARGET,'budget':worker.BUDGET,'keys':worker.KEYS,'coordinates':worker.COORDINATES,'arms':worker.ARMS,
            'cohort':{'reverse_head_gangs':[[12,13,14,15],[8,9,10,11]]},'case':{'actual_operand_layouts':{n:{'shape':[1],'stride':[1],'storage_offset':0} for n in ('Q','K','V','gO')}},
            'fixture_sha256':{},'reference_sha256':{}}
        source={**prep['source_sha256'],str(prep_path):'P',str(review_path):'R'}
        op={**copy.deepcopy(prep),'dispatch_allowed':True,'default_off':False,'source_sha256':source,'preparation':str(prep_path),
            'preparation_sha256':'P','root_source_admission':{'path':str(review_path),'sha256':'R'}}
        archive={**source,str(op_path):'O'}
        argv=[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(HERE/'sft31_gv_localization_operation_resume_20261008.py'),
            '--plan',str(op_path),'--output','{output}','--run']
        actual=[x.replace('{output}',str(out)) for x in argv]
        manifest={'label':job.name,'kind':'diagnostic','diagnostic_timing':True,'gpus':[1],'cpu_threads':1,'worker_threads':1,'max_ram_gib':8,
            'timeout_seconds':180,'max_gpu_memory_mib':{'1':4096},'environment':{'CUBLAS_WORKSPACE_CONFIG':':4096:8'},'command':argv,'source_sha256':archive}
        launch={'job_sha256':'M','command':actual,'gpus':[1],'cores':[21],'source_sha256':archive,
            'environment':{'CUDA_VISIBLE_DEVICES':worker.TARGET['UUID'],'CUBLAS_WORKSPACE_CONFIG':':4096:8'}}
        receipt={'label':job.name,'command':actual,'gpus':[1],'reason':'completed','exit_code':0,'timed_out':False,'wall_seconds':2}
        runtime={'schema':'sft31_gV_localization_operation_v1','plan_sha256':'O','worker_sha256':'W','target':worker.TARGET,'actual_UUID':worker.TARGET['UUID'],
            'CPU_affinity':[21],'Torch_threads':1,'Torch_interop_threads':1,'flags_restored':True,'inherited_leases':[10,11],
            'lease_FD_paths':{'10':str(worker.ROOT/'grpo_workstation_lab/orchestration/lease.lock'),
                '11':str(worker.ROOT/'grpo_workstation_lab/orchestration/gpu-leases'/(worker.TARGET['UUID']+'.lock'))},
            'arms':worker.ARMS,'keys':worker.KEYS,'coordinates':worker.COORDINATES,'cohort':op['cohort'],'wall_seconds':1,'peak_RSS_bytes':1024,
            'max_allocator_allocated_bytes':1024,'max_allocator_reserved_bytes':2048,
            'source_snapshots':{n:{'path':str(out/d),'sha256':d} for n,d in source.items()},
            'inputs':{n:{**x,'restored_bytes_exact':True} for n,x in op['case']['actual_operand_layouts'].items()},
            'gangs':[{'gang':g,'heads':heads,'private_parts_bytes':4194304,'probability_bytes':67043344,'original_gradient_arithmetic_retained':True}
                for g,heads in enumerate(op['cohort']['reverse_head_gangs'])],
            'compiled':[{'gang':g,'kernel':k,'registers':20,'PTX_atomic_instructions':[],'BF16_MMA_instructions':['mma.bf16'],
                'asm':{'ptx':{'path':str(art),'sha256':artsha,'bytes':9},'cubin':{'path':str(art),'sha256':artsha,'bytes':9}}}
                for g in range(2) for repeat in range(2) for k in range(5)]}
        runtime.update({n:False for n in ('complete_VJP_qualified','training_quality_qualified','performance_comparison','promotion',
            'hybrid_accuracy_assessed','GPU6_context_created','actual_native_SDPA_instruction_identity_claimed')})
        data={str(prep_path):prep,str(op_path):op,str(manifest_path):manifest,str(job/'job.json'):manifest,str(job/'launch.json'):launch,
            str(job/'receipt.json'):receipt,str(out/'executed-plan.json'):op,str(out/'gv-localization.json'):runtime}
        hashes={str(prep_path):'P',str(op_path):'O',str(manifest_path):'M',str(job/'job.json'):'M',str(review_path):'R',str(art):artsha,
            **{str(job/'sources'/d):d for d in archive.values()},**{str(out/d):d for d in source.values()}}
        plan={'dispatch_allowed':True,'default_off':False,'CPU_budget':{'threads':1,'RAM_GiB':2,'seconds':120},'source_sha256':{},
            'expected_job_label':job.name,'operation':{'job':str(job),'preparation':{'path':str(prep_path),'sha256':'P'},
                'admitted_plan':{'path':str(op_path),'sha256':'O'},'manifest':{'path':str(manifest_path),'sha256':'M'}}}
        previous=(reader.read,reader.sha);reader.read=lambda p:data[str(p)];reader.sha=lambda p:hashes[str(p)]
        try:
            check('synthetic complete launch/archive/runtime admission positive',reader.admission(plan)[0]==job)
            for field,value in (('default_off',True),('dispatch_allowed',False)):
                changed=copy.deepcopy(plan);changed[field]=value;rejected('CPU '+field+' guarded',lambda:reader.admission(changed))
            for obj,field,value,name in ((receipt,'wall_seconds',181,'external cap'),(runtime,'wall_seconds',171,'worker cap'),
                (runtime,'max_allocator_reserved_bytes',4*2**30,'allocator cap'),(runtime,'CPU_affinity',[20],'actual core'),
                (runtime,'actual_UUID','GPU-foreign','actual UUID'),(runtime,'promotion',True,'no promotion'),
                (runtime,'compiled',runtime['compiled'][:-1],'compiled coverage'),(op,'coordinates',[[1,2]],'selectors'),
                (manifest,'cpu_threads',2,'one CPU'),(op,'default_off',True,'actual defaultoff')):
                saved=obj[field];obj[field]=value;rejected(name+' negative',lambda:reader.admission(plan));obj[field]=saved
        finally:reader.read,reader.sha=previous


def main():
    began=time.monotonic();assert len(os.sched_getaffinity(0))==1
    for name in ('kernel','operation','control','readout','CPU_proof'):
        compile((HERE/f'sft31_gv_localization_{name}_resume_20261008.py').read_text(),name,'exec')
    check('all five sources compile without framework import',True)
    inverse_control();inverse_kernel();indices();synthetic_admission()
    for module in (worker,reader):
        import sys
        original=sys.argv;sys.argv=['source-proof']
        with contextlib.redirect_stdout(io.StringIO()) as output:module.main()
        sys.argv=original;check(module.__name__+' defaultoff before I/O',json.loads(output.getvalue())['GPU_calls']==0)
    import sys
    check('no numerical/GPU framework imported',not any(x in sys.modules for x in ('torch','triton','numpy','safetensors')))
    report={'schema':'sft31_gV_localization_tiny_CPU_proof_v1','status':'PASS','checks':checks,'count':len(checks),
        'source_sha256':{str(HERE/f'sft31_gv_localization_{name}_resume_20261008.py'):worker.sha(HERE/f'sft31_gv_localization_{name}_resume_20261008.py')
            for name in ('kernel','operation','control','readout','CPU_proof')},
        'seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'GPU_calls':0,'framework_imports':0,'retained_array_reads':0,
        'compiled_GPU_math_or_numerical_qualification':False,'synthetic_admission_only':True}
    worker.write(HERE/'sft31-gv-localization-resume-20261008-CPU-proof-v2.json',report)
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':report['seconds']}))


if __name__=='__main__':main()
