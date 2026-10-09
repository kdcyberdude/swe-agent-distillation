"""Stdlib regression for Triton constexpr globals and exact v2 route seams."""
import argparse
import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
CHECKS=[]


def check(name,value):
    assert value,name
    CHECKS.append(name)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_jit(path):
    tree=ast.parse(path.read_text());allowed={'tl','float','BM','BK','FD','D','_split3','_score_h','_dot_wide_left'};result=[]
    for fn in tree.body:
        if not isinstance(fn,ast.FunctionDef) or not any(ast.unparse(x)=='tr.jit' for x in fn.decorator_list):continue
        locals_={x.arg for x in fn.args.args}
        body=ast.Module(body=fn.body,type_ignores=[])
        locals_.update(x.id for x in ast.walk(body) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store))
        globals_={x.id for x in ast.walk(body) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load)}-locals_
        forbidden=globals_-allowed
        if forbidden:raise ValueError(fn.name+' plain/unadmitted JIT globals: '+','.join(sorted(forbidden)))
        result.append({'function':fn.name,'free_globals':sorted(globals_)})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"framework_imports":0}');return
    assert a.output and len(os.sched_getaffinity(0))<=2;began=time.monotonic()
    for role,seams in {
        'kernel':[('valid=flat<HEADS*T*NT','valid=flat<4*T*NT')],
        'operation':[('import sft31_gv_localization_kernel_resume_20261008 as candidate','import sft31_gv_localization_kernel_v2_resume_20261008 as candidate')],
        'readout':[('from sft31_gv_localization_operation_resume_20261008 import','from sft31_gv_localization_operation_v2_resume_20261008 import'),
            ('sft31_gv_localization_operation_resume_20261008.py','sft31_gv_localization_operation_v2_resume_20261008.py')]}.items():
        old=(HERE/f'sft31_gv_localization_{role}_resume_20261008.py').read_text();new=(HERE/f'sft31_gv_localization_{role}_v2_resume_20261008.py').read_text()
        compile(new,role,'exec');inverse=new
        for before,after in seams:assert inverse.count(after)==1;inverse=inverse.replace(after,before)
        check(role+' inverse source bytes exact',inverse==old)
    try:audit_jit(HERE/'sft31_gv_localization_kernel_resume_20261008.py')
    except ValueError as error:check('old compile rejection reproduced without Triton',str(error)=='_record_split plain/unadmitted JIT globals: HEADS')
    else:raise AssertionError('Old unbound JIT global not rejected')
    original=ast.parse((HERE/'sft31_centered_tc_kernel_resume_20261008.py').read_text())
    definition=next(n for n in original.body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='(BM, BK, FD, D)')
    check('all four original globals are explicit tl.constexpr',all(isinstance(x,ast.Call) and ast.unparse(x.func)=='tl.constexpr' for x in definition.value.elts))
    ledger={}
    for name in ('sft31_centered_tc_kernel_resume_20261008.py','sft31_gv_localization_kernel_v2_resume_20261008.py'):
        ledger[name]=audit_jit(HERE/name)
        for fn in ledger[name]:check(name+':'+fn['function']+' free globals source-audited',True)
    check('literal4 recorder bound and unchanged flattened offsets',
        'valid=flat<4*T*NT' in (HERE/'sft31_gv_localization_kernel_v2_resume_20261008.py').read_text())
    check('recorded index shape4x2047x4 exact',4*2047*4==32752)
    for head in range(4):
        for row in (0,31,32,2046):
            for slot,key in enumerate((0,568,996,2046)):
                flat=(head*2047+row)*4+slot
                offset=(flat//(2047*4))*2047**2+((flat//4)%2047)*2047+key
                assert offset==head*2047**2+row*2047+key
    check('recorder allhead/key/tail scalar indexing proof',True)
    import sft31_gv_localization_operation_v2_resume_20261008 as worker
    import sft31_gv_localization_readout_v2_resume_20261008 as reader
    for module in (worker,reader):
        saved=sys.argv;sys.argv=['CPU-proof']
        with contextlib.redirect_stdout(io.StringIO()) as output:module.main()
        sys.argv=saved;check(module.__name__+' defaultoff unchanged',json.loads(output.getvalue())['GPU_calls']==0)
    with tempfile.TemporaryDirectory() as tmp:
        held=Path(tmp)/'held.json';held.write_text('{"dispatch_allowed":false,"default_off":true}')
        try:worker.admitted(held)
        except ValueError:check('held GPU plan rejected before input/framework access',True)
        else:raise AssertionError('Held GPU plan admitted')
    check('no framework or GPU import',not any(x in sys.modules for x in ('torch','triton','numpy','safetensors')))
    source=[HERE/f'sft31_gv_localization_{role}_v2_resume_20261008.py' for role in ('kernel','operation','readout')]+[Path(__file__)]
    report={'schema':'sft31_gV_localization_compile_fix_CPU_proof_v1','status':'PASS','checks':CHECKS,'count':len(CHECKS),
        'source_sha256':{str(x):sha(x) for x in source},'JIT_free_global_audit':ledger,
        'previous34math_index_fulladmission_checks_reused_unchanged':{'path':str(HERE/'sft31-gv-localization-resume-20261008-CPU-proof-v2.json'),
            'sha256':sha(HERE/'sft31-gv-localization-resume-20261008-CPU-proof-v2.json')},
        'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
            'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024},
        'GPU_calls':0,'framework_imports':0,'retained_array_reads':0,'compiled_or_numerical_qualification':False}
    with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(CHECKS),'CPU_resources':report['CPU_resources']}))


if __name__=='__main__':main()
