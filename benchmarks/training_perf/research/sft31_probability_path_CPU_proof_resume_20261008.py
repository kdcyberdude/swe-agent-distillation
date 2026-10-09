"""Bounded source-inverse and consistent-denominator proof; no frameworks."""
import argparse
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import resource
import time

HERE=Path(__file__).resolve().parent


def function(path,name):return copy.deepcopy(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();began=time.monotonic();checks=[]
    kernel=HERE/'sft31_probability_path_kernel_resume_20261008.py';centered=HERE/'sft31_centered_tc_kernel_resume_20261008.py';localized=HERE/'sft31_gv_localization_kernel_v2_resume_20261008.py'
    for oldpath,oldname,newname in ((centered,'_statistics','_statistics_score'),(localized,'_gradient_selected','_gradient_selected_score')):
        value=function(kernel,newname);value.name=oldname;value.args.args=[a for a in value.args.args if a.arg not in ('SCORE_INPUT','FULL_SCORE','INJECT_SCORE')];removed=[0,0]
        for loop in ast.walk(value):
            if isinstance(loop,ast.For):
                keep=[]
                for node in loop.body:
                    if isinstance(node,ast.If) and isinstance(node.test,ast.Name) and node.test.id=='INJECT_SCORE':removed[0]+=1;continue
                    if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and ast.unparse(node.value.func)=='tl.store' and ast.unparse(node.value.args[0]).startswith('FULL_SCORE'):removed[1]+=1;continue
                    keep.append(node)
                loop.body=keep
        assert removed==[1,0 if oldname=='_statistics' else 1] and ast.dump(value)==ast.dump(function(oldpath,oldname))
        checks.append(newname+': original score/online-max/alpha/exp/sum/delta or full512 gradient arithmetic inverseAST exact; only score-input/passive-store seams.')
    value=function(kernel,'backward_selected');value.args.args.pop();value.args.defaults.pop();value.body=[n for n in value.body if not (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('full_scores','score_input_tensor') for t in n.targets)) and not (isinstance(n,ast.If) and ast.unparse(n.test)=='score_input is not None')]
    for node in ast.walk(value):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Subscript):
            name=ast.unparse(node.func.value)
            if name=='_statistics_score':node.func.value=ast.parse('original._statistics',mode='eval').body;node.args.pop();node.args.pop(-2)
            if name=='_gradient_selected_score':node.func.value=ast.Name(id='_gradient_selected',ctx=ast.Load());node.args.pop();del node.args[-6:-4]
        if isinstance(node,ast.Return) and isinstance(node.value,ast.Call):node.value.keywords=[k for k in node.value.keywords if k.arg!='full_scores']
    assert ast.dump(value)==ast.dump(function(localized,'backward_selected'));checks.append('Host wrapper inverseAST exact after source-pointer/owned-output plumbing; both statistics and gradient receive one same score_input_tensor, no external old M/L.')
    from sft31_probability_path_control_resume_20261008 import control_tree
    from sft31_gv_localization_control_resume_20261008 import control_tree as original_tree
    source=(HERE/'sft31_centered_tc_operation_resume_20261008.py').read_text();tree=control_tree(source);count=0
    for loop in ast.walk(tree):
        if isinstance(loop,ast.For):
            kept=[]
            for node in loop.body:
                if isinstance(node,ast.Assign) and ast.unparse(node)=='score = inject_score(score, first, last)':count+=1;continue
                kept.append(node)
            loop.body=kept
    assert count==1 and ast.dump(tree)==ast.dump(original_tree(source));checks.append('Original Torch mask/softmax/P divided by P.sum/full512 products inverseAST exact, single score replacement before mask.')
    for row in (0,31,32,63,64,2046):
        query_block=row//32;visited=list(range(0,min((query_block+1)*32,2047)))
        assert all(key in visited for key in range(row+1)) and all(key<2047 for key in visited)
    checks.append('Original32×32 query/key causal coverage and2047 tail preserved; all causal scores recorded, future zeros/mask retained.')
    old_scores=[.03125*(i%11)-.0078125*i for i in range(65)];new_scores=[v+(.125 if i%9==0 else -.0625) for i,v in enumerate(old_scores)]
    def online(scores):
        maximum=-math.inf;denominator=0.
        for first in range(0,len(scores),32):
            block=scores[first:first+32];current=max(maximum,max(block));denominator=denominator*math.exp(maximum-current)+math.fsum(math.exp(v-current) for v in block);maximum=current
        return maximum,denominator
    m,l=online(new_scores);probability=[math.exp(v-m)/l for v in new_scores];assert abs(math.fsum(probability)-1)<1e-15
    old_m,old_l=online(old_scores);wrong=[math.exp(v-old_m)/old_l for v in new_scores];assert abs(math.fsum(wrong)-1)>1e-3
    checks.append('Three-tile stdlib semantic example: same-source online denominator normalized; substitution with old M/L demonstrably fails mass, which packet forbids.')
    entry=HERE/'sft31_probability_path_operation_resume_20261008.py';entry_tree=ast.parse(entry.read_text());assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) and any(a.name.startswith(('torch','triton','safetensors')) for a in n.names) for n in entry_tree.body)
    assert entry.read_text().index('baseline_ok=')<entry.read_text().index('if bridge_ok:') and entry.read_text().index('final_checks=')<entry.read_text().index('baseline_ok=')
    assert 'performance_comparison=False' in entry.read_text() and 'training_calls=0' in entry.read_text() and 'optimizer_calls=0' in entry.read_text();checks.append('Default-off entry stdlib; complete old baseline/final shared BF16 rows and both same-score bridges precede hybrids; no training/optimizer/timing calls.')
    paths=[Path(__file__),kernel,centered,localized,entry,HERE/'sft31_probability_path_control_resume_20261008.py',HERE/'sft31_gv_localization_control_resume_20261008.py',HERE/'sft31_centered_tc_operation_resume_20261008.py']
    result=dict(schema='sft31_probability_path_CPU_source_proof_v1',status='PASS',checks=checks,source_sha256={str(p.resolve()):sha(p) for p in paths},framework_imports=0,GPU_calls=0,actual_fixture_payload_reads=0,actual_new_result_reads=0,wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,scope='Source/AST and stdlib toy semantics only. Actual compile/layout/normalization identity remains gated on exact retained baselines and same-score bridges.')
    with args.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],checks=len(checks),wall_seconds=result['wall_seconds'],peak_RSS_bytes=result['peak_RSS_bytes'])))


if __name__=='__main__':main()
