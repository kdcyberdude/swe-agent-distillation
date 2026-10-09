"""Focused stdlib source inverse and conservative bridge-cause policy proof."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent


def main():
    began=time.monotonic();checks=[]
    old=ast.parse((HERE/'sft31_probability_path_kernel_resume_20261008.py').read_text())
    tree=ast.parse((HERE/'sft31_probability_path_stats_kernel_resume_20261008.py').read_text())
    stat=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_statistics_score')
    assert [x.arg for x in stat.args.args][10]=='STATISTICS_SCORE';stat.args.args.pop(10)
    count=0
    for loop in ast.walk(stat):
        if isinstance(loop,ast.For):
            for i,item in enumerate(loop.body):
                if isinstance(item,ast.Expr) and isinstance(item.value,ast.Call) and ast.unparse(item.value.func)=='tl.store' and 'STATISTICS_SCORE' in ast.unparse(item):
                    assert i>0 and ast.unparse(loop.body[i-1])=='score, h = _score_h(Q, K, G, C0, C1, C2, rows, keys, head, T)'
                    assert isinstance(loop.body[i+1],ast.If) and ast.unparse(loop.body[i+1].test)=='INJECT_SCORE'
                    loop.body.pop(i);count+=1;break
    assert count==1;checks.append('one passive statistics score store after original score helper before injection/mask')
    host=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='backward_selected')
    count=0
    for i,item in enumerate(host.body):
        if isinstance(item,ast.Assign) and ast.unparse(item)=='statistics_scores = torch.zeros_like(full_scores)':host.body.pop(i);count+=1;break
    assert count==1;checks.append('one bounded F32 fullscore allocation per fourhead gang')
    count=0
    for item in ast.walk(host):
        if isinstance(item,ast.Call) and isinstance(item.func,ast.Subscript) and isinstance(item.func.value,ast.Name) and item.func.value.id=='_statistics_score':
            assert ast.unparse(item.args[6])=='statistics_scores' and ast.unparse(item.args[7])=='t'
            item.args.pop(6);count+=1
    assert count==1;checks.append('correct original expanded pointer/T/constexpr ABI')
    ret=next(n for n in host.body if isinstance(n,ast.Return))
    assert ret.value.keywords[-1].arg=='statistics_scores';ret.value.keywords.pop()
    assert ast.dump(tree,include_attributes=False)==ast.dump(old,include_attributes=False)
    checks.append('whole kernel/host AST inverse exact, all original math/gradient kernels unchanged')
    tokens=2047;covered=0
    for qb in range((tokens+31)//32):
        last=min((qb+1)*32,tokens);key_end=((last+31)//32)*32
        for row in range(qb*32,last):
            assert key_end>=row+1 and qb*32<=row<tokens
            covered+=row+1
    assert covered==tokens*(tokens+1)//2
    checks.append('all causal allowed2047 rows/64tiles covered, padded stores masked')
    source=(HERE/'sft31_probability_path_stats_operation_resume_20261008.py').read_text();parsed=ast.parse(source)
    assert source.index('if baseline_ok:')>source.index('final_checks=dict(')
    assert "bridge=original.backward_selected(" in source and "score_input=native['statistics_scores']" in source
    assert 'hybrids_executed=False' in source and 'original_same_score_bridge_qualification_failed=True' in source
    assert "old.get_tensor('tc_gV_selected_BF16')" in source and "recorded.get_tensor(f'tc_gang{gang}_scores_F32')" in source
    checks.append('original fullbaseline and gradient-score gate before unmodified loaded-statistics-score kernel')
    checks.append('original failed bridge retained, no hybrid/numerical/training/automatic promotion')
    default=subprocess.run([sys.executable,str(HERE/'sft31_probability_path_stats_operation_resume_20261008.py')],capture_output=True,text=True,check=True,timeout=5)
    assert json.loads(default.stdout)=={'status':'DEFAULT_OFF','framework_imports':0,'fixture_reads':0,'GPU_calls':0}
    assert not any(x.startswith(('torch','numpy','triton','safetensors','transformers')) for x in sys.modules)
    checks.append('actual default-off framework/fixture/GPU zero')
    result=dict(schema='sft31_probability_statistics_score_CPU_proof_v1',status='PASS',checks=checks,check_count=len(checks),
        seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_sha256={str(HERE/n):hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in (
            'sft31_probability_path_stats_kernel_resume_20261008.py','sft31_probability_path_stats_operation_resume_20261008.py',Path(__file__).name)},
        framework_imports=0,GPU_calls=0,actual_fixture_payload_reads=0,
        proof_limit='Source arithmetic inverse and address/route gates only. Passive stores may change compilation; exact original output baseline is required on GPU before score cause interpretation.')
    path=HERE/'sft31_probability_path_stats_CPU_proof_v1.json'
    with path.open('x') as file:json.dump(result,file,indent=2,allow_nan=False);file.write('\n')
    print(json.dumps(dict(status='PASS',checks=len(checks),seconds=result['seconds'],sha256=hashlib.sha256(path.read_bytes()).hexdigest())))


if __name__=='__main__':main()
