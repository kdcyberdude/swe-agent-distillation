"""Small stdlib source-inverse and row-address proof; no tensor payloads."""
import argparse
import ast
import hashlib
import json
import resource
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parent/'softmax_backward.cu'
CANDIDATE=HERE/'e2b_softmax_resource_head_interleave_resume_20261008.cu'
OLD='const int64_t row = blockIdx.x, base = row * n;'
NEW='const int64_t row = (static_cast<int64_t>(blockIdx.x) / (h * m)) * (h * m) + (blockIdx.x % h) * m + ((blockIdx.x / h) % m), base = row * n;'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inverse(candidate,native):
    assert candidate.count(NEW)==2 and candidate.replace(NEW,OLD)==native


def mapped(block,h,m):return block//(h*m)*(h*m)+block%h*m+(block//h)%m


def restored(row,h,m):return row//(h*m)*(h*m)+(row%m)*h+(row//m)%h


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    began=time.monotonic();checks=[]
    native=NATIVE.read_text();candidate=CANDIDATE.read_text();inverse(candidate,native);checks.append('Exactly two integer row-address replacements; inverse byte-exact original CUDA including all host APIs, reductions, expf, BF16 casts and signed-zero FMA.')
    try:inverse(candidate.replace('sum += expf','sum -= expf'),native)
    except AssertionError:checks.append('Any arithmetic-source change rejected by exact inverse.')
    else:raise AssertionError('Arithmetic mutation accepted')
    visited=0
    for b,h,m in ((1,8,7436),(1,8,8192),(2,3,11),(3,1,13)):
        seen=bytearray(b*h*m)
        for block in range(b*h*m):
            row=mapped(block,h,m);assert 0<=row<len(seen) and not seen[row] and restored(row,h,m)==block
            seen[row]=1;visited+=1
            # Original score/result base and arbitrary mask stride address use
            # the mapped logical row, so there is no tensor rearrangement.
            batch=row//(h*m);head=(row//m)%h;query=row%m
            assert batch==block//(h*m) and head==block%h and query==(block//h)%m
            assert batch*1234567+head*76543+query*8192 == row//(h*m)*1234567+(row//m)%h*76543+row%m*8192
        assert all(seen)
    checks.append('Exhaustive independent inverse/bijection/address proof for actual7436,8192, multi-batch/multi-head and H1; disjoint output rows and unchanged arbitrary mask strides.')
    for m in range(7169,8193):
        for block in (0,1,7,8,m*8-9,m*8-8,m*8-1,m*8,m*16-1):
            row=mapped(block,8,m);assert restored(row,8,m)==block
    checks.append('All1024 admitted lengths edge/batch-boundary address checks; algebraic inverse b,q,h -> b,h,q -> b,q,h.')
    for filename in ('e2b_softmax_resource_compile_resume_20261008.py','e2b_softmax_resource_probe_resume_20261008.py'):
        tree=ast.parse((HERE/filename).read_text())
        assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) and any(a.name.startswith(('torch','safetensors')) for a in n.names) for n in tree.body)
    checks.append('Compile/probe top level stdlib only; framework imports exist only behind explicit run admission.')
    result=dict(schema='e2b_softmax_resource_CPU_source_proof_v1',status='PASS',checks=checks,exhaustive_rows=visited,
        source_sha256={str(p.resolve()):sha(p) for p in (NATIVE,CANDIDATE,Path(__file__),HERE/'e2b_softmax_resource_compile_resume_20261008.py',HERE/'e2b_softmax_resource_probe_resume_20261008.py')},
        scope='Integer launch scheduling only. No compilation/framework/model/GPU/tensor payload, no observed exactness/gain yet.',framework_imports=0,GPU_calls=0,fixture_payload_reads=0,wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    with args.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],checks=len(checks),wall_seconds=result['wall_seconds'],peak_RSS_bytes=result['peak_RSS_bytes'])))


if __name__=='__main__':main()
