"""Launch regressions followed by one two-target no-CUDA resource gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys


def offline(output,shared_query=False):
    import torch
    import triton
    from triton.experimental.gluon._runtime import GluonASTSource
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import get_ptxas,sm_arch_from_capability
    if shared_query:
        import small_sft_gluon_shared_query as candidate
    else:
        import small_sft_gluon_query as candidate
    root = Path(__file__).resolve().parents[2]
    old = root/'benchmarks/results/training_perf/small_sft70_20261016/query-resident-forward-offline-v1'
    rows = []
    for arch in (89,120):
        folder = output/f'sm{arch}'
        folder.mkdir()
        row = dict(arch=arch,compiled=False,eligible_for_GPU=False)
        try:
            constants = dict(T=32212,QS=4096,QH=512,KS=512,KH=0,VS=512,VH=0)
            signature = {name:('*fp32' if name=='LSE' else '*bf16') for name in ('Q','K','V','O','LSE')}
            source = GluonASTSource(candidate.kernel,signature,constexprs=constants,
                attrs={(i,):[['tt.divisibility',16]] for i in range(5)})
            compiled = triton.compile(source,target=GPUTarget('cuda',arch,32),
                options=dict(num_warps=8,num_stages=1,enable_fp_fusion=False))
            assert compiled.module is None and compiled.function is None
            for kind in (source.ext,'ptx','cubin'):
                data = compiled.asm[kind]
                path = folder/('forward.'+kind)
                path.write_bytes(data) if isinstance(data,bytes) else path.write_text(data)
            ptx = compiled.asm['ptx']
            mma = [line for line in ptx.splitlines() if 'mma.sync.' in line]
            assert len(mma)==128 and all('.f32.bf16.bf16.f32' in line for line in mma)
            assert 'cvt.rn.f16' not in ptx
            ir = compiled.asm[source.ext]
            before_loop = ir.split('scf.for',1)[0]
            assert before_loop.count('tt.load')==4
            if shared_query:
                assert before_loop.count('ttg.local_alloc')==4
            else:
                assert 'tensor<32x128xbf16, #ttg.dot_op' in before_loop
            ptxas = get_ptxas(arch).path
            result = subprocess.run([ptxas,'-lineinfo','--fmad=false','-v','--regAllocOptLevel=2',
                '--gpu-name='+sm_arch_from_capability(arch),str(folder/'forward.ptx'),
                '-o',str(folder/'reassembled.cubin')],capture_output=True,text=True,timeout=20)
            (folder/'ptxas.log').write_text(result.stderr)
            assert result.returncode==0,result.stderr
            def value(pattern):
                match = re.search(pattern,result.stderr)
                assert match,pattern
                return int(match.group(1))
            row.update(compiled=True,shared_bytes=compiled.metadata.shared,
                registers=value(r'Used (\d+) registers'),stack_bytes=value(r'(\d+) bytes stack frame'),
                spill_store_bytes=value(r'(\d+) bytes spill stores'),spill_load_bytes=value(r'(\d+) bytes spill loads'),
                static_MMA_sites=len(mma),MMA_per_query_row_and_key_tile=len(mma)/32,
                query_storage='shared' if shared_query else 'register_operands',
                reassembled_matches=(folder/'reassembled.cubin').read_bytes()==compiled.asm['cubin'],
                ptxas_sha256=hashlib.sha256(Path(ptxas).read_bytes()).hexdigest())
            control = json.loads((old/f'sm{arch}-control/result.json').read_text())
            row['eligible_for_GPU'] = (row['reassembled_matches'] and row['shared_bytes']<=101376
                and row['registers']<=255 and all(row[k]<=control[k] for k in ('stack_bytes','spill_store_bytes','spill_load_bytes')))
        except Exception as error:
            row['error'] = type(error).__name__+': '+str(error)
        rows.append(row)
        (folder/'result.json').write_text(json.dumps(row,indent=2)+'\n')
        print(json.dumps(row),flush=True)
    assert not torch.cuda.is_initialized()
    result = dict(analysis_completed=True,rows=rows,CUDA_initialized=False,
        scope='One M32N64W8 explicit-layout candidate, full D512 BF16/F32 QK/PV once each. Four Q fragments loaded before key loop; streamed K/V feature blocks. Same masks, online equations and output widths. No arithmetic, training or performance qualification from compilation.')
    (output/'gate.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--offline',action='store_true')
    parser.add_argument('--shared-query',action='store_true')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    args.output.mkdir(parents=True,exist_ok=False)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('150s CPU bound')))
    signal.alarm(150)
    if args.offline:
        offline(args.output,args.shared_query)
    else:
        root = Path(__file__).resolve().parents[2]
        commands = [
            ['/home/kd/.local/bin/uv','run','--no-project','--python',sys.executable,'--with','pytest','python','-m','pytest','-q',
             str(Path(__file__).with_name('test_small_sft_gluon_shared_query.py' if args.shared_query else 'test_small_sft_gluon_query.py')),'--junitxml',str(args.output/'pytest.xml'),
             '-o','cache_dir='+str(args.output/'pytest-cache')],
            [sys.executable,__file__,'--offline','--output',str(args.output/'offline')],
        ]
        if args.shared_query:commands[1].append('--shared-query')
        rows = []
        for i,command in enumerate(commands):
            result = subprocess.run(command,capture_output=True,text=True,cwd=root,timeout=140)
            (args.output/f'command{i}.stdout').write_text(result.stdout)
            (args.output/f'command{i}.stderr').write_text(result.stderr)
            rows.append(dict(command=command,exit_code=result.returncode))
            assert result.returncode==0,result.stderr[-4000:]
        (args.output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows),indent=2)+'\n')
