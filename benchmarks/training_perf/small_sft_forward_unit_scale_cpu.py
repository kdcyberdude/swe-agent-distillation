"""Two source regressions then SM89 compile-only admission, without CUDA load."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    output=parser.parse_args().output;output.mkdir(parents=True,exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    result=subprocess.run(['/home/kd/.local/bin/uv','run','--no-project','--python',sys.executable,
        '--with','pytest','python','-m','pytest','-q',str(Path(__file__).with_name('test_small_sft_forward_unit_scale.py')),
        '--junitxml',str(output/'pytest.xml'),'-o','cache_dir='+str(output/'pytest-cache')],
        capture_output=True,text=True,timeout=40)
    (output/'tests.stdout').write_text(result.stdout);(output/'tests.stderr').write_text(result.stderr)
    assert result.returncode==0,result.stdout+result.stderr
    import torch
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import get_ptxas,sm_arch_from_capability
    import small_sft_forward_unit_scale as candidate
    assert not torch.cuda.is_initialized()
    rows=[]
    for name,fn in (('native',candidate.native().kernel()),('unit_scale',candidate.kernel())):
        folder=output/name;folder.mkdir()
        signature={key:'*fp32' if key=='LSE' else '*bf16' for key in ('Q','K','V','O','LSE')}
        constants=dict(T=32140,QS=4096,QH=512,KS=512,KH=0,VS=512,VH=0,M=64,N=64,R=64)
        compiled=triton.compile(ASTSource(fn,signature,constexprs=constants,
            attrs={(i,):[['tt.divisibility',16]] for i in range(5)}),
            target=GPUTarget('cuda',89,32),options=dict(num_warps=8,num_stages=1,enable_fp_fusion=False))
        assert compiled.module is None and compiled.function is None and compiled.metadata.shared<=99*1024
        ptx=compiled.asm['ptx'];mma=[line for line in ptx.splitlines() if 'mma.sync.' in line]
        assert mma and all('.f32.bf16.bf16.f32' in line for line in mma)
        path=folder/'forward.ptx';path.write_text(ptx);(folder/'forward.cubin').write_bytes(compiled.asm['cubin'])
        process=subprocess.run([get_ptxas(89).path,'-lineinfo','--fmad=false','-v','--regAllocOptLevel=2',
            '--gpu-name='+sm_arch_from_capability(89),str(path),'-o',str(folder/'reassembled.cubin')],
            capture_output=True,text=True,timeout=20)
        (folder/'ptxas.log').write_text(process.stderr);assert process.returncode==0,process.stderr
        def number(pattern):
            match=re.search(pattern,process.stderr);return int(match.group(1)) if match else None
        rows.append(dict(case=name,BF16_F32_only=True,MMA_static_sites=len(mma),shared_bytes=compiled.metadata.shared,
            registers=number(r'Used (\d+) registers'),stack_bytes=number(r'(\d+) bytes stack frame'),
            spill_store_bytes=number(r'(\d+) bytes spill stores'),spill_load_bytes=number(r'(\d+) bytes spill loads'),
            reassembled_matches=(folder/'reassembled.cubin').read_bytes()==compiled.asm['cubin']))
    assert not torch.cuda.is_initialized() and all(row['reassembled_matches'] for row in rows)
    (output/'result.json').write_text(json.dumps(dict(passed=True,rows=rows,
        scope='CPU source/explicitSM89compile only. Original shared99KiB bound and BF16/F32 work preserved. Static spill changes are recorded, not a speed claim. No device loaded.'),indent=2)+'\n')
