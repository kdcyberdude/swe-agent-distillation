"""Actual CPU graph proofs, then offline lane-layout/resources on both targets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import xml.etree.ElementTree as ET


def offline(output):
    import torch
    import triton
    from triton.compiler.compiler import ASTSource
    from triton.experimental.gluon._runtime import GluonASTSource
    from triton.backends.compiler import GPUTarget
    import small_sft_rmsnorm_warp_rows as candidate
    assert not torch.cuda.is_initialized()
    def deny(*args,**kwargs):raise AssertionError('No CUDA sensing or initialization in offline proof')
    for name in ('_lazy_init','init','is_available','device_count','current_device','get_device_capability','get_device_properties'):
        setattr(torch.cuda,name,deny)
    rows = []
    for arch in (89,120):
        for label,module,warps in [('one_row',candidate.current,4),('old_four_rows',candidate.prototype(),8),
                                    ('warp_rows',candidate.row_module(),4)]:
            for index,direction in enumerate(('forward','backward')):
                folder=output/f'sm{arch}-{label}-{direction}';folder.mkdir()
                function=module.kernels()[index]
                constants=dict(H=1,T=32212,D=1536,XB=32212*1536,XH=32212*1536,XT=1536,
                               SCALE=True,BLOCK=2048)
                pointers=('X','W','Y','S','R') if direction=='forward' else ('G','X','W','S','R','DX')
                if direction=='forward':constants['EPS']=1e-6
                else:constants.update(GB=32212*1536,GH=32212*1536,GT=1536,GD=1)
                if label!='one_row':constants.update(ROWS=4,TOTAL=32212)
                signature={name:('*fp32' if name in ('S','R') else '*bf16') for name in pointers}
                source_type=GluonASTSource if label=='warp_rows' else ASTSource
                source=source_type(function,signature,constexprs=constants,
                    attrs={(i,):[['tt.divisibility',16]] for i in range(len(pointers))})
                compiled=triton.compile(source,target=GPUTarget('cuda',arch,32),
                    options=dict(num_warps=warps,num_stages=3,enable_fp_fusion=False))
                assert compiled.module is None and compiled.function is None
                for ext in ('ttgir','ptx','cubin'):
                    path=folder/(direction+'.'+ext);data=compiled.asm[ext]
                    path.write_bytes(data) if isinstance(data,bytes) else path.write_text(data)
                resource=subprocess.run(['/usr/local/cuda-13/bin/cuobjdump','--dump-resource-usage',str(folder/(direction+'.cubin'))],
                    capture_output=True,text=True,timeout=15)
                (folder/'resources.txt').write_text(resource.stdout+resource.stderr)
                assert resource.returncode==0,resource.stderr
                def field(name):
                    match=re.search(name+r':\s*(\d+)',resource.stdout)
                    assert match,(name,resource.stdout)
                    return int(match.group(1))
                ptx=compiled.asm['ptx'];ir=compiled.asm['ttgir']
                record=dict(arch=arch,kind=label,direction=direction,num_warps=warps,
                    registers=field('REG'),stack_bytes=field('STACK'),local_bytes=field('LOCAL'),
                    shared_bytes=compiled.metadata.shared,
                    CTA_barrier_sites=len(re.findall(r'\b(?:bar\.sync|barrier\.cta\.\w+)\b',ptx)),
                    explicit_warps_4x1='warpsPerCTA=[4,1]' in re.sub(r'\s+','',ir),
                    cubin_sha256=hashlib.sha256(compiled.asm['cubin']).hexdigest())
                record['eligible_for_GPU']=(label=='warp_rows' and record['explicit_warps_4x1']
                    and record['CTA_barrier_sites']==record['shared_bytes']==record['stack_bytes']==record['local_bytes']==0
                    and record['registers']<=255)
                rows.append(record);(folder/'result.json').write_text(json.dumps(record,indent=2)+'\n')
                print(json.dumps(record),flush=True)
    assert not torch.cuda.is_initialized()
    passed=all(row['eligible_for_GPU'] for row in rows if row['kind']=='warp_rows')
    report=dict(compile_completed=True,rows=rows,CUDA_initialized=False,eligible_for_GPU=passed,
        scope='Offline only. Actual explicit row-warp layout, CTA barriers, register/shared/local/stack resources and exact binaries. Original one-row and old four-row kernels are compiler controls, not rerun GPU cost tests. FP64 operation accuracy, timing and model qualification remain separate.')
    (output/'offline.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();assert os.environ.get('CUDA_VISIBLE_DEVICES','')==''
    args.output.mkdir(parents=True,exist_ok=False)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('75s CPU bound')));signal.alarm(75)
    command=['/home/kd/.local/bin/uv','run','--no-project','--python',sys.executable,'--with','pytest','python','-m','pytest',
        '-q','-p','no:cacheprovider',str(Path(__file__).with_name('test_small_sft_rmsnorm_warp_rows.py')),
        '--junitxml='+str(args.output/'pytest.xml')]
    child=subprocess.run(command,capture_output=True,text=True,timeout=35)
    (args.output/'pytest.stdout').write_text(child.stdout);(args.output/'pytest.stderr').write_text(child.stderr)
    assert child.returncode==0,child.stdout[-4000:]+child.stderr[-4000:]
    suite=ET.parse(args.output/'pytest.xml').getroot().find('testsuite');assert int(suite.attrib['tests'])==13
    assert all(int(suite.attrib[k])==0 for k in ('failures','errors','skipped'))
    report=offline(args.output)
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,tests=13,offline=report,
        scope='CPU graph/source/stride/ragged/checkpoint/frozenweight/dimension-routing and two-target compile only. No numerical, GPU performance, model, quality or MFU qualification.'),indent=2)+'\n')
