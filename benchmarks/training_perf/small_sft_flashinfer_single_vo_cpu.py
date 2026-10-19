"""Private VO-split guard regressions, then fixed two-target no-CUDA FA2 build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def offline(output):
    os.environ.update(CUDA_VISIBLE_DEVICES='',FLASHINFER_CUDA_ARCH_LIST='8.9 12.0',
        FLASHINFER_WORKSPACE_BASE=str(output/'cache'),MAX_JOBS='2',FLASHINFER_NVCC_THREADS='1',
        CUDA_HOME='/usr/local/cuda-13',FLASHINFER_JIT_VERBOSE='0',FLASHINFER_JIT_LINEINFO='1')
    import torch
    import flashinfer
    from flashinfer.jit.attention import gen_single_prefill_module
    assert not torch.cuda.is_initialized()
    spec=gen_single_prefill_module('fa2',torch.bfloat16,torch.bfloat16,torch.bfloat16,
                                  512,512,0,False,False,False)
    from small_sft_flashinfer_single_vo import rewrite
    installed=Path(flashinfer.__file__).parent/'data/include/flashinfer/attention/prefill.cuh'
    before=installed.read_bytes()
    # Retain the header's relative include tree in the private artifact copy.
    shutil.copytree(installed.parents[2],output/'include')
    header=output/'include/flashinfer/attention/prefill.cuh'
    header.write_text(rewrite(before.decode()))
    assert installed.read_bytes()==before
    spec.extra_include_dirs=[output/'include',*(spec.extra_include_dirs or [])]
    spec.extra_cuda_cflags += ['--fmad=false','--ptxas-options=-v']
    spec.write_ninja()
    config=next(spec.sources[0].parent.glob('*config.inc')).read_text()
    assert 'false' in config and 'nv_bfloat16' in config and '512' in config
    (output/'module_spec.json').write_text(json.dumps(dict(name=spec.name,
        sources=[str(p) for p in spec.sources],library=str(spec.jit_library_path),
        cflags=spec.extra_cuda_cflags,source_sha256={str(p):sha(p) for p in spec.sources},
        config=config,private_header=str(header),private_header_sha256=sha(header),installed_header_sha256=sha(installed)),indent=2)+'\n')
    spec.build()
    assert spec.jit_library_path.is_file() and not torch.cuda.is_initialized()
    result=subprocess.run(['/usr/local/cuda-13/bin/cuobjdump','--dump-resource-usage',str(spec.jit_library_path)],capture_output=True,text=True,timeout=30)
    (output/'resources.stdout').write_text(result.stdout)
    (output/'resources.stderr').write_text(result.stderr)
    assert result.returncode==0 and 'sm_89' in result.stdout and 'sm_120' in result.stdout
    size=sum(p.stat().st_size for p in output.rglob('*') if p.is_file());assert size<2**30
    report=dict(passed=True,version=flashinfer.__version__,library=str(spec.jit_library_path),
        library_sha256=sha(spec.jit_library_path),CUDA_initialized=False,output_bytes=size,
        eligible_for_GPU=False,resource_audit_required=True,
        scope='Private two-guard BF16 VO-split on installedFlashInfer FA2 BF16QKV/output/F32QKacc/noFP16reduction/D512/posnone/nowindow/nosoftcap. BothSM89/SM120 inoneCPUbuiltfatlibrary, --fmad=false overridingdefault. Compileandprivateguardtests only; resources neednativecap audit before GPU, alloriginalcost/numerical/model/qualitygates remain.')
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--offline',action='store_true');a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']='';a.output.mkdir(parents=True,exist_ok=False)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('270second CPU bound')));signal.alarm(270)
    if a.offline:offline(a.output)
    else:
        folder=Path(__file__).resolve().parent
        commands=[['/home/kd/.local/bin/uv','run','--no-project','--python',sys.executable,'--with','pytest','python','-m','pytest','-q',str(folder/'test_small_sft_flashinfer_single_vo.py'),'--junitxml',str(a.output/'pytest.xml'),'-o','cache_dir='+str(a.output/'pytest-cache')],[sys.executable,__file__,'--offline','--output',str(a.output/'offline')]]
        rows=[]
        for i,command in enumerate(commands):
            r=subprocess.run(command,capture_output=True,text=True,timeout=240 if i else 30)
            (a.output/f'command{i}.stdout').write_text(r.stdout);(a.output/f'command{i}.stderr').write_text(r.stderr)
            rows.append(dict(command=command,exit_code=r.returncode))
            assert r.returncode==0,r.stdout[-2000:]+r.stderr[-4000:]
        (a.output/'result.json').write_text(json.dumps(dict(passed=True,commands=rows),indent=2)+'\n')
