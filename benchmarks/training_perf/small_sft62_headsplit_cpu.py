"""Independent partition/VJP regressions, then one exact SM89 offline resource gate."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reuse-tests', type=Path)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    here = Path(__file__).resolve().parent
    command = ['/home/kd/.local/bin/uv', '--cache-dir', str(a.output/'uv-cache'), 'run',
        '--no-project', '--python', sys.executable, '--with', 'pytest', 'python', '-m', 'pytest',
        '-q', str(here/'test_small_sft62_headsplit.py'), '--junitxml', str(a.output/'pytest.xml'),
        '-o', 'cache_dir='+str(a.output/'pytest-cache')]
    if a.reuse_tests:
        previous = json.loads((a.reuse_tests/'worker/result.json').read_text())
        pins = json.loads((a.reuse_tests/'job.json').read_text())['source_sha256']
        if previous['CPU_regressions'] != 2 or not previous['passed']:
            raise ValueError('Original two successful independent regressions required')
        for name in ('small_sft62_headsplit_forward.py', 'test_small_sft62_headsplit.py'):
            path = here/name
            if hashlib.sha256(path.read_bytes()).hexdigest() != pins[str(path)]:
                raise ValueError('Only unchanged successful semantic tests may be reused')
    else:
        with (a.output/'pytest.log').open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=45, check=True,
                env=dict(os.environ, PYTHONPATH=str(here)+os.pathsep+str(here.parents[1])))
    import torch
    import triton
    from triton.experimental.gluon._runtime import GluonASTSource
    from triton.backends.compiler import GPUTarget
    import small_sft62_headsplit_forward as candidate
    proof = dict(passed=True, CPU_regressions=2, GPU_calls=0, compiled=False,
        eligible_for_GPU=False, scope='One G2/M64/N64 D512 full primal, D256 warp groups, Q128features/registers plus128/shared, original full QK/PV work. Offline compilation is resource/arithmetic-type evidence only, not numerical/performance or training qualification.')
    try:
        signature = {name:('*fp32' if name == 'LSE' else '*bf16') for name in ('Q', 'K', 'V', 'O', 'LSE')}
        constants = dict(T=32140, QS=4096, QH=512, KS=512, KH=0, VS=512, VH=0)
        source = GluonASTSource(candidate.kernel, signature, constexprs=constants,
            attrs={(i,):[['tt.divisibility', 16]] for i in range(5)})
        log = io.StringIO(); original = triton.knobs.nvidia.dump_ptxas_log
        try:
            triton.knobs.nvidia.dump_ptxas_log = True
            with redirect_stdout(log):
                compiled = triton.compile(source, target=GPUTarget('cuda', 89, 32),
                    options=dict(num_warps=8, num_stages=1, enable_fp_fusion=False))
        finally:
            triton.knobs.nvidia.dump_ptxas_log = original
            (a.output/'ptxas.log').write_text(log.getvalue())
        if compiled.module is not None or compiled.function is not None:
            raise ValueError('Offline compilation must not load a CUDA module')
        for kind in (source.ext, 'ptx', 'cubin'):
            path = a.output/('forward.'+kind); data = compiled.asm[kind]
            path.write_bytes(data) if isinstance(data, bytes) else path.write_text(data)
        ptx = compiled.asm['ptx']
        sites = [line for line in ptx.splitlines() if 'mma.sync.' in line]
        if len(sites) != 256 or any('.f32.bf16.bf16.f32' not in line for line in sites) or 'cvt.rn.f16' in ptx:
            raise ValueError('Exactly full256 BF16/F32 MMA sites per64-key tile required')
        def number(pattern):
            match = re.search(pattern, log.getvalue())
            if not match:raise ValueError('Actual compiler resource field missing: '+pattern)
            return int(match.group(1))
        proof.update(compiled=True, shared_bytes=compiled.metadata.shared,
            registers=number(r'Used (\d+) registers'), stack_bytes=number(r'(\d+) bytes stack frame'),
            spill_store_bytes=number(r'(\d+) bytes spill stores'),
            spill_load_bytes=number(r'(\d+) bytes spill loads'), static_BF16_F32_MMA_sites=len(sites),
            cubin_sha256=hashlib.sha256(compiled.asm['cubin']).hexdigest())
        proof['eligible_for_GPU'] = proof['shared_bytes'] <= 101376 and proof['registers'] <= 255 and all(
            proof[key] == 0 for key in ('stack_bytes', 'spill_store_bytes', 'spill_load_bytes'))
    except Exception as error:
        proof['error'] = type(error).__name__+': '+str(error)
        (a.output/'compile-error.txt').write_text(traceback.format_exc())
    if torch.cuda.is_initialized():
        raise ValueError('No CUDA initialization allowed during offline gate')
    (a.output/'result.json').write_text(json.dumps(proof, indent=2)+'\n')
