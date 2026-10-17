"""Bounded exact-wheel-commit Marlin source acquisition; no runtime imports."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def fetch(output):
    commit=json.load(urllib.request.urlopen('https://api.github.com/repos/vllm-project/vllm/commits/ced6857af',timeout=20))['sha']
    base='csrc/libtorch_stable/quantization/marlin'
    files=['dequant.h','kernel.h','marlin.cuh','marlin_dtypes.cuh','marlin_mma.h','marlin_template.h','marlin.cu','gptq_marlin_repack.cu','generate_kernels.py']
    output.mkdir(parents=True,exist_ok=True);rows=[]
    for name in files:
        url=f'https://raw.githubusercontent.com/vllm-project/vllm/{commit}/{base}/{name}'
        with urllib.request.urlopen(url,timeout=20) as response:raw=response.read(256*1024+1)
        if len(raw)>256*1024:raise ValueError('Unexpectedly large native source')
        path=output/name
        if path.exists() and path.read_bytes()!=raw:raise ValueError('Never replace changed native source')
        path.write_bytes(raw)
        rows.append(dict(path=str(path),url=url,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    return dict(completed=True,CPU_only=True,native_wheel_commit='gced6857af',resolved_commit=commit,
        source_root=base,files=rows,
        resolved_lookup='Old csrc/quantization/marlin path404; exact source exists at stable-libtorch migrated path. The404 is not a source/capability blocker.',
        scope='Exact upstream revision corresponding to installed wheel version. Actual build flags/image binary identity and task equivalence still require independent binding.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    a=p.parse_args();a.manifest.write_text(json.dumps(fetch(a.output),indent=2)+'\n')
