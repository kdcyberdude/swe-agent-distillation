"""Read-only SASS audit of the runtime-selected causal FA2 D512 function."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from small_sft_attention_register_audit import summarize


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--compile',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    build=json.loads((a.compile/'result.json').read_text());library=Path(build['library']);assert sha(library)==build['library_sha256']
    resources=(a.compile/'resources.stdout').read_text()
    pattern=r' Function (\S*KernelTraitsILNS_8MaskModeE1ELj32ELj1ELj2ELj32ELj32ELj2ELj2\S*):'
    functions=set(re.findall(pattern,resources));assert len(functions)==1,functions
    function=functions.pop()
    command=['/usr/local/cuda-13/bin/cuobjdump','--dump-sass','--function',function,str(library)]
    result=subprocess.run(command,capture_output=True,text=True,timeout=15)
    (a.output/'sass').write_text(result.stdout);(a.output/'stderr').write_text(result.stderr);assert result.returncode==0
    rows=[]
    for section in result.stdout.split('Fatbin elf code:'):
        if 'Function :' not in section:continue
        arch=re.search(r'arch = (sm_\w+)',section);assert arch
        summary=summarize(section)
        rows.append(dict(architecture=arch[1],summary=summary))
    assert {r['architecture'] for r in rows}=={'sm_89','sm_120f'}
    report=dict(analysis_completed=True,function=function,rows=rows,library_sha256=build['library_sha256'],
        resources_sha256=sha(a.compile/'resources.stdout'),sass_sha256=sha(a.output/'sass'),command=command,
        GPU_admitted=False,scope='Static selectedcausalM32/Q2KV2/NUM_MMA_KV2 SASS only. Native100KiB perblock sharedmemory budget predicts98304dynamic plus0/1024static. SourceandSASS must establish keyloop/calls/fixedframe use before deciding meaningfulresourceeligibility. Originalabsolute40/168stackheuristic failed512; no automatic reinterpretation as passing, no numeric or performanceclaim.')
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(analysis_completed=True,rows=rows)),flush=True)
