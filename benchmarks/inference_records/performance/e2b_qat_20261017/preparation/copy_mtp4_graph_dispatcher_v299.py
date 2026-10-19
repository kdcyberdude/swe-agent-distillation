"""Copy one installed dispatcher source from the existing never-started source container."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess

HERE = Path(__file__).resolve().parent
DEST = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/mtp4_graph_dispatcher_source_v299')
CONTAINER = 'e2b-w4a16-static-source-v269'
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
NATIVE = '/usr/local/lib/python3.12/dist-packages/vllm/v1/cudagraph_dispatcher.py'


def inspect():
    value = json.loads(subprocess.check_output(['docker','inspect',CONTAINER],text=True,timeout=15))[0]
    result = dict(id=value['Id'],image=value['Image'],state=value['State']['Status'],pid=value['State']['Pid'])
    assert result['image']==IMAGE and result['state']=='created' and result['pid']==0
    return result


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30))
    before = inspect()
    DEST.mkdir(exist_ok=False)
    command = ['docker','cp',CONTAINER+':'+NATIVE,str(DEST/'cudagraph_dispatcher.py')]
    result = subprocess.run(command,capture_output=True,text=True,timeout=20,
        env=os.environ|dict(GOMAXPROCS='1'))
    (DEST/'stdout.txt').write_text(result.stdout)
    (DEST/'stderr.txt').write_text(result.stderr)
    (DEST/'copy_plan.json').write_text(json.dumps(dict(command=command,before=before,exit_code=result.returncode),indent=2)+'\n')
    assert result.returncode==0
    after = inspect()
    assert before==after
    path = DEST/'cudagraph_dispatcher.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CudagraphDispatcher')
    methods = [n.name for n in cls.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
    assert 'dispatch' in methods
    report = dict(passed=True,source=NATIVE,copy=str(path),bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),before=before,after=after,
        methods=methods,copy_command=command,
        scope='Static source copy from the exact installed image in a never-started container; PID stays0. No module import, engine, CUDA, graph capture, model, arithmetic or performance execution. Existing GPU6/services and all queued sources remain unchanged.')
    with (HERE/'mtp4_graph_dispatcher_source_v299.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,bytes=report['bytes'],sha256=report['sha256'],container_PID=0)))
