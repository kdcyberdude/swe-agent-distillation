"""Read installed V2 graph/proposal sources from the existing unstarted container."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
DEST = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/mtp4_V2_static_sources_v300')
PACKAGE = '/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/'


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30))
    old = runpy.run_path(str(HERE/'copy_mtp4_graph_dispatcher_v299.py'))
    before = old['inspect']()
    DEST.mkdir(exist_ok=False)
    files = []
    for name in ('cudagraph_utils.py','model_runner.py','spec_decode/gemma4/speculator.py'):
        target = DEST/name
        target.parent.mkdir(parents=True,exist_ok=True)
        command = ['docker','cp',old['CONTAINER']+':'+PACKAGE+name,str(target)]
        result = subprocess.run(command,capture_output=True,text=True,timeout=20,
            env=os.environ|dict(GOMAXPROCS='1'))
        target.with_suffix('.stdout.txt').write_text(result.stdout)
        target.with_suffix('.stderr.txt').write_text(result.stderr)
        assert result.returncode==0
        tree = ast.parse(target.read_text())
        row = dict(source=PACKAGE+name,copy=str(target),bytes=target.stat().st_size,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),command=command,
            imports=[ast.unparse(n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))])
        if name=='spec_decode/gemma4/speculator.py':
            assert row['sha256']=='9991210d7babd2caf2cd10797ca8688543dedeafbc3b86bc7c979c1a6ae9f949'
        files.append(row)
    assert sum(r['bytes'] for r in files)<1024*2**10
    after = old['inspect']()
    assert before==after
    report = dict(passed=True,before=before,after=after,files=files,
        scope='Static installed-image source copies only. Gemma proposer SHA matches the actual qualified MTP hook guard. The generic V1 dispatcher copied in V299 is not assumed to be the active V2 call path. No module import, engine, CUDA, graph capture, model, numerical or performance execution; no queued source changes.')
    with (HERE/'mtp4_V2_static_sources_v300.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,files=len(files),bytes=sum(r['bytes'] for r in files),container_PID=0)))
