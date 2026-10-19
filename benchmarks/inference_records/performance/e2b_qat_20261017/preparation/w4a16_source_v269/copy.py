"""Copy bounded W4A16 adapter sources from the never-started pinned image."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
TARGET = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/w4a16_source_v269')
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
NAME = 'e2b-w4a16-static-source-v269'

if __name__ == '__main__':
    TARGET.mkdir(exist_ok=False)
    command = ['docker','create','--name',NAME,'--network=none','--read-only',
        '--cap-drop=ALL','--cpus=1','--memory=128m','--entrypoint=/bin/true',IMAGE]
    created = subprocess.run(command,capture_output=True,text=True,timeout=15)
    (TARGET/'create.stdout').write_text(created.stdout)
    (TARGET/'create.stderr').write_text(created.stderr)
    created.check_returncode()
    state = json.loads(subprocess.check_output(['docker','inspect','--format',
        '{{json .State}}',NAME],text=True,timeout=10))
    assert state['Status'] == 'created' and not state['Running'] and state['Pid'] == 0
    rows = []
    paths = ['model_executor/kernels/linear/__init__.py'] + [
        'model_executor/kernels/linear/mixed_precision/'+name+'.py' for name in
        ['MPLinearKernel','machete','marlin','conch','exllama','triton_w4a16','humming']]
    for relative in paths:
        source = '/usr/local/lib/python3.12/dist-packages/vllm/'+relative
        target = TARGET/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        copied = subprocess.run(['docker','cp',NAME+':'+source,str(target)],
            capture_output=True,text=True,timeout=15)
        if copied.returncode:
            (TARGET/'copy_failure.json').write_text(json.dumps(dict(source=source,
                exit_code=copied.returncode,stdout=copied.stdout,stderr=copied.stderr),indent=2)+'\n')
        copied.check_returncode()
        assert 0 < target.stat().st_size < 1_000_000
        rows.append(dict(source=source,path=str(target),bytes=target.stat().st_size,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    receipt = dict(image=IMAGE,create_command=command,container_started=False,files=rows,
        scope='Static adapter source copies only. Container never started; no model/data mounts, '
            'GPU, CUDA, imports, network, JIT, package installation or backend change.')
    with (HERE/'receipt.json').open('x') as stream:
        stream.write(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(files=len(rows),bytes=sum(row['bytes'] for row in rows),container_started=False)))
