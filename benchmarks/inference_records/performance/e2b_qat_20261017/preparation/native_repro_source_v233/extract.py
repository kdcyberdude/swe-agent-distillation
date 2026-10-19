"""Read only reproducibility/Marlin sources from a never-started pinned image."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
TARGET = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/native_repro_source_v233')
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
NAME = 'e2b-native-repro-source-v233'


if __name__ == '__main__':
    TARGET.mkdir(exist_ok=False)
    config = json.loads(subprocess.check_output(['docker', 'image', 'inspect', IMAGE], text=True))[0]
    allowed = {'VLLM_ENABLE_V1_MULTIPROCESSING', 'VLLM_MARLIN_USE_ATOMIC_ADD',
        'CUBLAS_WORKSPACE_CONFIG', 'CUDA_VISIBLE_DEVICES'}
    environment = {value.split('=', 1)[0]: value.split('=', 1)[1]
        for value in config['Config']['Env'] if value.split('=', 1)[0] in allowed}
    create = ['docker', 'create', '--name', NAME, '--network=none', '--read-only',
        '--cap-drop=ALL', '--cpus=1', '--memory=512m', '--entrypoint=/bin/true', IMAGE]
    identifier = subprocess.check_output(create, text=True).strip()
    records = []
    try:
        for relative in ('envs.py', 'model_executor/layers/quantization/utils/marlin_utils.py',
                'v1/engine/core_client.py', 'v1/engine/llm_engine.py'):
            source = '/usr/local/lib/python3.12/dist-packages/vllm/'+relative
            target = TARGET/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(['docker', 'cp', identifier+':'+source, str(target)], check=True)
            records.append(dict(source=source, path=str(target), bytes=target.stat().st_size,
                sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        state = json.loads(subprocess.check_output(['docker', 'inspect', identifier], text=True))[0]['State']
        assert not state['Running'] and state['StartedAt'].startswith('0001-')
        result = dict(image=IMAGE, create_command=create, container_started=False,
            image_environment_whitelist=environment, files=records,
            scope='Static Python sources only; no model/data mounts, CUDA, network, application execution or runtime environment export.')
        with (HERE/'receipt.json').open('x') as stream:
            stream.write(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2))
    finally:
        subprocess.run(['docker', 'rm', identifier], check=True)
