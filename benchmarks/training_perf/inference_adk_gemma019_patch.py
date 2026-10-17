"""Fix the0.19.1 Gemma pipeline container-access bug; preserve all arithmetic."""
import argparse
import json
from pathlib import Path
import subprocess
from uuid import uuid4

from inference_bench import sha, write


PATCH = r'''import difflib,hashlib,importlib.metadata as m,json
from pathlib import Path
import torch
from vllm.sequence import IntermediateTensors
assert m.version('vllm')=='0.19.1'
x=torch.arange(8,dtype=torch.float32)
missing=IntermediateTensors({'hidden_states':x})
try:
    missing.get('per_layer_inputs')
except AttributeError:
    reproduced=True
else:
    raise AssertionError('Expected the original missing-get bug')
def consume(value):
    per_layer=value.tensors.get('per_layer_inputs')
    return value['hidden_states'] if per_layer is None else per_layer
compiled=torch.compile(consume,backend='eager',fullgraph=True)
assert torch.equal(compiled(missing),x)
ple=torch.ones_like(x)
present=IntermediateTensors({'hidden_states':x,'per_layer_inputs':ple})
assert consume(present) is ple and torch.equal(compiled(present),ple)
path=m.distribution('vllm').locate_file('vllm/model_executor/models/gemma4.py')
before=path.read_text()
old='per_layer_inputs = intermediate_tensors.get("per_layer_inputs")'
new='per_layer_inputs = intermediate_tensors.tensors.get("per_layer_inputs")'
assert before.count(old)==1
after=before.replace(old,new)
compile(after,str(path),'exec')
path.write_text(after)
report=dict(before_attribute_error_reproduced=reproduced,compiled_cpu_missing_PLE_passed=True,
    compiled_cpu_present_PLE_passed=True,source_before_sha256=hashlib.sha256(before.encode()).hexdigest(),
    source_after_sha256=hashlib.sha256(after.encode()).hexdigest(),
    patch=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
        fromfile='vllm/model_executor/models/gemma4.py',tofile='vllm/model_executor/models/gemma4.py')),
    scope='One pipeline metadata-container access only. No arithmetic, weights, precision, masks or sampling changes. '
          'CPU fullgraph regression uses the actual native IntermediateTensors class. GPU model startup remains separate.')
Path('/opt/gemma019_pipeline_patch.json').write_text(json.dumps(report,indent=2)+'\n')
'''


def run(args, spec):
    args.output.mkdir(parents=True, exist_ok=False)
    prerequisite = Path(spec['image_prepare_completion'])
    ready = json.loads(prerequisite.read_text())
    if sha(prerequisite) != spec['image_prepare_completion_sha256'] or not ready['completed']:
        raise ValueError('Require the CPU-qualified parent image')
    image = subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', ready['image']], text=True).strip()
    if image != ready['image_id']:
        raise ValueError('Parent image changed')
    name = 'adk-gemma019-patch-' + uuid4().hex[:12]
    command = ['docker', 'run', '-i', '--runtime=runc', '--cpus=2', '--memory=10g', '--name', name,
        '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'OMP_NUM_THREADS=1',
        '--entrypoint', '/opt/adk/bin/python', image, '-']
    write(args.output / 'patch_command.json', dict(command=command, script=PATCH))
    try:
        with (args.output / 'patch_test.log').open('w') as output:
            subprocess.run(command, input=PATCH, text=True, stdout=output, stderr=subprocess.STDOUT, timeout=100, check=True)
        subprocess.run(['docker', 'cp', name + ':/opt/gemma019_pipeline_patch.json', str(args.output / 'patch.json')], check=True)
        subprocess.run(['docker', 'commit', '--change', 'ENV NVIDIA_VISIBLE_DEVICES=all', name, spec['image']], check=True)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=20)
    image_id = subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', spec['image']], text=True).strip()
    write(args.output / 'completion.json', dict(completed=True, prepared=ready['prepared'], image=spec['image'],
        image_id=image_id, prepared_sources_sha256=ready['prepared_sources_sha256'],
        parent_cpu_completion_sha256=sha(prerequisite), patch_sha256=sha(args.output / 'patch.json'),
        scope='Reuse unchanged59 passing ADK CPU checks; targeted actual-class eager/fullgraph protocol regression passes. '
              'Native0.19.1 compatibility patch only, no Mirage/quality/performance claim.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
