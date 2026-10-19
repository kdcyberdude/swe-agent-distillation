"""Review historical helper changes and replay the real Docker argv without execution."""
import ast
import difflib
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
import inference_adk_qat_attention_probe as runner
from gpu_queue import UUIDS

REVIEWED = {
    'inference_adk_qat_attention_probe.py': '534df4f05e48e80c8694501643397aec27f3ac07020ca650c24d76c67275aa42',
    'inference_adk_qat_capture.py': 'd3d2aa5b7264f79b4d5c39f37eb14e8ca62bb607f6f1c3137cd4ff904fb5c6b6',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


if __name__ == '__main__':
    old = read(HERE.parent/'projection_operation_v39/sm120_job.json')
    queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/old['label']
    reviews = []
    for name, digest in REVIEWED.items():
        current = ROOT/'benchmarks/training_perf'/name
        assert sha(current) == digest
        previous = queue/'sources'/old['source_sha256'][str(current)]
        before, after = ast.parse(previous.read_text()), ast.parse(current.read_text())
        if name.endswith('attention_probe.py'):
            for function in ('sha', 'validate_device_identity'):
                nodes = [next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
                         for tree in (before, after)]
                assert ast.dump(nodes[0]) == ast.dump(nodes[1])
            scope = 'Reviewed run() changes add worker_script/decode routing and decode-only checks. Hash and device-identity functions unchanged.'
        else:
            for constant in ('CHECKPOINT_SHA256', 'CONFIG_SHA256'):
                values = [next(n.value for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == constant for t in n.targets)) for tree in (before, after)]
                assert ast.literal_eval(values[0]) == ast.literal_eval(values[1])
            scope = 'Only checkpoint/config constants imported by this operation are used; unchanged. Added full-attention capture code is not executed.'
        reviews.append(dict(source=str(current), previous_sha256=sha(previous), current_sha256=digest,
            used_semantics_checked=scope, diff=''.join(difflib.unified_diff(previous.read_text().splitlines(True),
                current.read_text().splitlines(True), fromfile='V39', tofile='current'))))
    target = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/humming_projection_CPU_v273/argv_fixture_v274')
    target.mkdir(exist_ok=False)
    commands = []
    for gpu in (0, 2):
        spec = read(HERE.parent/f'projection_operation_v39/{"sm120" if gpu == 0 else "sm89"}_spec.json')
        spec.update(work=str(target/f'gpu{gpu}/work'), container=f'CPU-fixture-only-v274-gpu{gpu}',
                    source_sha256={str(ROOT/'benchmarks/training_perf'/name):digest for name,digest in REVIEWED.items()})
        def no_execution(command, **kwargs):
            if command[:2] == ['docker','run']:
                assert command[command.index('--gpus')+1] == 'device='+UUIDS[gpu]
                assert command[command.index('--memory')+1] == '22g'
                assert command[command.index('--cpus')+1] == '4'
                assert command[command.index('--entrypoint')+2] == runner.IMAGE
                assert '/code/inference_adk_qat_humming_probe.py' in command
                for source, destination in ((spec['model'],'/model'),(spec['capture'],'/capture'),
                                             (spec['reference'],'/reference'),(str(ROOT/'benchmarks/training_perf'),'/code')):
                    assert f'type=bind,src={source},dst={destination},readonly' in command
                results = Path(spec['work'])/'results'
                results.mkdir()
                (results/'results.json').write_text(json.dumps(dict(passed=True,GPU_UUID=UUIDS[gpu],fixture_only=True)))
                commands.append(command)
            else:
                assert command == ['docker','rm','-f',spec['container']]
            return SimpleNamespace(returncode=0)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES':UUIDS[gpu]}), patch.object(runner.subprocess,'run',no_execution):
            runner.run(spec, target/f'gpu{gpu}/queue', projection=True,
                       worker_script='inference_adk_qat_humming_probe.py')
    report = dict(passed=True, helper_reviews=reviews, commands=commands, fixtures=str(target),
        source_sha256={str(p):sha(p) for p in (Path(__file__), Path(runner.__file__))},
        scope='Source review plus actual maintained runner argv replay with subprocess execution replaced by a fixture. '
              'Synthetic completion files remain under a CPU-fixture path. No Docker process, model, actor, GPU or numerical/performance claim.')
    with (HERE/'source_preflight_v274.json').open('x') as stream:
        stream.write(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=True, reviewed_helpers=len(reviews), actual_argv_replays=len(commands), execution_calls=0)))
