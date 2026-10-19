"""Replay native operation argv and the four-draft entrypoint with execution stubbed."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
import inference_adk_qat_attention_probe as runner
import inference_adk_qat_mtp_positions_witness as witness
from gpu_queue import UUIDS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    target = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/mtp4_CPU_v279/argv_fixture')
    target.mkdir(exist_ok=False)
    entry = ROOT/'benchmarks/training_perf/inference_adk_qat_mtp4_positions_witness.py'
    commands, worker_calls = [], []
    for gpu,arch in ((0,'sm120'),(2,'sm89')):
        spec = json.loads((HERE.parent/f'mtp_committed_positions_v255/{arch}_spec.json').read_text())
        spec.update(work=str(target/f'gpu{gpu}/work'),container=f'CPU-only-mtp4-argv-{arch}',
            source_sha256={str(p):sha(p) for p in (entry,Path(runner.__file__))})
        def no_execution(command, **kwargs):
            if command[:2] == ['docker','run']:
                assert command[command.index('--gpus')+1] == 'device='+UUIDS[gpu]
                assert command[command.index('--cpus')+1] == '4'
                assert command[command.index('--memory')+1] == '22g'
                assert '/code/'+entry.name in command
                for source,destination in ((spec['model'],'/model'),(spec['capture'],'/capture'),
                        (spec['reference'],'/reference'),(str(ROOT/'benchmarks/training_perf'),'/code')):
                    assert f'type=bind,src={source},dst={destination},readonly' in command
                results = Path(spec['work'])/'results'
                results.mkdir()
                (results/'results.json').write_text(json.dumps(dict(passed=True,GPU_UUID=UUIDS[gpu],fixture_only=True)))
                commands.append(command)
            else:
                assert command == ['docker','rm','-f',spec['container']]
            return SimpleNamespace(returncode=0)
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':UUIDS[gpu]}),patch.object(runner.subprocess,'run',no_execution):
            runner.run(spec,target/f'gpu{gpu}/queue',projection=True,worker_script=entry.name)
    def record_worker(*args,**kwargs):
        worker_calls.append(dict(paths=[str(p) for p in args],kwargs=kwargs))
    argv = [str(entry),'--worker','--capture','/capture','--reference','/reference','--output','/work/results']
    with patch.object(sys,'argv',argv),patch.object(witness,'worker',record_worker):
        runpy.run_path(str(entry),run_name='__main__')
    assert worker_calls == [dict(paths=['/capture','/reference','/work/results'],kwargs=dict(draft_tokens=4))]
    report = dict(passed=True,actual_argv_replays=commands,entrypoint_binding=worker_calls,
        source_sha256={str(p):sha(p) for p in (Path(__file__),entry,Path(runner.__file__),Path(witness.__file__))},
        scope='CPU-only actual maintained command/entrypoint replay with subprocess and model-worker execution stubbed. '
              'Synthetic completion files stay under an explicit fixture path. No Docker process, actor, model, GPU, '
              'native config construction, numerics or performance qualification.')
    with (HERE/'argv_binding_CPU.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,argv_replays=len(commands),forwarded_draft_tokens=4,execution_calls=0)))
