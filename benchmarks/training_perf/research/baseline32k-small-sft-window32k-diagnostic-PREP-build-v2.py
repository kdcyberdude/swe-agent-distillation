"""Append-only metadata-key retry; no framework, payload, or authority."""
import argparse
import ast
import copy
from pathlib import Path

worker=__import__('baseline32k-small-sft-window32k-diagnostic-worker-v2')
controller=__import__('baseline32k-small-sft-window32k-diagnostic-controller-v2')
HERE,ROOT=worker.HERE,worker.ROOT
PROOF=HERE/(worker.PREFIX+'CPUproof-v2.json')
PRIOR_PREP=worker.prior.PREP
FAILED=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-local32K-window-diagnostic-AD102-v1'


def sources():
    pending=[Path(__file__).resolve(),worker.ENTRY,Path(controller.__file__).resolve(),
        HERE/(worker.PREFIX+'CPUproof-v2.py')];seen=set()
    while pending:
        path=pending.pop()
        if path in seen:continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='__import__' and node.args:
                name=node.args[0]
                if isinstance(name,ast.Constant) and isinstance(name.value,str):
                    target=HERE/(name.value+'.py')
                    if target.is_file():pending.append(target.resolve())
    return {str(path):worker.sha(path) for path in seen}


def build():
    value=copy.deepcopy(worker.read(PRIOR_PREP))
    metadata=value['fixture_manifest']
    worker.require(worker.sha(metadata['path'])==metadata['sha256']
        and worker.read(metadata['path'])==value['fixture_metadata'],'Actual current metadata unchanged')
    path=value['fixture_payload']['path']
    worker.require(worker.stable_stat(Path(path))==value['fixture_stable_stat'][path],'Original current fixture stat retained; no tensor read')
    receipt=worker.read(FAILED/'receipt.json');result=worker.read(FAILED/'worker/worker.result.json')
    worker.require(receipt['exit_code']==1 and receipt['reason']=='completed' and receipt['timed_out'] is False
        and result['error']=="KeyError: 'strides'" and result['completed_cases']==[],
        'Actual naturally closed pre-math metadata failure; no inferred numerical result')
    value.update(schema='current32K_local_native_window_complete_VJP_PREP_v2',
        job_label='baseline32k-small-SFT-local32K-window-diagnostic-AD102-v2',
        startup_retry=dict(only_runtime_change="meta['strides'] -> meta['original_strides']",
            prior_preparation=dict(path=str(PRIOR_PREP),sha256=worker.sha(PRIOR_PREP)),
            actual_v1_closed={str(FAILED/name):worker.sha(FAILED/name) for name in
                ('receipt.json','worker/worker.result.json','worker/summary.json')},
            prior_completed_operations=0,prior_clock_or_numerical_qualified=False))
    value['source_sha256'].update(sources())
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:
        value=build();value['source_proof'][str(PROOF)]=worker.sha(PROOF);worker.write(worker.PREP,value)
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_reads":0}')
