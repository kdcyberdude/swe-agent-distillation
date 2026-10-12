"""Held same-input FA4 source and resource packet; no framework/GPU/payload."""
import argparse
import ast
import copy
from pathlib import Path
worker=__import__('baseline32k-small-sft-fa4-local32k-worker-v1')
controller=__import__('baseline32k-small-sft-fa4-local32k-controller-v1')
HERE,ROOT=worker.HERE,worker.ROOT
PROOF=HERE/(worker.PREFIX+'CPUproof-v1.json')
OVERLAY=ROOT/'benchmarks/results/training_perf/baseline32k-flashattention-source-review-v1/package-overlay-v1.json'

def sources():
    pending=[worker.ENTRY,Path(controller.__file__).resolve(),Path(__file__).resolve(),
        HERE/(worker.PREFIX+'CPUproof-v1.py')];seen=set()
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
    value=copy.deepcopy(worker.read(worker.prior.PREP));overlay=worker.read(OVERLAY)
    worker.require(overlay['revision']==worker.config.UPSTREAM_REVISION and len(overlay['files'])==60,
        'Frozen complete actual FA4 upstream namespace')
    value.update(schema='current32K_local_FA4_complete_VJP_PREP_v1',
        job_label='baseline32k-small-SFT-FA4-local32K-SM120-v1',active_compute_physical_gpu=0,
        execution=worker.EXECUTION,timeout_seconds=120,cost=worker.operation.LIMITS,policy=worker.operation.POLICY,
        FA4_overlay=dict(path=str(OVERLAY),sha256=worker.sha(OVERLAY)),
        FA4_config_proof=dict(path=str(HERE/'baseline32k-fa4-sm120-config-CPUproof-v1.json'),
            sha256=worker.sha(HERE/'baseline32k-fa4-sm120-config-CPUproof-v1.json')),
        reference='Same represented BF16 Q8/KV1,D256,current32212 causal512 and incoming; bounded FP32 QK/softmax/AV and complete analytical input VJP, local128query tiles with GQA head sum/overlapping KV accumulation.',
        decision='Does actual privately configured SM120 FA4 preserve native and higher-precision operationFW/VJP under old declared bounds? Import/compile/reference caps separate; no fullmodel/quality/MFU/timing promotion.',
        actual_compile_or_numerical_qualified=False,compiler_cache_reserve_bytes=3*2**30)
    value['source_sha256'].update(sources())
    for row in overlay['files']:value['source_sha256'][row['path']]=row['sha256']
    value['source_sha256'][str(OVERLAY)]=worker.sha(OVERLAY)
    inventory=HERE/'baseline32k-fa4-native-dependency-python-inventory-v1.json'
    data=worker.read(inventory)
    value['FA4_dependency_Python_inventory']=dict(path=str(inventory),sha256=worker.sha(inventory),
        scope='Conservative installed Python/pth closure; native library closure remains root ingress responsibility')
    pins=data['source_pins']
    if isinstance(pins,dict):value['source_sha256'].update(pins)
    else:
        for row in pins:value['source_sha256'][row['path']]=row['sha256']
    value['source_sha256'][str(inventory)]=worker.sha(inventory)
    return value

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:worker.write(worker.PREP,build())
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_reads":0}')
