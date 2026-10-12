"""Held source and compact control metadata; no framework/payload/authority."""
import argparse
import ast
import copy
from pathlib import Path
worker=__import__('baseline32k-small-SFT-checkpoint-ablation-worker-v1')
controller=__import__('baseline32k-small-SFT-checkpoint-ablation-controller-v1')
HERE=worker.HERE;PROOF=HERE/(worker.PREFIX+'CPUproof-v1.json')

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
    value=copy.deepcopy(worker.read(worker.prior.PREP));value['source_sha256'].update(sources())
    candidate=worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-native-window32K-pilot-v1/worker'
    result=worker.read(candidate/'result.json');native=value['baseline']
    value.update(schema='small32K_checkpoint_early_stop_ablation_PREP_v1',
        job_label='baseline32k-small-SFT-checkpoint-earlystop-ablation-v1',operation=worker.OPERATION,
        gradient_controls=dict(native=dict(path=native['gradient_path'],stat=controller.prior.stat(native['gradient_path']),
                gradient_sha256=native['native_raw_gradient_sha256']),
            candidate_default=dict(path=str(candidate/'rank2.gradients.safetensors'),
                stat=controller.prior.stat(candidate/'rank2.gradients.safetensors'),
                gradient_sha256=result['per_rank'][2]['rows'][1]['gradient_sha256'])),
        cost=dict(value['cost'],worker_seconds=100,controller_seconds=110,queue_seconds=120,cpu_threads=26,
            owned_output_max_bytes=128*2**20,capture_max_bytes=2*2**20,disk_headroom_bytes=8*2**30),
        capture=dict(metadata_only=True,rows_per_rank=2048,metadata_bytes_per_rank=2*2**20,
            raw_preclip_gradients_bytes_per_rank=10723408,no_layer_tensor_payload=True),
        decision='Does only measured checkpoint early-stop disabled alter retained failed raw-gradient agreement? Original warmup/reset, same current32K inputs/flags/window; stop before measured clip/Adam. Replay/shared-KV identities diagnostic, no quality or speed promotion.',
        dispatch_hold_reasons=['Root source/model/current-owner/all6 exclusive/fresh admission review required.'],
        qualification=dict(sustained=False,numerical=False,training_quality=False),
        candidate_default_result=dict(path=str(candidate/'result.json'),sha256=worker.sha(candidate/'result.json')))
    worker.require(result['inputs_sha256']==value['inputs_sha256'] and len(result['per_rank'])==6,
        'Exact retained candidate default all6 input control')
    return value

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:worker.write(worker.PREP,build())
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_reads":0}')
