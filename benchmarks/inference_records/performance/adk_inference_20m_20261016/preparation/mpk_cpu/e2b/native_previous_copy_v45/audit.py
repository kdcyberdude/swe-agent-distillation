"""Retain the exact native attempt and independently inspect its six tensors."""
import hashlib
import copy
import json
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
LABEL = 'adk-e2b-native-previous-copy-20261017-v45'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')


def validate_settings(current,reference):
    settings=copy.deepcopy(current)
    settings['parallel_config']['worker_cls']=reference['parallel_config']['worker_cls']
    actual=settings['cache_config']['num_gpu_blocks'];original=reference['cache_config']['num_gpu_blocks']
    if type(actual)is not int or actual*settings['cache_config']['block_size']<6*32768:
        raise ValueError('Observed native KV capacity cannot support six full32K requests')
    settings['cache_config']['num_gpu_blocks']=original
    if settings!=reference:raise ValueError('Only explicit capture worker and auto-sized KV capacity may differ')
    return dict(actual_blocks=actual,reference_blocks=original,block_size=settings['cache_config']['block_size'],
        configured_memory_policy_unchanged=True,scope='Observer memory may change auto-sized capacity; not a serving/performance equivalence claim')


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES','')!='':raise ValueError('CPU-only closure')
    bundle=ART/'e2b_native_previous_copy_candidate_v45';path=bundle/'spec.json'
    spec=json.loads(path.read_text());output=ART/'e2b_native_previous_copy_v45'
    if spec['label']!=LABEL or Path(spec['bundle']).resolve()!=bundle.resolve() or Path(spec['output']).resolve()!=output:
        raise ValueError('Only the original V45 native attempt may be closed')
    jobdir=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    receipt=json.loads((jobdir/'receipt.json').read_text())
    if receipt['label']!=LABEL:raise ValueError('Terminal receipt belongs to a different native attempt')
    job=json.loads((jobdir/'job.json').read_text())
    if job['label']!=LABEL or job['command'][-3:]!=[str(path),'--spec-sha256',sha(path)]:
        raise ValueError('Terminal job does not bind the exact V45 spec')
    retained=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_previous_copy_v45'
    retained.mkdir(exist_ok=False)
    files=[(p,p.relative_to(output)) for p in output.rglob('*') if p.is_file() and p.suffix!='.pt' and not any(part in ('cache','__pycache__','tmp','ipc') for part in p.relative_to(output).parts)]
    files += [(jobdir/name,Path('queue')/name) for name in ('job.json','launch.json','receipt.json','log.txt') if (jobdir/name).is_file()]
    manifest=[]
    for source,relative in files:
        target=retained/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        if sha(source)!=sha(target):raise ValueError('Retained bytes changed')
        manifest.append(dict(source=str(source),stored_path=str(relative),sha256=sha(target)))
    payloads=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in output.rglob('*.pt')]
    write(retained/'retention.json',dict(files=manifest,external_tensor_payloads=payloads,caches_or_model_weights_retained=False))
    try:
        if receipt['exit_code']!=0 or receipt['reason']!='completed':raise ValueError('Native capture did not complete')
        import run as controller
        controller.read_spec(path,sha(path));capture=controller.validate_generation(spec)
        state=json.loads((output/'generation/state/state.json').read_text())
        reference=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/e2b_native_worker_class_v40/auto/generation/state/state.json'
        old=json.loads(reference.read_text())
        if state['tensors']!=old['tensors'] or len(state['tensors'])!=621:raise ValueError('Native registered model state differs')
        capacity=validate_settings(state['settings'],old['settings'])
        import torch
        values=torch.load(output/'generation/materialized_BF16.pt',map_location='cpu',weights_only=True)
        expected={f'layer{layer}.{kind}':width for layer,gate in ((0,12288),(15,24576))
            for kind,width in (('norm_output',1536),('gate_output',gate),('gelu_output',gate//2))}
        if set(values)!=set(expected):raise ValueError('Exactly six materialized boundaries required')
        for key,width in expected.items():
            row=values[key];tensor=row['value']
            if tensor.dtype!=torch.bfloat16 or tuple(tensor.shape)!=(1,width) or tensor.device.type!='cpu' or not torch.isfinite(tensor).all().item():raise ValueError('Native BF16 capture representation differs')
            if row['count']!=334 or row['epoch']!=1 or row['position']!=capture['actual_position'] or not row['captured'] or not 0<=row['armed_host_calls']<334:raise ValueError('Original device replay count/epoch/position differs')
            if row['observed_count']!=335 or row['observed_position']!=capture['actual_position']+1:raise ValueError('Separate extra native observation missing')
        bindings=json.loads((output/'generation/bindings.json').read_text())
        for layer in (0,15):
            for kind in ('norm_output','gate_output','gelu_output'):
                bound=[b for b in bindings if b.get('layer')==layer and b.get('kind')==kind]
                if not bound or not all(b['original_weight_pointer']>0 and b['native_buffer_pointer']>0 and b['position_buffer_pointer']>0 and b['positions_from_native_wrapper_argument'] for b in bound):raise ValueError('Actual native tensor/position binding missing')
                if kind!='gate_output' and not all(len(b['native_cubin_sha256'])==64 and b['native_cubin_bytes']>0 and b['original_run_method_unchanged'] and b['CUDA_calls']==0 and b['compiler_calls']==0 for b in bound):raise ValueError('Actual original native kernel identity missing')
        report=dict(completed=True,passed=True,native335_exact=True,replay_count=334,materialized_boundaries=6,
            registered_model_tensors_equal=621,observed_extra_count=335,capacity=capacity,Mirage_executed=False,full_quality=False,speed_qualified=False,
            GPU_successors_admitted=0,scope='Native output capture only; native BF16/FP64 operation and persistent-model gates remain open')
    except Exception as error:
        report=dict(completed=True,passed=False,error_type=type(error).__name__,error=str(error),GPU_successors_admitted=0)
    write(retained/'closed_audit.json',report);print(json.dumps(report))


if __name__=='__main__':main()
