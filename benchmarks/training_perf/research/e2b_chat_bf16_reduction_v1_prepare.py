"""Seal one sole-flag450-action replay using original unchanged evidence."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    os.sched_setaffinity(0,[36,37])
    cached=json.loads((HERE/'e2b_chat_cached_prefix_v1_manifest.json').read_text())
    original=json.loads((HERE/'e2b_chat_native_control_v1_packet.json').read_text())
    previous=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_chat_cached_prefix_v1'
    record=json.loads((previous/'independent-cached-prefix-readout-v1.json').read_text())
    assert record['cached_vs_actor']['passed'] is False and original['retained_candidate_comparison']['passed'] is False
    assert original['segment']['input_ids'][:137]==json.loads((previous/'worker/cached-prefix.json').read_text())['input_ids']
    files=[HERE/f'e2b_chat_bf16_reduction_v1{suffix}' for suffix in
        ('.py','_flags.py','_test.py','_readout.py','_prepare.py','_CPU-verification.json')]
    for path in files:
        if path.suffix=='.py':ast.parse(path.read_text())
    files += [ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/backends/cuda/__init__.py',
        previous/'job.json',previous/'launch.json',previous/'receipt.json',previous/'worker/cached-prefix.json',
        previous/'independent-cached-prefix-readout-v1.json',HERE/'e2b-cached-prefix45-decision-v1.json']
    sources={**cached['source_sha256'],**{str(p):sha(p) for p in files}}
    packet={'schema':'e2b_actual_chat_bf16_reduction_packet_v1','source_sha256':sources,
        'checkpoint_identity':original['checkpoint_identity'],'full_checkpoint_sha256':original['full_checkpoint_sha256'],
        'request_id':original['request_id'],'segment':original['segment'],'actor_scores':original['actor_scores'],
        'default_FP32_scores':original['retained_FP32_candidate_scores'],
        'retained_default_comparison':original['retained_candidate_comparison'],
        'original_body_flags':original['original_body_flags'],'controlled_body_flags':[False,True,True,False],
        'splitK_flags_unchanged':[True,True],'density_thresholds':{'mean':.02,'max':.10},'seed':7,
        'geometry':{'input_tokens':542,'prompt_tokens':92,'action_tokens':450,'head_chunk_sizes':[128,128,128,66],
            'cache':False,'model_calls':1,'attention_calls':35},
        'scope':'One base450-action same-geometry/math/seed/weights/head chunk controlled evaluation; ONLY allow_bf16_reduced_precision_reduction=False for entire scorebody context then restoredTrue. FP32attention/head componentrefs reusedunchanged; no actualalgorithm identityclaim. No actor/defaultrepeat/tensors/reference/training/adapter/gradient/quality/fullcycle evidence.',
        'decision':'Does removalof BF16 reducedprecision permission improve or worsen same450-action behavior/current-policy correspondence? Both originaldensity limitsunchanged. Passingbase doesnot admitadapter/cycle; source+actualgradient qualification pending iflaterselected.',
        'limits':{'gpus':[2],'CPU_threads':4,'host_GiB':24,'GPU_GiB':21,'inner_seconds':80,'outer_seconds':90}}
    target=HERE/'e2b_chat_bf16_reduction_v1_packet.json';write(target,packet)
    label='e2b_actual_chat_bf16_reduction_v1'
    manifest={'label':label,'kind':'diagnostic','gpus':[2],'cpu_threads':4,'worker_threads':4,
        'max_ram_gib':24,'max_gpu_memory_mib':{'2':21504},'timeout_seconds':90,
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'e2b_chat_bf16_reduction_v1.py'),
            '--packet',str(target),'--output','{output}'],
        'source_sha256':{**sources,str(target):sha(target)},'decision':packet['decision']}
    sys.path.insert(0,str(HERE.parent));from gpu_queue import validate
    validate(manifest);assert not (ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label).exists()
    output=HERE/'e2b_chat_bf16_reduction_v1_manifest.json';write(output,manifest)
    write(HERE/'e2b_chat_bf16_reduction_v1_preparation.json',{'status':'QUEUE_READY_ROOT_REVIEW',
        'manifest_sha256':sha(output),'source_pins':len(manifest['source_sha256']),
        'CPU_check':json.loads((HERE/'e2b_chat_bf16_reduction_v1_CPU-verification.json').read_text()),
        'GPU_jobs_launched':0,'actor_replays':0,'default_replays':0,'reference_computations':0})
    print(json.dumps({'manifest':str(output),'sha256':sha(output),'source_pins':len(manifest['source_sha256'])}))


if __name__=='__main__':main()
