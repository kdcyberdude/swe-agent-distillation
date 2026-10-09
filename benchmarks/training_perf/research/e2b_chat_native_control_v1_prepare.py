"""Pin a single original-native replay against the existing450-action candidate."""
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
    from e2b_chat_fp32_attention_v3_readout import detailed
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_chat_FP32_attention_density_v3'
    proof=detailed(job);assert proof['status']=='two_chat_density_rejected'
    assert proof['coverage']['actual_chat_calls']==2 and proof['coverage']['scored_calls']==1
    old_manifest=json.loads((job/'job.json').read_text());native=json.loads((job/'worker/native.json').read_text())
    cases=json.loads((job/'worker/actual-chat-cases.json').read_text());case=cases[0];row=native['rows'][0]
    from e2b_actor_density_v1 import UUIDS
    assert case['mode']==row['mode']=='base' and native['UUID']==UUIDS[2] and native['SM']==[8,9]
    assert native['original_body_flags']==[False,True,True,True] and native['body_flags_restored']
    assert case['prompt_tokens']==92 and case['generated_tokens']==450 and len(case['segment']['input_ids'])==542
    assert case['segment']['action_mask']==[False]*92+[True]*450
    assert case['segment']['old_logprobs']==[None]*92+case['actor_scores']
    assert row['exact_selected_mask']==case['segment']['action_mask'] and row['request_id']==case['request_id']
    assert row['comparison']==proof['recomputed_density'][0]['comparison']
    assert case['actor_scores']==row['comparison']['actor_raw_logprobs']
    receipt=json.loads((job/'receipt.json').read_text());packet_path=Path(receipt['command'][receipt['command'].index('--packet')+1])
    prior_packet=json.loads((job/'sources'/old_manifest['source_sha256'][str(packet_path)]).read_text())
    files=[HERE/'e2b_chat_native_control_v1.py',Path(__file__).resolve()]
    for path in files:ast.parse(path.read_text())
    retained=[job/'job.json',job/'launch.json',job/'receipt.json',job/'worker/native.json',job/'worker/actual-chat-cases.json',
        job/'independent-chat-density-readout-v3.json',job/'independent-density-outliers-v1.json']
    retained += [job/'worker/base-ordinary_tool-http.json',job/'worker/base-ordinary_tool-sampler.json',
        Path(case['terminal_source']),job/'worker/realized-head.json']
    sources={**old_manifest['source_sha256'],**{str(p):sha(p) for p in [*files,*retained]}}
    packet={'schema':'e2b_actual_chat_native_control_packet_v1','source_sha256':sources,
        'checkpoint_identity':prior_packet['original_packet']['actor']['checkpoint_identity'],
        'full_checkpoint_sha256':prior_packet['full_checkpoint_sha256'],'request_id':case['request_id'],
        'segment':case['segment'],'actor_scores':case['actor_scores'],
        'retained_FP32_candidate_scores':row['comparison']['native_teacher_forced_logprobs'],
        'retained_candidate_comparison':row['comparison'],'retained_candidate_SM':native['SM'],
        'original_body_flags':native['original_body_flags'],'seed':7,
        'source_candidate':str(job/'worker/native.json'),'source_qualification':str(job/'independent-chat-density-readout-v3.json'),
        'retained_candidate_status':'FAILED_MAX_GATE_UNCHANGED','density_thresholds':{'mean':.02,'max':.10},
        'protocol':'One original nativeV3 defaultBF16 attention score pass on SAME542-ID/450-actions/basezeroB/seed7/GPU2/SM89/defaultbody+FP32head. Prior FP32 candidate scores reused unchanged; no replay/ref/head/actor/generation.',
        'limits':{'gpus':[2],'CPU_threads':4,'host_GiB':24,'GPU_GiB':21,'inner_seconds':80,'outer_seconds':90}}
    target=HERE/'e2b_chat_native_control_v1_packet.json';write(target,packet)
    label='e2b_actual_chat_native_control_v1'
    manifest={'label':label,'kind':'diagnostic','gpus':[2],'cpu_threads':4,'worker_threads':4,
        'max_ram_gib':24,'max_gpu_memory_mib':{'2':22528},'timeout_seconds':90,
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'e2b_chat_native_control_v1.py'),
            '--packet',str(target),'--output','{output}'],
        'source_sha256':{**sources,str(target):sha(target)},
        'decision':'Single original-native450-action replay against retained FP32 candidate; isolate effect and preserve all max-gate failures. No new generation/model quality/admission or performance claim.'}
    sys.path.insert(0,str(HERE.parent));from gpu_queue import validate
    validate(manifest);assert not (ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label).exists()
    output=HERE/'e2b_chat_native_control_v1_manifest.json';write(output,manifest)
    write(HERE/'e2b_chat_native_control_v1_preparation.json',{'status':'QUEUE_READY_ROOT_REVIEW',
        'manifest_sha256':sha(output),'source_pins':len(manifest['source_sha256']),
        'CPU_identity_gate':'Pure detailed() raw128-source/chat/sampler/terminal/head/mask/flag/GPU qualification checks plus same542/450/basezeroB assertions',
        'GPU_jobs_launched':0,'candidate_replays':0,'reference_computations':0})
    print(json.dumps({'manifest':str(output),'sha256':sha(output),'source_pins':len(manifest['source_sha256'])}))


if __name__=='__main__':main()
