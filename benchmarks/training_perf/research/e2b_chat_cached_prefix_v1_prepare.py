"""Seal ONE actual-HFcache45-action diagnostic; retain whole450 failure."""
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
    from e2b_chat_native_control_v1_readout import detailed
    control_job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_chat_native_control_v1'
    proof=detailed(control_job);assert proof['status']=='control_effect_assessed'
    assert proof['native_control_comparison']['passed'] is False and proof['retained_FP32_candidate_comparison']['passed'] is False
    receipt=json.loads((control_job/'receipt.json').read_text());old_manifest=json.loads((control_job/'job.json').read_text())
    original_path=Path(receipt['command'][receipt['command'].index('--packet')+1])
    original=json.loads((control_job/'sources'/old_manifest['source_sha256'][str(original_path)]).read_text())
    control=json.loads((control_job/'worker/native-control.json').read_text())
    ids=original['segment']['input_ids'][:137]
    segment={**original['segment'],'input_ids':ids,'action_mask':[False]*92+[True]*45,
        'old_logprobs':[None]*92+original['actor_scores'][:45]}
    assert ids[136]==808 and len(ids)==137 and len(control['control_scores'])==450
    assert proof['effect']['first_native_outlier_action']==32 and proof['effect']['first_candidate_outlier_action']==44
    files=[HERE/f'e2b_chat_cached_prefix_v1{suffix}' for suffix in
        ('.py','_policy.py','_test.py','_readout.py','_prepare.py','_CPU-verification.json')]
    for path in files:
        if path.suffix=='.py':ast.parse(path.read_text())
    installed=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers'
    files += [installed/'cache_utils.py',installed/'masking_utils.py',
        installed/'models/gemma4/modeling_gemma4.py',installed/'models/gemma4/configuration_gemma4.py']
    retained=[control_job/'job.json',control_job/'launch.json',control_job/'receipt.json',control_job/'worker/native-control.json',
        control_job/'independent-native-control-readout-v1.json']
    sources={**old_manifest['source_sha256'],**{str(p):sha(p) for p in [*files,*retained]}}
    packet={'schema':'e2b_actual_chat_cached_prefix_packet_v1','source_sha256':sources,
        'checkpoint_identity':original['checkpoint_identity'],'full_checkpoint_sha256':original['full_checkpoint_sha256'],
        'request_id':original['request_id'],'segment':segment,'actor_scores':original['actor_scores'][:45],
        'monolithic_FP32_scores':original['retained_FP32_candidate_scores'][:45],
        'monolithic_native_scores':control['control_scores'][:45],
        'original_body_flags':original['original_body_flags'],'seed':7,
        'whole450_failure':{'native':proof['native_control_comparison'],'FP32_candidate':proof['retained_FP32_candidate_comparison']},
        'unchanged_density_thresholds':{'mean':.02,'max':.10},
        'schedule':{'prompt_length':92,'target_actions':45,'body_calls':45,'prefill_tokens':92,'saved_decode_steps':44,
            'final_incoming_position':135,'final_input_token_id':ids[135],'final_target_position':136,
            'final_target_token_id':ids[136],'final_cache_length':136,'source_cache_layers':15,'shared_layers':20,
            'shared_source_layers':{'full_attention':14,'sliding_attention':13},'head_chunk_size':128,'actual_selected_head_rows':45},
        'semantics':'Native text_model input_ids+explicit position_ids, native full/sliding masks, native DynamicCache15source layers; per-call native PLE lookup/project, fresh native sharedKV dictionary from13/14 to20shared layers. Config use_cacheFalse remains; explicit call use_cacheTrue. Never feed last targetaction44.',
        'contract_limits':'Below512window, no eviction/long-context/fullcycle evidence. Head45rows rather than original128firstchunk is a disclosed qualified-FP32head diagnostic shape. Cachedscores compare same represented45actions only; whole450/native13 andFP32nine max failures retained.',
        'decision':'Does true native cached teacher forcing reduce the first originalnative action32 andFP32 action44 outliers? Stop on unsupported nativecache/mask/sharedKV; no emulation, sampling, references, optimizer or automatic admission.',
        'limits':{'gpus':[2],'CPU_threads':4,'host_GiB':24,'GPU_GiB':21,'inner_seconds':80,'outer_seconds':90}}
    target=HERE/'e2b_chat_cached_prefix_v1_packet.json';write(target,packet)
    label='e2b_actual_chat_cached_prefix_v1'
    manifest={'label':label,'kind':'diagnostic','gpus':[2],'cpu_threads':4,'worker_threads':4,
        'max_ram_gib':24,'max_gpu_memory_mib':{'2':21504},'timeout_seconds':90,
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'e2b_chat_cached_prefix_v1.py'),
            '--packet',str(target),'--output','{output}'],
        'source_sha256':{**sources,str(target):sha(target)},'decision':packet['decision']}
    sys.path.insert(0,str(HERE.parent));from gpu_queue import validate
    validate(manifest);assert not (ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label).exists()
    output=HERE/'e2b_chat_cached_prefix_v1_manifest.json';write(output,manifest)
    write(HERE/'e2b_chat_cached_prefix_v1_preparation.json',{'status':'QUEUE_READY_ROOT_REVIEW',
        'manifest_sha256':sha(output),'source_pins':len(manifest['source_sha256']),
        'CPU_check':json.loads((HERE/'e2b_chat_cached_prefix_v1_CPU-verification.json').read_text()),
        'installed_source_scope':'Gemma4TextModel.forward/Attention.forward; DynamicCache config truncates20sharedlayers; create_causal/sliding_window mask. Exact installed file hashes pinned.',
        'GPU_jobs_launched':0,'actor_replays':0,'candidate_monolithic_replays':0,'reference_computations':0})
    print(json.dumps({'manifest':str(output),'sha256':sha(output),'source_pins':len(manifest['source_sha256'])}))


if __name__=='__main__':main()
