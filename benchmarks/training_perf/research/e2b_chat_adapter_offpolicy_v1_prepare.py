"""Seal one saved adapter511 score; no queue or GPU execution."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def main():
    os.sched_setaffinity(0, [36,37]); began = time.monotonic()
    from e2b_chat_fp32_attention_v3_readout import detailed
    from e2b_chat_adapter_offpolicy_v1_readout import adapter_fingerprints, ratios
    from e2b_actor_density_v1 import UUIDS, comparisons
    old = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_chat_FP32_attention_density_v3'
    proof = detailed(old)
    assert proof['coverage']['actual_chat_calls'] == 2 and proof['coverage']['scored_calls'] == 1
    assert proof['status'] == 'two_chat_density_rejected' and proof['owned_cleanup_verified']
    assert proof['realized_FP32_head'] and proof['resident_adapter_verified'] and not proof['native_density_passed']
    manifest = json.loads((old/'job.json').read_text()); receipt = json.loads((old/'receipt.json').read_text())
    path = Path(receipt['command'][receipt['command'].index('--packet')+1])
    prior = json.loads((old/'sources'/manifest['source_sha256'][str(path)]).read_text())
    cases = json.loads((old/'worker/actual-chat-cases.json').read_text()); case = cases[1]
    native = json.loads((old/'worker/native.json').read_text()); base = native['rows'][0]['comparison']
    assert len(native['rows']) == 1 and native['UUID'] == UUIDS[2] and native['SM'] == [8,9]
    assert native['original_body_flags'] == [False,True,True,True] and native['body_flags_restored']
    assert comparisons(cases[0]['actor_scores'],base['native_teacher_forced_logprobs']) == base and not base['passed']
    assert case['mode'] == 'adapter' and case['prompt_tokens'] == 113 and case['generated_tokens'] == 511
    assert len(case['segment']['input_ids']) == 624 and case['segment']['action_mask'] == [False]*113+[True]*511
    assert case['segment']['old_logprobs'] == [None]*113+case['actor_scores']
    source = prior['original_packet']['adapter']
    assert sha(source['source_full_adapters']) == source['source_full_adapters_sha256']
    fingerprints = adapter_fingerprints(source['source_full_adapters'])
    targets = {n.rsplit('.lora_',1)[0] for n in fingerprints}
    assert len(targets) == 50 and sum(n.endswith('.q_proj') for n in targets) == 35
    assert sum(n.endswith('.v_proj') for n in targets) == 15
    assert len(base['actor_raw_logprobs']) == 450 and ratios([-1.,-2.],[-1.,-2.])['min'] == 1.
    files = [HERE/('e2b_chat_adapter_offpolicy_v1'+suffix) for suffix in ('.py','_readout.py','_prepare.py')]
    trees = [ast.parse(p.read_text()) for p in files]
    calls = [n for n in ast.walk(trees[0]) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    assert sum(n.func.attr == 'score_selected_actions' for n in calls) == 1
    assert not any(isinstance(n,ast.Break) for n in ast.walk(trees[0]))
    assert 'torch' not in sys.modules and not (ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_chat_adapter_offpolicy_v1').exists()
    retained = [old/'job.json',old/'launch.json',old/'receipt.json',old/'worker/chat-density.json',
        old/'worker/actual-chat-cases.json',old/'worker/native.json',old/'independent-chat-density-readout-v3.json',
        old/'worker/adapter-summary_conditioned_tool-http.json',old/'worker/adapter-summary_conditioned_tool-tokenize.json',
        old/'worker/adapter-summary_conditioned_tool-arm.json',old/'worker/adapter-summary_conditioned_tool-sampler.json',
        old/'worker/adapter-summary_conditioned_tool-resident.json',old/'worker/realized-head.json',
        old/'worker/realized-head-after.json',Path(case['terminal_source']),
        HERE/'e2b-offpolicy-baseline-decision-v1.json',HERE/'e2b_chat_fp32_attention_v3_readout.py']
    sources = {**manifest['source_sha256'],**{str(p):sha(p) for p in [*files,*retained]}}
    for path,digest in sources.items(): assert sha(path) == digest, path
    bindings = {'original_job':str(old), 'original_job_receipt_sha256':sha(old/'receipt.json'),
        'old_density_status':proof['status'],'base_comparison_source':str(old/'worker/native.json'),
        'base_comparison_source_sha256':sha(old/'worker/native.json'), 'base_actions_reused':450,
        'adapter_request_id':case['request_id'],'adapter_case_source':str(old/'worker/actual-chat-cases.json'),
        'actor_recipe_sha256':proof['actor_recipe_sha256'],'serving_adapter_sha256':proof['adapter_sha256'],
        'full_native_adapter_sha256':source['source_full_adapters_sha256'],
        'realized_FP32_head_verified':True,'neutral_sampler_and_terminal_verified':True,
        'resident_adapter_verified':True,'original_renderer_verified':True,
        'qualified_graphics_session':proof['qualified_graphics_session'],
        'sampler_source':case['sampler_source'],'terminal_source':case['terminal_source']}
    packet = {'schema':'e2b_saved_adapter511_offpolicy_evidence_packet_v1','source_sha256':sources,
        'arithmetic_mode':prior['arithmetic_mode'], 'original_body_flags':native['original_body_flags'],
        'checkpoint_identity':prior['original_packet']['actor']['checkpoint_identity'],
        'full_checkpoint_sha256':prior['full_checkpoint_sha256'],'adapter':source,'case':case,
        'retained_base_comparison':base,'density_thresholds':{'mean':.02,'max':.10},'seed':7,
        'behavior_source_bindings':bindings, 'old_two_chat_density_pass':False,'wholecycle_admission':False,
        'scope':'One actual saved nonzero-adapter113+511 case; source-bound GPU2/defaultbody/FP32attention+head128. '
            'Original base450 scores and actor evidence reused. No numerical max-gate early exit, old correspondence assessment unchanged; no actor/generation/GRPO update/admission.',
        'limits':{'gpus':[2],'CPU_threads':4,'host_GiB':24,'Torch_GPU_GiB':21,'inner_seconds':80,'outer_seconds':90}}
    packet_path = HERE/'e2b_chat_adapter_offpolicy_v1_packet.json'; write(packet_path,packet)
    new_manifest = {'label':'e2b_actual_chat_adapter_offpolicy_v1','kind':'diagnostic','gpus':[2],
        'cpu_threads':4,'worker_threads':4,'max_ram_gib':24,'max_gpu_memory_mib':{'2':22528},'timeout_seconds':90,
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(files[0]),'--packet',str(packet_path),'--output','{output}'],
        'source_sha256':{**sources,str(packet_path):sha(packet_path)},'decision':packet['scope']}
    sys.path.insert(0,str(HERE.parent)); from gpu_queue import validate
    validate(new_manifest)
    target = HERE/'e2b_chat_adapter_offpolicy_v1_manifest.json'; write(target,new_manifest)
    checks = {'original_two_chat_failed_prefix_recomputed':True,'actual_adapter113_511_ids_masks_q_bound':True,
        'actual_full_adapter_BF16_100_tensors_35q_15v_verified':True,'exact_base450_current_scores_reused':True,
        'only_one_native_score_call_and_no_numerical_earlybreak':True,'all_live_sources_match_archived_inputs':True,
        'queue_manifest_valid_and_label_unique':True,'Torch_imported':False,'GPU_jobs_launched':0}
    receipt = {'schema':'e2b_saved_adapter511_CPU_preparation_v1','status':'QUEUE_READY_ROOT_REVIEW',
        'manifest':str(target),'manifest_sha256':sha(target),'source_pins':len(new_manifest['source_sha256']),
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,'checks':checks,
        'original_runtime_files_changed':False,'old_two_chat_pass':False,'wholecycle_admission':False}
    write(HERE/'e2b_chat_adapter_offpolicy_v1_preparation.json',receipt)
    print(json.dumps(receipt))


if __name__ == '__main__': main()
