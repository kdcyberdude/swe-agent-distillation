"""Seal one native-only123-ID density screen after component qualification."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    os.sched_setaffinity(0,[36,37]);start=time.monotonic()
    files=[HERE/('e2b_attention_candidate_v1'+suffix) for suffix in
        ('_integration.py','_semantics_test.py','_density.py','_density_prepare.py','_readout.py','_readout_test.py')]
    for p in files:ast.parse(p.read_text())
    cpu=HERE/'e2b_attention_candidate_v1_density_cpu';cpu.mkdir()
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(HERE),
        'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
    command=[str(ROOT/'benchmarks/.venv/bin/python'),'-m','unittest','-v','e2b_attention_candidate_v1_semantics_test']
    completed=subprocess.run(command,env=env,text=True,capture_output=True,timeout=120)
    receipt={'status':'PASS' if completed.returncode==0 else 'FAIL','exit_code':completed.returncode,'tests':3,
        'command':command,'stdout':completed.stdout,'stderr':completed.stderr,'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'CPU_seconds':time.monotonic()-start,'peak_child_RSS_bytes':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024,
        'GPU_execution':False,'model_weights_loaded':False}
    write(cpu/'receipt.json',receipt);assert completed.returncode==0 and receipt['peak_child_RSS_bytes']<=2*2**30
    from e2b_actor_density_v1 import parse_response
    previous=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v6'
    sample=previous/'worker/base-ordinary_tool-sample.json';raw=json.loads(sample.read_text())
    assert hashlib.sha256(raw['response_utf8'].encode()).hexdigest()==raw['response_sha256']
    parsed=parse_response(raw['request'],json.loads(raw['response_utf8']))
    witness=json.loads((previous/'retained-density-readout-v6.json').read_text())
    comparison=witness['retained_case']['decoded_vs_native'];actor=parsed['raw_generated_logprobs']
    assert actor==comparison['actor_raw_logprobs'] and len(actor)==32 and len(raw['request']['prompt'])==91
    ids=raw['request']['prompt']+parsed['generated_token_ids']
    component=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_candidate_v1_gpu2'
    readout=component/'independent-readout-v1.json';component_report=json.loads(readout.read_text())
    assert component_report['selected_SM89_operation_candidate']=='FP32_eager'
    sm89=next(r for r in component_report['records'] if r['physical_gpu']==2)
    assert sm89['variants']['FP32_eager']['all_signals_original_strict_pass']
    package=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
    dependencies=[HERE/n for n in ('e2b_actor_density_v1.py','e2b_grpo_native_v2.py','e2b_grpo_native_v3.py',
        'e2b_fp32_head_autograd_v1.py','e2b_stable_selected_logprob_v1.py')]
    data=[sample,previous/'retained-density-readout-v6.json',previous/'worker/base-ordinary_tool-arm.json',
        previous/'worker/base-ordinary_tool-sampler.json',previous/'worker/realized-head.json',previous/'receipt.json',
        readout,component/'worker/attention-candidate.json',component/'worker/candidate-proof.safetensors',
        HERE/'e2b_attention_candidate_v1_plan.json',HERE/'e2b_attention_candidate_v1_reference.safetensors']
    sources={str(p):sha(p) for p in [*files,*dependencies,*data,cpu/'receipt.json',
        ROOT/'benchmarks/resum_training.py',ROOT/'grpo_workstation_lab/adapters/qat_bf16_softcap_logprobs_v1.py',
        ROOT/'benchmarks/training_perf/gpu_queue.py',ROOT/'benchmarks/gpu_setup/run.py',
        ROOT/'models/gemma-4-E2B-it/config.json',package/'transformers/models/gemma4/modeling_gemma4.py',
        package/'transformers/masking_utils.py',package/'torch/version.py']}
    packet={'schema':'e2b_fixedtoken_FP32_attention_density_packet_v1','source_sha256':sources,
        'full_checkpoint_sha256':'2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550',
        'source_actor_request_id':raw['request']['request_id'],'actor_scores':actor,
        'retained_native_scores':comparison['native_teacher_forced_logprobs'],
        'segment':{'input_ids':ids,'action_mask':[False]*91+[True]*32,'old_logprobs':[None]*91+actor,'resum_segment_index':0},
        'component_qualification':{'source':str(readout),'scope':'Only captured head256/lastquery121/122KV/one common-gO operation',
            'SM89_FP32_all_four_signals_original_strict_pass':True},
        'precision_contract':'Original flags[False,True,True,True] remain for body; require allow_tf32False throughout attention forward/backward and installation through checkpoint recomputation. Existing nativeV3 head scope unchanged.',
        'mask_contract':'Native Gemma4 full/sliding additive masks unchanged, scale1, GQA repeatKV unchanged; prospective QK/P/AV FP32 and finalBF16 only. CPU actual512mask/padding/D256+D512 tests; no globalhead GPU backward qualification claim.',
        'density_thresholds_unchanged':{'mean_abs_logprob_error':.02,'max_abs_logprob_error':.10},
        'control_protocol':'Same loaded base with zeroB/rank32 qvLoRA; original then candidate123-ID teacher forcing, no RNG/optimizer/modelstate change. Original byte equality is diagnostic, numerical control comparison reported under unchanged .02/.10 budgets.',
        'scope':'ONE retained base ordinary request; no adapter/compaction/general-density admission, new actor/generation/episode/reward/update, full35 tensor observers or performance claim',
        'resource_limits':{'GPU':[2],'GPU6_excluded':True,'CPU_threads':4,'host_GiB':24,'added_VRAM_MiB':22528,'inner_seconds':80,'outer_seconds':90}}
    packet_path=HERE/'e2b_attention_candidate_v1_density_packet.json';write(packet_path,packet)
    manifest={'label':'e2b_fixedtoken_FP32_attention_density_v1','kind':'diagnostic','gpus':[2],
        'cpu_threads':4,'worker_threads':4,'max_ram_gib':24,'max_gpu_memory_mib':{'2':22528},'timeout_seconds':90,
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'e2b_attention_candidate_v1_density.py'),
            '--packet',str(packet_path),'--output','{output}'],
        'source_sha256':{**sources,str(packet_path):sha(packet_path)},
        'decision':'Reuse one actual actor123IDs/32scores; native-only original-control then component-qualified FP32-attention teacher forcing; unchanged .02/.10 density gates; no fullcampaign/admission/quality promotion.'}
    sys.path.insert(0,str(HERE.parent));from gpu_queue import validate
    validate(manifest);manifest_path=HERE/'e2b_attention_candidate_v1_density_manifest.json';write(manifest_path,manifest)
    write(HERE/'e2b_attention_candidate_v1_density_preparation.json',{'status':'QUEUE_READY_ROOT_REVIEW',
        'manifest':str(manifest_path),'manifest_sha256':sha(manifest_path),'packet_sha256':sha(packet_path),
        'source_pins':len(manifest['source_sha256']),'CPU_receipt':str(cpu/'receipt.json'),'GPU_jobs_launched':0})
    print(json.dumps({'manifest':str(manifest_path),'sha256':sha(manifest_path),'source_pins':len(manifest['source_sha256'])}))


if __name__=='__main__':main()
