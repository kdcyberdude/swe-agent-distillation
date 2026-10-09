"""CPU-only sealing of two actual chat route diagnostics; no queue launch."""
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
    os.sched_setaffinity(0,[36,37]);began=time.monotonic()
    files=[HERE/('e2b_chat_fp32_attention_v3'+suffix) for suffix in
        ('.py','_readout.py','_test.py','_prepare.py')]
    for path in files:ast.parse(path.read_text())
    cpu=HERE/'e2b_chat_fp32_attention_v3_cpu';cpu.mkdir()
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(HERE),
        'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
    command=[str(ROOT/'benchmarks/.venv/bin/python'),'-m','unittest','-v','e2b_chat_fp32_attention_v3_test']
    completed=subprocess.run(command,env=env,capture_output=True,text=True,timeout=120)
    receipt={'status':'PASS' if completed.returncode==0 else 'FAIL','exit_code':completed.returncode,
        'tests':3,'command':command,'stdout':completed.stdout,'stderr':completed.stderr,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_child_RSS_bytes':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024,
        'GPU_execution':False,'model_weights_loaded':False}
    write(cpu/'receipt.json',receipt);assert completed.returncode==0 and receipt['peak_child_RSS_bytes']<=2*2**30
    original_path=HERE/'e2b_actor_density_v6_packet.json';original=json.loads(original_path.read_text())
    original['inputs']=str(HERE/'e2b_chat_fp32_attention_v2_inputs.json')
    original['source_sha256'][original['inputs']]=sha(original['inputs'])
    for path,digest in original['source_sha256'].items():assert sha(path)==digest,path
    fixed=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_fixedtoken_FP32_attention_density_v1/independent-fixedtoken-readout-v1.json'
    assert json.loads(fixed.read_text())['recomputed_density_metrics']['candidate_vs_actual_actor']['passed']
    package=ROOT/'benchmarks/.venv/lib/python3.12/site-packages'
    dependencies=[HERE/name for name in ('e2b_chat_capture_v1.py','e2b_actor_chat_entry_v1.py',
        'e2b_cycle_runtime_witness_v1.py','e2b_chat_sampler_witness_v1.py','e2b_actor_resident_witness_v1.py',
        'e2b_actor_density_v1.py','e2b_actor_density_v6.py','e2b_owner_snapshot_v1.py',
        'e2b_attention_candidate_v1_integration.py','e2b_grpo_native_v2.py','e2b_grpo_native_v3.py',
        'e2b_fp32_head_autograd_v1.py','e2b_stable_selected_logprob_v1.py','e2b-grpo-full-cycle-entry-v4.py','e2b_chat_fp32_attention_v1_protocol.py',
        'e2b_chat_fp32_attention_v1_native.py','e2b_owner_snapshot_v2.py')]
    installed=[package/name for name in ('vllm/entrypoints/openai/chat_completion/serving.py',
        'vllm/entrypoints/openai/chat_completion/protocol.py','vllm/entrypoints/serve/tokenize/protocol.py',
        'vllm/entrypoints/serve/tokenize/serving.py','transformers/masking_utils.py','torch/version.py')]
    source={**original['source_sha256'],**{str(p):sha(p) for p in [*files,*dependencies,*installed,original_path,
        fixed,cpu/'receipt.json',HERE/'e2b_attention_candidate_v1_density_packet.json',
        HERE/'e2b_chat_fp32_attention_v2_rendering_proof.json',HERE/'e2b_chat_fp32_attention_v3_cpu_first_attempt.json']}}
    proof=json.loads((HERE/'e2b_chat_fp32_attention_v2_rendering_proof.json').read_text())
    for path,digest in proof['source_sha256'].items():assert sha(path)==digest,path
    source.update(proof['source_sha256'])
    session_path=HERE/'e2b_chat_fp32_attention_v3_graphics_session.json'
    session_proof=json.loads(session_path.read_text())
    for path,digest in session_proof['source_sha256'].items():assert sha(path)==digest,path
    source.update(session_proof['source_sha256']);source[str(session_path)]=sha(session_path)
    fixture=json.loads(Path(original['inputs']).read_text());assert len(fixture['cases'])==2
    packet={'schema':'e2b_actual_chat_FP32_attention_packet_v3','original_packet':original,'source_sha256':source,
        'arithmetic_mode':'default_BF16_body_FP32_attention_FP32_head_stable_selected_VJP_v1',
        'graphics_session':session_proof['graphics_session'],'graphics_session_source':str(session_path),
        'density_thresholds_unchanged':original['thresholds'],'full_checkpoint_sha256':'2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550',
        'coverage_plan':[{'mode':m,'case':c['name'],'prompt_tokens':len(c['input_ids']),
            'resum_segment_index':c['resum_segment_index'],'requested_max_tokens':512,'actual_generated_tokens':'UNMEASURED'}
            for m,c in zip(('base','adapter'),fixture['cases'])],
        'renderer':'Actual /tokenize messages/tools/thinkingTrue must reproduce pinned fixture IDs; vLLM actual auto-openai string-to-text-array normalization; original chat_completion_full_generator engine-terminal observer, no completion -0 suffix',
        'sampler':'CycleWitness actual rawFP32 vs TopKTopP full-vocabulary equality + requested/effective neutral/penalty branch, exact request/seed/action/LoRA epoch; legacy unavailable observations retained',
        'adapter':'Fresh quiet resident100A/B bytes + unused zeros from same retained nonzero SFT export; native full adapter exact name/dtype/shape source copy',
        'precision':'BF16 default body flags[False,True,True,True] unchanged; installed FP32 attention encloses scorer and nativeV3 head scope; attention allow_tf32False during whole FWD/BWD for future learner',
        'scope':'Two harmless representative actual chats. Summary-conditioned fixture is not fresh compactor output. Natural emitted lengths only; no K6/reward/update/training-quality/general-density or32k qualification.',
        'resource_limits':{'gpus':[0,2],'GPU6_excluded':True,'CPU_threads':12,'actor_threads':8,'native_threads':4,
            'host_GiB':64,'added_VRAM_MiB':{'0':30000,'2':22528},'inner_seconds':220,'outer_seconds':240,
            'lifetime':'Actor stops before native load; root queue inherited sharedLAB/exclusiveUUID leases; strict fresh owner ancestry snapshots on rejection'}}
    packet_path=HERE/'e2b_chat_fp32_attention_v3_packet.json';write(packet_path,packet)
    label='e2b_actual_chat_FP32_attention_density_v3'
    manifest={'label':label,'kind':'diagnostic','gpus':[0,2],'cpu_threads':12,'worker_threads':4,
        'max_ram_gib':64,'max_gpu_memory_mib':{'0':30000,'2':22528},'timeout_seconds':240,
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'e2b_chat_fp32_attention_v3.py'),
            '--packet',str(packet_path),'--output','{output}'],
        'source_sha256':{**source,str(packet_path):sha(packet_path)},
        'decision':'Actual two-chat base ordinary + nonzero summary-conditioned density under unchanged .02/.10; 512 output bound, exact renderer/sampler/natural terminal/realized-head/resident/export/mask bindings, no cycle admission.'}
    sys.path.insert(0,str(HERE.parent));from gpu_queue import validate
    validate(manifest);assert not (ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label).exists()
    path=HERE/'e2b_chat_fp32_attention_v3_manifest.json';write(path,manifest)
    write(HERE/'e2b_chat_fp32_attention_v3_preparation.json',{'status':'QUEUE_READY_ROOT_REVIEW','manifest':str(path),
        'manifest_sha256':sha(path),'source_pins':len(manifest['source_sha256']),'CPU_receipt':str(cpu/'receipt.json'),
        'GPU_jobs_launched':0,'old_runtime_files_changed':False})
    print(json.dumps({'manifest':str(path),'sha256':sha(path),'source_pins':len(manifest['source_sha256'])}))


if __name__=='__main__':main()
