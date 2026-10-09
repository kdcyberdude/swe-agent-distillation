"""Create-only CPU verification + bounded prospective actor/native queue recipe."""
import ast
import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent))
from gpu_queue import validate


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    os.sched_setaffinity(0,[28,29]);began=time.monotonic()
    old=json.loads((HERE/'e2b_actor_density_v1_packet.json').read_text())
    # Existing sources are immutable; stale controller pins fail preparation.
    for path,digest in old['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('Original evidence source changed: '+path)
    resident=json.loads((HERE/'e2b-resident-witness-preparation-v2.json').read_text())
    proof=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_native_head_numerical_v3/worker/head-numerical.json'
    evidence=json.loads(proof.read_text())
    if evidence['status']!='component_accuracy_supported' or not evidence['original_native_selected_scores_reproduced']:
        raise ValueError('Qualified default-body head operation required')
    new=['e2b_actor_density_v5.py','e2b_grpo_native_v2.py','e2b_grpo_native_v3.py',
        'e2b_fp32_head_autograd_v1.py','e2b_stable_selected_logprob_v1.py',
        'e2b_sampler_distribution_witness_v4.py','e2b_sampler_distribution_witness_v3.py','test_e2b_sampler_inactive_penalties_v4.py','e2b_sampler_distribution_witness_v2.py','test_e2b_sampler_request_binding_v3.py','e2b_sampler_distribution_witness_v1.py','test_e2b_sampler_backend_v2.py','test_e2b_sampler_distribution_witness_v1.py',
        'test_e2b_grpo_native_v3.py','test_e2b_actor_density_v2.py','prepare_e2b_actor_density_v5.py']
    paths=[HERE/name for name in new]
    paths+=[ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v2/receipt.json',ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v2/worker/density-diagnostic.json',ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v2/worker/actor.log']
    paths+=[ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v3_r1/receipt.json',ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v3_r1/worker/density-diagnostic.json',ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v3_r1/worker/actor.log']
    paths+=[ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v4/receipt.json',ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v4/worker/density-diagnostic.json',ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_actor_native_density_v4/worker/actor.log']
    paths+=[ROOT/'grpo_workstation_lab/adapters/live_sampler_density_capture_v1.py',proof,
        proof.parent.parent/'receipt.json',HERE/'e2b_head_numerical_v3.py',HERE/'e2b_head_numerical_v3_plan.json']
    installed=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    paths+=[installed/name for name in ['v1/sample/sampler.py','v1/sample/ops/topk_topp_sampler.py',
        'v1/worker/gpu_model_runner.py','v1/worker/gpu_input_batch.py','sampling_params.py',
        'entrypoints/serve/dev/rpc/api_router.py','v1/worker/gpu_worker.py','config/vllm.py','envs.py','v1/engine/input_processor.py','v1/engine/async_llm.py']]
    sources={**old['source_sha256'],**resident['source_sha256'],**{str(path):sha(path) for path in paths}}
    for name in new:ast.parse((HERE/name).read_text())
    tests=['test_e2b_sampler_distribution_witness_v1','test_e2b_grpo_native_v3','test_e2b_actor_density_v2','test_e2b_sampler_backend_v2','test_e2b_sampler_request_binding_v3','test_e2b_sampler_inactive_penalties_v4']
    command=[str(ROOT/'benchmarks/.venv/bin/python'),'-m','unittest','-v',*tests]
    environment={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
        'OPENBLAS_NUM_THREADS':'2','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(HERE)}
    started=time.monotonic();run=subprocess.run(command,env=environment,capture_output=True,text=True,timeout=120)
    rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
    receipt=HERE/'e2b-actor-density-cpu-v5';receipt.mkdir(exist_ok=False)
    snapshots=receipt/'sources';snapshots.mkdir()
    for name in new:
        path=HERE/name;(snapshots/sha(path)).write_bytes(path.read_bytes())
    cpu={'kind':'e2b_actor_density_v5_CPU_verification','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'command':command,'environment':{k:environment[k] for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','PYTHONPATH')},
        'affinity':sorted(os.sched_getaffinity(0)),'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr,
        'wall_seconds':time.monotonic()-started,'peak_child_RSS_bytes':rss,'RAM_cap_bytes':2*2**30,
        'actual_GPU_execution':False,'full_weights_loaded':False,'source_sha256':{str(HERE/n):sha(HERE/n) for n in new}}
    write(receipt/'receipt.json',cpu)
    if run.returncode or rss>2*2**30:raise ValueError('CPU gate failed; retained receipt')
    packet={**old,'kind':'e2b_actual_actor_native_density_packet_v2',
        'arithmetic':'default_BF16_body_FP32_head_stable_selected_VJP_v3','head_qualification':str(proof),
        'actor_overrides':['--enforce-eager','--no-async-scheduling','--worker-extension-cls',
            'e2b_sampler_distribution_witness_v4.DensityWitness','--hf-overrides','{"head_dtype":"float32"}'],
        'actor_extra_environment':{'PYTHONPATH':str(HERE),'VLLM_SERVER_DEV_MODE':'1','VLLM_USE_V2_MODEL_RUNNER':'0'},
        'source_sha256':sources,'sampler_contract':'e2b_observed_neutral_distribution_v2',
        'legacy_sampler_contract_changed':False,'runner_selection':'VLLM_USE_V2_MODEL_RUNNER=0; explicit classic sampler interface, fresh density required',
        'scope':'Actual neutral one-request sampling/HTTP density and100 GPU-resident adapter bytes; prospective FP32-head E2B. No fresh task reward, GRPO update, quality or32k admission.'}
    packet_path=HERE/'e2b_actor_density_v5_packet.json';write(packet_path,packet)
    manifest={'label':'e2b_actual_actor_native_density_v5','kind':'diagnostic','gpus':[0,2],
        'cpu_threads':12,'worker_threads':4,'timeout_seconds':600,'max_ram_gib':48,
        'max_gpu_memory_mib':{'0':30000,'2':22528},
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'e2b_actor_density_v5.py'),
            '--packet',str(packet_path),'--output','{output}'],
        'source_sha256':{**sources,str(packet_path):sha(packet_path)},
        'decision':'Matched defaultBF16-body/FP32-head base+nonzero E2B action density, neutral actual sampler and100 resident adapter tensor witnesses. Stop at first mean>.02/max>.10 or identity/mask/witness failure; no GRPO update.'}
    if (ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']).exists():raise ValueError('Queue label already exists; create a fresh manifest')
    if manifest['label']!='e2b_actual_actor_native_density_v5':raise ValueError('Fresh worker/manifest label identity mismatch')
    validate(manifest);write(HERE/'e2b_actor_density_v5_manifest.json',manifest)
    write(HERE/'e2b_actor_density_v5_preparation.json',{'kind':'e2b_actual_actor_density_v2_preparation',
        'status':'queue_ready_root_review_required','queue_enqueued':False,'GPU_launched':False,
        'tests_passed':16,'CPU_receipt':str(receipt/'receipt.json'),'CPU_receipt_sha256':sha(receipt/'receipt.json'),
        'worker_sha256':sha(HERE/'e2b_actor_density_v5.py'),'native_helper_sha256':sha(HERE/'e2b_grpo_native_v3.py'),
        'sampler_extension_sha256':sha(HERE/'e2b_sampler_distribution_witness_v4.py'),
        'packet_sha256':sha(packet_path),'manifest_sha256':sha(HERE/'e2b_actor_density_v5_manifest.json'),
        'head_component_status':evidence['status'],'head_evidence_sha256':sha(proof),
        'wall_seconds':time.monotonic()-began,'legacy_v1_evidence_preserved':True,
        'strict_precision_scope':'Scoped head forward+VJP only; each context restores caller body flags even after exception',
        'not_measured':['actual FP32 actor/native density','actual sampler full-vocab equality','actual resident adapter bytes',
            'fresh K6 task reward','full GRPO update/export/reload','training quality or32768-token capacity']})
    print(json.dumps({'status':'queue_ready','manifest':str(HERE/'e2b_actor_density_v5_manifest.json'),'tests':16}))


if __name__=='__main__':main()
