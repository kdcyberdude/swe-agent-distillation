"""CPU preparation and root-only fresh admission for the detached body diagnostic."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

runtime = __import__('baseline32k-large-grpo-native-body-replay-runtime-v3')
controller = __import__('baseline32k-large-grpo-native-body-replay-controller-v3')
ROOT,HERE = runtime.ROOT,runtime.HERE
read,write,sha,require = runtime.read,runtime.write,runtime.sha,runtime.require
PAID = ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1TRAIN8REQUESTS7505E0BASE32KOCT11C'
JOINED = HERE/'baseline32k-large-grpo-cycle-parent-CURRENT-attempt0-joined-v4.json'
HEAD = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-original-first-wave-common-hidden-head-q-diagnostic-v10/worker/rank1.head.json'
FULL = HERE/'baseline32k-large-grpo-cycle-model-full-content-v1.json'
PROOF = HERE/'baseline32k-large-grpo-native-body-replay-CPUproof-v3.json'

def ref(path):
    return dict(path=str(path),sha256=sha(path))

def fixture():
    case = read(JOINED)['calls'][1]
    old,current = case['case'],case['verified']
    witness = read(HEAD)['prespecified_worst_action']
    require(old['seed'] == 2026092900 and old['episode_segment_index'] == 1
        and old['rollout_index'] == 0 and old['generated'][0] == 100
        and old['action_positions'][0] == 1610 and old['server_scores'][0] == -0.20557081699371338
        and current['current_native_logprobs'][0] == -0.20557022094726562
        and current['original_behavior_scores_replaced'] is False
        and current['forced_sampling_logprobs_used_as_current'] is False,
        'Exact paid canonical original native/CURRENT first action')
    value = dict(operation=runtime.operation(),prompt_token_ids=old['prompt'],
        prompt_sha256=hashlib.sha256(runtime.json.dumps(old['prompt'],separators=(',',':')).encode()).hexdigest(),
        learner_HEAD10_witness=witness,historical_native_postsoftcap_sampler_logits_sha256='be4c0b40437c708e5a315af198b09ddcc9979dd2a85e26bea13177dd4de06941',
        underlying_evidence=dict(native_CURRENT_join=ref(JOINED),HEAD10=ref(HEAD),
            server_config=ref(PAID/'server_config.json'),canonical_seed=2026092900,original_task_number=8,
            rollout_id=old['rollout_id'],native_request_id='chatcmpl-ad3d2ce0abc1de3b-a84b17ce'),
        scope='Retained exact native prefix/action and common learnerhidden; old actorhidden unavailable. No old CURRENT authority reuse.')
    runtime.check_fixture(value)
    return value

def prepare():
    value = fixture()
    if runtime.FIXTURE.exists():
        require(read(runtime.FIXTURE) == value,'Retained unchanged exact fixture')
    else:
        write(runtime.FIXTURE,value)
    require(read(PROOF)['passed'] is True and read(PROOF)['GPU_framework_calls'] == 0,
        'Closed actual source/interface/terminal CPU proof')
    full = read(FULL)
    stat = full['after_stat']
    require(full['original_full_hash_matches'] and full['stable_identity'] and full['status'] == 'pass',
        'Actual earned full-content identity proof')
    paths = [Path(runtime.__file__).resolve(),Path(controller.__file__).resolve(),Path(__file__).resolve(),
        HERE/'baseline32k-large-grpo-native-body-replay-CPUproof-v3.py',PROOF,runtime.FIXTURE,
        FULL,JOINED,HEAD,PAID/'server_config.json',PAID/'manifest.json',controller.LOCK_HELPER,
        HERE/'baseline32k-large-grpo-native-body-replay-controller-v2.py',
        HERE/'baseline32k-large-grpo-native-body-replay-runtime-v2.py',
        HERE/'baseline32k-large-grpo-native-body-replay-PREP-v2.json',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/serial_utils.py',
        ROOT/'grpo_workstation_lab/adapters/native_current_head_capture_v1.py',
        HERE/'baseline32k-large-grpo-native-body-replay-controller-v1.py',
        HERE/'baseline32k-large-grpo-native-body-replay-runtime-v1.py',
        HERE/'baseline32k-large-grpo-native-body-replay-PREP-v1.json',
        ROOT/'benchmarks/training_perf/gpu_queue.py',ROOT/'benchmarks/gpu_setup/run.py',
        ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json',
        ROOT/'grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py',
        ROOT/'grpo_workstation_lab/adapters/vllm30_v2_resident_hook_v5.py']
    manifest = read(PAID/'manifest.json')
    paths += [ROOT/name for name in manifest['source_sha256']
        if '/vllm/' in name and name.endswith('.py')]
    site = ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    paths += [site/name for name in ['entrypoints/llm.py','engine/arg_utils.py','config/model.py',
        'config/cache.py','config/kernel.py','config/structured_outputs.py','v1/engine/llm_engine.py',
        'v1/engine/core_client.py','v1/worker/gpu_worker.py','v1/worker/gpu/input_batch.py',
        'v1/executor/uniproc_executor.py','model_executor/models/gemma4.py',
        'model_executor/layers/logits_processor.py','lora/layers/logits_processor.py',
        'lora/layers/base.py','lora/layers/vocab_parallel_embedding.py',
        'model_executor/layers/quantization/compressed_tensors/compressed_tensors.py',
        'model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py']]
    pins = {str(path):sha(path) for path in dict.fromkeys(paths)}
    checkpoint = dict(path=full['model_path'],full_sha256=full['sha256'],
        full_content_receipt=ref(FULL),stat=[stat[x] for x in ('device','inode','size','mtime_ns','ctime_ns')])
    plan = dict(operation=runtime.operation(),controller=str(controller.ENTRY),fixture=str(runtime.FIXTURE),
        source_sha256=pins,checkpoint_identity=checkpoint,gpus=list(range(6)),active_model_gpu=5,
        cpu_threads=26,worker_threads=8,max_ram_gib=168,timeout_seconds=300,
        max_gpu_memory_mib={str(i):(30720 if i == 5 else 64) for i in range(6)},
        estimated_native_actor_peak_plus_reserve_gib=29.85,
        decision='Reproduce retained firsttoken q and capture native bodyhidden/rawhead on exact1610prefix; distinguish learnerbody from head. No rollout rerun or learner qualification.',
        cost='One native PP1/TP1 startup+1610prefix, shadow M1head+one discarded unforced token;≤300s/all6exclusive. Actual cost/memory unknown; no sustained MFU claim.',
        quality_scope='No-grad localization only;0BW/AVG/Adam/newrollouts/fullcycles.',
        source_scope='Installed native runner with original engine knobs; paid staged observer sample AST equals installed. Fresh prefixcache/server-wrapper differences retained unknown until q reproduced.',
        source_proof=ref(PROOF))
    controller.validate(plan)
    write(runtime.PREP,plan)
    return dict(prepared=ref(runtime.PREP),fixture=ref(runtime.FIXTURE),sources=len(pins),GPU_calls=0)

def admit():
    # Root alone executes this after current leases have naturally closed.
    plan = controller.validate(read(runtime.PREP))
    for name,digest in plan['source_sha256'].items():
        require(sha(name) == digest,'Frozen source/input changed: '+name)
    actual = Path(plan['checkpoint_identity']['path']).stat()
    require([actual.st_dev,actual.st_ino,actual.st_size,actual.st_mtime_ns,actual.st_ctime_ns]
        == plan['checkpoint_identity']['stat'],'Stable earned checkpoint identity')
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    queue = __import__('gpu_queue')
    status = queue.sample(ROOT/'grpo_workstation_lab/orchestration')
    require(not status['active_lab_jobs'] and all(not status['gpus'][i]['owners']
        or all(owner['type'] == 'G' for owner in status['gpus'][i]['owners']) for i in range(6)),
        'Actual free training ownership before fresh root admission')
    review_path = HERE/'baseline32k-large-grpo-native-body-replay-root-review-v3.json'
    write(review_path,dict(source_review_passed=True,checked_at_UTC=runtime.utc(),
        source_sha256=plan['source_sha256'],prepared_sha256=sha(runtime.PREP),actual_owners=status,
        qualification_scope=plan['quality_scope'],source_proof=plan['source_proof']))
    admitted = dict(operation=runtime.operation(),prepared_sha256=sha(runtime.PREP),
        root_admission=dict(admitted=True,checked_at_UTC=runtime.utc(),review=ref(review_path)))
    write(runtime.AP,admitted)
    pins = dict(plan['source_sha256'],**{str(runtime.PREP):sha(runtime.PREP),str(runtime.AP):sha(runtime.AP),
        str(review_path):sha(review_path)})
    manifest = dict(label='baseline32k-large-grpo-retained-first-token-native-body-replay-v3',kind='diagnostic',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(controller.ENTRY),'--execute','--output','{output}'],
        gpus=list(range(6)),cpu_threads=26,worker_threads=8,max_ram_gib=168,timeout_seconds=300,
        source_sha256=pins,max_gpu_memory_mib=plan['max_gpu_memory_mib'],decision=plan['decision'])
    queue.validate(manifest)
    path = HERE/'baseline32k-large-grpo-native-body-replay-manifest-v3.json'
    write(path,manifest)
    return dict(admitted=ref(runtime.AP),manifest=ref(path),enqueued=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group();action.add_argument('--prepare',action='store_true');action.add_argument('--admit',action='store_true')
    args = parser.parse_args()
    if not args.prepare and not args.admit:
        print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == ({45} if args.prepare else {46}),
            'Explicit root preparation/admission CPU allocation')
        print(runtime.json.dumps(prepare() if args.prepare else admit()))
