"""Default-off fixed-prefix native body witness; no rollout or learner update."""
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / 'benchmarks/training_perf/research'
MODEL = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
FIXTURE = HERE / 'baseline32k-large-grpo-native-body-replay-input-v2.json'
PREP = HERE / 'baseline32k-large-grpo-native-body-replay-PREP-v2.json'
AP = HERE / 'baseline32k-large-grpo-native-body-replay-admitted-v2.json'
UUIDS = ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
    'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
    'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011']

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 8*2**20,
        'Bounded regular source/metadata file')
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')

def utc():
    return datetime.now(timezone.utc).isoformat()

def engine_options():
    # Paid actor omitted dtype/quantization: preserve native auto/config defaults.
    return dict(model=str(MODEL), served_model_name='gemma-4-31b-it-qat-w4a16-ct',
        pipeline_parallel_size=1, tensor_parallel_size=1, max_model_len=32768,
        max_num_seqs=1, max_num_batched_tokens=1024, block_size=16,
        kv_cache_memory_bytes=4831838208, enable_prefix_caching=True,
        language_model_only=True, enable_lora=True, max_lora_rank=32,
        lora_dtype='bfloat16', logprobs_mode='raw_logprobs', async_scheduling=False,
        reasoning_parser='gemma4',
        compilation_config={'inductor_compile_config': {'emulate_precision_casts': True}},
        kernel_config={'ir_op_priority': {'rms_norm': ['native'], 'fused_add_rms_norm': ['native']}})

def operation():
    return dict(kind='large_QAT_fixed_prefix_native_body_q_hidden_diagnostic_v2',
        canonical_task_number=8, task_id='requests_7505', seed=2026092900,
        original_wave_rank=1, original_flat_segment_index=1,
        prompt_tokens=1610, prediction_position=1609, action_position=1610, token_id=100,
        max_combined_tokens=32768, native_engine_options=engine_options(),
        VLLM_USE_V2_MODEL_RUNNER='1', fresh_prefix_cache=True,
        historical_cache_state_unknown=True, detached_unforced_output_tokens=1,
        original_behavior_q=-0.20557081699371338, original_CURRENT_q=-0.20557022094726562,
        historical_q_reproduction_max_abs=1e-4,
        original_q_mean_gate=.02, original_q_max_gate=.10,
        no_grad=True, backward_steps=0, gradient_AVG_executed=False, Adam_steps=0,
        new_rollouts=0, complete_cycles=0, MFU=None, actor_hidden_historically_available=False)

def check_fixture(value):
    require(value['operation'] == operation(), 'Exact declared retained-input operation')
    ids = value['prompt_token_ids']
    require(len(ids) == 1610 and all(type(x) is int and 0 <= x < 262144 for x in ids),
        'Exact represented1610 token prefix')
    require(hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
        == 'ddbe3be6fbf1995405041c4979e71863904eeb6647b51c1f24ea99c8f271c7d7',
        'Paid canonical prefix identity')
    witness = value['learner_HEAD10_witness']
    raw = bytes.fromhex(witness['BF16_hidden_hex'])
    require(len(raw) == 10752 and hashlib.sha256(raw).hexdigest()
        == 'f580789d3d0214c069ea0d2138a10ea9600bca4446bb5e58cf9ea5ad0d28c720',
        'Paid common-learner hidden witness identity')
    require(witness['position'] == 1610 and witness['token_id'] == 100
        and witness['native_M1'] == -1.950899362564087,
        'Prescribed learner control and action unchanged')
    return value

def terminal(witness, fixture):
    delta = abs(witness['native_q'] - fixture['operation']['original_behavior_q'])
    return dict(scope='Detached fixed-prefix native body diagnostic; no original CURRENT authority or earned rollout.',
        historical_q_abs_error=delta, historical_q_reproduced=math.isfinite(delta) and delta <= 1e-4,
        declared_reproduction_max_abs=1e-4,
        justification='Strict diagnostic reproduction tolerance,200x below unchanged original mean q gate; no gate relaxation or learner promotion.',
        old_raw_head_hash_matches=witness['postsoftcap_sampler_logits_sha256'] == fixture['historical_native_postsoftcap_sampler_logits_sha256'],
        fresh_cache_vs_historical_cache_unknown=True, actor_hidden_historically_available=False,
        learner_numerical_qualified=False, training_quality_qualified=False,
        backward_steps=0, gradient_AVG_executed=False, optimizer_steps=0,
        new_rollouts=0, complete_cycles=0, MFU=None)

def bytes_of(torch, tensor):
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()

def install(worker, config):
    """Actual collective_rpc worker callback, armed after model warmup."""
    import torch
    fixture = check_fixture(config['fixture'])
    runner = worker.model_runner
    require(worker.use_v2_model_runner and runner.batch_sharder is None,
        'Actual unsharded native V2 runner')
    require(not hasattr(runner, '_body_replay_original_sample'), 'One bounded observer installation')
    cfg = runner.vllm_config
    require(cfg.model_config.dtype == torch.bfloat16
        and cfg.model_config.quantization == 'compressed-tensors'
        and cfg.model_config.max_model_len == 32768
        and cfg.parallel_config.tensor_parallel_size == cfg.parallel_config.pipeline_parallel_size == 1
        and cfg.scheduler_config.max_num_batched_tokens == 1024
        and cfg.scheduler_config.max_num_seqs == 1
        and cfg.cache_config.block_size == 16
        and cfg.cache_config.enable_prefix_caching
        and cfg.cache_config.kv_cache_memory_bytes == 4831838208,
        'Actual paid model/parallel/cache/scheduler configuration')
    original = runner.sample
    language = runner.model.language_model if hasattr(runner.model,'language_model') else runner.model
    layers = language.model.layers
    require(len(layers) == 60 and not runner.lora_manager.list_adapters(),
        'Original all60-layer zero-adapter native base')
    backends = [layer.self_attn.attn.attn_backend.get_name() for layer in layers]
    kernels = [type(layer.self_attn.qkv_proj.scheme.kernel).__name__ for layer in layers]
    require(set(backends) == {'TRITON_ATTN'} and set(kernels) == {'MarlinLinearKernel'},
        'Actual original TRITON attention/native Marlin body')
    runner._body_replay_original_sample = original
    runner._body_replay_observations = []

    def observed(self, hidden_states, input_batch, grammar_output):
        # This is outside compiled model arithmetic and delegates original sample once.
        require(not torch.is_grad_enabled(), 'No-grad native diagnostic only')
        if input_batch.num_reqs == 1 and input_batch.num_draft_tokens == 0:
            selected_positions = input_batch.positions[input_batch.logits_indices].cpu().tolist()
            if selected_positions == [1609]:
                require(not self._body_replay_observations and grammar_output is None,
                    'One unmodified native query without grammar forcing')
                slot = int(input_batch.idx_mapping_np[0])
                represented = self.req_states.all_token_ids.gpu[slot,:1610].cpu().tolist()
                require(represented == fixture['prompt_token_ids'], 'Actual runner tokens exactly paid prefix')
                state = hidden_states[input_batch.logits_indices]
                model = self.model
                language = model.language_model if hasattr(model,'language_model') else model
                head, processor = language.lm_head, language.logits_processor
                require(tuple(state.shape) == (1,5376) and state.dtype == torch.bfloat16
                    and tuple(head.weight.shape) == (262144,5376) and head.weight.dtype == torch.bfloat16
                    and head.tp_size == 1 and processor.soft_cap == 30 and processor.scale == 1
                    and processor.head_dtype in (None,torch.bfloat16), 'Actual native BF16 softcap30 tied-head geometry')
                version = head.weight._version
                captured = []
                old_get = processor._get_logits
                require('_get_logits' not in processor.__dict__, 'No prior instance head observer to replace')
                def shadow_get(_processor, *args, **kwargs):
                    raw = old_get(*args, **kwargs)
                    require(tuple(raw.shape) == (1,262144) and raw.dtype == torch.bfloat16,
                        'Actual native one-row raw BF16 head')
                    captured.append(hashlib.sha256(bytes_of(torch,raw)).hexdigest())
                    return raw
                processor._get_logits = MethodType(shadow_get,processor)
                try:
                    logits = model.compute_logits(state)
                finally:
                    del processor._get_logits
                require(len(captured) == 1 and logits.dtype == torch.bfloat16
                    and head.weight._version == version, 'One native shadow head, unchanged weights')
                row = logits[0].float()
                native_q = float(row[100] - torch.logsumexp(row,dim=0))
                raw = bytes_of(torch,state)
                learner = torch.frombuffer(bytearray.fromhex(fixture['learner_HEAD10_witness']['BF16_hidden_hex']),
                    dtype=torch.bfloat16).float()
                current = state.detach().float().cpu().reshape(-1)
                delta = current - learner
                witness = dict(checked_at_UTC=utc(),worker_PID=os.getpid(),request_id=input_batch.req_ids[0],
                    represented_prefix_sha256=fixture['prompt_sha256'],prediction_position=1609,action_position=1610,token_id=100,
                    native_q=native_q,raw_head_sha256=captured[0],
                    raw_head_scope='BF16 native tied-head output BEFORE softcap',
                    postsoftcap_sampler_logits_sha256=hashlib.sha256(bytes_of(torch,logits)).hexdigest(),
                    historical_hash_comparison_scope='BF16 native sampler logits AFTER softcap',BF16_hidden_shape=[1,5376],
                    BF16_hidden_sha256=hashlib.sha256(raw).hexdigest(),BF16_hidden_hex=raw.hex(),
                    learner_hidden_relative_L2=float(delta.norm()/learner.norm().clamp_min(1e-30)),
                    learner_hidden_max_abs=float(delta.abs().max()),
                    learner_hidden_equal_elements=int((delta == 0).sum()),
                    native_head_quant_method=type(head.quant_method).__name__,head_weight_version_before_after=[version,head.weight._version],
                    head_weight_data_ptr=head.weight.data_ptr(),
                    native_model_class=type(model).__name__,native_language_class=type(language).__name__,
                    native_attention_backend_by_layer=backends,native_QKV_kernel_by_layer=kernels,
                    final_chunk_computed_tokens=int(input_batch.num_computed_tokens_np[0]),
                    final_chunk_scheduled_tokens=int(input_batch.num_scheduled_tokens[0]),
                    raw_head_ref_scope='Actual native head shadow call on finalhidden; subsequent unforced sampling unchanged.',
                    historical_actor_hidden_unavailable=True,FP64_used=False,full_FP32_head_copy=False)
                require(math.isfinite(native_q) and bool(torch.isfinite(current).all()), 'Finite native witness')
                write(Path(config['output'])/'native-body-witness.json',witness)
                self._body_replay_observations.append(witness)
        return original(hidden_states,input_batch,grammar_output)

    runner.sample = MethodType(observed,runner)
    return dict(installed=True,worker_PID=os.getpid(),runner_class=type(runner).__name__)

def uninstall(worker):
    runner = worker.model_runner
    require(hasattr(runner,'_body_replay_original_sample'), 'Actual installed observer before teardown')
    runner.sample = runner._body_replay_original_sample
    del runner._body_replay_original_sample
    observations = len(runner._body_replay_observations)
    del runner._body_replay_observations
    return dict(restored_original_sample=True,observations=observations,worker_PID=os.getpid())

def run_native(output, fixture, factory=None, sampling_factory=None):
    if factory is None:
        from vllm import LLM, SamplingParams
        factory,sampling_factory = LLM,SamplingParams
    engine = None
    installed = False
    try:
        engine = factory(**engine_options())
        result = engine.collective_rpc(install,timeout=30,args=({'fixture':fixture,'output':str(output)},))
        require(len(result) == 1 and result[0]['installed'], 'One actual native worker observer')
        installed = True
        params = sampling_factory(temperature=1,top_p=1,top_k=0,max_tokens=1,logprobs=0)
        answers = engine.generate([{'prompt_token_ids':fixture['prompt_token_ids']}],params,use_tqdm=False)
        require(len(answers) == 1 and len(answers[0].outputs) == 1, 'One detached replay output')
        ids = list(answers[0].outputs[0].token_ids)
        require(len(ids) <= 1, 'At most one unforced disposable token; never an earned action')
        write(Path(output)/'discarded-detached-output.json',dict(token_ids=ids,not_an_earned_rollout=True,
            original_behavior_not_replaced=True,tools_called=0,rewards_created=0,optimizer_steps=0))
        witness = read(Path(output)/'native-body-witness.json')
        conclusion = terminal(witness,fixture)
        write(Path(output)/'diagnostic-result.json',conclusion)
        return conclusion
    finally:
        if engine is not None:
            try:
                if installed:
                    restored = engine.collective_rpc(uninstall,timeout=15)
                    write(Path(output)/'observer-teardown.json',dict(actual_workers=restored))
            finally:
                engine.llm_engine.engine_core.shutdown(timeout=15)
