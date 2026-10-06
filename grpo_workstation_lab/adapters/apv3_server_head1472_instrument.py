"""Lab-only vLLM prompt-head hook. Installed in each worker by sitecustomize."""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import stat

PROMPT_LENGTH = 1450
QUERY_INDEX = 1448
TARGET_POSITION = 1449
TARGET_ID = 3927
PROMPT_SHA = '8609fe4bb82efeff29b375a0cf3a2699a079310b4908c9f63dfbb8faf64c4fbe'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def validate_source(path: Path, expected: str):
    require(hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected,
            'installed prompt-logprob source changed')


def summarize_row(raw_row, post_row, token_id, torch):
    """A tiny-row oracle shared with CPU tests; post_row is the actual vLLM output."""
    require(raw_row.ndim == post_row.ndim == 1 and
            raw_row.numel() == post_row.numel() and
            0 <= token_id < post_row.numel(), 'head row/token shape differs')
    post32 = post_row.float()
    pre = float(raw_row[token_id].float().item())
    post = float(post32[token_id].item())
    lse = float(torch.logsumexp(post32, dim=-1).item())
    independent = float(torch.log_softmax(post32, dim=-1)[token_id].item())
    require(all(math.isfinite(x) for x in (pre, post, lse, independent)) and
            abs(independent - (post - lse)) <= 2e-5,
            'head score nonfinite or algebraically inconsistent')
    return {'selected_pre_softcap_logit': pre,
            'selected_post_softcap_logit': post,
            'full_vocab_post_softcap_logsumexp': lse,
            'independent_fp32_log_softmax': independent,
            'raw_head_dtype': str(raw_row.dtype),
            'postcap_dtype': str(post_row.dtype)}


def arming_is_valid(path: Path):
    """Absent during LLM warmup; present only for the one frozen request."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid(),
                'foreign arming file owner/type')
        with os.fdopen(fd) as stream:
            fd = -1
            row = json.load(stream)
    finally:
        if fd != -1:
            os.close(fd)
    expected = {
        'schema_version': 1, 'status': 'armed_after_llm_return',
        'experiment_id': 'APV3SERVERHEAD1472',
        'prompt_ids_sha256': PROMPT_SHA,
        'manifest_sha256': os.environ.get('APV3_HEAD1472_MANIFEST_SHA'),
        'main_pid': int(os.environ.get('APV3_HEAD1472_MAIN_PID', '0')),
        'main_start_ticks': int(os.environ.get('APV3_HEAD1472_MAIN_START_TICKS', '0')),
        'invocation_id': os.environ.get('INVOCATION_ID'),
        'request_count_max': 1,
    }
    require(expected['main_pid'] > 1 and expected['main_start_ticks'] > 0 and
            bool(expected['manifest_sha256']) and bool(expected['invocation_id']) and
            row == expected, 'foreign or malformed arming receipt')
    return True


def wrap_prompt_compute(original, torch, output_path: Path, arming_path: Path):
    """Capture only absolute query 1448 from a single unchunked prompt request."""
    def traced(token_ids, hidden_states, logits_fn, top_count, mode='raw_logprobs'):
        if not arming_is_valid(arming_path):
            return original(token_ids, hidden_states, logits_fn, top_count, mode)
        require(mode == 'raw_logprobs' and top_count == 1 and
                tuple(token_ids.shape) == (PROMPT_LENGTH,) and
                int(hidden_states.shape[0]) == PROMPT_LENGTH and
                int(token_ids[QUERY_INDEX].item()) == TARGET_ID,
                'original one-request prompt logprob layout differs')
        outer = getattr(logits_fn, '__self__', None)
        model = getattr(outer, 'language_model', None)
        require(model is not None and hasattr(model, 'lm_head') and
                hasattr(model, 'logits_processor'),
                'actual delegated Gemma4 head unavailable')
        suppressed = getattr(outer, '_suppress_token_ids', None)
        require(suppressed is None or isinstance(suppressed, (list, tuple, set)),
                'outer suppression token list differs')
        offset = 0
        captured = []
        def observed(states):
            nonlocal offset
            local = QUERY_INDEX - offset if offset <= QUERY_INDEX < offset + states.shape[0] else None
            processor = model.logits_processor
            original_get = processor._get_logits
            actual_raw = []
            def observed_get(*args, **kwargs):
                raw = original_get(*args, **kwargs)
                if local is not None:
                    require(raw is not None and raw.ndim == 2 and
                            raw.shape[0] == states.shape[0],
                            'actual pre-softcap logits shape differs')
                    actual_raw.append(raw[local].detach().clone())
                return raw
            processor._get_logits = observed_get
            try:
                logits = logits_fn(states)
            finally:
                processor._get_logits = original_get
            require(logits is not None and logits.ndim == 2 and
                    logits.shape[0] == states.shape[0], 'vLLM postcap logits shape differs')
            if local is not None:
                require(len(actual_raw) == 1 and
                        actual_raw[0].numel() == logits.shape[-1],
                        'actual pre-softcap logits hook unavailable')
                captured.append(summarize_row(actual_raw[0], logits[local], TARGET_ID, torch))
            offset += states.shape[0]
            return logits
        selected_ids, scores, ranks = original(
            token_ids, hidden_states, observed, top_count, mode)
        require(offset == PROMPT_LENGTH and len(captured) == 1 and
                tuple(selected_ids.shape) == tuple(scores.shape) == (PROMPT_LENGTH, 2) and
                int(selected_ids[QUERY_INDEX, 0].item()) == TARGET_ID,
                'vLLM prompt score row alignment differs')
        selected = float(scores[QUERY_INDEX, 0].item())
        require(math.isfinite(selected), 'raw prompt score nonfinite')
        receipt = {'schema_version': 1, 'status': 'one_prompt_row_captured',
                   'query_position': QUERY_INDEX, 'target_position': TARGET_POSITION,
                   'target_token_id': TARGET_ID, 'prompt_length': PROMPT_LENGTH,
                   'outer_suppression_active': bool(suppressed),
                   'target_suppressed_by_outer': TARGET_ID in suppressed if suppressed else False,
                   'vllm_raw_prompt_logprob': selected,
                   'selected_token_rank': int(ranks[QUERY_INDEX].item()),
                   **captured[0]}
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open('x') as stream:
            json.dump(receipt, stream, sort_keys=True, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        directory = os.open(output_path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return selected_ids, scores, ranks
    return traced


def install():
    import torch
    from vllm.v1.worker.gpu.sample import prompt_logprob
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.lora.layers.logits_processor import LogitsProcessorWithLoRA
    source = Path(prompt_logprob.__file__)
    expected = os.environ['APV3_HEAD1472_PROMPT_SOURCE_SHA']
    validate_source(source, expected)
    validate_source(Path(inspect.getsourcefile(LogitsProcessor)),
                    os.environ['APV3_HEAD1472_LOGITS_SOURCE_SHA'])
    validate_source(Path(inspect.getsourcefile(LogitsProcessorWithLoRA)),
                    os.environ['APV3_HEAD1472_LORA_LOGITS_SOURCE_SHA'])
    output = Path(os.environ['APV3_HEAD1472_CAPTURE'])
    arming = Path(os.environ['APV3_HEAD1472_ARMING'])
    require(output.is_absolute() and output.name == 'head147.json',
            'capture path differs')
    require(arming == output.with_name('arm.json'), 'arming path differs')
    prompt_logprob.compute_prompt_logprobs_with_chunking = wrap_prompt_compute(
        prompt_logprob.compute_prompt_logprobs_with_chunking, torch, output, arming)
    os.environ['APV3_HEAD1472_PATCH_ACTIVE'] = '1'
