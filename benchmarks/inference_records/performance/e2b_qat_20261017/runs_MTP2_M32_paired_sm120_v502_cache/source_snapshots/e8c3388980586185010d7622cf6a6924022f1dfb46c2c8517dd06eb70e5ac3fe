import pytest

from inference_adk_qat_mtp_compatibility import validate_runtime


def runtime():
    return dict(runner_module='vllm.v1.worker.gpu.model_runner', speculator='Gemma4Speculator',
        method='mtp', drafts=2, rejection_method='standard', target_quantization='compressed-tensors',
        target_dtype='torch.bfloat16', draft_dtype='torch.bfloat16', draft_quantization=None,
        shared_embeddings=True, observer_installed=True, successful_native_calls=dict(propose=20, verify=18),
        kv_sharing_targets=[f'language_model.model.layers.{index}.self_attn.attn' for index in (13, 13, 13, 14)])


def test_native_verification_and_original_target_sharing_are_required():
    validate_runtime(runtime())
    for key in ('propose', 'verify'):
        changed = runtime()
        changed['successful_native_calls'][key] = 0
        with pytest.raises(ValueError):
            validate_runtime(changed)


@pytest.mark.parametrize('change', [dict(runner_module='vllm.v1.worker.gpu_model_runner'),
    dict(rejection_method='synthetic'), dict(draft_quantization='compressed-tensors'),
    dict(target_dtype='torch.float16'), dict(drafts=4), dict(shared_embeddings=False),
    dict(observer_installed=False), dict(kv_sharing_targets=['wrong']*4)])
def test_changed_runtime_or_nonstandard_verification_is_rejected(change):
    with pytest.raises(ValueError):
        validate_runtime(dict(runtime(), **change))


def test_four_draft_runtime_requires_explicit_expected_depth_and_standard_verification():
    value = dict(runtime(), drafts=4)
    validate_runtime(value, draft_tokens=4)
    for changed in (runtime(), dict(value, rejection_method='synthetic')):
        with pytest.raises(ValueError):
            validate_runtime(changed, draft_tokens=4)
