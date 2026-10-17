"""Compare trusted local checkpoint state with its live restored counterpart."""
def restore_default_adapter(model, checkpoint):
    """Load the root adapter when Trainer instead visits the saved ref subdir.

    GRPO saves default at the checkpoint root and its frozen reference under
    ref/. Transformers5.8 loads only subdirectory adapters in this layout.
    Copy before train/optimizer construction, retaining Parameter identities.
    """
    from pathlib import Path
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    state = load_file(str(Path(checkpoint) / 'adapter_model.safetensors'))
    loaded = set_peft_model_state_dict(model, state, adapter_name='default')
    errors = differences(state, get_peft_model_state_dict(model, adapter_name='default'))
    if loaded.unexpected_keys or errors:
        raise ValueError('Explicit default adapter restore failed: ' + str(errors))
    return dict(exact=True, tensors=len(state), scope='Root default adapter only; Trainer restores ref/Adam/scheduler/RNG')


def differences(expected, actual, path='state'):
    import torch
    if isinstance(expected, torch.Tensor):
        same = isinstance(actual, torch.Tensor) and expected.dtype == actual.dtype and torch.equal(expected.cpu(), actual.cpu())
        return [] if same else [path]
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            return [path + '.keys']
        return [error for key in expected for error in differences(expected[key], actual[key], f'{path}.{key}')]
    if isinstance(expected, (tuple, list)):
        if type(expected) is not type(actual) or len(expected) != len(actual):
            return [path + '.length']
        return [error for i, value in enumerate(expected) for error in differences(value, actual[i], f'{path}.{i}')]
    return [] if expected == actual else [path]
