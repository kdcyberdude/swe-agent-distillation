"""Exact restoration checks for trusted local adapter/Adam/scheduler state."""
def restore_adapter(model, checkpoint):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    expected = load_file(str(checkpoint / 'adapter_model.safetensors'))
    current = get_peft_model_state_dict(model)
    if expected.keys() != current.keys():
        raise ValueError('Checkpoint adapter inventory differs')
    set_peft_model_state_dict(model, expected)
    if differences(expected, get_peft_model_state_dict(model)):
        raise ValueError('Root adapter restore failed')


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
        return [error for index, value in enumerate(expected) for error in differences(value, actual[index], f'{path}.{index}')]
    return [] if expected == actual else [path]
