"""Exact restoration checks for trusted local adapter/Adam/scheduler state."""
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
