"""Fresh optimizer-boundary restore diagnostics on trusted local checkpoints."""
import json


def verify_repeatability(control, restored):
    import torch
    from safetensors.torch import load_file
    a = json.loads((control / 'worker/consumer/run/result.json').read_text())
    b = json.loads((restored / 'worker/consumer/run/result.json').read_text())
    left = [row['sha256'] for row in a['training_inputs'] if row['step'] == 2]
    right = [row['sha256'] for row in b['training_inputs'] if row['step'] == 2]
    x = load_file(str(control / 'worker/consumer/run/trainer/checkpoint-3/adapter_model.safetensors'))
    y = load_file(str(restored / 'worker/consumer/run/trainer/checkpoint-3/adapter_model.safetensors'))
    if x.keys() != y.keys():
        raise ValueError('Continuation changed adapter topology')
    unequal = [name for name in x if not torch.equal(x[name], y[name])]
    numerator = sum(float((x[name].double()-y[name].double()).square().sum()) for name in x)
    denominator = sum(float(x[name].double().square().sum()) for name in x)
    return dict(continuation_state_valid=b.get('restored_state', {}).get('exact', False)
        and b.get('all_cuda_rng_restored_exact', False) and bool(left) and left == right,
        full_state=b.get('restored_state'), input_mask_stream_exact=left == right,
        all_cuda_rng_exact=b.get('all_cuda_rng_restored_exact', False),
        post_update_adapter_exact=not unequal, unequal_tensors=unequal,
        adapter_relative_l2=(numerator/max(denominator, 1e-30))**.5,
        scope='Fresh continuation state and repeatability; different floating-point updates alone do not establish wrong gradients')
